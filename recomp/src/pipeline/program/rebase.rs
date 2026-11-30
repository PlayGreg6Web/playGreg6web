//! Image base assignment and build-time rebasing of a program's modules.

use crate::image::{self, BaseRelocKind, DIR_BASERELOC, IMAGE_FILE_RELOCS_STRIPPED};
use crate::pe::Pe64;

/// Image ranges are reserved in units of the Windows allocation granularity.
pub const ALLOCATION_GRANULARITY: u64 = 0x1_0000;
/// Every module must end below the runtime's virtual module handles
/// (`kVirtualModuleBase` in `runtime/os/win32_loader.h`).
pub const ADDRESS_LIMIT: u64 = 0x0000_7FF8_0000_0000;
/// Default range every module must lie in: the runtime's guest image pool `[4 GiB, 16 GiB)`
/// (O18, `docs/wasm_abi.md` "Guest Address Space"; identity-mapped in the browser).
pub const DEFAULT_ADDRESS_POOL: (u64, u64) = (0x1_0000_0000, 0x4_0000_0000);

/// One module to place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Request {
    pub name: String,
    pub preferred_base: u64,
    pub size_of_image: u32,
    /// `IMAGE_FILE_RELOCS_STRIPPED` is not set (the module can be moved).
    pub relocatable: bool,
}

/// Reserved extent of an image: `SizeOfImage` rounded up to the allocation granularity.
pub fn reserved_size(size_of_image: u32) -> u64 {
    u64::from(size_of_image).next_multiple_of(ALLOCATION_GRANULARITY)
}

/// Assigns every module a disjoint range inside `pool` (`[lo, hi)`, at most up to
/// [`ADDRESS_LIMIT`]), in request order: a module keeps its preferred base when
/// `[base, base + reserved)` lies in the pool and overlaps nothing placed before it; otherwise it
/// goes to the lowest granularity-aligned address at or above `max(preferred base, lo)` where it
/// fits in the pool, or, when there is none, the lowest such address at or above `lo` (a module
/// that cannot be moved is an error). With the executable first and inside the pool it keeps its
/// base, and the result depends only on the requests, their order and the pool.
pub fn assign_bases(requests: &[Request], pool: (u64, u64)) -> Result<Vec<u64>, String> {
    let (lo, hi) = (
        pool.0.max(ALLOCATION_GRANULARITY),
        pool.1.min(ADDRESS_LIMIT),
    );
    if lo >= hi {
        return Err(format!(
            "empty address pool [0x{:x}, 0x{:x})",
            pool.0, pool.1
        ));
    }
    let mut placed: Vec<(u64, u64)> = Vec::new();
    let mut bases = Vec::with_capacity(requests.len());
    for request in requests {
        let size = reserved_size(request.size_of_image);
        let fits = |start: u64, placed: &[(u64, u64)]| {
            start >= lo
                && start.checked_add(size).is_some_and(|end| end <= hi)
                && placed.iter().all(|&(s, e)| start + size <= s || e <= start)
        };
        let base = if fits(request.preferred_base, &placed) {
            request.preferred_base
        } else if !request.relocatable {
            return Err(format!(
                "{} has its relocations stripped and cannot move from its preferred base 0x{:x},                  which overlaps another module or lies outside the address pool [0x{lo:x}, 0x{hi:x})",
                request.name, request.preferred_base
            ));
        } else {
            let first_fit = |from: u64| {
                let start = from.next_multiple_of(ALLOCATION_GRANULARITY);
                let mut candidates: Vec<u64> = placed
                    .iter()
                    .map(|&(_, end)| end.next_multiple_of(ALLOCATION_GRANULARITY))
                    .filter(|&c| c >= start)
                    .collect();
                candidates.push(start);
                candidates.sort_unstable();
                candidates.into_iter().find(|&c| fits(c, &placed))
            };
            first_fit(request.preferred_base.max(lo))
                .or_else(|| first_fit(lo))
                .ok_or_else(|| {
                    format!(
                        "no free range of 0x{size:x} bytes in the address pool [0x{lo:x}, 0x{hi:x}) for {}",
                        request.name
                    )
                })?
        };
        placed.push((base, base + size));
        bases.push(base);
    }
    Ok(bases)
}

/// Whether the PE can be moved from its preferred base.
pub fn relocatable(pe: &Pe64) -> bool {
    pe.coff.characteristics & IMAGE_FILE_RELOCS_STRIPPED == 0
}

/// The file bytes of `pe` as if the loader had mapped it at `new_base`: every base relocation
/// site gets `new_base - preferred` added (`DIR64` 64-bit, `HIGHLOW` low 32 bits, exactly like
/// [`image::apply_relocations`]) and `OptionalHeader.ImageBase` becomes `new_base`. Everything
/// derived from the result (discovery, lifted constants, `.pdata` and EH VAs, export and IAT
/// VAs, TLS directory, the packed image) is then consistent with `new_base`, and the guest image
/// loads there without further relocation. Sites outside file-backed bytes are an error (the
/// file cannot carry the relocated value).
pub fn rebase_pe(file: &[u8], pe: &Pe64, new_base: u64) -> Result<Vec<u8>, String> {
    let preferred = pe.optional.image_base;
    let mut bytes = file.to_vec();
    if new_base == preferred {
        return Ok(bytes);
    }
    if !relocatable(pe) {
        return Err("relocations stripped (IMAGE_FILE_RELOCS_STRIPPED)".to_string());
    }
    let relocations = match pe.optional.data_directory(DIR_BASERELOC) {
        Some(dir) => {
            let start = pe
                .rva_to_file_offset(dir.virtual_address)
                .ok_or("base relocation directory is not file-backed")?;
            let end = start + dir.size as usize;
            if dir.size == 0
                || pe.rva_to_file_offset(dir.virtual_address + dir.size - 1) != Some(end - 1)
            {
                return Err("base relocation directory is not contiguous in the file".to_string());
            }
            image::parse_base_relocations(&file[start..end])
                .map_err(|e| format!("bad base relocations: {e}"))?
                .relocations
        }
        None => Vec::new(),
    };
    let delta = new_base.wrapping_sub(preferred);
    // Pre-index non-overlapping sections once so sorted relocations resolve in O(1) amortized.
    let mut spans: Vec<(u32, u32, u32, usize)> = Vec::with_capacity(pe.sections.len());
    let mut all_valid = true;
    for s in &pe.sections {
        let virt = s.virtual_extent();
        if virt == 0 {
            continue;
        }
        if s.checked_virtual_end().is_none() || s.checked_raw_end().is_none() {
            all_valid = false;
            break;
        }
        let Ok(raw_off) = usize::try_from(s.raw_offset) else {
            all_valid = false;
            break;
        };
        spans.push((s.virtual_address, virt, s.mapped_raw_size(), raw_off));
    }
    spans.sort_unstable_by_key(|s| s.0);
    let fast = all_valid && spans.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0);
    let mut span_idx = 0usize;
    let file_len = bytes.len();
    for reloc in &relocations {
        let width = reloc.kind.width();
        let width_usize = width as usize;
        let fast_offset = if fast {
            while span_idx < spans.len() && reloc.rva >= spans[span_idx].0 + spans[span_idx].1 {
                span_idx += 1;
            }
            spans
                .get(span_idx)
                .and_then(|&(va, _virt, mapped_raw, raw_off)| {
                    let delta_rva = reloc.rva.checked_sub(va)?;
                    let end_delta = delta_rva.checked_add(width)?;
                    if end_delta <= mapped_raw {
                        let off = raw_off.checked_add(usize::try_from(delta_rva).ok()?)?;
                        (off.checked_add(width_usize)? <= file_len).then_some(off)
                    } else {
                        None
                    }
                })
        } else {
            None
        };
        let offset = match fast_offset {
            Some(o) => o,
            None => pe
                .rva_to_file_offset(reloc.rva)
                .filter(|&o| {
                    pe.rva_to_file_offset(reloc.rva + width - 1) == Some(o + width_usize - 1)
                })
                .ok_or_else(|| {
                    format!(
                        "base relocation at RVA 0x{:x} lies outside file-backed bytes",
                        reloc.rva
                    )
                })?,
        };
        match reloc.kind {
            BaseRelocKind::Dir64 => {
                let slot = &mut bytes[offset..offset + 8];
                let value = u64::from_le_bytes(slot.try_into().expect("8 bytes"));
                slot.copy_from_slice(&value.wrapping_add(delta).to_le_bytes());
            }
            BaseRelocKind::HighLow => {
                let slot = &mut bytes[offset..offset + 4];
                let value = u32::from_le_bytes(slot.try_into().expect("4 bytes"));
                slot.copy_from_slice(&value.wrapping_add(delta as u32).to_le_bytes());
            }
        }
    }
    // OptionalHeader64.ImageBase: PE signature (4) + COFF header (20) + 24.
    let field = pe.e_lfanew as usize + 4 + 20 + 24;
    bytes[field..field + 8].copy_from_slice(&new_base.to_le_bytes());
    Ok(bytes)
}
