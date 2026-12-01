//! Embedded PC-relative `.rodata` constant pool helpers for RDNA2 `s_getpc_b64` (`#663`).
//!
//! AMD RDNA2 (GFX10.3) shaders embed read-only lookup tables and constant pools after
//! `s_endpgm` in their own binary slice, addressing them via:
//!   `s_getpc_b64 s[lo:hi]` -> `s_add_u32 s_lo, s_lo, rel_off` -> `s_addc_u32 s_hi, s_hi, 0`
//! and consuming them either via `s_load_dword*` / `s_buffer_load_*` or by assembling a
//! 4-dword hardware V# descriptor (`s_movk_i32 num_records`, `s_mov_b32 flags`) for
//! `buffer_load_*` / `tbuffer_load_*`.
//!
//! Resolving these pools from the shader's own byte slice lets SMEM constant loads fold
//! directly to immediate `u32` values (including inline descriptors/samplers) and lets
//! dynamic SMEM/MUBUF/MTBUF reads lower to self-contained module-scope `var<private>`
//! `array<u32, N>` constant pools with zero `@group/@binding` slots and zero unresolved
//! `unsupported_salu_op` bindings.

/// Upper bound on bytes extracted into a single inline WGSL `.rodata` pool (`64 KiB` =
/// `16_384` `u32` words), preventing malformed V# `num_records` from bloating emitted WGSL.
pub(super) const MAX_RODATA_POOL_BYTES: usize = 65_536;

/// Deduplication key identifying an embedded `.rodata` slice within a shader binary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct RodataPoolSpec {
    pub(super) byte_offset: u32,
    pub(super) byte_len: u32,
}

/// Extracted little-endian `u32` words for one module-scope `var<private>` `.rodata` pool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct RodataPoolPlan {
    pub(super) byte_offset: u32,
    pub(super) dwords: Vec<u32>,
}

/// Read `count` little-endian `u32` dwords from `shader_bytes` starting at `byte_offset`,
/// enforcing optional `byte_limit` (from a V# `num_records`) with exact RDNA2 OOB-zero
/// semantics for tail bytes past the pool end.
///
/// Returns `None` if `byte_offset` is negative, `count == 0`, or `byte_offset` lies
/// completely outside `shader_bytes` (or past `byte_limit`).
pub(super) fn read_rodata_dwords(
    shader_bytes: &[u8],
    byte_offset: i32,
    count: u8,
    byte_limit: Option<u32>,
) -> Option<Vec<u32>> {
    if byte_offset < 0 || count == 0 {
        return None;
    }
    let start = byte_offset as usize;
    if start >= shader_bytes.len() {
        return None;
    }
    let end_limit = match byte_limit {
        Some(lim) if lim > 0 => start.saturating_add(lim as usize).min(shader_bytes.len()),
        Some(_) => return None,
        None => shader_bytes.len(),
    };
    if start >= end_limit {
        return None;
    }
    let n = usize::from(count);
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let base = start.saturating_add(k * 4);
        let mut raw = [0u8; 4];
        for (b_idx, slot) in raw.iter_mut().enumerate() {
            let pos = base.saturating_add(b_idx);
            if pos < end_limit {
                *slot = shader_bytes[pos];
            }
        }
        out.push(u32::from_le_bytes(raw));
    }
    Some(out)
}

/// Resolve an in-bounds [`RodataPoolSpec`] for a PC-relative pointer at `byte_offset`
/// within `shader_bytes`, bounded by `num_records` (when non-zero and `!idxen`) and
/// [`MAX_RODATA_POOL_BYTES`].
pub(super) fn resolve_pc_relative_pool(
    shader_bytes: &[u8],
    byte_offset: i32,
    num_records: Option<u32>,
    idxen: bool,
) -> Option<RodataPoolSpec> {
    if byte_offset < 0 {
        return None;
    }
    let base = byte_offset as usize;
    if base >= shader_bytes.len() {
        return None;
    }
    let avail = shader_bytes.len() - base;
    let raw_len = match num_records {
        Some(nr) if nr > 0 && !idxen => (nr as usize).min(avail),
        _ => avail,
    };
    let byte_len = raw_len.min(MAX_RODATA_POOL_BYTES);
    if byte_len == 0 {
        return None;
    }
    Some(RodataPoolSpec {
        byte_offset: base as u32,
        byte_len: byte_len as u32,
    })
}

/// Materialize all `ceil(spec.byte_len / 4)` little-endian `u32` dwords from `shader_bytes`
/// for `spec`, zero-padding any trailing partial dword.
pub(super) fn extract_rodata_pool_dwords(
    shader_bytes: &[u8],
    spec: RodataPoolSpec,
) -> Option<Vec<u32>> {
    let base = spec.byte_offset as usize;
    let len = (spec.byte_len as usize).min(MAX_RODATA_POOL_BYTES);
    if len == 0 || base >= shader_bytes.len() {
        return None;
    }
    let end = base.saturating_add(len).min(shader_bytes.len());
    let actual_len = end.saturating_sub(base);
    if actual_len == 0 {
        return None;
    }
    let word_count = actual_len.div_ceil(4);
    let mut dwords = Vec::with_capacity(word_count);
    for w in 0..word_count {
        let pos = base + w * 4;
        let mut raw = [0u8; 4];
        for (i, slot) in raw.iter_mut().enumerate() {
            if pos + i < end {
                *slot = shader_bytes[pos + i];
            }
        }
        dwords.push(u32::from_le_bytes(raw));
    }
    Some(dwords)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_and_extracts_aligned_and_tail_padded_rodata_safely() {
        let mut bytes = vec![0u8; 16];
        bytes.extend_from_slice(&0x1122_3344u32.to_le_bytes());
        bytes.extend_from_slice(&0x5566_7788u32.to_le_bytes());
        bytes.extend_from_slice(&[0xAA, 0xBB]); // 2-byte partial tail

        assert_eq!(
            read_rodata_dwords(&bytes, 16, 3, None),
            Some(vec![0x1122_3344, 0x5566_7788, 0x0000_BBAA])
        );
        assert_eq!(read_rodata_dwords(&bytes, -4, 1, None), None);
        assert_eq!(read_rodata_dwords(&bytes, 26, 1, None), None);

        let spec = resolve_pc_relative_pool(&bytes, 16, Some(512), false)
            .expect("in-bounds pool must resolve");
        assert_eq!(
            spec,
            RodataPoolSpec {
                byte_offset: 16,
                byte_len: 10,
            }
        );
        assert_eq!(
            extract_rodata_pool_dwords(&bytes, spec),
            Some(vec![0x1122_3344, 0x5566_7788, 0x0000_BBAA])
        );
    }

    #[test]
    fn respects_num_records_and_max_pool_cap() {
        let bytes = vec![0xCDu8; MAX_RODATA_POOL_BYTES + 256];
        let spec_small = resolve_pc_relative_pool(&bytes, 64, Some(16), false).unwrap();
        assert_eq!(spec_small.byte_len, 16);
        let dwords = extract_rodata_pool_dwords(&bytes, spec_small).unwrap();
        assert_eq!(dwords, vec![0xCDCD_CDCD; 4]);

        let spec_capped = resolve_pc_relative_pool(&bytes, 0, Some(u32::MAX), false).unwrap();
        assert_eq!(spec_capped.byte_len as usize, MAX_RODATA_POOL_BYTES);
    }
}
