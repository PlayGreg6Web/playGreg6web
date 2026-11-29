//! Unbounded extent inference, function-pointer tables, and instruction-boundary sweeps.

use iced_x86::{Decoder, DecoderOptions, Instruction};

use crate::cfg::{JumpTable, JumpTableIndex};
use crate::code_image::CodeImage;

use super::MAX_JUMP_TABLE_ENTRIES;
use super::types::{EntryEncoding, read};

/// Fewest leading entries an inferred table must have.
const MIN_INFERRED_ENTRIES: usize = 2;
/// Most entries read for an inferred table.
pub(super) const MAX_INFERRED_ENTRIES: usize = 4096;
/// Largest `.pdata` gap accepted as the extent of a leaf function's inferred table.
const MAX_LEAF_GAP: u64 = 0x1000;

/// A matched table load (`[base + index*scale]` on a known table base, the dispatch shape of a
/// compiled switch) whose index bound the slice cannot prove, e.g. a remainder computed by a loop
/// or a merge with several incoming paths. The table is read from index 0 while entries land
/// inside the `.pdata` function that contains the jump, each on an instruction start
/// ([`Boundaries`]); the first entry that does not ends it.
/// Over-reading only adds case blocks inside the function, under-reading leaves a value to the
/// runtime dispatcher (see [`JumpTable::inferred`]). A jump outside every `.pdata` range is in a
/// leaf function (no unwind data): its cases are taken from the jump to the next discovered
/// function entry (`leaf` = `[entry, next entry)`), inside the gap between the neighbouring
/// `.pdata` ranges (bounded on both sides, at most [`MAX_LEAF_GAP`] bytes). Not done without a
/// `.pdata` owner or both bounds.
pub(super) fn infer_extent(
    image: &CodeImage<'_>,
    jmp: &Instruction,
    load_site: u64,
    table: u64,
    encoding: EntryEncoding,
    leaf: Option<(u64, u64)>,
    limit: usize,
) -> Option<JumpTable> {
    if limit < MIN_INFERRED_ENTRIES {
        return None;
    }
    let owner = image.function_table.function_at(jmp.ip());
    let leaf_gap = match owner {
        Some(_) => None,
        None => {
            let (gap_start, gap_end) = image
                .function_table
                .gap_at(jmp.ip())
                .filter(|(start, end)| end.checked_sub(*start).is_some_and(|g| g <= MAX_LEAF_GAP))?;
            let (entry, next) = leaf?;
            let (start, end) = (entry.max(gap_start), next.min(gap_end));
            (start <= jmp.ip() && jmp.ip() < end).then_some(())?;
            let next_ip = jmp.next_ip();
            // Reject IP wraparound and empty post-dispatch spans.
            (next_ip > jmp.ip() && next_ip < end).then_some(())?;
            // Cases after the dispatch only: an over-read entry that lands before it (e.g. inside
            // another switch's dispatch sequence) would split blocks of proven code.
            Some((next_ip, end))
        }
    };
    let inside = |target: u64| match leaf_gap {
        Some((start, end)) => (start..end).contains(&target),
        None => image.function_table.function_at(target) == owner,
    };
    let entry_size = encoding.entry_size();
    let cap = limit
        .min(MAX_INFERRED_ENTRIES)
        .min(usize::try_from(MAX_JUMP_TABLE_ENTRIES).unwrap_or(usize::MAX));
    let mut boundaries = Boundaries::default();
    let mut targets = Vec::new();
    let mut va = table;
    while targets.len() < cap {
        let Some(chunk) = read(image, va, entry_size) else {
            break;
        };
        let Some(target) = encoding.decode(chunk) else {
            break;
        };
        // An entry inside an instruction is not a case: it is past the table's end (e.g. the
        // next table, whose entries are relative to another base).
        let sweep_from = leaf_gap.map(|(start, _)| start);
        if image.code_bytes(target).is_err()
            || !inside(target)
            || !boundaries.on_boundary(image, target, sweep_from)
        {
            break;
        }
        targets.push(target);
        let Some(next_va) = va.checked_add(entry_size) else {
            break;
        };
        va = next_va;
    }
    (targets.len() >= MIN_INFERRED_ENTRIES).then(|| JumpTable {
        site: jmp.ip(),
        load_site,
        table,
        targets,
        index: None,
        inferred: true,
        alternates: Vec::new(),
    })
}

/// Whether `va` is the first byte of a function: a `.pdata` function start, or, in code no
/// `.pdata` range covers (a leaf function has no unwind data), a 16-byte aligned address that
/// follows `int3` / `nop` padding. Never true for an address inside a `.pdata` range, so a
/// mid-function pointer is not taken for a function.
pub(crate) fn is_function_start(image: &CodeImage<'_>, va: u64) -> bool {
    if image.code_bytes(va).is_err() {
        return false;
    }
    match image.function_table.range_at(va) {
        Some(r) => r.start == va && r.function == va,
        None => {
            va.is_multiple_of(16)
                && va
                    .checked_sub(1)
                    .and_then(|prev| image.bytes_at(prev, 1))
                    .is_some_and(|b| matches!(b, [0xcc | 0x90]))
        }
    }
}

/// Maximum consecutive unrelocated null (`0u64`) sentinel slots skipped inside a sparse relocated
/// function-pointer table by [`infer_fn_table_capped`].
const MAX_INTERIOR_NULL_SLOTS: usize = 4;

/// Whether `table` is a relocated 64-bit function-pointer table (bounded or inferred, single or
/// multi-base alternates): backed by PE `DIR64` data relocations and every target is the start of
/// a function other than the jumping one.
pub(crate) fn is_fn_table(image: &CodeImage<'_>, table: &JumpTable) -> bool {
    if image.data_relocs.is_empty() || table.targets.is_empty() {
        return false;
    }
    if table.inferred && table.targets.len() < MIN_INFERRED_ENTRIES {
        return false;
    }
    let has_reloc_slot = |t: &JumpTable| {
        image.data_relocs.contains(&t.table)
            || t.table
                .checked_add(8)
                .is_some_and(|next| image.data_relocs.contains(&next))
    };
    if !table.tables().all(has_reloc_slot) {
        return false;
    }
    let owner = image.function_table.function_at(table.site);
    table
        .all_targets()
        .all(|t| is_function_start(image, t) && (owner.is_none() || owner != Some(t)))
}

/// Bounded 64-bit absolute function-pointer table (`jmp [base + idx*8]` / `mov r, [base + idx*8];
/// jmp r`) with a proven index range `[bound.min, bound.max]`. Every slot in the proven range must
/// be either a `DIR64`-relocated [`is_function_start`] pointer or an unrelocated `0` sentinel;
/// dense tables stay `inferred: false` while null-padded tables become `inferred: true` (requiring
/// at least [`MIN_INFERRED_ENTRIES`] valid function targets).
pub(super) fn resolve_bounded_fn_table(
    image: &CodeImage<'_>,
    jmp: &Instruction,
    load_site: u64,
    table_start: u64,
    count_usize: usize,
    index: Option<JumpTableIndex>,
) -> Option<JumpTable> {
    if count_usize == 0 || image.data_relocs.is_empty() {
        return None;
    }
    let owner = image.function_table.function_at(jmp.ip());
    let mut targets = Vec::with_capacity(count_usize);
    let mut has_nulls = false;
    let mut va = table_start;
    for _ in 0..count_usize {
        let raw = read(image, va, 8).and_then(|chunk| EntryEncoding::Absolute64.decode(chunk))?;
        if image.data_relocs.contains(&va) {
            if !is_function_start(image, raw) || (owner.is_some() && owner == Some(raw)) {
                return None;
            }
            targets.push(raw);
        } else if raw == 0 {
            has_nulls = true;
        } else {
            return None;
        }
        va = va.checked_add(8)?;
    }
    if targets.is_empty() || (has_nulls && targets.len() < MIN_INFERRED_ENTRIES) {
        return None;
    }
    Some(JumpTable {
        site: jmp.ip(),
        load_site,
        table: table_start,
        targets,
        index: if has_nulls { None } else { index },
        inferred: has_nulls,
        alternates: Vec::new(),
    })
}

/// An unbounded read of a 64-bit pointer table (`jmp [base + index*8]`) whose entries are
/// function starts rather than case labels of the jumping function: a tail call through a
/// function-pointer table. The table is read from index 0 while every non-zero slot is a
/// base-relocated pointer (`.rdata` slots the loader rewrites, [`CodeImage::data_relocs`]) whose
/// value is the start of a function ([`is_function_start`]); at most one leading unrelocated `0`
/// sentinel (for 1-based enum tables) and runs of up to [`MAX_INTERIOR_NULL_SLOTS`] unrelocated
/// `0` slots between valid entries are skipped. The first non-zero invalid slot or longer zero
/// run ends it, so the extent stops at the next unrelocated word, symbol, padding, or table.
/// Fewer than [`MIN_INFERRED_ENTRIES`] entries do not count. The table is never assumed complete:
/// the lifted `switch` sends every other value through the runtime dispatcher, as for an
/// unresolved jump. Without relocation data nothing is recognised.
pub(super) fn infer_fn_table_capped(
    image: &CodeImage<'_>,
    jmp: &Instruction,
    load_site: u64,
    table: u64,
    encoding: EntryEncoding,
    limit: usize,
) -> Option<JumpTable> {
    if encoding != EntryEncoding::Absolute64
        || limit < MIN_INFERRED_ENTRIES
        || image.data_relocs.is_empty()
    {
        return None;
    }
    let owner = image.function_table.function_at(jmp.ip());
    let cap = limit
        .min(MAX_INFERRED_ENTRIES)
        .min(usize::try_from(MAX_JUMP_TABLE_ENTRIES).unwrap_or(usize::MAX));
    let mut targets = Vec::new();
    let mut va = table;
    let mut consecutive_nulls: usize = 0;
    for slot_idx in 0..cap {
        let Some(raw) =
            read(image, va, 8).and_then(|chunk| EntryEncoding::Absolute64.decode(chunk))
        else {
            break;
        };
        if image.data_relocs.contains(&va) {
            if !is_function_start(image, raw) || (owner.is_some() && owner == Some(raw)) {
                break;
            }
            targets.push(raw);
            consecutive_nulls = 0;
        } else if raw == 0 {
            consecutive_nulls += 1;
            // Allow at most 1 leading null at slot 0 (1-based enum table), and up to
            // `MAX_INTERIOR_NULL_SLOTS` consecutive nulls between valid entries.
            if (slot_idx == 0 && consecutive_nulls > 1)
                || (targets.is_empty() && slot_idx > 0)
                || consecutive_nulls > MAX_INTERIOR_NULL_SLOTS
            {
                break;
            }
        } else {
            break;
        }
        let Some(next) = va.checked_add(8) else {
            break;
        };
        va = next;
    }
    (targets.len() >= MIN_INFERRED_ENTRIES).then(|| JumpTable {
        site: jmp.ip(),
        load_site,
        table,
        targets,
        index: None,
        inferred: true,
        alternates: Vec::new(),
    })
}

/// Longest linear sweep (bytes) [`Boundaries`] decodes to place one target.
const MAX_SWEEP_BYTES: u64 = 1 << 20;

/// Instruction starts of a linear sweep over code, used to reject table entries that land inside
/// an instruction. A `.pdata` chunk holds only code, so decoding it from its start yields its
/// real instruction boundaries; a leaf function's span is swept from the given start (the
/// instruction after the dispatch). A target the sweep cannot place (no chunk, too far, invalid
/// bytes before it) counts as not on a boundary: the entry is not taken, never guessed.
#[derive(Default)]
struct Boundaries {
    /// `(sweep start, instruction starts)` of the sweeps done so far.
    sweeps: Vec<(u64, Vec<u64>)>,
}

impl Boundaries {
    fn on_boundary(&mut self, image: &CodeImage<'_>, target: u64, start: Option<u64>) -> bool {
        let Some(start) = start.or_else(|| image.function_table.range_at(target).map(|r| r.start))
        else {
            return false;
        };
        if target < start || target - start > MAX_SWEEP_BYTES {
            return false;
        }
        let idx = match self.sweeps.iter().position(|(s, _)| *s == start) {
            Some(i) => i,
            None => {
                self.sweeps.push((start, Vec::new()));
                self.sweeps.len() - 1
            }
        };
        let starts = &mut self.sweeps[idx].1;
        if starts.last().is_none_or(|&last| last < target) {
            // Extend the sweep up to `target`.
            let from = starts.last().copied().map_or(Some(start), |last| {
                // Resume after the last decoded instruction.
                image.code_bytes(last).ok().and_then(|b| {
                    let mut d = Decoder::with_ip(64, b, last, DecoderOptions::NONE);
                    let i = d.decode();
                    (!i.is_invalid()).then(|| i.next_ip())
                })
            });
            let Some(from) = from else {
                return false;
            };
            if from <= target {
                let Ok(bytes) = image.code_bytes(from) else {
                    return false;
                };
                let len = usize::try_from(target - from + 1).unwrap_or(usize::MAX);
                let bytes = &bytes[..bytes.len().min(len.saturating_add(15))];
                let mut decoder = Decoder::with_ip(64, bytes, from, DecoderOptions::NONE);
                let mut instr = Instruction::default();
                while decoder.can_decode() {
                    decoder.decode_out(&mut instr);
                    if instr.is_invalid() {
                        break;
                    }
                    starts.push(instr.ip());
                    if instr.ip() >= target {
                        break;
                    }
                }
            }
        }
        starts.binary_search(&target).is_ok()
    }
}
