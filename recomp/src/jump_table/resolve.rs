//! Trace-level jump-table resolution entrypoints.

use iced_x86::{FlowControl, OpKind};

use crate::cfg::JumpTable;
use crate::code_image::CodeImage;

use super::MAX_JUMP_TABLE_ENTRIES;
use super::infer::{
    MAX_INFERRED_ENTRIES, infer_extent, infer_fn_table_capped, resolve_bounded_fn_table,
};
use super::slicer::Slicer;
use super::types::{EntryEncoding, Step, Value, read};

/// Resolve the jump table dispatched by the indirect `jmp` that ends `trace`.
#[cfg(test)]
pub(crate) fn resolve(image: &CodeImage<'_>, trace: &[Step<'_>]) -> Option<JumpTable> {
    resolve_in(image, trace, None)
}

/// [`resolve`] for a jump whose function extent is known: `leaf` is `[entry, next entry)` of the
/// discovered function containing the jump. It is used only for a jump outside every `.pdata`
/// range (a leaf function), to bound an inferred table ([`infer_extent`]).
pub(crate) fn resolve_in(
    image: &CodeImage<'_>,
    trace: &[Step<'_>],
    leaf: Option<(u64, u64)>,
) -> Option<JumpTable> {
    let at = trace.len().checked_sub(1)?;
    let jmp = trace.get(at)?.instr;
    if jmp.is_invalid() || jmp.flow_control() != FlowControl::IndirectBranch {
        return None;
    }
    let mut slicer = Slicer::new(image, trace);
    let (load, encoding) = match jmp.op0_kind() {
        OpKind::Register if jmp.op0_register().is_gpr64() => {
            match slicer.value(jmp.op0_register(), at, 0)? {
                Value::Target { load, encoding } => (load, encoding),
                _ => return None,
            }
        }
        OpKind::Memory if !jmp.is_ip_rel_memory_operand() && jmp.memory_size().size() == 8 => {
            let load = slicer.table_load(at, 0, 8, 0)?;
            (load, EntryEncoding::Absolute64)
        }
        _ => return None,
    };
    let load_site = trace.get(load.at)?.instr.ip();

    let Some(bound) = slicer.bound(load.index, load.index_at, load.index_width, 0) else {
        return infer_extent(
            image,
            jmp,
            load_site,
            load.table,
            encoding,
            leaf,
            MAX_INFERRED_ENTRIES,
        )
        .or_else(|| {
            infer_fn_table_capped(
                image,
                jmp,
                load_site,
                load.table,
                encoding,
                MAX_INFERRED_ENTRIES,
            )
        });
    };
    if bound.min > bound.max {
        return None;
    }
    let count = bound.max.checked_sub(bound.min)?.checked_add(1)?;
    if count > MAX_JUMP_TABLE_ENTRIES {
        return None;
    }
    let count_usize = usize::try_from(count).ok()?;
    let entry_size = encoding.entry_size();
    let table_start = load.table.checked_add(bound.min.checked_mul(entry_size)?)?;
    let byte_len = count.checked_mul(entry_size)?;
    table_start.checked_add(byte_len)?;
    // The only bound is the width of a zero-extended byte/word or an unnarrowed logical right
    // shift (`0x0f`, `0x1f`, `0x3f`, `0x7f`, `0xff`, ..., `0xffff`, with no guard narrowing it):
    // a table that ends before that range does is read as far as its entries stay valid, as for a
    // table without a bound. A bound narrowed by a guard still rejects an incomplete table.
    let width_only = slicer.width_only
        && bound.min == 0
        && bound.max > 0
        && bound.max <= 0xffff
        && (bound.max & (bound.max + 1)) == 0;
    let infer_within_width = || {
        width_only
            .then(|| {
                infer_extent(
                    image,
                    jmp,
                    load_site,
                    load.table,
                    encoding,
                    leaf,
                    count_usize,
                )
                .or_else(|| {
                    infer_fn_table_capped(
                        image,
                        jmp,
                        load_site,
                        load.table,
                        encoding,
                        count_usize,
                    )
                })
            })
            .flatten()
    };
    let Some(bytes) = read(image, table_start, byte_len) else {
        return infer_within_width();
    };
    let owner = image.function_table.function_at(jmp.ip());
    let mut targets = Vec::with_capacity(count_usize);
    let mut intra_ok = true;
    for chunk in bytes.chunks_exact(entry_size as usize) {
        let Some(target) = encoding.decode(chunk) else {
            intra_ok = false;
            break;
        };
        if image.code_bytes(target).is_err() || image.function_table.function_at(target) != owner {
            intra_ok = false;
            break;
        }
        targets.push(target);
    }
    if intra_ok && targets.len() == count_usize {
        return Some(JumpTable {
            site: jmp.ip(),
            load_site,
            table: table_start,
            targets,
            index: bound.index,
            inferred: false,
            alternates: Vec::new(),
        });
    }
    // Bounded 64-bit absolute function-pointer table (cross-function tail-call dispatch): when
    // intra-function validation rejected entries pointing to other functions, accept a relocated
    // table whose every slot is either a valid function start or an unrelocated null sentinel.
    if encoding == EntryEncoding::Absolute64
        && !width_only
        && let Some(fn_table) = resolve_bounded_fn_table(
            image,
            jmp,
            load_site,
            table_start,
            count_usize,
            bound.index,
        )
    {
        return Some(fn_table);
    }
    infer_within_width()
}
