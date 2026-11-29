//! Classification of unresolved indirect jumps after jump-table resolution fails.

use iced_x86::{Instruction, Mnemonic, OpKind, Register};

use crate::cfg::UnresolvedJump;
use crate::code_image::CodeImage;

use super::MAX_SLICE_DEPTH;
use super::slicer::Slicer;
use super::types::{Step, Value};

/// Why the indirect jump ending `trace` did not resolve (call only after [`super::resolve_in`] failed).
pub(crate) fn classify(image: &CodeImage<'_>, trace: &[Step<'_>]) -> UnresolvedJump {
    let Some(at) = trace.len().checked_sub(1) else {
        return UnresolvedJump::Computed;
    };
    let jmp = trace[at].instr;
    if jmp.is_invalid() {
        return UnresolvedJump::Computed;
    }
    if jmp.op0_kind() == OpKind::Memory {
        let scaled = !jmp.is_ip_rel_memory_operand()
            && jmp.memory_index() != Register::None
            && jmp.memory_index_scale() == 8;
        if scaled {
            let mut slicer = Slicer::new(image, trace);
            return if slicer.table_load(at, 0, 8, 0).is_some() {
                UnresolvedJump::TableUnbounded
            } else {
                UnresolvedJump::TableBaseUnknown
            };
        }
        return UnresolvedJump::MemoryOperand;
    }
    if jmp.op0_kind() != OpKind::Register {
        return UnresolvedJump::Computed;
    }
    let mut slicer = Slicer::new(image, trace);
    if let Some(Value::Target { .. }) = slicer.value(jmp.op0_register(), at, 0) {
        return UnresolvedJump::TableUnbounded;
    }
    // Follow register copies to the instruction that computes the target.
    let mut reg = jmp.op0_register();
    let mut before = at;
    for _ in 0..MAX_SLICE_DEPTH {
        let Some(def) = slicer.def(reg, before) else {
            return UnresolvedJump::RegisterLiveIn;
        };
        let Some(instr) = trace.get(def).map(|s| s.instr) else {
            return UnresolvedJump::Computed;
        };
        let src_reg = (instr.op_count() == 2 && instr.op1_kind() == OpKind::Register)
            .then(|| instr.op1_register());
        match instr.mnemonic() {
            Mnemonic::Mov if src_reg.is_some_and(|r| r.is_gpr64()) => {
                reg = src_reg.unwrap_or(reg);
                before = def;
                continue;
            }
            Mnemonic::Mov | Mnemonic::Movsxd | Mnemonic::Movzx | Mnemonic::Movsx
                if instr.op_count() == 2 && instr.op1_kind() == OpKind::Memory =>
            {
                return if is_table_read(instr) {
                    UnresolvedJump::TableBaseUnknown
                } else if instr.mnemonic() == Mnemonic::Mov
                    && instr.op0_register().is_gpr64()
                    && instr.memory_size().size() == 8
                {
                    UnresolvedJump::LoadedPointer
                } else {
                    UnresolvedJump::Computed
                };
            }
            Mnemonic::Add | Mnemonic::Lea => {
                // `add target, base` / `lea target, [a + b]`: table-shaped when an operand was
                // read from a table.
                let operands: Vec<Register> = if instr.mnemonic() == Mnemonic::Add {
                    std::iter::once(instr.op0_register())
                        .chain(src_reg)
                        .collect()
                } else {
                    [instr.memory_base(), instr.memory_index()]
                        .into_iter()
                        .filter(|r| *r != Register::None)
                        .collect()
                };
                let table_shaped = operands.iter().any(|&r| {
                    slicer
                        .def(r, def)
                        .and_then(|d| trace.get(d))
                        .is_some_and(|s| is_table_read(s.instr))
                });
                return if table_shaped {
                    UnresolvedJump::TableBaseUnknown
                } else {
                    UnresolvedJump::Computed
                };
            }
            _ => return UnresolvedJump::Computed,
        }
    }
    UnresolvedJump::Computed
}

/// `mov r32 / movsxd r64 / mov r64 / movzx / movsx, [base + index*scale + disp]` with a scaled
/// index (2, 4, or 8).
fn is_table_read(instr: &Instruction) -> bool {
    let valid_mnemonic = matches!(
        instr.mnemonic(),
        Mnemonic::Mov | Mnemonic::Movsxd | Mnemonic::Movzx | Mnemonic::Movsx
    );
    valid_mnemonic
        && instr.op_count() == 2
        && instr.op1_kind() == OpKind::Memory
        && instr.memory_index() != Register::None
        && match instr.mnemonic() {
            Mnemonic::Movzx | Mnemonic::Movsx => {
                instr.memory_size().size() == 2 && instr.memory_index_scale() == 2
            }
            _ => matches!(instr.memory_index_scale(), 4 | 8),
        }
}
