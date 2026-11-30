//! Intra-procedural forward GPR dataflow analysis (`GprFact`, `compute_block_entry_gpr_facts`) and
//! per-instruction GPR read/full-write mask computation (`gpr_rw_masks`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use iced_x86::{Code, Instruction, InstructionInfoFactory, Mnemonic, OpAccess, OpKind, Register};

use crate::cfg::{self, Edge, Terminator};

use super::flag_liveness::FlagSummaries;
use super::{
    RBP, RSP, RegRef, ends_in_transfer, integer, is_immediate, mask, memory_access, reg_ref,
    sign_extend_u64,
};

/// R71: intra-procedural forward dataflow lattice fact for one 64-bit GPR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::lift) enum GprFact {
    /// Unvisited / unreachable (identity element for join).
    Top,
    /// Provably holds exact 64-bit constant `u64` on all incoming paths.
    Const(u64),
    /// Provably equals `entry_rsp.wrapping_add(offset as u64)` with
    /// `offset.abs() <= STACK_FRAME_MAX_DISP`.
    StackOffset(i64),
    /// Provably within `STACK_FRAME_HALF` of `entry_rsp` across non-identical incoming paths.
    StackFrame,
    /// Unknown / varying across incoming paths.
    Bottom,
}

impl GprFact {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Top, x) | (x, Self::Top) => x,
            (Self::Const(a), Self::Const(b)) if a == b => Self::Const(a),
            (Self::StackOffset(a), Self::StackOffset(b)) if a == b => Self::StackOffset(a),
            (Self::StackOffset(a), Self::StackOffset(b))
                if a.abs() <= memory_access::STACK_FRAME_HALF
                    && b.abs() <= memory_access::STACK_FRAME_HALF =>
            {
                Self::StackFrame
            }
            (Self::StackOffset(a), Self::StackFrame) | (Self::StackFrame, Self::StackOffset(a))
                if a.abs() <= memory_access::STACK_FRAME_HALF =>
            {
                Self::StackFrame
            }
            (Self::StackFrame, Self::StackFrame) => Self::StackFrame,
            _ => Self::Bottom,
        }
    }
}

/// R71: intra-procedural forward dataflow analysis computing per-block entry [`GprFact`]s
/// (compile-time constants and bounded `entry_rsp`-relative stack offsets) over `func.blocks`.
///
/// Soundness invariants:
/// - `func.entry` starts with `RSP = StackOffset(0)` and all other GPRs `Bottom`.
/// - Every block in `func.resume_targets` starts with all GPRs `Bottom` (re-entry from unwind).
/// - Direct calls kill `RSP` and every GPR in `flag_summaries.written_by(target)` (or all GPRs
///   when summaries are absent); indirect calls and runtime helpers kill all GPRs.
/// - Every unmodelled instruction conservatively kills all GPRs reported written by `iced_x86`.
pub(super) fn compute_block_entry_gpr_facts(
    func: &cfg::Function,
    flag_summaries: Option<&FlagSummaries>,
    faulting_calls: &BTreeSet<u64>,
) -> BTreeMap<u64, [GprFact; 16]> {
    let mut in_state: BTreeMap<u64, [GprFact; 16]> = func
        .blocks
        .keys()
        .map(|&va| (va, [GprFact::Top; 16]))
        .collect();
    let mut work: VecDeque<u64> = VecDeque::new();
    let mut queued: BTreeSet<u64> = BTreeSet::new();

    if let Some(entry_in) = in_state.get_mut(&func.entry) {
        *entry_in = [GprFact::Bottom; 16];
        entry_in[RSP] = GprFact::StackOffset(0);
        work.push_back(func.entry);
        queued.insert(func.entry);
    }
    for &resume_va in &func.resume_targets {
        if let Some(resume_in) = in_state.get_mut(&resume_va) {
            *resume_in = [GprFact::Bottom; 16];
            if queued.insert(resume_va) {
                work.push_back(resume_va);
            }
        }
    }

    let mut factory = InstructionInfoFactory::new();
    while let Some(va) = work.pop_front() {
        queued.remove(&va);
        let Some(block) = func.blocks.get(&va) else {
            continue;
        };
        let mut state = in_state[&va];
        let (body, transfer) = match block.instructions.split_last() {
            Some((last, rest)) if ends_in_transfer(block.terminator) => (rest, Some(last)),
            _ => (&block.instructions[..], None),
        };
        let mut falls_through = true;
        for ins in body {
            if !transfer_gpr_instruction(
                &mut state,
                ins,
                flag_summaries,
                faulting_calls,
                &mut factory,
            ) {
                falls_through = false;
                break;
            }
        }
        if !falls_through {
            continue;
        }
        if let (Terminator::Branch, Some(term)) = (block.terminator, transfer)
            && matches!(
                term.code(),
                Code::Loop_rel8_64_RCX | Code::Loope_rel8_64_RCX | Code::Loopne_rel8_64_RCX
            )
        {
            state[integer::RCX] = GprFact::Bottom;
        }
        for target in block.successors.iter().filter_map(Edge::intra_target) {
            if let Some(succ_in) = in_state.get_mut(&target) {
                let mut changed = false;
                for i in 0..16 {
                    let joined = succ_in[i].join(state[i]);
                    if joined != succ_in[i] {
                        succ_in[i] = joined;
                        changed = true;
                    }
                }
                if changed && queued.insert(target) {
                    work.push_back(target);
                }
            }
        }
    }
    in_state
}

fn add_stack_offset(base: i64, delta: i64) -> GprFact {
    base.checked_add(delta)
        .filter(|total| total.abs() <= memory_access::STACK_FRAME_MAX_DISP)
        .map_or(GprFact::Bottom, GprFact::StackOffset)
}

fn add_fact_offset(fact: GprFact, delta: i64) -> GprFact {
    match fact {
        GprFact::Const(c) => GprFact::Const(c.wrapping_add(delta as u64)),
        GprFact::StackOffset(d) => add_stack_offset(d, delta),
        GprFact::StackFrame if delta == 0 => GprFact::StackFrame,
        _ => GprFact::Bottom,
    }
}

/// True if `m` is a power-of-two stack-alignment mask `-(1 << k)` with `1 <= k <= 12` (<= 4 KiB).
fn align_mask_slack(m: u64) -> Option<i64> {
    let slack = (!m) as i64;
    if slack > 0 && slack <= 4095 && ((slack as u64) & (slack as u64 + 1)) == 0 {
        Some(slack)
    } else {
        None
    }
}

fn read_reg_const(state: &[GprFact; 16], reg: Register) -> Option<u64> {
    match reg_ref(reg).ok()? {
        RegRef::Low(idx, bits) => match state[idx] {
            GprFact::Const(c) => Some(c & mask(bits)),
            _ => None,
        },
        RegRef::High8(idx) => match state[idx] {
            GprFact::Const(c) => Some((c >> 8) & 0xFF),
            _ => None,
        },
    }
}

fn write_gpr_fact(state: &mut [GprFact; 16], reg: Register, val: GprFact) {
    let Ok(r) = reg_ref(reg) else {
        return;
    };
    match r {
        RegRef::Low(idx, 64) => state[idx] = val,
        RegRef::Low(idx, 32) => {
            state[idx] = match val {
                GprFact::Const(c) => GprFact::Const(c & mask(32)),
                _ => GprFact::Bottom,
            };
        }
        RegRef::Low(idx, bits) => {
            state[idx] = match (state[idx], val) {
                (GprFact::Const(old), GprFact::Const(new)) => {
                    let m = mask(bits);
                    GprFact::Const((old & !m) | (new & m))
                }
                _ => GprFact::Bottom,
            };
        }
        RegRef::High8(idx) => {
            state[idx] = match (state[idx], val) {
                (GprFact::Const(old), GprFact::Const(new)) => {
                    GprFact::Const((old & !0xFF00) | ((new & 0xFF) << 8))
                }
                _ => GprFact::Bottom,
            };
        }
    }
}

fn kill_written_gprs(
    state: &mut [GprFact; 16],
    ins: &Instruction,
    factory: &mut InstructionInfoFactory,
) {
    let info = factory.info(ins);
    for ur in info.used_registers() {
        if matches!(
            ur.access(),
            OpAccess::Write | OpAccess::CondWrite | OpAccess::ReadWrite | OpAccess::ReadCondWrite
        ) {
            let r = ur.register();
            if r.is_gpr() && r.full_register().is_gpr64() {
                state[r.full_register().number()] = GprFact::Bottom;
            }
        }
    }
    for i in 0..ins.op_count() {
        if ins.op_kind(i) == OpKind::Register
            && matches!(
                info.op_access(i),
                OpAccess::Write
                    | OpAccess::CondWrite
                    | OpAccess::ReadWrite
                    | OpAccess::ReadCondWrite
            )
        {
            let r = ins.op_register(i);
            if r.is_gpr() && r.full_register().is_gpr64() {
                state[r.full_register().number()] = GprFact::Bottom;
            }
        }
    }
}

fn is_cmovcc_mnemonic(m: Mnemonic) -> bool {
    use Mnemonic as M;
    matches!(
        m,
        M::Cmovo
            | M::Cmovno
            | M::Cmovb
            | M::Cmovae
            | M::Cmove
            | M::Cmovne
            | M::Cmovbe
            | M::Cmova
            | M::Cmovs
            | M::Cmovns
            | M::Cmovp
            | M::Cmovnp
            | M::Cmovl
            | M::Cmovge
            | M::Cmovle
            | M::Cmovg
    )
}

/// Applies one body instruction to `state`. Returns `false` only when the instruction is known to
/// trap unconditionally (a direct call into unmapped/non-executable memory).
fn transfer_gpr_instruction(
    state: &mut [GprFact; 16],
    ins: &Instruction,
    flag_summaries: Option<&FlagSummaries>,
    faulting_calls: &BTreeSet<u64>,
    factory: &mut InstructionInfoFactory,
) -> bool {
    use Mnemonic as M;
    if ins.code() == Code::INVALID {
        *state = [GprFact::Bottom; 16];
        return true;
    }
    let m = ins.mnemonic();
    if m == M::Call {
        if ins.op_kind(0) == OpKind::NearBranch64 {
            if faulting_calls.contains(&ins.ip()) {
                return false;
            }
            let target = ins.near_branch_target();
            if let Some(summaries) = flag_summaries {
                let written = summaries.written_by(target);
                for (idx, slot) in state.iter_mut().enumerate() {
                    if idx == RSP || (written & (1u64 << idx)) != 0 {
                        *slot = GprFact::Bottom;
                    }
                }
            } else {
                *state = [GprFact::Bottom; 16];
            }
        } else {
            *state = [GprFact::Bottom; 16];
        }
        return true;
    }
    if matches!(m, M::Cpuid | M::Rdtsc | M::Rdtscp | M::Xgetbv) {
        *state = [GprFact::Bottom; 16];
        return true;
    }
    if ins.has_lock_prefix() || ins.is_string_instruction() {
        kill_written_gprs(state, ins, factory);
        return true;
    }
    match m {
        M::Nop
        | M::Endbr64
        | M::Cmp
        | M::Test
        | M::Bt
        | M::Mfence
        | M::Lfence
        | M::Sfence
        | M::Pause
        | M::Prefetchnta
        | M::Prefetcht0
        | M::Prefetcht1
        | M::Prefetcht2
        | M::Prefetchw
        | M::Prefetchwt1
        | M::Prefetch
        | M::Prefetchit0
        | M::Prefetchit1
        | M::Clflush
        | M::Clflushopt
        | M::Clwb
        | M::Cldemote
        | M::Reservednop
        | M::Rdsspd
        | M::Rdsspq
        | M::Monitorx
        | M::Mwaitx
        | M::Cld
        | M::Std
        | M::Clc
        | M::Stc
        | M::Cmc
        | M::Fnclex
        | M::Fclex
        | M::Fninit
        | M::Finit
        | M::Wait
        | M::Fnop
        | M::Fldcw
        | M::Clzero => {}
        M::Mov => {
            if ins.op_kind(0) == OpKind::Register {
                let r0 = ins.op_register(0);
                let val = match ins.op_kind(1) {
                    kind if is_immediate(kind) => ins
                        .try_immediate(1)
                        .ok()
                        .map_or(GprFact::Bottom, GprFact::Const),
                    OpKind::Register => {
                        let r1 = ins.op_register(1);
                        if r0.is_gpr64() && r1.is_gpr64() {
                            state[r1.number()]
                        } else {
                            read_reg_const(state, r1).map_or(GprFact::Bottom, GprFact::Const)
                        }
                    }
                    _ => GprFact::Bottom,
                };
                write_gpr_fact(state, r0, val);
            }
        }
        M::Movzx | M::Movsx | M::Movsxd => {
            if ins.op_kind(0) == OpKind::Register {
                let r0 = ins.op_register(0);
                let val = if ins.op_kind(1) == OpKind::Register {
                    let r1 = ins.op_register(1);
                    let src_bits = (r1.size() * 8) as u32;
                    read_reg_const(state, r1).map_or(GprFact::Bottom, |c| {
                        let ext = if m == M::Movzx {
                            c & mask(src_bits)
                        } else {
                            sign_extend_u64(c & mask(src_bits), src_bits)
                        };
                        GprFact::Const(ext)
                    })
                } else {
                    GprFact::Bottom
                };
                write_gpr_fact(state, r0, val);
            }
        }
        M::Lea => {
            if ins.op_kind(0) == OpKind::Register && ins.op_kind(1) == OpKind::Memory {
                let base = ins.memory_base();
                let index = ins.memory_index();
                let disp = ins.memory_displacement64();
                let addr32 = base.is_gpr32() || index.is_gpr32();
                let res = if base == Register::EIP {
                    GprFact::Bottom
                } else if base == Register::RIP && index == Register::None {
                    GprFact::Const(disp)
                } else if base == Register::None && index == Register::None {
                    GprFact::Const(if addr32 { disp & mask(32) } else { disp })
                } else {
                    let base_fact = match base {
                        Register::None | Register::RIP => GprFact::Const(0),
                        r if r.is_gpr64() => state[r.number()],
                        r if r.is_gpr32() => match state[r.full_register().number()] {
                            GprFact::Const(c) => GprFact::Const(c & mask(32)),
                            _ => GprFact::Bottom,
                        },
                        _ => GprFact::Bottom,
                    };
                    let idx_fact = match index {
                        Register::None => GprFact::Const(0),
                        r if r.is_gpr64() => match state[r.number()] {
                            GprFact::Const(c) => {
                                GprFact::Const(c.wrapping_mul(u64::from(ins.memory_index_scale())))
                            }
                            _ => GprFact::Bottom,
                        },
                        r if r.is_gpr32() => match state[r.full_register().number()] {
                            GprFact::Const(c) => GprFact::Const(
                                (c & mask(32)).wrapping_mul(u64::from(ins.memory_index_scale())),
                            ),
                            _ => GprFact::Bottom,
                        },
                        _ => GprFact::Bottom,
                    };
                    match (base_fact, idx_fact) {
                        (GprFact::Const(a), GprFact::Const(b)) => {
                            let sum = a.wrapping_add(b).wrapping_add(disp);
                            GprFact::Const(if addr32 { sum & mask(32) } else { sum })
                        }
                        (GprFact::StackOffset(d), GprFact::Const(b)) if !addr32 => {
                            add_stack_offset(d, b.wrapping_add(disp) as i64)
                        }
                        (GprFact::StackFrame, GprFact::Const(b))
                            if !addr32 && b.wrapping_add(disp) == 0 =>
                        {
                            GprFact::StackFrame
                        }
                        _ => GprFact::Bottom,
                    }
                };
                write_gpr_fact(state, ins.op_register(0), res);
            } else {
                kill_written_gprs(state, ins, factory);
            }
        }
        M::Xor | M::Sub
            if ins.op_count() == 2
                && ins.op_kind(0) == OpKind::Register
                && ins.op_kind(1) == OpKind::Register
                && ins.op_register(0) == ins.op_register(1) =>
        {
            write_gpr_fact(state, ins.op_register(0), GprFact::Const(0));
        }
        M::Add | M::Sub | M::And | M::Or | M::Xor => {
            if ins.op_kind(0) == OpKind::Register {
                let r0 = ins.op_register(0);
                let bits = (r0.size() * 8) as u32;
                let a = if r0.is_gpr64() {
                    state[r0.number()]
                } else {
                    read_reg_const(state, r0).map_or(GprFact::Bottom, GprFact::Const)
                };
                let b = match ins.op_kind(1) {
                    kind if is_immediate(kind) => ins
                        .try_immediate(1)
                        .ok()
                        .map_or(GprFact::Bottom, |v| GprFact::Const(v & mask(bits))),
                    OpKind::Register => {
                        let r1 = ins.op_register(1);
                        if r0.is_gpr64() && r1.is_gpr64() {
                            state[r1.number()]
                        } else {
                            read_reg_const(state, r1).map_or(GprFact::Bottom, GprFact::Const)
                        }
                    }
                    _ => GprFact::Bottom,
                };
                let res = match m {
                    M::Add => match (a, b) {
                        (GprFact::Const(x), GprFact::Const(y)) => {
                            GprFact::Const(x.wrapping_add(y) & mask(bits))
                        }
                        (GprFact::StackOffset(d), GprFact::Const(y))
                        | (GprFact::Const(y), GprFact::StackOffset(d))
                            if bits == 64 =>
                        {
                            add_stack_offset(d, y as i64)
                        }
                        (GprFact::StackFrame, GprFact::Const(0))
                        | (GprFact::Const(0), GprFact::StackFrame)
                            if bits == 64 =>
                        {
                            GprFact::StackFrame
                        }
                        _ => GprFact::Bottom,
                    },
                    M::Sub => match (a, b) {
                        (GprFact::Const(x), GprFact::Const(y)) => {
                            GprFact::Const(x.wrapping_sub(y) & mask(bits))
                        }
                        (GprFact::StackOffset(d), GprFact::Const(y)) if bits == 64 => d
                            .checked_sub(y as i64)
                            .filter(|t| t.abs() <= memory_access::STACK_FRAME_MAX_DISP)
                            .map_or(GprFact::Bottom, GprFact::StackOffset),
                        (GprFact::StackOffset(d1), GprFact::StackOffset(d2)) if bits == 64 => {
                            GprFact::Const(d1.wrapping_sub(d2) as u64)
                        }
                        (GprFact::StackFrame, GprFact::Const(0)) if bits == 64 => {
                            GprFact::StackFrame
                        }
                        _ => GprFact::Bottom,
                    },
                    M::And => match (a, b) {
                        (GprFact::Const(x), GprFact::Const(y)) => {
                            GprFact::Const((x & y) & mask(bits))
                        }
                        (GprFact::StackOffset(d), GprFact::Const(y))
                            if bits == 64
                                && align_mask_slack(y).is_some_and(|slack| {
                                    d.abs()
                                        .checked_add(slack)
                                        .is_some_and(|t| t <= memory_access::STACK_FRAME_HALF)
                                }) =>
                        {
                            GprFact::StackFrame
                        }
                        _ => GprFact::Bottom,
                    },
                    M::Or => match (a, b) {
                        (GprFact::Const(x), GprFact::Const(y)) => {
                            GprFact::Const((x | y) & mask(bits))
                        }
                        _ => GprFact::Bottom,
                    },
                    M::Xor => match (a, b) {
                        (GprFact::Const(x), GprFact::Const(y)) => {
                            GprFact::Const((x ^ y) & mask(bits))
                        }
                        _ => GprFact::Bottom,
                    },
                    _ => GprFact::Bottom,
                };
                write_gpr_fact(state, r0, res);
            }
        }
        M::Inc | M::Dec | M::Neg | M::Not => {
            if ins.op_kind(0) == OpKind::Register {
                let r0 = ins.op_register(0);
                let bits = (r0.size() * 8) as u32;
                let a = if r0.is_gpr64() {
                    state[r0.number()]
                } else {
                    read_reg_const(state, r0).map_or(GprFact::Bottom, GprFact::Const)
                };
                let res = match (m, a) {
                    (M::Inc, GprFact::Const(x)) => GprFact::Const(x.wrapping_add(1) & mask(bits)),
                    (M::Dec, GprFact::Const(x)) => GprFact::Const(x.wrapping_sub(1) & mask(bits)),
                    (M::Inc, GprFact::StackOffset(d)) if bits == 64 => add_stack_offset(d, 1),
                    (M::Dec, GprFact::StackOffset(d)) if bits == 64 => add_stack_offset(d, -1),
                    (M::Neg, GprFact::Const(x)) => {
                        GprFact::Const(0u64.wrapping_sub(x) & mask(bits))
                    }
                    (M::Not, GprFact::Const(x)) => GprFact::Const((!x) & mask(bits)),
                    _ => GprFact::Bottom,
                };
                write_gpr_fact(state, r0, res);
            }
        }
        M::Shl | M::Sal | M::Shr | M::Sar => {
            if ins.op_kind(0) == OpKind::Register {
                let r0 = ins.op_register(0);
                let bits = (r0.size() * 8) as u32;
                let count_mask = if bits == 64 { 63 } else { 31 };
                let res = if is_immediate(ins.op_kind(1))
                    && let Ok(raw) = ins.try_immediate(1)
                    && let Some(c) = read_reg_const(state, r0)
                {
                    let amt = (raw & count_mask) as u32;
                    let v = match m {
                        M::Shl | M::Sal => {
                            if amt >= bits {
                                0
                            } else {
                                (c << amt) & mask(bits)
                            }
                        }
                        M::Shr => {
                            if amt >= bits {
                                0
                            } else {
                                (c & mask(bits)) >> amt
                            }
                        }
                        M::Sar => {
                            let sx = sign_extend_u64(c & mask(bits), bits) as i64;
                            ((sx >> amt.min(63)) as u64) & mask(bits)
                        }
                        _ => unreachable!(),
                    };
                    GprFact::Const(v)
                } else {
                    GprFact::Bottom
                };
                write_gpr_fact(state, r0, res);
            }
        }
        M::Push => {
            let inc = ins.stack_pointer_increment();
            state[RSP] = if matches!(inc, -8 | -2) {
                add_fact_offset(state[RSP], i64::from(inc))
            } else {
                GprFact::Bottom
            };
        }
        M::Pop => {
            let inc = ins.stack_pointer_increment();
            state[RSP] = if matches!(inc, 8 | 2) {
                add_fact_offset(state[RSP], i64::from(inc))
            } else {
                GprFact::Bottom
            };
            if ins.op_kind(0) == OpKind::Register {
                write_gpr_fact(state, ins.op_register(0), GprFact::Bottom);
            }
        }
        M::Pushfq => {
            state[RSP] = add_fact_offset(state[RSP], -8);
        }
        M::Popfq => {
            state[RSP] = add_fact_offset(state[RSP], 8);
        }
        M::Enter if ins.code() == Code::Enterq_imm16_imm8 && (ins.immediate8_2nd() & 31) == 0 => {
            let frame = add_fact_offset(state[RSP], -8);
            state[RBP] = frame;
            state[RSP] = add_fact_offset(frame, -i64::from(ins.immediate16()));
        }
        M::Leave if ins.code() == Code::Leaveq => {
            state[RSP] = add_fact_offset(state[RBP], 8);
            state[RBP] = GprFact::Bottom;
        }
        M::Xchg if ins.op_kind(0) == OpKind::Register && ins.op_kind(1) == OpKind::Register => {
            let r0 = ins.op_register(0);
            let r1 = ins.op_register(1);
            if r0.is_gpr64() && r1.is_gpr64() {
                state.swap(r0.number(), r1.number());
            } else {
                kill_written_gprs(state, ins, factory);
            }
        }
        cm if is_cmovcc_mnemonic(cm) && ins.op_kind(0) == OpKind::Register => {
            let r0 = ins.op_register(0);
            if ins.op_kind(1) == OpKind::Register {
                let r1 = ins.op_register(1);
                if r0 == r1 {
                    if r0.is_gpr32() {
                        let idx = r0.full_register().number();
                        state[idx] = match state[idx] {
                            GprFact::Const(c) => GprFact::Const(c & mask(32)),
                            _ => GprFact::Bottom,
                        };
                    }
                } else if r0.is_gpr64() && r1.is_gpr64() {
                    let joined = state[r0.number()].join(state[r1.number()]);
                    state[r0.number()] = joined;
                } else if r0.is_gpr32() && r1.is_gpr32() {
                    let a = match state[r0.full_register().number()] {
                        GprFact::Const(c) => GprFact::Const(c & mask(32)),
                        _ => GprFact::Bottom,
                    };
                    let b = match state[r1.full_register().number()] {
                        GprFact::Const(c) => GprFact::Const(c & mask(32)),
                        _ => GprFact::Bottom,
                    };
                    state[r0.full_register().number()] = a.join(b);
                } else {
                    write_gpr_fact(state, r0, GprFact::Bottom);
                }
            } else {
                write_gpr_fact(state, r0, GprFact::Bottom);
            }
        }
        _ => {
            kill_written_gprs(state, ins, factory);
        }
    }
    true
}

/// R65a: for a modelled non-trapping instruction (`flag_liveness::flag_effect(ins).is_some()`),
/// returns `(reads, full_writes)` bitmasks over GPRs `rax..r15` (`0..15`):
/// - `reads`: superset of every GPR whose `%gpr` alloca lifting `ins` may load (including memory
///   base/index registers, implicit sources, and partial 8/16-bit or conditional destinations).
/// - `full_writes`: subset of every GPR (excluding `rsp`) whose full 64-bit `%gpr` alloca lifting
///   `ins` unconditionally overwrites (64-bit writes and zero-extending 32-bit writes) without
///   loading `%gpr` first.
pub(in crate::lift) fn gpr_rw_masks(
    ins: &Instruction,
    info: &iced_x86::InstructionInfo,
) -> (u16, u16) {
    use Mnemonic as M;
    let rsp_bit = 1u16 << RSP;
    // Register zeroing/borrow-mask idioms (`xor`/`sub`/`sbb r32/r64, r32/r64`) write directly
    // in `alu()` without loading the register. 8/16-bit forms go through `merge_gpr` and
    // therefore read the full 64-bit register.
    if matches!(ins.mnemonic(), M::Xor | M::Sub | M::Sbb)
        && ins.op_count() == 2
        && ins.op_kind(0) == OpKind::Register
        && ins.op_kind(1) == OpKind::Register
        && ins.op_register(0) == ins.op_register(1)
    {
        let r = ins.op_register(0);
        if r.is_gpr() && r.full_register().is_gpr64() {
            let bit = 1u16 << r.full_register().number();
            return if r.is_gpr64() || r.is_gpr32() {
                (0, bit & !rsp_bit)
            } else {
                (bit, 0)
            };
        }
    }

    let mut reads = 0u16;
    for ur in info.used_registers() {
        let r = ur.register();
        if r.is_gpr() && r.full_register().is_gpr64() {
            let bit = 1u16 << r.full_register().number();
            let access = ur.access();
            let is_read = matches!(
                access,
                OpAccess::Read
                    | OpAccess::CondRead
                    | OpAccess::ReadWrite
                    | OpAccess::ReadCondWrite
                    | OpAccess::CondWrite
            );
            let is_partial_write = access == OpAccess::Write && !(r.is_gpr64() || r.is_gpr32());
            if is_read || is_partial_write {
                reads |= bit;
            }
        }
    }
    for mem_reg in [ins.memory_base(), ins.memory_index()] {
        if mem_reg.is_gpr() && mem_reg.full_register().is_gpr64() {
            reads |= 1u16 << mem_reg.full_register().number();
        }
    }
    for i in 1..ins.op_count() {
        if ins.op_kind(i) == OpKind::Register {
            let r = ins.op_register(i);
            if r.is_gpr()
                && r.full_register().is_gpr64()
                && !matches!(info.op_access(i), OpAccess::Write | OpAccess::None)
            {
                reads |= 1u16 << r.full_register().number();
            }
        }
    }

    let mut full_writes = 0u16;
    let is_unconditional_op0_full_write = matches!(
        ins.mnemonic(),
        M::Mov
            | M::Movzx
            | M::Movsx
            | M::Movsxd
            | M::Lea
            | M::Movbe
            | M::Pop
            | M::Shlx
            | M::Shrx
            | M::Sarx
            | M::Rorx
            | M::Mulx
            | M::Andn
            | M::Blsi
            | M::Blsr
            | M::Blsmsk
            | M::Bzhi
            | M::Bextr
            | M::Tzcnt
            | M::Lzcnt
            | M::Popcnt
            | M::Movd
            | M::Vmovd
            | M::Movq
            | M::Vmovq
            | M::Movmskps
            | M::Vmovmskps
            | M::Movmskpd
            | M::Vmovmskpd
            | M::Pmovmskb
            | M::Vpmovmskb
            | M::Cvtss2si
            | M::Vcvtss2si
            | M::Cvttss2si
            | M::Vcvttss2si
            | M::Cvtsd2si
            | M::Vcvtsd2si
            | M::Cvttsd2si
            | M::Vcvttsd2si
            | M::Pextrd
            | M::Vpextrd
            | M::Pextrq
            | M::Vpextrq
            | M::Pextrb
            | M::Vpextrb
            | M::Pextrw
            | M::Vpextrw
            | M::Pdep
            | M::Pext
    ) || (ins.mnemonic() == M::Imul && ins.op_count() == 3);

    if is_unconditional_op0_full_write
        && ins.op_count() > 0
        && ins.op_kind(0) == OpKind::Register
        && info.op_access(0) == OpAccess::Write
    {
        let r0 = ins.op_register(0);
        if r0.is_gpr() && (r0.is_gpr64() || r0.is_gpr32()) {
            let bit = 1u16 << r0.full_register().number();
            if reads & bit == 0 {
                full_writes |= bit;
            }
        }
    }
    if ins.mnemonic() == M::Mulx
        && ins.op_count() >= 2
        && ins.op_kind(1) == OpKind::Register
        && info.op_access(1) == OpAccess::Write
    {
        let r1 = ins.op_register(1);
        if r1.is_gpr() && (r1.is_gpr64() || r1.is_gpr32()) {
            let bit = 1u16 << r1.full_register().number();
            if reads & bit == 0 {
                full_writes |= bit;
            }
        }
    }
    if matches!(ins.mnemonic(), M::Cdq | M::Cqo) {
        let rdx_bit = 1u16 << 2;
        if reads & rdx_bit == 0 {
            full_writes |= rdx_bit;
        }
    }
    // One-operand 32/64-bit `mul`/`imul` unconditionally writes the high half to `edx`/`rdx`.
    if matches!(ins.mnemonic(), M::Mul | M::Imul)
        && ins.op_count() == 1
        && matches!(
            match ins.op_kind(0) {
                OpKind::Register => ins.op_register(0).size(),
                OpKind::Memory => ins.memory_size().size(),
                _ => 0,
            },
            4 | 8
        )
    {
        let rdx_bit = 1u16 << 2;
        if reads & rdx_bit == 0 {
            full_writes |= rdx_bit;
        }
    }
    // Any other GPR destination (e.g. `bsf`/`bsr`, `cmovcc`, 8/16-bit writes) is conservatively
    // treated as a read so a later full write cannot bypass an earlier partial/conditional access.
    if ins.op_count() > 0 && ins.op_kind(0) == OpKind::Register {
        let r0 = ins.op_register(0);
        if r0.is_gpr() && r0.full_register().is_gpr64() {
            let bit = 1u16 << r0.full_register().number();
            if full_writes & bit == 0 {
                reads |= bit;
            }
        }
    }
    (reads, full_writes & !rsp_bit)
}
