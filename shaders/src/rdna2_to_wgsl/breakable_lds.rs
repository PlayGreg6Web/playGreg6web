//! Uniformity-preserving one-shot `Breakable` lowering and Wave64 cross-warp LDS hazard barriers.
//!
//! 1. **Flag-guarded `Breakable` lowering:** Lowers one-shot `StructuredNode::Breakable` blocks
//!    (up to `MAX_FLAG_BREAKABLE_SITES` local `Break` leaves) using a boolean skip flag instead of
//!    `Statement::Loop`, preserving WGSL §16.4 workgroup uniformity after the block so downstream
//!    `pg6_wave_lds` DPP16 / `v_permlanex16_b32` / `v_readlane_b32` reductions remain active.
//! 2. **Wave64 cross-warp LDS barrier detection:** On RDNA2 Wave64, an `8x8` workgroup executes as
//!    one lockstep 64-lane wave and often writes/atomics LDS without an `s_barrier` before reading
//!    LDS. On Warp32 / SIMD32 / SIMD16 GPUs, those lanes span multiple unsynchronized subgroups, so
//!    un-barriered LDS write/atomic -> read/atomic hazards emit a minimal top-level uniform
//!    `workgroupBarrier()`.

use naga::{BinaryOperator, Expression, Handle, LocalVariable, Statement, UnaryOperator};

use crate::rdna2::{Rdna2Detail, Rdna2Instruction};
use crate::rdna2_cfg::{BlockId, BranchKind, ControlFlowGraph, StructuredNode};

use super::control_flow::CfLocals;
use super::exec_dataflow::{ExecCfgAnalysis, ExecFlowState, refine_branch_edge};
use super::ir_state::{IrEmitter, LdsAccessKind};
use super::isa_helpers::{DsLdsOp, ds_lds_op, ds_signed_atomic_op};

/// Maximum number of local `Break` sites inside a `Breakable` lowered via boolean skip flag
/// instead of `Statement::Loop` (preserves WGSL §16.4 uniformity without excessive nesting).
pub(super) const MAX_FLAG_BREAKABLE_SITES: usize = 16;

#[inline]
fn mark_sgpr_bit(mask: &mut u128, reg: u8) {
    if reg <= 105 {
        *mask |= 1u128 << reg;
    }
}

#[inline]
fn is_uniform_scalar_src(src: u8, nonuniform_sgprs: u128) -> bool {
    if src <= 105 {
        (nonuniform_sgprs & (1u128 << src)) == 0
    } else {
        // Inline integer/float constants (128..=248) and literal 32-bit immediate (255).
        (128..=248).contains(&src) || src == 255
    }
}

/// Compute a conservative bitmask of SGPRs (`0..=105`) that could hold a non-uniform value
/// anywhere in the shader under WGSL §16.4 uniformity rules.
///
/// Only SGPRs written solely by pure constant/uniform `SOP1`/`SOP2`/`SOPK` operations outside
/// non-uniform control flow (e.g., counted loop induction variables `s = 0; s += 8; s < 64`)
/// remain clear (`0`). Any SGPR written by `VOP*`, `SMEM`, `DS`, `MIMG`, `MUBUF`, `FLAT`, or
/// inside a conditional branch is conservatively marked non-uniform.
fn compute_nonuniform_sgpr_mask(
    root: &StructuredNode,
    cfg: &ControlFlowGraph,
    insts: &[Rdna2Instruction],
) -> u128 {
    // Any SGPR that is NEVER written by a pure scalar op in the program (e.g., uninitialized or
    // seeded from user SGPRs / storage / hardware regs) starts conservatively non-uniform.
    let mut pure_scalar_written = 0u128;
    let mut dirty = 0u128;

    for inst in insts {
        if inst.truncated {
            continue;
        }
        match &inst.detail {
            Rdna2Detail::Sop1 { sdst, .. }
            | Rdna2Detail::Sop2 { sdst, .. }
            | Rdna2Detail::Sopk { sdst, .. } => {
                mark_sgpr_bit(&mut pure_scalar_written, *sdst);
            }
            Rdna2Detail::Smem { sdata, .. } => {
                // Conservatively taint all 16 destination SGPRs of any SMEM load (storage buffers
                // are non-uniform in WGSL §16.4).
                for k in 0..16u8 {
                    mark_sgpr_bit(&mut dirty, sdata.saturating_add(k));
                }
            }
            Rdna2Detail::Vop1 { op: 0x02, vdst, .. } => {
                // v_readfirstlane_b32 writes scalar dest.
                mark_sgpr_bit(&mut dirty, *vdst & 0x7F);
            }
            Rdna2Detail::Vop3 { op, vdst, sdst, .. } => {
                if *op == 0x360 {
                    mark_sgpr_bit(&mut dirty, *vdst & 0x7F);
                }
                if let Some(s) = sdst {
                    mark_sgpr_bit(&mut dirty, *s);
                    mark_sgpr_bit(&mut dirty, s.saturating_add(1));
                }
            }
            _ => {}
        }
    }

    // Any SGPR written inside an `If` branch (except a trivial Break/Continue/empty branch) is
    // conservatively marked non-uniform so WGSL §16.4 never sees a conditional write to a loop
    // induction variable.
    fn taint_conditional_writes(
        node: &StructuredNode,
        in_if: bool,
        cfg: &ControlFlowGraph,
        insts: &[Rdna2Instruction],
        dirty: &mut u128,
    ) {
        match node {
            StructuredNode::Block(id) if in_if => {
                if let Some(block) = cfg.blocks.get(*id) {
                    for idx in block.instr_range.clone() {
                        if let Some(inst) = insts.get(idx) {
                            match &inst.detail {
                                Rdna2Detail::Sop1 { sdst, .. }
                                | Rdna2Detail::Sop2 { sdst, .. }
                                | Rdna2Detail::Sopk { sdst, .. } => {
                                    mark_sgpr_bit(dirty, *sdst);
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            StructuredNode::Seq(nodes) => {
                for n in nodes {
                    taint_conditional_writes(n, in_if, cfg, insts, dirty);
                }
            }
            StructuredNode::If {
                then_branch,
                else_branch,
                ..
            } => {
                taint_conditional_writes(then_branch, true, cfg, insts, dirty);
                if let Some(e) = else_branch {
                    taint_conditional_writes(e, true, cfg, insts, dirty);
                }
            }
            StructuredNode::Loop { body } | StructuredNode::Breakable { body } => {
                taint_conditional_writes(body, in_if, cfg, insts, dirty);
            }
            StructuredNode::IfSel { then_branch, .. } => {
                taint_conditional_writes(then_branch, true, cfg, insts, dirty);
            }
            _ => {}
        }
    }
    taint_conditional_writes(root, false, cfg, insts, &mut dirty);

    let all_sgprs = (1u128 << 106) - 1;
    let mut nonuniform = (all_sgprs & !pure_scalar_written) | dirty;

    // Fixed-point propagate non-uniformity through SOP1/SOP2/SOPK ops.
    loop {
        let prev = nonuniform;
        for inst in insts {
            if inst.truncated {
                continue;
            }
            match &inst.detail {
                Rdna2Detail::Sop1 { op, sdst, ssrc0, .. } => {
                    // Only standard 32-bit move/bitwise/arithmetic ops preserve uniformity cleanly.
                    let ok = matches!(*op, 0x03 | 0x05 | 0x06 | 0x07 | 0x08 | 0x0B | 0x0C)
                        && is_uniform_scalar_src(*ssrc0, nonuniform);
                    if !ok {
                        mark_sgpr_bit(&mut nonuniform, *sdst);
                    }
                }
                Rdna2Detail::Sop2 {
                    sdst, ssrc0, ssrc1, ..
                } => {
                    if !is_uniform_scalar_src(*ssrc0, nonuniform)
                        || !is_uniform_scalar_src(*ssrc1, nonuniform)
                    {
                        mark_sgpr_bit(&mut nonuniform, *sdst);
                    }
                }
                Rdna2Detail::Sopk { op, sdst, .. } => {
                    // s_movk_i32 (0x00) writes a constant; s_addk_i32 (0x0F) / s_mulk_i32 (0x10)
                    // read sdst and an immediate.
                    let ok = *op == 0x00
                        || (matches!(*op, 0x0F | 0x10) && is_uniform_scalar_src(*sdst, nonuniform));
                    if !ok {
                        mark_sgpr_bit(&mut nonuniform, *sdst);
                    }
                }
                _ => {}
            }
        }
        if nonuniform == prev {
            break;
        }
    }
    nonuniform
}

fn node_contains_cf_exit(node: &StructuredNode) -> bool {
    match node {
        StructuredNode::Break | StructuredNode::Continue | StructuredNode::Return => true,
        StructuredNode::Seq(nodes) => nodes.iter().any(node_contains_cf_exit),
        StructuredNode::If {
            then_branch,
            else_branch,
            ..
        } => {
            node_contains_cf_exit(then_branch)
                || else_branch.as_deref().is_some_and(node_contains_cf_exit)
        }
        StructuredNode::Loop { body } | StructuredNode::Breakable { body } => {
            node_contains_cf_exit(body)
        }
        StructuredNode::IfSel { then_branch, .. } => node_contains_cf_exit(then_branch),
        StructuredNode::Dispatch { .. } => true,
        StructuredNode::Block(_) | StructuredNode::SetSel(_) => false,
    }
}

/// Returns `true` iff every `Break`/`Continue` controlling `body`'s exit (and any nested loops)
/// is strictly workgroup-uniform under WGSL §16.4 (Tint + Naga), so `CF_after` the loop remains
/// workgroup-uniform and downstream `workgroupBarrier()` calls (e.g., Wave64 cross-warp LDS
/// barriers after counted histogram loops) remain valid.
pub(super) fn is_uniform_exit_loop(
    body: &StructuredNode,
    cfg: &ControlFlowGraph,
    insts: &[Rdna2Instruction],
) -> bool {
    let nonuniform_sgprs = compute_nonuniform_sgpr_mask(body, cfg, insts);

    fn check_node(
        node: &StructuredNode,
        cfg: &ControlFlowGraph,
        insts: &[Rdna2Instruction],
        nonuniform_sgprs: u128,
        last_scc_uniform: &mut bool,
    ) -> bool {
        match node {
            StructuredNode::Block(id) => {
                let Some(block) = cfg.blocks.get(*id) else {
                    *last_scc_uniform = false;
                    return true;
                };
                for idx in block.instr_range.clone() {
                    let Some(inst) = insts.get(idx) else {
                        continue;
                    };
                    if inst.truncated {
                        *last_scc_uniform = false;
                        continue;
                    }
                    match &inst.detail {
                        Rdna2Detail::Sopc { ssrc0, ssrc1, .. } => {
                            *last_scc_uniform = is_uniform_scalar_src(*ssrc0, nonuniform_sgprs)
                                && is_uniform_scalar_src(*ssrc1, nonuniform_sgprs);
                        }
                        Rdna2Detail::Sop2 { ssrc0, ssrc1, .. } => {
                            *last_scc_uniform = is_uniform_scalar_src(*ssrc0, nonuniform_sgprs)
                                && is_uniform_scalar_src(*ssrc1, nonuniform_sgprs);
                        }
                        Rdna2Detail::Sopk { op, sdst, .. } => {
                            if matches!(*op, 0x02..=0x0D | 0x0F) {
                                *last_scc_uniform = is_uniform_scalar_src(*sdst, nonuniform_sgprs);
                            }
                        }
                        Rdna2Detail::Sop1 { op, ssrc0, .. } => {
                            if *op != 0x03 {
                                *last_scc_uniform = is_uniform_scalar_src(*ssrc0, nonuniform_sgprs);
                            }
                        }
                        _ => {}
                    }
                }
                true
            }
            StructuredNode::Seq(nodes) => {
                for n in nodes {
                    if !check_node(n, cfg, insts, nonuniform_sgprs, last_scc_uniform) {
                        return false;
                    }
                }
                true
            }
            StructuredNode::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                let has_exit = node_contains_cf_exit(then_branch)
                    || else_branch.as_deref().is_some_and(node_contains_cf_exit);
                if !has_exit {
                    *last_scc_uniform = false;
                    return true;
                }
                if !matches!(cond, BranchKind::Scc0 | BranchKind::Scc1) || !*last_scc_uniform {
                    return false;
                }
                let mut then_scc = *last_scc_uniform;
                let mut else_scc = *last_scc_uniform;
                let ok_then = check_node(then_branch, cfg, insts, nonuniform_sgprs, &mut then_scc);
                let ok_else = else_branch.as_deref().map_or(true, |e| {
                    check_node(e, cfg, insts, nonuniform_sgprs, &mut else_scc)
                });
                *last_scc_uniform = false;
                ok_then && ok_else
            }
            StructuredNode::Loop { body: inner } => {
                let mut inner_scc = false;
                let ok = check_node(inner, cfg, insts, nonuniform_sgprs, &mut inner_scc);
                *last_scc_uniform = false;
                ok
            }
            StructuredNode::Break | StructuredNode::Continue => true,
            StructuredNode::Return
            | StructuredNode::Breakable { .. }
            | StructuredNode::IfSel { .. }
            | StructuredNode::Dispatch { .. }
            | StructuredNode::SetSel(_) => false,
        }
    }

    let mut last_scc_uniform = false;
    check_node(body, cfg, insts, nonuniform_sgprs, &mut last_scc_uniform)
}

/// Classify a `DS` opcode's LDS memory access kind for cross-warp Wave64 barrier insertion.
/// Wave-shuffle ops (`Swizzle`/`Permute`/`BPermute`) use `pg6_wave_lds` with their own barriers.
pub(super) fn classify_lds_hazard_access(op: u8) -> Option<LdsAccessKind> {
    if matches!(op, 0x4E | 0x4F | 0xB0 | 0x1E | 0x1F | 0xA0..=0xA3) {
        return Some(LdsAccessKind::Write);
    }
    if matches!(op, 0x77 | 0x78 | 0xB1 | 0x39..=0x3C | 0xA4..=0xA7) {
        return Some(LdsAccessKind::Read);
    }
    if matches!(op, 0x10 | 0x30 | 0x3E | 0x3F) || ds_signed_atomic_op(op).is_some() {
        return Some(LdsAccessKind::Atomic);
    }
    match ds_lds_op(op)? {
        DsLdsOp::Swizzle | DsLdsOp::Permute | DsLdsOp::BPermute => None,
        DsLdsOp::ReadContiguous(_) | DsLdsOp::Read2 { .. } => Some(LdsAccessKind::Read),
        DsLdsOp::WriteContiguous(_) | DsLdsOp::Write2 { .. } => Some(LdsAccessKind::Write),
        DsLdsOp::Atomic { .. } => Some(LdsAccessKind::Atomic),
    }
}

fn block_has_lds_access(
    id: BlockId,
    cfg: &ControlFlowGraph,
    insts: &[Rdna2Instruction],
) -> bool {
    let Some(block) = cfg.blocks.get(id) else {
        return false;
    };
    block.instr_range.clone().any(|idx| {
        insts.get(idx).is_some_and(|inst| {
            !inst.truncated
                && matches!(
                    inst.detail,
                    Rdna2Detail::Ds { op, .. } if classify_lds_hazard_access(op).is_some()
                )
        })
    })
}

pub(super) fn node_has_lds_access(
    node: &StructuredNode,
    cfg: &ControlFlowGraph,
    insts: &[Rdna2Instruction],
) -> bool {
    let mut stack = vec![node];
    while let Some(cur) = stack.pop() {
        match cur {
            StructuredNode::Block(id) => {
                if block_has_lds_access(*id, cfg, insts) {
                    return true;
                }
            }
            StructuredNode::Seq(nodes) => stack.extend(nodes.iter()),
            StructuredNode::If {
                then_branch,
                else_branch,
                ..
            } => {
                stack.push(then_branch);
                if let Some(e) = else_branch {
                    stack.push(e);
                }
            }
            StructuredNode::Loop { body } | StructuredNode::Breakable { body } => stack.push(body),
            StructuredNode::IfSel { then_branch, .. } => stack.push(then_branch),
            StructuredNode::Dispatch { blocks, .. } => {
                if blocks.iter().any(|&bid| block_has_lds_access(bid, cfg, insts)) {
                    return true;
                }
            }
            StructuredNode::Break
            | StructuredNode::Continue
            | StructuredNode::Return
            | StructuredNode::SetSel(_) => {}
        }
    }
    false
}

/// Count `StructuredNode::Break` leaves targeting the immediately enclosing `Breakable`
/// (does not descend into nested `Loop`, `Breakable`, or `Dispatch` constructs).
pub(super) fn count_local_breaks(node: &StructuredNode) -> usize {
    match node {
        StructuredNode::Break => 1,
        StructuredNode::Seq(nodes) => nodes.iter().map(count_local_breaks).sum(),
        StructuredNode::If {
            then_branch,
            else_branch,
            ..
        } => {
            count_local_breaks(then_branch)
                + else_branch.as_deref().map_or(0, count_local_breaks)
        }
        StructuredNode::IfSel { then_branch, .. } => count_local_breaks(then_branch),
        StructuredNode::Block(_)
        | StructuredNode::Continue
        | StructuredNode::Return
        | StructuredNode::SetSel(_)
        | StructuredNode::Loop { .. }
        | StructuredNode::Breakable { .. }
        | StructuredNode::Dispatch { .. } => 0,
    }
}

impl IrEmitter {
    /// Lower the body of a one-shot `StructuredNode::Breakable` using a boolean skip flag `brk`
    /// instead of `Statement::Loop`, replacing direct `Break` leaves with `brk = true;` and
    /// guarding trailing sibling statements in `if (!brk) { ... }`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_breakable_body(
        &mut self,
        node: &StructuredNode,
        brk: Handle<LocalVariable>,
        cfg: &ControlFlowGraph,
        insts: &[Rdna2Instruction],
        locals: CfLocals,
        exec_cfg: &ExecCfgAnalysis,
        exec_state: &mut ExecFlowState,
    ) {
        if self.body_terminated() {
            return;
        }
        match node {
            StructuredNode::Break => {
                let tru = self.lit_bool(true);
                self.store_local(brk, tru);
            }
            StructuredNode::Seq(nodes) => {
                self.lower_breakable_slice(nodes, brk, cfg, insts, locals, exec_cfg, exec_state);
            }
            StructuredNode::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                let condition = self.branch_condition(*cond);
                let entry_state = *exec_state;
                let subgroups_active = self.subgroups_active();
                let mut then_state = refine_branch_edge(entry_state, *cond, true, subgroups_active);
                let mut then_terminated = false;
                let accept = self.lower_nested(|s| {
                    s.sync_exec_state(then_state);
                    s.lower_breakable_body(
                        then_branch,
                        brk,
                        cfg,
                        insts,
                        locals,
                        exec_cfg,
                        &mut then_state,
                    );
                    then_terminated = s.body_terminated();
                });
                let mut else_state =
                    refine_branch_edge(entry_state, *cond, false, subgroups_active);
                let mut else_terminated = false;
                let reject = match else_branch {
                    Some(e) => self.lower_nested(|s| {
                        s.sync_exec_state(else_state);
                        s.lower_breakable_body(
                            e,
                            brk,
                            cfg,
                            insts,
                            locals,
                            exec_cfg,
                            &mut else_state,
                        );
                        else_terminated = s.body_terminated();
                    }),
                    None => naga::Block::new(),
                };
                *exec_state = match (then_terminated, else_terminated) {
                    (true, true) => ExecFlowState::BOTTOM,
                    (true, false) => else_state,
                    (false, true) => then_state,
                    (false, false) => then_state.meet(else_state),
                };
                self.sync_exec_state(*exec_state);
                self.push_stmt(Statement::If {
                    condition,
                    accept,
                    reject,
                });
            }
            StructuredNode::IfSel { value, then_branch } => {
                let Some(sel) = locals.sel else {
                    return;
                };
                if count_local_breaks(then_branch) == 0 {
                    self.lower_structured_with_budget(
                        node, cfg, insts, locals, exec_cfg, exec_state,
                    );
                    return;
                }
                let cur = self.load_local(sel);
                let want = self.lit_u32(*value);
                let op = if *value == 0 {
                    BinaryOperator::NotEqual
                } else {
                    BinaryOperator::Equal
                };
                let condition = self.emit_bin(op, cur, want);
                let entry_state = *exec_state;
                let mut then_state = entry_state;
                let mut then_terminated = false;
                let accept = self.lower_nested(|s| {
                    s.sync_exec_state(then_state);
                    s.lower_breakable_body(
                        then_branch,
                        brk,
                        cfg,
                        insts,
                        locals,
                        exec_cfg,
                        &mut then_state,
                    );
                    then_terminated = s.body_terminated();
                });
                *exec_state = if then_terminated {
                    entry_state
                } else {
                    entry_state.meet(then_state)
                };
                self.sync_exec_state(*exec_state);
                self.push_stmt(Statement::If {
                    condition,
                    accept,
                    reject: naga::Block::new(),
                });
            }
            _ => {
                self.lower_structured_with_budget(node, cfg, insts, locals, exec_cfg, exec_state);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_breakable_slice(
        &mut self,
        nodes: &[StructuredNode],
        brk: Handle<LocalVariable>,
        cfg: &ControlFlowGraph,
        insts: &[Rdna2Instruction],
        locals: CfLocals,
        exec_cfg: &ExecCfgAnalysis,
        exec_state: &mut ExecFlowState,
    ) {
        for (idx, n) in nodes.iter().enumerate() {
            if self.body_terminated() {
                break;
            }
            self.lower_breakable_body(n, brk, cfg, insts, locals, exec_cfg, exec_state);
            if matches!(n, StructuredNode::Break) || self.body_terminated() {
                break;
            }
            let rest = &nodes[idx + 1..];
            if !rest.is_empty() && count_local_breaks(n) > 0 {
                if rest.len() == 1 && matches!(rest[0], StructuredNode::Break) {
                    break;
                }
                let broken = self.load_local(brk);
                let cont = self.emit_expr(Expression::Unary {
                    op: UnaryOperator::LogicalNot,
                    expr: broken,
                });
                let entry_state = *exec_state;
                let mut rest_state = entry_state;
                let accept = self.lower_nested(|s| {
                    s.sync_exec_state(rest_state);
                    s.lower_breakable_slice(rest, brk, cfg, insts, locals, exec_cfg, &mut rest_state);
                });
                *exec_state = entry_state.meet(rest_state);
                self.sync_exec_state(*exec_state);
                self.push_stmt(Statement::If {
                    condition: cont,
                    accept,
                    reject: naga::Block::new(),
                });
                break;
            }
        }
    }
}
