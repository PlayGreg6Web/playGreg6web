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

use std::collections::BTreeSet;

use naga::{BinaryOperator, Expression, Handle, LocalVariable, Statement, UnaryOperator};

use crate::rdna2::{Rdna2Detail, Rdna2Instruction, SENDMSG_ID_GS_ALLOC_REQ, sendmsg_id};
use crate::rdna2_cfg::{BlockId, BranchKind, ControlFlowGraph, StructuredNode};

use super::control_flow::CfLocals;
use super::dpp::is_dpp_src0;
use super::exec_dataflow::{ExecCfgAnalysis, ExecFlowState, refine_branch_edge};
use super::exec_predication::is_exec_masked_side_effect_inst;
use super::ir_state::{IrEmitter, LdsAccessKind};
use super::isa_helpers::{DsLdsOp, ds_lds_op, ds_signed_atomic_op};

/// Maximum number of local `Break` sites inside a `Breakable` lowered via boolean skip flag
/// instead of `Statement::Loop` (preserves WGSL §16.4 uniformity without excessive nesting).
pub(super) const MAX_FLAG_BREAKABLE_SITES: usize = 16;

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

/// Identifies GFX10.3 NGG/Mesh `s_barrier` instructions that sit solely inside a
/// `MSG_GS_ALLOC_REQ`-guarded dummy-export branch immediately before a workgroup-uniform
/// `s_barrier`.
///
/// On AMD RDNA2 GFX10.3 mesh shaders, DXC emits:
/// ```text
///   if (lane == 0) {
///       s_sendmsg(MSG_GS_ALLOC_REQ)
///       if (empty_meshlet) {
///           s_barrier           // hardware wait for GS_ALLOC_REQ ack before dummy exp
///           v_bfrev_b32 ...
///           exp pos0 off, ...
///           exp prim ..., done
///       }
///   }
///   s_barrier                   // workgroup-uniform barrier
/// ```
/// Under WGSL §16.4, a `workgroupBarrier()` inside the doubly-nested lane-0 branch is
/// non-uniform and previously had to be dropped (`dropped_unproven: 1`). In our `ms_out` compute
/// emulation, `MSG_GS_ALLOC_REQ` and the dummy `exp` both write `ms_out` synchronously on lane 0
/// with no cross-thread LDS/storage access before the immediately following workgroup-uniform
/// `s_barrier`, so the inner NGG hardware handshake barrier is a sound no-op while the outer
/// workgroup-uniform `s_barrier` remains intact.
pub(super) fn find_ngg_alloc_handshake_barriers(
    root: &StructuredNode,
    cfg: &ControlFlowGraph,
    insts: &[Rdna2Instruction],
) -> BTreeSet<usize> {
    fn is_benign_preamble_inst(inst: &Rdna2Instruction) -> bool {
        if inst.truncated {
            return false;
        }
        match inst.detail {
            Rdna2Detail::Sopp { op, .. } => matches!(
                op,
                0x00 | 0x0C | 0x0D | 0x0E | 0x0F | 0x13 | 0x14 | 0x15 | 0x16 | 0x20 | 0x21 | 0x23
            ),
            // EXEC mask restore (`s_mov_b32/b64 exec, ...` / `s_or_b32/b64 exec, ...`).
            Rdna2Detail::Sop1 { op, sdst, .. } => matches!(op, 0x03 | 0x04) && sdst == 126,
            Rdna2Detail::Sop2 { sdst, .. } => sdst == 126,
            _ => false,
        }
    }

    fn first_block_has_leading_barrier(
        node: &StructuredNode,
        cfg: &ControlFlowGraph,
        insts: &[Rdna2Instruction],
    ) -> bool {
        match node {
            StructuredNode::Block(id) => {
                let Some(block) = cfg.blocks.get(*id) else {
                    return false;
                };
                for idx in block.instr_range.clone() {
                    let Some(inst) = insts.get(idx) else {
                        return false;
                    };
                    if !inst.truncated && matches!(inst.detail, Rdna2Detail::Sopp { op: 0x0A, .. }) {
                        return true;
                    }
                    if !is_benign_preamble_inst(inst) {
                        return false;
                    }
                }
                false
            }
            StructuredNode::Seq(nodes) => nodes
                .first()
                .is_some_and(|n| first_block_has_leading_barrier(n, cfg, insts)),
            _ => false,
        }
    }

    fn block_ends_with_gs_alloc_req(
        id: BlockId,
        cfg: &ControlFlowGraph,
        insts: &[Rdna2Instruction],
    ) -> bool {
        let Some(block) = cfg.blocks.get(id) else {
            return false;
        };
        let mut saw_alloc = false;
        for idx in block.instr_range.clone() {
            let Some(inst) = insts.get(idx) else {
                return false;
            };
            if inst.truncated {
                return false;
            }
            if matches!(
                inst.detail,
                Rdna2Detail::Sopp { op: 0x10 | 0x11, simm16, .. }
                    if sendmsg_id(simm16) == SENDMSG_ID_GS_ALLOC_REQ
            ) {
                saw_alloc = true;
                continue;
            }
            if saw_alloc {
                // Only benign waits/nops/branches may follow GS_ALLOC_REQ before the dummy-exp if.
                let ok_after = matches!(
                    inst.detail,
                    Rdna2Detail::Sopp { op, .. }
                        if matches!(op, 0x00 | 0x02 | 0x04..=0x09 | 0x0C | 0x0E | 0x21 | 0x23)
                );
                if !ok_after {
                    return false;
                }
            }
        }
        saw_alloc
    }

    fn collect_pure_dummy_exp_barriers(
        node: &StructuredNode,
        cfg: &ControlFlowGraph,
        insts: &[Rdna2Instruction],
        out: &mut Vec<usize>,
    ) -> bool {
        let StructuredNode::Block(id) = *node else {
            return false;
        };
        let Some(block) = cfg.blocks.get(id) else {
            return false;
        };
        let mut saw_exp = false;
        for idx in block.instr_range.clone() {
            let Some(inst) = insts.get(idx) else {
                return false;
            };
            if inst.truncated {
                return false;
            }
            match inst.detail {
                Rdna2Detail::Sopp { op: 0x0A, .. } => out.push(idx),
                Rdna2Detail::Exp { .. } => saw_exp = true,
                Rdna2Detail::Sopp { op, .. }
                    if matches!(
                        op,
                        0x00 | 0x02 | 0x04..=0x09 | 0x0C | 0x0D | 0x0E | 0x20 | 0x21 | 0x23
                    ) => {}
                Rdna2Detail::Sop1 { .. }
                | Rdna2Detail::Sop2 { .. }
                | Rdna2Detail::Sopk { .. }
                | Rdna2Detail::Sopc { .. }
                | Rdna2Detail::Vop1 { .. }
                | Rdna2Detail::Vop2 { .. }
                | Rdna2Detail::Vop3 { .. }
                | Rdna2Detail::Vop3P { .. }
                | Rdna2Detail::Vopc { .. } => {}
                _ => return false,
            }
        }
        saw_exp && !out.is_empty()
    }

    fn inspect_alloc_arm(
        arm: &StructuredNode,
        cfg: &ControlFlowGraph,
        insts: &[Rdna2Instruction],
        out: &mut BTreeSet<usize>,
    ) {
        let StructuredNode::Seq(inner) = arm else {
            return;
        };
        for j in 0..inner.len().saturating_sub(1) {
            let StructuredNode::Block(alloc_bid) = inner[j] else {
                continue;
            };
            if !block_ends_with_gs_alloc_req(alloc_bid, cfg, insts) {
                continue;
            }
            let StructuredNode::If {
                then_branch,
                else_branch,
                ..
            } = &inner[j + 1]
            else {
                continue;
            };
            // Ensure no LDS/memory trailing siblings exist after the dummy-exp branch inside the
            // outer `if (lane == 0)`.
            let tail_clean = inner[j + 2..].iter().all(|tail| {
                matches!(tail, StructuredNode::Block(bid)
                    if cfg.blocks.get(*bid).is_some_and(|b| {
                        b.instr_range.clone().all(|k| {
                            insts.get(k).is_some_and(is_benign_preamble_inst)
                        })
                    }))
            });
            if !tail_clean {
                continue;
            }
            if else_branch.is_none() {
                let mut found = Vec::new();
                if collect_pure_dummy_exp_barriers(then_branch, cfg, insts, &mut found) {
                    out.extend(found);
                }
            }
        }
    }

    fn visit(
        node: &StructuredNode,
        cfg: &ControlFlowGraph,
        insts: &[Rdna2Instruction],
        out: &mut BTreeSet<usize>,
    ) {
        match node {
            StructuredNode::Seq(nodes) => {
                for i in 0..nodes.len().saturating_sub(1) {
                    if let StructuredNode::If {
                        then_branch,
                        else_branch,
                        ..
                    } = &nodes[i]
                        && first_block_has_leading_barrier(&nodes[i + 1], cfg, insts)
                    {
                        if else_branch.is_none() {
                            inspect_alloc_arm(then_branch, cfg, insts, out);
                        } else if let Some(eb) = else_branch {
                            inspect_alloc_arm(then_branch, cfg, insts, out);
                            inspect_alloc_arm(eb, cfg, insts, out);
                        }
                    }
                }
                for n in nodes {
                    visit(n, cfg, insts, out);
                }
            }
            StructuredNode::If {
                then_branch,
                else_branch,
                ..
            } => {
                visit(then_branch, cfg, insts, out);
                if let Some(eb) = else_branch {
                    visit(eb, cfg, insts, out);
                }
            }
            StructuredNode::Loop { body } | StructuredNode::Breakable { body } => {
                visit(body, cfg, insts, out);
            }
            StructuredNode::IfSel { then_branch, .. } => visit(then_branch, cfg, insts, out),
            _ => {}
        }
    }

    let mut out = BTreeSet::new();
    visit(root, cfg, insts, &mut out);
    out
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
        locals: CfLocals<'_>,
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
        locals: CfLocals<'_>,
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

/// Returns `true` iff `inst` is a cross-lane wave operation that requires workgroup-uniform
/// control flow for lossless `pg6_wave_lds` emulation (`DPP16`/`DPP8`, `v_permlane*`,
/// `ds_swizzle`/`ds_permute`/`ds_bpermute`, `v_readfirstlane_b32`, or non-spill `v_readlane_b32`).
fn is_uniform_wave_op(inst: &Rdna2Instruction, lane_spill_vgprs: &BTreeSet<u8>) -> bool {
    if inst.truncated {
        return false;
    }
    match inst.detail {
        Rdna2Detail::Vop1 { op, src0, .. } => is_dpp_src0(src0) || op == 0x02,
        Rdna2Detail::Vop2 { src0, .. } | Rdna2Detail::Vopc { src0, .. } => is_dpp_src0(src0),
        Rdna2Detail::Vop3 { op, src0, .. } => match op {
            0x362 | 0x377 | 0x378 => true,
            0x360 => {
                // Non-spill `v_readlane_b32`: VGPR not written via `v_writelane_b32`.
                (256..=511)
                    .contains(&src0)
                    .then(|| (src0 - 256) as u8)
                    .is_some_and(|v| !lane_spill_vgprs.contains(&v))
            }
            _ => false,
        },
        Rdna2Detail::Ds { op, .. } => matches!(
            ds_lds_op(op),
            Some(DsLdsOp::Swizzle | DsLdsOp::Permute | DsLdsOp::BPermute)
        ),
        _ => false,
    }
}

/// Returns `true` when `then_branch` of a top-level compute `StructuredNode::If { cond: ExecNz,
/// else_branch: None }` can be safely flattened in-place at `cf_depth == 0` (with
/// `exec_known_one = false`) so enclosed wave reductions (`DPP16`/`v_permlane*`/`v_readlane`)
/// execute in workgroup-uniform control flow via `pg6_wave_lds` + `workgroupBarrier()`.
pub(super) fn can_flatten_uniform_exec_nz(
    then_branch: &StructuredNode,
    cfg: &ControlFlowGraph,
    insts: &[Rdna2Instruction],
    lane_spill_vgprs: &BTreeSet<u8>,
) -> bool {
    fn check_block(
        id: BlockId,
        cfg: &ControlFlowGraph,
        insts: &[Rdna2Instruction],
        lane_spill_vgprs: &BTreeSet<u8>,
        count_wave_ops: bool,
        has_wave_op: &mut bool,
    ) -> bool {
        let Some(block) = cfg.blocks.get(id) else {
            return false;
        };
        let mut widened_exec = false;
        for idx in block.instr_range.clone() {
            let Some(inst) = insts.get(idx) else {
                continue;
            };
            if count_wave_ops && is_uniform_wave_op(inst, lane_spill_vgprs) {
                *has_wave_op = true;
            }
            match inst.detail {
                // Scalar stores, sendmsg, and exports are not EXEC-predicated per lane.
                Rdna2Detail::Smem { op, .. } if (0x10..=0x17).contains(&op) => return false,
                Rdna2Detail::Sopp { op: 0x10 | 0x11, .. } | Rdna2Detail::Exp { .. } => {
                    return false;
                }
                // `s_or_saveexec_b32/b64` or `s_mov exec, const` widens EXEC beyond active lanes.
                Rdna2Detail::Sop1 {
                    op: 0x26 | 0x27, ..
                } => widened_exec = true,
                Rdna2Detail::Sop1 {
                    op: 0x03 | 0x04,
                    sdst: 126,
                    ssrc0,
                    ..
                } => {
                    widened_exec = ssrc0 >= 128;
                }
                Rdna2Detail::Sop2 {
                    op: 0x0E | 0x0F,
                    sdst: 126,
                    ..
                } => widened_exec = true,
                _ => {
                    if widened_exec && is_exec_masked_side_effect_inst(inst) {
                        return false;
                    }
                }
            }
        }
        // Any `s_or_saveexec` widening must be restored before leaving the block.
        !widened_exec
    }

    fn walk(
        node: &StructuredNode,
        cfg: &ControlFlowGraph,
        insts: &[Rdna2Instruction],
        lane_spill_vgprs: &BTreeSet<u8>,
        loop_depth: u32,
        uniform_top: bool,
        has_wave_op: &mut bool,
    ) -> bool {
        match node {
            StructuredNode::Block(id) => check_block(
                *id,
                cfg,
                insts,
                lane_spill_vgprs,
                uniform_top,
                has_wave_op,
            ),
            StructuredNode::Seq(nodes) => nodes.iter().all(|n| {
                walk(
                    n,
                    cfg,
                    insts,
                    lane_spill_vgprs,
                    loop_depth,
                    uniform_top,
                    has_wave_op,
                )
            }),
            StructuredNode::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                let child_uniform =
                    uniform_top && *cond == BranchKind::Execnz && else_branch.is_none();
                let ok_then = walk(
                    then_branch,
                    cfg,
                    insts,
                    lane_spill_vgprs,
                    loop_depth,
                    child_uniform,
                    has_wave_op,
                );
                let ok_else = else_branch.as_deref().is_none_or(|e| {
                    walk(e, cfg, insts, lane_spill_vgprs, loop_depth, false, has_wave_op)
                });
                ok_then && ok_else
            }
            // Never flatten a top-level `Execnz` containing a `Loop`: inactive lanes (`exec == 0`)
            // entering a flattened loop can stall or diverge on loop-exit predicates / barriers
            // (`DXGI_ERROR_DEVICE_HUNG`). One-shot `Breakable` blocks remain safe if loop-free.
            StructuredNode::Loop { .. } => false,
            StructuredNode::Breakable { body } => walk(
                body,
                cfg,
                insts,
                lane_spill_vgprs,
                loop_depth + 1,
                false,
                has_wave_op,
            ),
            StructuredNode::Break | StructuredNode::Continue => loop_depth > 0,
            StructuredNode::Return
            | StructuredNode::SetSel(_)
            | StructuredNode::IfSel { .. }
            | StructuredNode::Dispatch { .. } => false,
        }
    }

    let mut has_wave_op = false;
    walk(then_branch, cfg, insts, lane_spill_vgprs, 0, true, &mut has_wave_op) && has_wave_op
}
