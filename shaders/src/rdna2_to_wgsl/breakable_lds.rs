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
use crate::rdna2_cfg::{BlockId, ControlFlowGraph, StructuredNode};

use super::control_flow::CfLocals;
use super::exec_dataflow::{ExecCfgAnalysis, ExecFlowState, refine_branch_edge};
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
