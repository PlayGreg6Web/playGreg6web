//! RDNA2 `EXEC`-mask lane predication for VGPR writes and side-effecting stores/atomics.
//!
//! On AMD RDNA2 (GFX10.3) hardware, scalar instructions (`SOP*`, `SMEM`) execute wave-wide
//! ignoring `EXEC`, while vector instructions (`VOP*`, `MUBUF`, `MTBUF`, `MIMG`, `FLAT`, `DS`,
//! `VINTRP`) are masked per lane by `EXEC`. Shaders frequently update `EXEC` without a
//! surrounding `s_cbranch_execz` (e.g. `s_andn2_b64 exec, saved, exec; v_lshrrev_b64 v6, 0, -1;
//! s_mov_b64 exec, saved` to fill culled lanes with `NaN` while preserving active lanes'
//! computed outputs). Without per-lane predication, the active lanes' registers or memory
//! writes are clobbered whenever `exec_mask` may be `0u`.
//!
//! This module tracks `exec_known_one` across instructions and structured/dispatch control flow:
//! - VGPR writes use branchless `select(old, new, exec_mask != 0u)` when `exec_may_be_zero()`,
//!   preserving WGSL uniform control flow for `subgroup*()` and `textureSample()`.
//! - Side-effecting vector stores and atomics (`buffer_store*`, `buffer_atomic*`, `image_store*`,
//!   `image_atomic*`, `ds_write*`, `ds_atomic*`, `flat_store*`, `flat_atomic*`) are guarded by
//!   `if (exec_mask != 0u) { ... }` when `exec_may_be_zero()`.

use naga::{BinaryOperator, Expression, Handle, Literal, LocalVariable, Statement};

use crate::rdna2::{Rdna2Detail, Rdna2Instruction};
use crate::rdna2_cfg::{BlockId, BranchKind, ControlFlowGraph, Terminator};

use super::ir_state::IrEmitter;
use super::isa_helpers::{
    DsLdsOp, DsPlanOp, ds_plan_op, mimg_addr_layout, mtbuf_is_store, mubuf_is_atomic,
    mubuf_is_store,
};

/// Returns `true` when `inst` is a vector memory, image, or LDS store/atomic whose side effect
/// is masked by `EXEC` on RDNA2 hardware and never requires WGSL uniform control flow.
pub(super) fn is_exec_masked_side_effect_inst(inst: &Rdna2Instruction) -> bool {
    match &inst.detail {
        Rdna2Detail::Mubuf { op, .. } => mubuf_is_store(*op) || mubuf_is_atomic(*op),
        Rdna2Detail::Mtbuf { op, .. } => mtbuf_is_store(*op),
        Rdna2Detail::Mimg { op, .. } => {
            mimg_addr_layout(*op).is_some_and(|layout| layout.is_store)
        }
        Rdna2Detail::Ds { op, .. } => matches!(
            ds_plan_op(*op),
            Some(
                DsPlanOp::Lowerable(
                    DsLdsOp::WriteContiguous(_)
                        | DsLdsOp::Write2 { .. }
                        | DsLdsOp::Atomic { .. }
                ) | DsPlanOp::SignedAtomic { .. }
                    | DsPlanOp::Cmpst { .. }
                    | DsPlanOp::Write2B64 { .. }
                    | DsPlanOp::WriteD16Hi
                    | DsPlanOp::OrderedCount
                    | DsPlanOp::WriteAddTid
            )
        ),
        Rdna2Detail::Flat { op, .. } => {
            // GFX10.3 FLAT/GLOBAL/SCRATCH stores (0x18..=0x1F) and atomics (0x30..=0x5F).
            matches!(*op, 0x18..=0x1F | 0x30..=0x5F)
        }
        _ => false,
    }
}

/// Returns `true` when every CFG predecessor edge entering `block_id` guarantees `exec_mask != 0u`
/// on entry to `block_id` (allowing predicated instructions in `block_id` to stay unguarded until
/// the block itself modifies `exec_mask`).
pub(super) fn dispatch_block_entry_exec_known_one(
    block_id: BlockId,
    entry: BlockId,
    entry_known_one: bool,
    subgroups_active: bool,
    cfg: &ControlFlowGraph,
) -> bool {
    let mut has_pred = false;
    for (pred_id, pred) in cfg.blocks.iter().enumerate() {
        let _ = pred_id;
        match pred.terminator {
            Terminator::Fallthrough(t) | Terminator::Branch(t) => {
                if t == block_id {
                    return false;
                }
            }
            Terminator::CondBranch {
                kind,
                target,
                fallthrough,
            } => {
                let hits_target = target == block_id;
                let hits_fallthrough = fallthrough == block_id;
                if !hits_target && !hits_fallthrough {
                    continue;
                }
                has_pred = true;
                if subgroups_active {
                    // Under `WaveEmulMode::Subgroups`, `Execz`/`Execnz` tests wave-uniform
                    // `subgroupBallot(exec_mask != 0u)`, which proves at least one lane is
                    // active rather than every lane having `exec_mask == 1u`.
                    return false;
                }
                // Only `Execz` fallthrough (`exec_mask != 0u`) or `Execnz` target (`exec_mask != 0u`)
                // strictly guarantees `exec_mask != 0u` on entry.
                let target_ok = !hits_target || kind == BranchKind::Execnz;
                let fallthrough_ok = !hits_fallthrough || kind == BranchKind::Execz;
                if !target_ok || !fallthrough_ok {
                    return false;
                }
            }
            Terminator::End => {}
        }
    }
    if has_pred {
        true
    } else {
        block_id == entry && entry_known_one
    }
}

impl IrEmitter {
    /// `true` when `exec_mask` is tracked in this shader and the current lane's `exec_mask` is
    /// not statically guaranteed to be `1u`.
    #[inline]
    pub(super) fn exec_may_be_zero(&self) -> bool {
        self.exec_local.is_some() && !self.exec_known_one
    }

    /// Update `exec_known_one` whenever `store_local` writes to `exec_local`.
    #[inline]
    pub(super) fn note_local_store_for_exec(
        &mut self,
        local: Handle<LocalVariable>,
        value: Handle<Expression>,
    ) {
        if self.exec_local == Some(local) {
            self.exec_known_one = matches!(
                self.func.expressions[value],
                Expression::Literal(Literal::U32(1))
            );
        }
    }

    /// Emit `exec_mask != 0u` as a boolean expression.
    pub(super) fn emit_exec_active_bool(&mut self) -> Handle<Expression> {
        let e = self.load_exec();
        let zero = self.lit_u32(0);
        self.emit_bin(BinaryOperator::NotEqual, e, zero)
    }

    /// Store `value` into a VGPR local, predicating with branchless `select(old, value, exec_mask != 0u)`
    /// whenever `exec_mask` may be `0u`.
    pub(super) fn store_vgpr_local_predicated(
        &mut self,
        local: Handle<LocalVariable>,
        value: Handle<Expression>,
    ) {
        if self.exec_may_be_zero() {
            let old = self.load_local(local);
            let active = self.emit_exec_active_bool();
            let merged = self.emit_select(active, value, old);
            self.store_local(local, merged);
        } else {
            self.store_local(local, value);
        }
    }

    /// Wrap a side-effecting vector store/atomic in `if (exec_mask != 0u) { ... }` when `exec_mask`
    /// may be `0u`, temporarily setting `exec_known_one = true` inside the guarded body so any
    /// atomic-return VGPR store inside does not emit a redundant `select`.
    pub(super) fn emit_exec_guarded_side_effect(&mut self, f: impl FnOnce(&mut Self)) {
        if !self.exec_may_be_zero() {
            f(self);
            return;
        }
        let active = self.emit_exec_active_bool();
        let prev_known = self.exec_known_one;
        let accept = self.lower_nested(|s| {
            s.exec_known_one = true;
            f(s);
        });
        self.exec_known_one = prev_known;
        self.push_stmt(Statement::If {
            condition: active,
            accept,
            reject: naga::Block::new(),
        });
    }
}
