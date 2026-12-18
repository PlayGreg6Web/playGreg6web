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

use naga::{BinaryOperator, Block, Expression, Handle, Literal, LocalVariable, Statement};

use crate::convert::ShaderStage;
use crate::rdna2::{Rdna2Detail, Rdna2Instruction, vop2_is_co_ci};
use crate::rdna2_cfg::{BlockId, BranchKind, ControlFlowGraph, Terminator};

use super::dpp::is_dpp_src0;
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

/// Returns `true` iff `inst` can be safely placed inside a coalesced `if (exec_mask != 0u) { ... }`
/// whole-run vector guard with `exec_known_one = true` inside the block.
///
/// Strictly `false` for:
/// - `subgroups_active` mode (wave-wide `subgroup*()` ops must stay in uniform control flow),
/// - all `SOP*` and `SMEM` instructions (including `s_barrier` and branches),
/// - `VOPC` / `VOP3` comparisons and carry-out ops (`v_cmp*`/`v_cmpx*`/`v_add_co*`) that write
///   `EXEC`, `VCC`, or `SGPR`s (clearing inactive lane bits to `0` rather than preserving them),
/// - scalar-dest / cross-lane vector ops (`v_readfirstlane_b32`, `v_readlane_b32`,
///   `v_writelane_b32`, `v_permlane16_b32`, `v_permlanex16_b32`, DPP16/DPP8),
/// - fragment implicit-LOD `MIMG` sampling (`textureSample`, `textureSampleBias`,
///   `textureSampleCompare`, `image_get_lod`, or `dpdx`/`dpdy` derivative ops),
/// - `EXP` (exports / fragment `discard`),
/// - `DS` cross-lane/wave ops (`ds_swizzle`, `ds_permute`, `ds_bpermute`, `ds_append`,
///   `ds_ordered_count`) and unknown/truncated instructions.
pub(super) fn is_exec_run_gateable_inst(
    inst: &Rdna2Instruction,
    stage: ShaderStage,
    subgroups_active: bool,
) -> bool {
    if subgroups_active || inst.truncated {
        return false;
    }
    match &inst.detail {
        Rdna2Detail::Vop1 { op, src0, .. } => !is_dpp_src0(*src0) && *op != 0x02,
        Rdna2Detail::Vop2 { op, src0, .. } => !is_dpp_src0(*src0) && !vop2_is_co_ci(*op),
        Rdna2Detail::Vop3 { op, src0, sdst, .. } => {
            if *op <= 0xFF || sdst.is_some() {
                return false;
            }
            if (0x100..=0x13F).contains(op) && vop2_is_co_ci((*op - 0x100) as u8) {
                return false;
            }
            if matches!(*op, 0x365 | 0x366) && matches!(*src0, 126 | 127) {
                return false;
            }
            !matches!(*op, 0x182 | 0x360 | 0x361 | 0x377 | 0x378)
        }
        Rdna2Detail::Vop3P { .. } | Rdna2Detail::Vintrp { .. } => true,
        Rdna2Detail::Mimg { op, .. } => {
            if matches!(*op, 0xE6 | 0xE7) {
                // GFX10.3 BVH ray-intersection ops: explicit per-lane traversal, no derivatives.
                return true;
            }
            let Some(layout) = mimg_addr_layout(*op) else {
                return false;
            };
            if layout.is_load || layout.is_store || layout.is_gather4 {
                return true;
            }
            if layout.is_get_lod {
                return false;
            }
            let explicit_lod =
                layout.is_zero_lod || layout.lod_off.is_some() || layout.grad_off.is_some();
            // Compute and vertex stages never emit implicit derivatives in WGSL; fragment stage
            // requires explicit LOD/grad so implicit `textureSample`/`textureSampleBias` stay in
            // uniform control flow.
            explicit_lod || stage != ShaderStage::Fragment
        }
        Rdna2Detail::Mubuf { .. } | Rdna2Detail::Mtbuf { .. } | Rdna2Detail::Flat { .. } => true,
        Rdna2Detail::Ds { op, .. } => matches!(
            ds_plan_op(*op),
            Some(
                DsPlanOp::Lowerable(
                    DsLdsOp::ReadContiguous(_)
                        | DsLdsOp::WriteContiguous(_)
                        | DsLdsOp::Read2 { .. }
                        | DsLdsOp::Write2 { .. }
                        | DsLdsOp::Atomic { .. }
                ) | DsPlanOp::SignedAtomic { .. }
                    | DsPlanOp::Cmpst { .. }
                    | DsPlanOp::Write2B64 { .. }
                    | DsPlanOp::Read2B64 { .. }
                    | DsPlanOp::WriteD16Hi
                    | DsPlanOp::ReadD16 { .. }
                    | DsPlanOp::WriteAddTid
                    | DsPlanOp::ReadAddTid
            )
        ),
        Rdna2Detail::Sopp { .. }
        | Rdna2Detail::Sopc { .. }
        | Rdna2Detail::Sop1 { .. }
        | Rdna2Detail::Sopk { .. }
        | Rdna2Detail::Sop2 { .. }
        | Rdna2Detail::Smem { .. }
        | Rdna2Detail::Vopc { .. }
        | Rdna2Detail::Exp { .. }
        | Rdna2Detail::Unknown { .. } => false,
    }
}

/// Returns `true` when `inst` is a vector memory, image, or LDS operation (worth gating even as a
/// single-instruction run to avoid wasted texture fetches and buffer loads on inactive lanes).
#[inline]
pub(super) fn is_exec_run_memory_or_image_inst(inst: &Rdna2Instruction) -> bool {
    matches!(
        inst.detail,
        Rdna2Detail::Mimg { .. }
            | Rdna2Detail::Mubuf { .. }
            | Rdna2Detail::Mtbuf { .. }
            | Rdna2Detail::Flat { .. }
            | Rdna2Detail::Ds { .. }
    )
}

/// Returns `true` for pure zero-statement RDNA2 scheduling/waitcnt hints (`s_waitcnt`, `s_clause`,
/// `s_nop`, `s_waitcnt_vscnt`, etc.) that emit no WGSL statements, never modify registers, and are
/// NOT barriers or branches — allowing adjacent gateable memory/VALU ops separated only by
/// `s_waitcnt` to share a single `if (exec_mask != 0u)` guard.
#[inline]
pub(super) fn is_exec_run_noop_bridge_inst(inst: &Rdna2Instruction) -> bool {
    if inst.truncated {
        return false;
    }
    match inst.detail {
        Rdna2Detail::Sopp { op, .. } => matches!(op, 0x00 | 0x0C | 0x0F | 0x20 | 0x22 | 0x23 | 0x25),
        Rdna2Detail::Sopk { op, .. } => matches!(op, 0x17..=0x1A),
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
            self.exec_known_one = self.expr_known_exec_one_local(value, 8);
        }
    }

    /// Check whether `expr` is provably `exec_mask == 1u` (including straight-line saved-`EXEC`
    /// SGPR restores via `s_mov exec_lo, sN` / `s_or exec_lo, exec_lo, sN` when `!structured_cf`).
    fn expr_known_exec_one_local(&self, expr: Handle<Expression>, depth: u8) -> bool {
        if depth == 0 {
            return false;
        }
        match self.func.expressions[expr] {
            Expression::Literal(Literal::U32(v)) => {
                if self.subgroups_active() {
                    v == 1
                } else {
                    (v & 1) == 1
                }
            }
            Expression::Binary {
                op: BinaryOperator::And,
                left,
                right,
            } if !self.subgroups_active() && !self.structured_cf => {
                self.expr_known_exec_one_local(left, depth - 1)
                    && self.expr_known_exec_one_local(right, depth - 1)
            }
            Expression::Binary {
                op: BinaryOperator::InclusiveOr,
                left,
                right,
            } if !self.subgroups_active() && !self.structured_cf => {
                self.expr_known_exec_one_local(left, depth - 1)
                    || self.expr_known_exec_one_local(right, depth - 1)
            }
            Expression::Load { pointer }
                if !self.subgroups_active() && !self.structured_cf =>
            {
                let Expression::LocalVariable(lv) = self.func.expressions[pointer] else {
                    return false;
                };
                if Some(lv) == self.exec_local {
                    return self.exec_known_one;
                }
                self.straight_line_local_is_known_bit0_one(lv, depth - 1)
            }
            _ => false,
        }
    }

    /// Bounded reverse scan over top-level straight-line statements (`!structured_cf`) to find
    /// whether the most recent store to `target` proved bit 0 == `1u`.
    fn straight_line_local_is_known_bit0_one(
        &self,
        target: Handle<LocalVariable>,
        depth: u8,
    ) -> bool {
        fn block_writes_local(
            block: &Block,
            exprs: &naga::Arena<Expression>,
            target: Handle<LocalVariable>,
        ) -> bool {
            for stmt in block.iter() {
                match stmt {
                    Statement::Store { pointer, .. } => {
                        if matches!(exprs[*pointer], Expression::LocalVariable(lv) if lv == target)
                        {
                            return true;
                        }
                    }
                    Statement::If { accept, reject, .. } => {
                        if block_writes_local(accept, exprs, target)
                            || block_writes_local(reject, exprs, target)
                        {
                            return true;
                        }
                    }
                    Statement::Loop {
                        body, continuing, ..
                    } => {
                        if block_writes_local(body, exprs, target)
                            || block_writes_local(continuing, exprs, target)
                        {
                            return true;
                        }
                    }
                    Statement::Switch { cases, .. } => {
                        if cases
                            .iter()
                            .any(|c| block_writes_local(&c.body, exprs, target))
                        {
                            return true;
                        }
                    }
                    _ => {}
                }
            }
            false
        }

        for stmt in self.func.body.iter().rev().take(128) {
            match stmt {
                Statement::Store { pointer, value } => {
                    if matches!(self.func.expressions[*pointer], Expression::LocalVariable(lv) if lv == target)
                    {
                        return self.expr_known_exec_one_local(*value, depth);
                    }
                }
                Statement::If { accept, reject, .. } => {
                    if block_writes_local(accept, &self.func.expressions, target)
                        || block_writes_local(reject, &self.func.expressions, target)
                    {
                        return false;
                    }
                }
                Statement::Loop { .. } | Statement::Switch { .. } => return false,
                _ => {}
            }
        }
        false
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
