//! Subgroup-aware `exec`/`vcc` lane-mask helpers and lockstep `switch` dispatch scheduling
//! for [`crate::wave_emul::WaveEmulMode::Subgroups`].
//!
//! Under `WaveEmulMode::Subgroups`, `v_cmp_*` writes hardware `subgroupBallot(cond).xy` masks
//! into SGPR pairs where lane `i`'s predicate lives in bit `sg_lane` (not bit `0`). These
//! helpers keep per-lane `exec_mask` (`0u`/`1u`) and `vcc` (`bool`) synchronized with full
//! 64-bit subgroup masks across `s_*_saveexec_b64`, `s_{and,or,not,...}_b64`, `s_bcnt1_i32_b64`,
//! `s_ff1_i32_b64`, `v_mbcnt_{lo,hi}`, and `subgroupMin` lockstep state-machine loops.

use naga::{
    BinaryOperator, Block, CollectiveOperation, Expression, Handle, Span, Statement,
    SubgroupOperation, SwitchCase,
};

use crate::rdna2_cfg::{ExecMaskOp, ExecMaskWrite};
use crate::wave_emul::emit_subgroup_collective;

use super::ir_state::IrEmitter;

impl IrEmitter {
    /// Emit `subgroupMin(value)` (`u32`) for subgroup-lockstep state-machine scheduling.
    pub(super) fn emit_wave_min_u32(&mut self, value: Handle<Expression>) -> Handle<Expression> {
        self.emitted_subgroup_ops = true;
        emit_subgroup_collective(
            &mut self.func,
            SubgroupOperation::Min,
            CollectiveOperation::Reduce,
            value,
            self.types.u32_ty,
        )
    }

    /// Extract this invocation's boolean lane bit (`sg_lane`) from a 64-bit `(lo, hi)`
    /// subgroup bitmask when `subgroups_active()`, or bit `0` of `lo` otherwise.
    pub(super) fn extract_lane_bit_from_mask(
        &mut self,
        lo: Handle<Expression>,
        hi: Handle<Expression>,
    ) -> Handle<Expression> {
        if self.subgroups_active() {
            let sg_lane = self.emit_subgroup_invocation_id();
            let word = if !self.is_wave32 {
                let c32 = self.lit_u32(32);
                let in_hi = self.emit_bin(BinaryOperator::GreaterEqual, sg_lane, c32);
                self.emit_select(in_hi, hi, lo)
            } else {
                lo
            };
            let mask31 = self.lit_u32(31);
            let sh = self.emit_bin(BinaryOperator::And, sg_lane, mask31);
            let shifted = self.emit_bin(BinaryOperator::ShiftRight, word, sh);
            let one = self.lit_u32(1);
            let bit = self.emit_bin(BinaryOperator::And, shifted, one);
            let zero = self.lit_u32(0);
            self.emit_bin(BinaryOperator::NotEqual, bit, zero)
        } else {
            let one = self.lit_u32(1);
            let bit = self.emit_bin(BinaryOperator::And, lo, one);
            let zero = self.lit_u32(0);
            self.emit_bin(BinaryOperator::NotEqual, bit, zero)
        }
    }

    /// Read `exec` (`126`) as a 64-bit `(lo, hi)` scalar mask.
    ///
    /// When `exec_local` is active under `WaveEmulMode::Subgroups`, broadcasts every lane's
    /// active bit via `subgroupBallot(exec_mask != 0u)` so `s_bcnt1_i32_b64`, `s_ff1_i32_b64`,
    /// `s_*_saveexec_b64`, `s_andn2_b64`, and `v_mbcnt_{lo,hi}` see the exact active-lane mask.
    pub(super) fn read_exec_pair(&mut self) -> (Handle<Expression>, Handle<Expression>) {
        if self.exec_local.is_none() {
            return (self.lit_u32(0xFFFF_FFFF), self.lit_u32(0xFFFF_FFFF));
        }
        if self.subgroups_active() {
            let exec_u = self.load_exec();
            let zero = self.lit_u32(0);
            let active = self.emit_bin(BinaryOperator::NotEqual, exec_u, zero);
            let ballot = self.emit_wave_ballot(active);
            let lo = self.emit_expr(Expression::AccessIndex {
                base: ballot,
                index: 0,
            });
            let hi = if self.is_wave32 {
                self.lit_u32(0)
            } else {
                self.emit_expr(Expression::AccessIndex {
                    base: ballot,
                    index: 1,
                })
            };
            (lo, hi)
        } else {
            (self.load_exec(), self.lit_u32(0))
        }
    }

    /// Update per-lane `exec_mask` (`0u`/`1u`) from a 64-bit `(lo, hi)` mask.
    pub(super) fn store_exec_from_mask(&mut self, lo: Handle<Expression>, hi: Handle<Expression>) {
        if let Some(local) = self.exec_local {
            if self.subgroups_active() {
                let active = self.extract_lane_bit_from_mask(lo, hi);
                let bit = self.bool_to_u32(active);
                self.store_local(local, bit);
            } else {
                self.store_exec_lane_bit(lo);
            }
        }
    }

    /// Update `vcc` (`106`) from a 64-bit `(lo, hi)` mask, extracting bit `sg_lane` when
    /// `subgroups_active()` (or storing full `u32` halves when `vcc_is_u32`).
    pub(super) fn store_vcc_from_mask(&mut self, lo: Handle<Expression>, hi: Handle<Expression>) {
        if self.vcc_is_u32 {
            if let Some(local) = self.vcc_local {
                self.store_local(local, lo);
            }
            if !self.is_wave32
                && let Some(hi_local) = self.vcc_hi_local
            {
                self.store_local(hi_local, hi);
            }
        } else {
            let cond = self.extract_lane_bit_from_mask(lo, hi);
            self.store_vcc(cond);
        }
    }

    /// Mask a 64-bit `(lo, hi)` subgroup result to the active hardware subgroup lanes
    /// (`subgroupBallot(true).xy`) so bitwise inversions (`~old`, `~raw`) on Wave32 GPUs
    /// never set phantom bits `[63:32]` that would falsely pin `scc = true`.
    pub(super) fn mask_to_active_subgroup_lanes(
        &mut self,
        lo: Handle<Expression>,
        hi: Handle<Expression>,
        wave64: bool,
    ) -> (Handle<Expression>, Handle<Expression>) {
        let t = self.lit_bool(true);
        let active = self.emit_wave_ballot(t);
        let act_lo = self.emit_expr(Expression::AccessIndex {
            base: active,
            index: 0,
        });
        let m_lo = self.emit_bin(BinaryOperator::And, lo, act_lo);
        let m_hi = if wave64 && !self.is_wave32 {
            let act_hi = self.emit_expr(Expression::AccessIndex {
                base: active,
                index: 1,
            });
            self.emit_bin(BinaryOperator::And, hi, act_hi)
        } else {
            self.lit_u32(0)
        };
        (m_lo, m_hi)
    }

    /// Subgroup-aware lowering for `s_*_saveexec_b32/b64` and `s_andn{1,2}_wrexec_b32/b64`.
    pub(super) fn translate_exec_mask_write_subgroups(
        &mut self,
        write: ExecMaskWrite,
        sdst: u8,
        ssrc0: u8,
        literal: Option<u32>,
    ) -> bool {
        let (s_lo, s_hi) = if write.wave64 {
            self.read_ssrc_pair(ssrc0, literal)
        } else {
            (self.read_src_u32(u16::from(ssrc0), literal), self.lit_u32(0))
        };
        let (old_lo, old_hi) = self.read_exec_pair();
        let (bin, not_s, not_e, not_result) = match write.op {
            ExecMaskOp::AndSaveExec => (BinaryOperator::And, false, false, false),
            ExecMaskOp::OrSaveExec => (BinaryOperator::InclusiveOr, false, false, false),
            ExecMaskOp::XorSaveExec => (BinaryOperator::ExclusiveOr, false, false, false),
            ExecMaskOp::AndN2SaveExec | ExecMaskOp::AndN2WrExec => {
                (BinaryOperator::And, false, true, false)
            }
            ExecMaskOp::OrN2SaveExec => (BinaryOperator::InclusiveOr, false, true, false),
            ExecMaskOp::NandSaveExec => (BinaryOperator::And, false, false, true),
            ExecMaskOp::NorSaveExec => (BinaryOperator::InclusiveOr, false, false, true),
            ExecMaskOp::XnorSaveExec => (BinaryOperator::ExclusiveOr, false, false, true),
            ExecMaskOp::AndN1SaveExec | ExecMaskOp::AndN1WrExec => {
                (BinaryOperator::And, true, false, false)
            }
            ExecMaskOp::OrN1SaveExec => (BinaryOperator::InclusiveOr, true, false, false),
        };
        let eval_half = |this: &mut Self, s: Handle<Expression>, old: Handle<Expression>| {
            let lhs = if not_s { this.emit_bit_not(s) } else { s };
            let rhs = if not_e { this.emit_bit_not(old) } else { old };
            let raw = this.emit_bin(bin, lhs, rhs);
            if not_result {
                this.emit_bit_not(raw)
            } else {
                raw
            }
        };
        let raw_lo = eval_half(self, s_lo, old_lo);
        let raw_hi = if write.wave64 && !self.is_wave32 {
            eval_half(self, s_hi, old_hi)
        } else {
            self.lit_u32(0)
        };
        let (new_lo, new_hi) = if not_s || not_e || not_result {
            self.mask_to_active_subgroup_lanes(raw_lo, raw_hi, write.wave64)
        } else {
            (raw_lo, raw_hi)
        };
        let (saved_lo, saved_hi) =
            if matches!(write.op, ExecMaskOp::AndN1WrExec | ExecMaskOp::AndN2WrExec) {
                (new_lo, new_hi)
            } else {
                (old_lo, old_hi)
            };
        if write.wave64 {
            self.store_sdst_pair(sdst, saved_lo, saved_hi);
        } else {
            self.store_sgpr_u32(sdst, saved_lo);
        }
        self.store_exec_from_mask(new_lo, new_hi);
        if write.wave64 {
            self.update_scc_nonzero_pair(new_lo, new_hi);
        } else {
            self.update_scc_nonzero(new_lo);
        }
        true
    }
}

/// Returns `true` if any statement inside `cases` performs a hardware subgroup operation,
/// requiring subgroup-lockstep (`subgroupMin`) dispatch scheduling so divergent lanes
/// reconverge before `subgroupBroadcastFirst` / `subgroupBallot` / `subgroupShuffle`.
pub(super) fn switch_cases_use_subgroups(cases: &[SwitchCase]) -> bool {
    fn block_uses_subgroups(block: &Block) -> bool {
        for stmt in block.iter() {
            match stmt {
                Statement::SubgroupBallot { .. }
                | Statement::SubgroupCollectiveOperation { .. }
                | Statement::SubgroupGather { .. } => return true,
                Statement::Block(inner) => {
                    if block_uses_subgroups(inner) {
                        return true;
                    }
                }
                Statement::If { accept, reject, .. } => {
                    if block_uses_subgroups(accept) || block_uses_subgroups(reject) {
                        return true;
                    }
                }
                Statement::Switch { cases, .. } => {
                    if cases.iter().any(|c| block_uses_subgroups(&c.body)) {
                        return true;
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    if block_uses_subgroups(body) || block_uses_subgroups(continuing) {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }
    cases.iter().any(|c| block_uses_subgroups(&c.body))
}

/// Emit the lockstep `if (min_pc == EXIT) { break; } if (cur == min_pc) { switch (cur) { ... } }`
/// body when `subgroups_active()` and the dispatch loop contains subgroup operations.
pub(super) fn emit_dispatch_switch_body(
    emitter: &mut IrEmitter,
    cur: Handle<Expression>,
    exit: Handle<Expression>,
    cases: Vec<SwitchCase>,
) {
    if emitter.subgroups_active() && switch_cases_use_subgroups(&cases) {
        let min_pc = emitter.emit_wave_min_u32(cur);
        let leave = emitter.emit_bin(BinaryOperator::Equal, min_pc, exit);
        let mut brk = Block::new();
        brk.push(Statement::Break, Span::UNDEFINED);
        emitter.push_stmt(Statement::If {
            condition: leave,
            accept: brk,
            reject: Block::new(),
        });
        let at_min = emitter.emit_bin(BinaryOperator::Equal, cur, min_pc);
        let mut step_body = Block::new();
        step_body.push(
            Statement::Switch {
                selector: cur,
                cases,
            },
            Span::UNDEFINED,
        );
        emitter.push_stmt(Statement::If {
            condition: at_min,
            accept: step_body,
            reject: Block::new(),
        });
    } else {
        let leave = emitter.emit_bin(BinaryOperator::Equal, cur, exit);
        let mut brk = Block::new();
        brk.push(Statement::Break, Span::UNDEFINED);
        emitter.push_stmt(Statement::If {
            condition: leave,
            accept: brk,
            reject: Block::new(),
        });
        emitter.push_stmt(Statement::Switch {
            selector: cur,
            cases,
        });
    }
}
