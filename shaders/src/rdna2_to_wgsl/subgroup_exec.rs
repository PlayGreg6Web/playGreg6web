//! Subgroup-aware `exec`/`vcc` lane-mask helpers and lockstep `switch` dispatch scheduling
//! for [`crate::wave_emul::WaveEmulMode::Subgroups`].
//!
//! Under `WaveEmulMode::Subgroups`, `v_cmp_*` writes hardware `subgroupBallot(cond).xy` masks
//! into SGPR pairs where lane `i`'s predicate lives in bit `sg_lane` (not bit `0`). These
//! helpers keep per-lane `exec_mask` (`0u`/`1u`) and `vcc` (`bool`) synchronized with full
//! 64-bit subgroup masks across `s_*_saveexec_b64`, `s_{and,or,not,...}_b64`, `s_bcnt1_i32_b64`,
//! `s_ff1_i32_b64`, `v_mbcnt_{lo,hi}`, and `subgroupMin` lockstep state-machine loops.

use naga::{
    BinaryOperator, Binding, Block, BuiltIn, CollectiveOperation, Expression, FunctionArgument,
    Handle, Literal, LocalVariable, MathFunction, Span, Statement, SubgroupOperation, SwitchCase,
};

use crate::convert::ShaderStage;
use crate::rdna2_cfg::{ExecMaskOp, ExecMaskWrite};
use crate::wave_emul::{WaveEmulMode, emit_subgroup_collective};

use super::ir_state::IrEmitter;

impl IrEmitter {
    /// Emit `@builtin(subgroup_size) sg_size: u32`, lazily adding the entry-point argument.
    pub(super) fn emit_subgroup_size(&mut self) -> Handle<Expression> {
        self.emitted_subgroup_ops = true;
        let idx = if let Some(idx) = self.subgroup_size_arg {
            idx
        } else {
            let idx = self.func.arguments.len() as u32;
            self.func.arguments.push(FunctionArgument {
                name: Some("sg_size".to_string()),
                ty: self.types.u32_ty,
                binding: Some(Binding::BuiltIn(BuiltIn::SubgroupSize)),
            });
            self.subgroup_size_arg = Some(idx);
            idx
        };
        self.raw_expr(Expression::FunctionArgument(idx))
    }

    /// Mask a `subgroupShuffle` lane index so it is always `< subgroup_size` (avoiding UB on
    /// Wave32 NVIDIA/Apple or Wave16 Intel GPUs while preserving `0..63` on Wave64 GPUs).
    pub(super) fn mask_subgroup_shuffle_lane(
        &mut self,
        lane: Handle<Expression>,
    ) -> Handle<Expression> {
        if matches!(self.func.expressions[lane], Expression::Literal(Literal::U32(0))) {
            return lane;
        }
        let sg_size = self.emit_subgroup_size();
        let one = self.lit_u32(1);
        let sg_mask = self.emit_bin(BinaryOperator::Subtract, sg_size, one);
        let clamped = if self.is_wave32 {
            let mask31 = self.lit_u32(31);
            self.emit_bin(BinaryOperator::And, lane, mask31)
        } else {
            lane
        };
        self.emit_bin(BinaryOperator::And, clamped, sg_mask)
    }

    /// Emit `v_readfirstlane_b32` honoring `exec_mask` under `WaveEmulMode::Subgroups`:
    /// broadcasts the value from the lowest active lane (`exec_mask != 0u`), falling back to
    /// lane 0 when no lane is active.
    pub(super) fn emit_wave_readfirstlane_exec(
        &mut self,
        value: Handle<Expression>,
    ) -> Handle<Expression> {
        let (lo, hi) = self.read_exec_pair();
        let zero = self.lit_u32(0);
        let lo_nz = self.emit_bin(BinaryOperator::NotEqual, lo, zero);
        let lo_tz = self.emit_expr(Expression::Math {
            fun: MathFunction::CountTrailingZeros,
            arg: lo,
            arg1: None,
            arg2: None,
            arg3: None,
        });
        let first_lane = if self.is_wave32 {
            self.emit_select(lo_nz, lo_tz, zero)
        } else {
            let hi_nz = self.emit_bin(BinaryOperator::NotEqual, hi, zero);
            let hi_tz = self.emit_expr(Expression::Math {
                fun: MathFunction::CountTrailingZeros,
                arg: hi,
                arg1: None,
                arg2: None,
                arg3: None,
            });
            let c32 = self.lit_u32(32);
            let hi_lane = self.emit_bin(BinaryOperator::Add, c32, hi_tz);
            let hi_or_zero = self.emit_select(hi_nz, hi_lane, zero);
            self.emit_select(lo_nz, lo_tz, hi_or_zero)
        };
        self.emit_wave_shuffle(value, first_lane)
    }

    /// Update per-lane `exec_mask` from a 32-bit write to `exec_lo` (`126`) under `Subgroups`.
    pub(super) fn store_exec_lo_u32(&mut self, val: Handle<Expression>) {
        let Some(local) = self.exec_local else {
            return;
        };
        if self.is_wave32 {
            let zero = self.lit_u32(0);
            self.store_exec_from_mask(val, zero);
        } else {
            let sg_lane = self.emit_subgroup_invocation_id();
            let c32 = self.lit_u32(32);
            let in_lo = self.emit_bin(BinaryOperator::Less, sg_lane, c32);
            let mask31 = self.lit_u32(31);
            let sh = self.emit_bin(BinaryOperator::And, sg_lane, mask31);
            let shifted = self.emit_bin(BinaryOperator::ShiftRight, val, sh);
            let one = self.lit_u32(1);
            let bit = self.emit_bin(BinaryOperator::And, shifted, one);
            let old = self.load_local(local);
            let updated = self.emit_select(in_lo, bit, old);
            self.store_local(local, updated);
        }
    }

    /// Update per-lane `exec_mask` from a 32-bit write to `exec_hi` (`127`) under `Subgroups`.
    pub(super) fn store_exec_hi_u32(&mut self, val: Handle<Expression>) {
        if self.is_wave32 {
            return;
        }
        let Some(local) = self.exec_local else {
            return;
        };
        let sg_lane = self.emit_subgroup_invocation_id();
        let c32 = self.lit_u32(32);
        let in_hi = self.emit_bin(BinaryOperator::GreaterEqual, sg_lane, c32);
        let mask31 = self.lit_u32(31);
        let sh = self.emit_bin(BinaryOperator::And, sg_lane, mask31);
        let shifted = self.emit_bin(BinaryOperator::ShiftRight, val, sh);
        let one = self.lit_u32(1);
        let bit = self.emit_bin(BinaryOperator::And, shifted, one);
        let old = self.load_local(local);
        let updated = self.emit_select(in_hi, bit, old);
        self.store_local(local, updated);
    }

    /// Mask a per-lane compare/carry condition with `exec_mask != 0u` under `Subgroups` so
    /// inactive lanes never set bits in `vcc` or SGPR ballot masks.
    pub(super) fn mask_cond_with_exec(&mut self, cond: Handle<Expression>) -> Handle<Expression> {
        if self.exec_local.is_none() || (!self.subgroups_active() && self.exec_known_one) {
            return cond;
        }
        if matches!(self.func.expressions[cond], Expression::Literal(Literal::Bool(false))) {
            return cond;
        }
        let exec_u = self.load_exec();
        let zero = self.lit_u32(0);
        let active = self.emit_bin(BinaryOperator::NotEqual, exec_u, zero);
        self.emit_bin(BinaryOperator::LogicalAnd, cond, active)
    }

    /// Wave-uniform `exec != 0` check under `WaveEmulMode::Subgroups`.
    ///
    /// Uses [`Self::read_exec_pair`] (`subgroupBallot(exec_mask != 0u)`) so `s_cbranch_execz` /
    /// `s_cbranch_execnz` branches uniformly across the whole wave instead of diverging per lane
    /// and desynchronizing scalar registers (`SOP*` / `SMEM`).
    pub(super) fn load_exec_nonzero_subgroups(&mut self) -> Handle<Expression> {
        if self.exec_local.is_none() {
            return self.lit_bool(true);
        }
        let (lo, hi) = self.read_exec_pair();
        let combined = if self.is_wave32 {
            lo
        } else {
            self.emit_bin(BinaryOperator::InclusiveOr, lo, hi)
        };
        let zero = self.lit_u32(0);
        self.emit_bin(BinaryOperator::NotEqual, combined, zero)
    }

    /// Wave-uniform `vcc != 0` check under `Subgroups` when `vcc` is stored as a per-lane `bool`.
    pub(super) fn load_vcc_nonzero_subgroups_bool(&mut self) -> Handle<Expression> {
        if self.vcc_local.is_none() {
            return self.lit_bool(false);
        }
        let v = self.load_vcc();
        let ballot = self.emit_wave_ballot(v);
        let lo = self.emit_expr(Expression::AccessIndex {
            base: ballot,
            index: 0,
        });
        let combined = if self.is_wave32 {
            lo
        } else {
            let hi = self.emit_expr(Expression::AccessIndex {
                base: ballot,
                index: 1,
            });
            self.emit_bin(BinaryOperator::InclusiveOr, lo, hi)
        };
        let zero = self.lit_u32(0);
        self.emit_bin(BinaryOperator::NotEqual, combined, zero)
    }

    /// Extract this lane's `vcc` bit when `vcc_is_u32`: handles `Subgroups`, Compute
    /// `WorkgroupLds` constant wave bitmasks (`vcc_lo`/`vcc_hi` loaded with e.g. `0x55555555`),
    /// and standard per-lane bit-0 fallback.
    pub(super) fn load_vcc_u32(&mut self, vcc_local: Handle<LocalVariable>) -> Handle<Expression> {
        if self.subgroups_active() {
            return self.load_vcc_u32_subgroups(vcc_local);
        }
        if self.is_wave_bitmask_ssrc(106, !self.is_wave32) {
            let lo = self.load_local(vcc_local);
            let hi = if !self.is_wave32
                && let Some(hi_local) = self.vcc_hi_local
            {
                self.load_local(hi_local)
            } else {
                self.lit_u32(0)
            };
            let bit = self.extract_compute_lane_bit_from_mask(lo, hi);
            let zero = self.lit_u32(0);
            return self.emit_bin(BinaryOperator::NotEqual, bit, zero);
        }
        let raw = self.load_local(vcc_local);
        let one = self.lit_u32(1);
        let bit = self.emit_bin(BinaryOperator::And, raw, one);
        let zero = self.lit_u32(0);
        self.emit_bin(BinaryOperator::NotEqual, bit, zero)
    }

    /// Extract this lane's `vcc` bit when `vcc_is_u32` and `subgroups_active()`.
    pub(super) fn load_vcc_u32_subgroups(
        &mut self,
        vcc_local: Handle<LocalVariable>,
    ) -> Handle<Expression> {
        let lo = self.load_local(vcc_local);
        let hi = if !self.is_wave32
            && let Some(hi_local) = self.vcc_hi_local
        {
            self.load_local(hi_local)
        } else {
            self.lit_u32(0)
        };
        self.extract_lane_bit_from_mask(lo, hi)
    }

    /// Store a per-lane boolean into `u32`-backed `vcc` via `subgroupBallot(val)` under `Subgroups`.
    pub(super) fn store_vcc_u32_subgroups(&mut self, val: Handle<Expression>) {
        let ballot = self.emit_wave_ballot(val);
        let lo = self.emit_expr(Expression::AccessIndex {
            base: ballot,
            index: 0,
        });
        if let Some(local) = self.vcc_local {
            self.store_local(local, lo);
        }
        if !self.is_wave32
            && let Some(hi_local) = self.vcc_hi_local
        {
            let hi = self.emit_expr(Expression::AccessIndex {
                base: ballot,
                index: 1,
            });
            self.store_local(hi_local, hi);
        }
    }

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
        } else if let Some(pair) = self.read_wave_lds_exec_ballot() {
            pair
        } else {
            (self.load_exec(), self.lit_u32(0))
        }
    }

    /// `true` when Compute `WorkgroupLds` wave emulation is active without hardware subgroups,
    /// so constant 64-bit/32-bit wave lane bitmasks (`s_mov_b64 exec, 1`, `s_mov_b32 s12, 17;
    /// s_mov_b32 s13, 17; s_mov_b64 exec, s12`) must be sliced per-lane via `local_invocation_index`.
    #[inline]
    pub(super) fn wave_lane_exec_active(&self) -> bool {
        !self.subgroups_active()
            && self.stage == ShaderStage::Compute
            && self.wave_emul_mode == WaveEmulMode::WorkgroupLds
    }

    /// `true` when `ssrc` carries a compile-time scalar wave lane bitmask (e.g. inline constant
    /// `1` or SGPR pair loaded with constants `s12=17, s13=17`) rather than a per-lane `0u/1u`
    /// boolean saved from `exec`/`vcc`/`v_cmp_*`.
    #[inline]
    pub(super) fn is_wave_bitmask_ssrc(&self, ssrc: u8, wave64: bool) -> bool {
        if !self.wave_lane_exec_active() {
            return false;
        }
        match ssrc {
            128..=208 | 255 => true,
            0..=107 => {
                let mask = self.sgpr_const_mask | self.tsharp_dims.wave_ballot_sgprs;
                let lo_ok = (mask & (1u128 << ssrc)) != 0;
                if wave64 && ssrc < 107 {
                    lo_ok && (mask & (1u128 << (ssrc + 1))) != 0
                } else {
                    lo_ok
                }
            }
            _ => false,
        }
    }

    #[inline]
    pub(super) fn cur_inst_reads_wave_exec_ballot(&self) -> bool {
        self.wave_lane_exec_active()
            && !self.in_nonuniform_cf()
            && self
                .tsharp_dims
                .wave_ballot_exec
                .contains(&self.tsharp_dims.cur_inst_idx)
    }

    #[inline]
    pub(super) fn ssrc_is_wave_ballot_or_exec(&self, ssrc: u8, wave64: bool) -> bool {
        if !self.wave_lane_exec_active() || self.in_nonuniform_cf() {
            return false;
        }
        if ssrc == 126 || ssrc == 127 {
            return self
                .tsharp_dims
                .wave_ballot_exec
                .contains(&self.tsharp_dims.cur_inst_idx);
        }
        // Only propagate runtime wave-ballot SGPRs (`wave_ballot_sgprs`), NEVER inline constants
        // (`128..=208 | 255`): `control_flow.rs` folds `s_mov_b32/b64 sdst, exec_lo` (when
        // `exec_known_one == true`) to `eff_ssrc0 = 129` (literal `1u`), which is a per-lane
        // boolean and must NOT be tagged as a 64-bit wave bitmask (otherwise restoring `exec`
        // slices `(1u, 0u)` by lane and kills lanes 1..63!). Real constant masks are already
        // tracked separately in `sgpr_const_mask` by `exec_dataflow.rs`.
        if ssrc <= 107 {
            let m = self.tsharp_dims.wave_ballot_sgprs;
            let lo = (m & (1u128 << ssrc)) != 0;
            if wave64 && ssrc < 107 {
                lo && (m & (1u128 << (ssrc + 1))) != 0
            } else {
                lo
            }
        } else {
            false
        }
    }

    #[inline]
    pub(super) fn ssrc_is_wave_lane_idx(&self, ssrc: u8) -> bool {
        self.wave_lane_exec_active()
            && ssrc <= 107
            && (self.tsharp_dims.wave_lane_idx_sgprs & (1u128 << ssrc)) != 0
    }

    #[inline]
    pub(super) fn mark_wave_ballot_sgpr(&mut self, sdst: u8, wave64: bool) {
        if wave64 {
            if sdst <= 106 {
                self.tsharp_dims.wave_ballot_sgprs |= (1u128 << sdst) | (1u128 << (sdst + 1));
            }
        } else if sdst <= 107 {
            self.tsharp_dims.wave_ballot_sgprs |= 1u128 << sdst;
        }
    }

    #[inline]
    pub(super) fn mark_wave_lane_idx_sgpr(&mut self, sdst: u8) {
        if sdst <= 107 {
            self.tsharp_dims.wave_lane_idx_sgprs |= 1u128 << sdst;
        }
    }

    /// `s_and_b32` / `s_or_b32` / `s_xor_b32` in `WorkgroupLds` mode with exact wave-bitmask
    /// slicing when combining a wave bitmask (e.g. `1u << s_first`) with per-lane `exec_lo`.
    pub(super) fn translate_sop2_bitwise32_wave(
        &mut self,
        op: u8,
        sdst: u8,
        ssrc0: u8,
        ssrc1: u8,
        literal: Option<u32>,
    ) {
        let in_ballot_exec = self.cur_inst_reads_wave_exec_ballot();
        let l_mask = self.is_wave_bitmask_ssrc(ssrc0, false)
            || (in_ballot_exec && (ssrc0 == 126 || ssrc0 == 127));
        let r_mask = self.is_wave_bitmask_ssrc(ssrc1, false)
            || (in_ballot_exec && (ssrc1 == 126 || ssrc1 == 127));
        let mut l = self.read_src_u32(u16::from(ssrc0), literal);
        let mut r = self.read_src_u32(u16::from(ssrc1), literal);
        if self.wave_lane_exec_active()
            && !in_ballot_exec
            && (sdst == 126 || ssrc0 == 126 || ssrc1 == 126)
        {
            let zero = self.lit_u32(0);
            if l_mask && !r_mask {
                l = self.extract_compute_lane_bit_from_mask(l, zero);
            } else if r_mask && !l_mask {
                r = self.extract_compute_lane_bit_from_mask(r, zero);
            }
        }
        let bin = match op {
            0x0E => BinaryOperator::And,
            0x10 => BinaryOperator::InclusiveOr,
            _ => BinaryOperator::ExclusiveOr,
        };
        let res = self.emit_bin(bin, l, r);
        if sdst == 126 && l_mask && r_mask && self.wave_lane_exec_active() {
            let zero = self.lit_u32(0);
            self.store_exec_from_wave_bitmask(res, zero);
        } else {
            self.store_sgpr_u32(sdst, res);
            if sdst <= 105 && l_mask && r_mask && self.wave_lane_exec_active() {
                self.mark_wave_ballot_sgpr(sdst, false);
            }
        }
        self.update_scc_nonzero(res);
    }

    /// Extract this compute invocation's bit (`0u`/`1u`) from a 64-bit `(lo, hi)` wave lane
    /// bitmask using `lane = local_invocation_index & (wave_size - 1)`.
    pub(super) fn extract_compute_lane_bit_from_mask(
        &mut self,
        lo: Handle<Expression>,
        hi: Handle<Expression>,
    ) -> Handle<Expression> {
        let local_idx = self.emit_compute_local_index();
        let wave_mask = self.lit_u32(if self.is_wave32 { 31 } else { 63 });
        let lane = self.emit_bin(BinaryOperator::And, local_idx, wave_mask);
        let word = if !self.is_wave32 {
            let c32 = self.lit_u32(32);
            let is_hi = self.emit_bin(BinaryOperator::GreaterEqual, lane, c32);
            self.emit_select(is_hi, hi, lo)
        } else {
            lo
        };
        let mask31 = self.lit_u32(31);
        let sh = self.emit_bin(BinaryOperator::And, lane, mask31);
        let shifted = self.emit_bin(BinaryOperator::ShiftRight, word, sh);
        let one = self.lit_u32(1);
        self.emit_bin(BinaryOperator::And, shifted, one)
    }

    /// Store per-lane `exec_mask` (`0u`/`1u`) by slicing a 64-bit `(lo, hi)` wave lane bitmask
    /// at this compute thread's wave lane (`local_invocation_index & (wave_size - 1)`).
    pub(super) fn store_exec_from_wave_bitmask(
        &mut self,
        lo: Handle<Expression>,
        hi: Handle<Expression>,
    ) {
        if let Some(local) = self.exec_local {
            let bit = self.extract_compute_lane_bit_from_mask(lo, hi);
            self.store_local(local, bit);
        }
    }

    /// Store per-lane `vcc` (`bool`) by slicing a 64-bit `(lo, hi)` wave lane bitmask at this
    /// compute thread's wave lane (`local_invocation_index & (wave_size - 1)`).
    pub(super) fn store_compute_vcc_from_wave_bitmask(
        &mut self,
        lo: Handle<Expression>,
        hi: Handle<Expression>,
    ) {
        if self.vcc_is_u32 {
            self.store_vcc_from_mask(lo, hi);
            return;
        }
        let bit = self.extract_compute_lane_bit_from_mask(lo, hi);
        let zero = self.lit_u32(0);
        let cond = self.emit_bin(BinaryOperator::NotEqual, bit, zero);
        self.store_vcc(cond);
    }

    /// Update the low (`is_hi == false`, lanes `0..31`) or high (`is_hi == true`, lanes `32..63`)
    /// 32-lane half of per-lane `vcc` (`bool`) from a 32-bit compute wave bitmask.
    pub(super) fn store_compute_vcc_half_from_wave_bitmask(
        &mut self,
        val: Handle<Expression>,
        is_hi: bool,
    ) {
        if self.is_wave32 {
            if !is_hi {
                let zero = self.lit_u32(0);
                self.store_compute_vcc_from_wave_bitmask(val, zero);
            }
            return;
        }
        let local_idx = self.emit_compute_local_index();
        let mask63 = self.lit_u32(63);
        let lane = self.emit_bin(BinaryOperator::And, local_idx, mask63);
        let c32 = self.lit_u32(32);
        let in_half = self.emit_bin(
            if is_hi { BinaryOperator::GreaterEqual } else { BinaryOperator::Less },
            lane,
            c32,
        );
        let mask31 = self.lit_u32(31);
        let sh = self.emit_bin(BinaryOperator::And, lane, mask31);
        let shifted = self.emit_bin(BinaryOperator::ShiftRight, val, sh);
        let one = self.lit_u32(1);
        let bit = self.emit_bin(BinaryOperator::And, shifted, one);
        let zero = self.lit_u32(0);
        let bit_cond = self.emit_bin(BinaryOperator::NotEqual, bit, zero);
        let old = self.load_vcc();
        let updated = self.emit_select(in_half, bit_cond, old);
        self.store_vcc(updated);
    }

    /// Update the low or high 32-lane half of per-lane `exec_mask` from a 32-bit compute wave
    /// bitmask (`s_mov_b32 exec_lo/exec_hi, ssrc`).
    pub(super) fn store_compute_exec_half_from_wave_bitmask(
        &mut self,
        ssrc0: u8,
        val: Handle<Expression>,
        is_hi: bool,
    ) {
        let Some(local) = self.exec_local else {
            return;
        };
        if self.is_wave32 {
            if is_hi {
                return;
            }
            if ssrc0 == 193 {
                let one = self.lit_u32(1);
                self.store_local(local, one);
            } else {
                let zero = self.lit_u32(0);
                self.store_exec_from_wave_bitmask(val, zero);
            }
            return;
        }
        let local_idx = self.emit_compute_local_index();
        let mask63 = self.lit_u32(63);
        let lane = self.emit_bin(BinaryOperator::And, local_idx, mask63);
        let c32 = self.lit_u32(32);
        let in_half = self.emit_bin(
            if is_hi { BinaryOperator::GreaterEqual } else { BinaryOperator::Less },
            lane,
            c32,
        );
        let mask31 = self.lit_u32(31);
        let sh = self.emit_bin(BinaryOperator::And, lane, mask31);
        let shifted = self.emit_bin(BinaryOperator::ShiftRight, val, sh);
        let one = self.lit_u32(1);
        let bit = self.emit_bin(BinaryOperator::And, shifted, one);
        let old = self.load_local(local);
        let updated = self.emit_select(in_half, bit, old);
        self.store_local(local, updated);
    }

    /// Fallback for `store_vcc_lo_u32` / `store_vcc_hi_u32` when `!self.vcc_is_u32`: slices
    /// compile-time multi-lane wave bitmasks (e.g. `0x55555555` / `0xaaaaaaaa`) per lane in
    /// Compute `WorkgroupLds` mode instead of testing bit 0 (`val & 1u`).
    pub(super) fn store_vcc_half_non_u32(&mut self, val: Handle<Expression>, is_hi: bool) {
        if self.wave_lane_exec_active()
            && let Expression::Literal(Literal::U32(v)) = self.func.expressions[val]
            && (v > 1 || is_hi)
        {
            self.store_compute_vcc_half_from_wave_bitmask(val, is_hi);
            return;
        }
        if !is_hi {
            let zero = self.lit_u32(0);
            let cond = self.extract_lane_bit_from_mask(val, zero);
            self.store_vcc(cond);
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
