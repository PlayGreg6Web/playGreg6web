//! AMD RDNA2 (GFX10.3) `VOP_DPP` (`src0 == 0xFA`) and `VOP_DPP8` / `VOP_DPP8FI`
//! (`src0 == 0xE9 | 0xEA`) cross-lane data-parallel primitive decoding and WGSL/Naga IR
//! lowering for `VOP1`, `VOP2`, and `VOPC`.
//!
//! Under `WaveEmulMode::Subgroups` (compute and fragment stages), lane remapping lowers to
//! hardware `subgroupShuffle` (via [`IrEmitter::emit_wave_shuffle`]) with bounds clamping via
//! [`IrEmitter::mask_subgroup_shuffle_lane`], honoring `bound_ctrl`, `row_mask`, `bank_mask`,
//! and float `abs`/`neg` input modifiers. Outside subgroup mode, in-bounds shuffles read the
//! lane's own `vsrc0` so single-lane reductions remain deterministic and Naga-valid.

use naga::{BinaryOperator, Expression, Handle};

use crate::rdna2::vop2_is_madk;

use super::ir_state::IrEmitter;
use super::isa_helpers::vopc_sdwab_sdst;

/// Reserved operand sentinel routed through [`IrEmitter::active_dpp_src0_u32`] during DPP lowering.
pub(super) const DPP_SRC0_SENTINEL: u16 = 0xFF02;

/// True when a 9-bit `src0` operand selects an RDNA2 DPP extension dword (`DPP16`, `DPP8`, `DPP8FI`).
#[inline]
pub(super) const fn is_dpp_src0(src0: u16) -> bool {
    matches!(src0, 0xFA | 0xE9 | 0xEA)
}

/// Decode the true 9-bit `src0` VGPR operand (`256 + w1[7:0]`) from a DPP extension word `w1`.
#[inline]
pub(super) const fn dpp_src0_operand(w1: u32) -> u16 {
    256 + (w1 & 0xFF) as u16
}

/// Decoded RDNA2 DPP16 (`src0 == 0xFA`) extension dword.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Dpp16Info {
    pub(super) vsrc0: u8,
    pub(super) dpp_ctrl: u16,
    pub(super) fetch_inactive: bool,
    pub(super) bound_ctrl: bool,
    pub(super) src0_neg: bool,
    pub(super) src0_abs: bool,
    pub(super) src1_neg: bool,
    pub(super) src1_abs: bool,
    pub(super) bank_mask: u8,
    pub(super) row_mask: u8,
}

/// Decode all GFX10.3 `VOP_DPP` (`src0 == 0xFA`) fields from extension dword `w1`.
#[inline]
pub(super) const fn decode_dpp16(w1: u32) -> Dpp16Info {
    Dpp16Info {
        vsrc0: (w1 & 0xFF) as u8,
        dpp_ctrl: ((w1 >> 8) & 0x1FF) as u16,
        fetch_inactive: ((w1 >> 18) & 1) != 0,
        bound_ctrl: ((w1 >> 19) & 1) != 0,
        src0_neg: ((w1 >> 20) & 1) != 0,
        src0_abs: ((w1 >> 21) & 1) != 0,
        src1_neg: ((w1 >> 22) & 1) != 0,
        src1_abs: ((w1 >> 23) & 1) != 0,
        bank_mask: ((w1 >> 24) & 0xF) as u8,
        row_mask: ((w1 >> 28) & 0xF) as u8,
    }
}

/// Decoded RDNA2 DPP8 / DPP8FI (`src0 == 0xE9 | 0xEA`) extension dword.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Dpp8Info {
    pub(super) vsrc0: u8,
    /// Per-lane selectors within each 8-lane group (`sel[lane & 7]` in `0..=7`).
    pub(super) sel: [u8; 8],
    pub(super) fetch_inactive: bool,
}

/// Decode GFX10.3 `VOP_DPP8` / `VOP_DPP8FI` fields from extension dword `w1`.
#[inline]
pub(super) const fn decode_dpp8(src0: u16, w1: u32) -> Dpp8Info {
    Dpp8Info {
        vsrc0: (w1 & 0xFF) as u8,
        sel: [
            ((w1 >> 8) & 7) as u8,
            ((w1 >> 11) & 7) as u8,
            ((w1 >> 14) & 7) as u8,
            ((w1 >> 17) & 7) as u8,
            ((w1 >> 20) & 7) as u8,
            ((w1 >> 23) & 7) as u8,
            ((w1 >> 26) & 7) as u8,
            ((w1 >> 29) & 7) as u8,
        ],
        fetch_inactive: src0 == 0xEA,
    }
}

/// Result of lowering a DPP source lane lookup: the fetched `u32` value plus an optional
/// boolean indicating whether this lane's source was valid (only `Some` when out-of-bounds
/// lanes exist and `bound_ctrl == false`, meaning OOB lanes must preserve `vdst`).
struct DppSrcValue {
    val_u32: Handle<Expression>,
    in_bounds: Option<Handle<Expression>>,
}

impl IrEmitter {
    /// Emit a DPP16 (`0xFA`) cross-lane `u32` fetch for `dpp.vsrc0`.
    fn emit_dpp16_src_u32(&mut self, dpp: Dpp16Info) -> DppSrcValue {
        let raw_u = self.read_src_u32(256 + u16::from(dpp.vsrc0), None);
        if !self.subgroups_active() {
            return DppSrcValue {
                val_u32: raw_u,
                in_bounds: None,
            };
        }

        let lane = self.emit_subgroup_invocation_id();
        let ctrl = dpp.dpp_ctrl;

        // Compute `(src_lane, optional_in_bounds_cond)`.
        let (src_lane, in_bounds): (Handle<Expression>, Option<Handle<Expression>>) = match ctrl {
            // QUAD_PERM: 4x2-bit selectors within each 4-lane quad.
            0x000..=0x0FF => {
                let p0 = (ctrl & 3) as u32;
                let p1 = ((ctrl >> 2) & 3) as u32;
                let p2 = ((ctrl >> 4) & 3) as u32;
                let p3 = ((ctrl >> 6) & 3) as u32;
                // Fast paths for XOR swaps (e.g. 0xB1 = ^1, 0x4E = ^2, 0x1B = ^3) & broadcasts.
                if p0 == 1 && p1 == 0 && p2 == 3 && p3 == 2 {
                    let c1 = self.lit_u32(1);
                    (self.emit_bin(BinaryOperator::ExclusiveOr, lane, c1), None)
                } else if p0 == 2 && p1 == 3 && p2 == 0 && p3 == 1 {
                    let c2 = self.lit_u32(2);
                    (self.emit_bin(BinaryOperator::ExclusiveOr, lane, c2), None)
                } else if p0 == 3 && p1 == 2 && p2 == 1 && p3 == 0 {
                    let c3 = self.lit_u32(3);
                    (self.emit_bin(BinaryOperator::ExclusiveOr, lane, c3), None)
                } else if p0 == p1 && p1 == p2 && p2 == p3 {
                    let base_mask = self.lit_u32(!3u32);
                    let qbase = self.emit_bin(BinaryOperator::And, lane, base_mask);
                    if p0 == 0 {
                        (qbase, None)
                    } else {
                        let c = self.lit_u32(p0);
                        (self.emit_bin(BinaryOperator::InclusiveOr, qbase, c), None)
                    }
                } else {
                    let mask3 = self.lit_u32(3);
                    let q = self.emit_bin(BinaryOperator::And, lane, mask3);
                    let base_mask = self.lit_u32(!3u32);
                    let qbase = self.emit_bin(BinaryOperator::And, lane, base_mask);
                    let c0 = self.lit_u32(0);
                    let c1 = self.lit_u32(1);
                    let c2 = self.lit_u32(2);
                    let l0 = self.lit_u32(p0);
                    let l1 = self.lit_u32(p1);
                    let l2 = self.lit_u32(p2);
                    let l3 = self.lit_u32(p3);
                    let is0 = self.emit_bin(BinaryOperator::Equal, q, c0);
                    let is1 = self.emit_bin(BinaryOperator::Equal, q, c1);
                    let is2 = self.emit_bin(BinaryOperator::Equal, q, c2);
                    let s23 = self.emit_select(is2, l2, l3);
                    let s123 = self.emit_select(is1, l1, s23);
                    let sel = self.emit_select(is0, l0, s123);
                    (self.emit_bin(BinaryOperator::InclusiveOr, qbase, sel), None)
                }
            }
            // ROW_SHL(1..=15): lane reads `row_lane + shift` within its 16-lane row.
            0x101..=0x10F => {
                let shift = u32::from(ctrl - 0x100);
                let m15 = self.lit_u32(15);
                let row_lane = self.emit_bin(BinaryOperator::And, lane, m15);
                let limit = self.lit_u32(16 - shift);
                let ok = self.emit_bin(BinaryOperator::Less, row_lane, limit);
                let sh_lit = self.lit_u32(shift);
                let target = self.emit_bin(BinaryOperator::Add, lane, sh_lit);
                let safe_target = self.emit_select(ok, target, lane);
                (safe_target, Some(ok))
            }
            // ROW_SHR(1..=15): lane reads `row_lane - shift` within its 16-lane row.
            0x111..=0x11F => {
                let shift = u32::from(ctrl - 0x110);
                let m15 = self.lit_u32(15);
                let row_lane = self.emit_bin(BinaryOperator::And, lane, m15);
                let sh_lit = self.lit_u32(shift);
                let ok = self.emit_bin(BinaryOperator::GreaterEqual, row_lane, sh_lit);
                let target = self.emit_bin(BinaryOperator::Subtract, lane, sh_lit);
                let safe_target = self.emit_select(ok, target, lane);
                (safe_target, Some(ok))
            }
            // ROW_ROR(1..=15): lane reads `(row_lane - shift) & 15` within its 16-lane row.
            0x121..=0x12F => {
                let shift = u32::from(ctrl - 0x120);
                let base_mask = self.lit_u32(!15u32);
                let rbase = self.emit_bin(BinaryOperator::And, lane, base_mask);
                let add = self.lit_u32(16 - shift);
                let m15 = self.lit_u32(15);
                let sum = self.emit_bin(BinaryOperator::Add, lane, add);
                let rot = self.emit_bin(BinaryOperator::And, sum, m15);
                (self.emit_bin(BinaryOperator::InclusiveOr, rbase, rot), None)
            }
            // WAVE_SHL1: lane reads `lane + 1` (OOB on last lane).
            0x130 => {
                let sg_size = self.emit_subgroup_size();
                let c1 = self.lit_u32(1);
                let last = self.emit_bin(BinaryOperator::Subtract, sg_size, c1);
                let ok = self.emit_bin(BinaryOperator::Less, lane, last);
                let target = self.emit_bin(BinaryOperator::Add, lane, c1);
                let safe_target = self.emit_select(ok, target, lane);
                (safe_target, Some(ok))
            }
            // WAVE_ROL1: lane reads `(lane + 1) & (sg_size - 1)`.
            0x134 => {
                let sg_size = self.emit_subgroup_size();
                let c1 = self.lit_u32(1);
                let mask = self.emit_bin(BinaryOperator::Subtract, sg_size, c1);
                let next = self.emit_bin(BinaryOperator::Add, lane, c1);
                (self.emit_bin(BinaryOperator::And, next, mask), None)
            }
            // WAVE_SHR1: lane reads `lane - 1` (OOB on lane 0).
            0x138 => {
                let c0 = self.lit_u32(0);
                let c1 = self.lit_u32(1);
                let ok = self.emit_bin(BinaryOperator::Greater, lane, c0);
                let target = self.emit_bin(BinaryOperator::Subtract, lane, c1);
                let safe_target = self.emit_select(ok, target, lane);
                (safe_target, Some(ok))
            }
            // WAVE_ROR1: lane reads `(lane - 1) & (sg_size - 1)`.
            0x13C => {
                let sg_size = self.emit_subgroup_size();
                let c1 = self.lit_u32(1);
                let mask = self.emit_bin(BinaryOperator::Subtract, sg_size, c1);
                let prev = self.emit_bin(BinaryOperator::Add, lane, mask);
                (self.emit_bin(BinaryOperator::And, prev, mask), None)
            }
            // ROW_MIRROR: reverse lanes within each 16-lane row (`lane ^ 15`).
            0x140 => {
                let c15 = self.lit_u32(15);
                (self.emit_bin(BinaryOperator::ExclusiveOr, lane, c15), None)
            }
            // ROW_HALF_MIRROR: reverse lanes within each 8-lane half-row (`lane ^ 7`).
            0x141 => {
                let c7 = self.lit_u32(7);
                (self.emit_bin(BinaryOperator::ExclusiveOr, lane, c7), None)
            }
            // ROW_BCAST15: row 1 reads lane 15, row 3 reads lane 47; rows 0 & 2 are OOB.
            0x142 => {
                let c16 = self.lit_u32(16);
                let bit4 = self.emit_bin(BinaryOperator::And, lane, c16);
                let c0 = self.lit_u32(0);
                let ok = self.emit_bin(BinaryOperator::NotEqual, bit4, c0);
                let base_mask = self.lit_u32(!15u32);
                let rbase = self.emit_bin(BinaryOperator::And, lane, base_mask);
                let c1 = self.lit_u32(1);
                let target = self.emit_bin(BinaryOperator::Subtract, rbase, c1);
                let safe_target = self.emit_select(ok, target, lane);
                (safe_target, Some(ok))
            }
            // ROW_BCAST31: rows 2 & 3 (`lane >= 32`) read lane 31; rows 0 & 1 are OOB.
            0x143 => {
                let c32 = self.lit_u32(32);
                let ok = self.emit_bin(BinaryOperator::GreaterEqual, lane, c32);
                let c31 = self.lit_u32(31);
                let safe_target = self.emit_select(ok, c31, lane);
                (safe_target, Some(ok))
            }
            // ROW_SHARE(0..=15): broadcast lane `k` within each 16-lane row.
            0x150..=0x15F => {
                let k = u32::from(ctrl - 0x150);
                let base_mask = self.lit_u32(!15u32);
                let rbase = self.emit_bin(BinaryOperator::And, lane, base_mask);
                if k == 0 {
                    (rbase, None)
                } else {
                    let ck = self.lit_u32(k);
                    (self.emit_bin(BinaryOperator::InclusiveOr, rbase, ck), None)
                }
            }
            // ROW_XMASK(0..=15): XOR lane index with `k` within each 16-lane row.
            0x160..=0x16F => {
                let k = u32::from(ctrl - 0x160);
                if k == 0 {
                    (lane, None)
                } else {
                    let ck = self.lit_u32(k);
                    (self.emit_bin(BinaryOperator::ExclusiveOr, lane, ck), None)
                }
            }
            // Unknown/reserved DPP control: pass self-lane through safely.
            _ => (lane, None),
        };

        let safe_lane = self.mask_subgroup_shuffle_lane(src_lane);
        let shuffled = self.emit_wave_shuffle(raw_u, safe_lane);

        if let Some(ok) = in_bounds {
            if dpp.bound_ctrl {
                // bound_ctrl=1: out-of-bounds lanes receive 0u as source operand (and still write dst).
                let zero = self.lit_u32(0);
                let val_u32 = self.emit_select(ok, shuffled, zero);
                DppSrcValue {
                    val_u32,
                    in_bounds: None,
                }
            } else {
                // bound_ctrl=0: out-of-bounds lanes do not modify destination.
                DppSrcValue {
                    val_u32: shuffled,
                    in_bounds: Some(ok),
                }
            }
        } else {
            DppSrcValue {
                val_u32: shuffled,
                in_bounds: None,
            }
        }
    }

    /// Emit a DPP8 / DPP8FI (`0xE9 | 0xEA`) cross-lane `u32` fetch for `dpp.vsrc0`.
    fn emit_dpp8_src_u32(&mut self, dpp: Dpp8Info) -> DppSrcValue {
        let raw_u = self.read_src_u32(256 + u16::from(dpp.vsrc0), None);
        if !self.subgroups_active() {
            return DppSrcValue {
                val_u32: raw_u,
                in_bounds: None,
            };
        }
        let lane = self.emit_subgroup_invocation_id();
        let mask7 = self.lit_u32(7);
        let g = self.emit_bin(BinaryOperator::And, lane, mask7);
        let base_mask = self.lit_u32(!7u32);
        let gbase = self.emit_bin(BinaryOperator::And, lane, base_mask);
        let mut sel = self.lit_u32(u32::from(dpp.sel[7]));
        for i in (0..7).rev() {
            let idx = self.lit_u32(i as u32);
            let is_i = self.emit_bin(BinaryOperator::Equal, g, idx);
            let target = self.lit_u32(u32::from(dpp.sel[i]));
            sel = self.emit_select(is_i, target, sel);
        }
        let src_lane = self.emit_bin(BinaryOperator::InclusiveOr, gbase, sel);
        let safe_lane = self.mask_subgroup_shuffle_lane(src_lane);
        let shuffled = self.emit_wave_shuffle(raw_u, safe_lane);
        DppSrcValue {
            val_u32: shuffled,
            in_bounds: None,
        }
    }

    /// Compute the destination write-enable condition for DPP16 `row_mask`, `bank_mask`,
    /// and optional `in_bounds`. Returns `None` when all lanes unconditionally write.
    fn emit_dpp_write_cond(
        &mut self,
        row_mask: u8,
        bank_mask: u8,
        in_bounds: Option<Handle<Expression>>,
    ) -> Option<Handle<Expression>> {
        let mut cond = in_bounds;
        if self.subgroups_active() && (row_mask != 0xF || bank_mask != 0xF) {
            let lane = self.emit_subgroup_invocation_id();
            let one = self.lit_u32(1);
            let zero = self.lit_u32(0);
            if bank_mask != 0xF {
                let sh2 = self.lit_u32(2);
                let m3 = self.lit_u32(3);
                let bank_shifted = self.emit_bin(BinaryOperator::ShiftRight, lane, sh2);
                let bank_idx = self.emit_bin(BinaryOperator::And, bank_shifted, m3);
                let bank_bit = self.emit_bin(BinaryOperator::ShiftLeft, one, bank_idx);
                let bm = self.lit_u32(u32::from(bank_mask));
                let bm_hit = self.emit_bin(BinaryOperator::And, bank_bit, bm);
                let bm_ok = self.emit_bin(BinaryOperator::NotEqual, bm_hit, zero);
                cond = Some(match cond {
                    Some(prev) => self.emit_bin(BinaryOperator::LogicalAnd, prev, bm_ok),
                    None => bm_ok,
                });
            }
            if row_mask != 0xF {
                let sh4 = self.lit_u32(4);
                let m3 = self.lit_u32(3);
                let row_shifted = self.emit_bin(BinaryOperator::ShiftRight, lane, sh4);
                let row_idx = self.emit_bin(BinaryOperator::And, row_shifted, m3);
                let row_bit = self.emit_bin(BinaryOperator::ShiftLeft, one, row_idx);
                let rm = self.lit_u32(u32::from(row_mask));
                let rm_hit = self.emit_bin(BinaryOperator::And, row_bit, rm);
                let rm_ok = self.emit_bin(BinaryOperator::NotEqual, rm_hit, zero);
                cond = Some(match cond {
                    Some(prev) => self.emit_bin(BinaryOperator::LogicalAnd, prev, rm_ok),
                    None => rm_ok,
                });
            }
        }
        cond
    }

    /// Lower a `VOP1` instruction with DPP16 (`0xFA`) or DPP8/DPP8FI (`0xE9 | 0xEA`).
    pub(super) fn translate_vop1_dpp(&mut self, op: u8, vdst: u8, src0: u16, w1: u32) -> bool {
        let (dpp_val, abs0, neg0, row_mask, bank_mask) = if src0 == 0xFA {
            let dpp = decode_dpp16(w1);
            (
                self.emit_dpp16_src_u32(dpp),
                dpp.src0_abs,
                dpp.src0_neg,
                dpp.row_mask,
                dpp.bank_mask,
            )
        } else {
            let dpp = decode_dpp8(src0, w1);
            (self.emit_dpp8_src_u32(dpp), false, false, 0xF, 0xF)
        };

        let write_cond = self.emit_dpp_write_cond(row_mask, bank_mask, dpp_val.in_bounds);
        let preserves_vgpr = write_cond.is_some() && !matches!(op, 0x00 | 0x02 | 0x1B | 0x41 | 0x65);
        let old_dst_f = if preserves_vgpr {
            Some(self.load_vgpr_f32(vdst))
        } else {
            None
        };

        self.active_dpp_src0_u32 = Some(dpp_val.val_u32);
        let handled = self.translate_vop1(op, vdst, DPP_SRC0_SENTINEL, None, 0, false, abs0, neg0);
        self.active_dpp_src0_u32 = None;

        if handled
            && let (Some(cond), Some(old_f)) = (write_cond, old_dst_f)
        {
            let new_f = self.load_vgpr_f32(vdst);
            let merged = self.emit_select(cond, new_f, old_f);
            self.store_vgpr_f32(vdst, merged);
        }
        handled
    }

    /// Lower a `VOP2` instruction with DPP16 (`0xFA`) or DPP8/DPP8FI (`0xE9 | 0xEA`).
    pub(super) fn translate_vop2_dpp(
        &mut self,
        op: u8,
        vdst: u8,
        vsrc1: u8,
        src0: u16,
        w1: u32,
    ) -> bool {
        if vop2_is_madk(op) {
            return false;
        }
        let (dpp_val, abs, neg, row_mask, bank_mask) = if src0 == 0xFA {
            let dpp = decode_dpp16(w1);
            let abs = u8::from(dpp.src0_abs) | (u8::from(dpp.src1_abs) << 1);
            let neg = u8::from(dpp.src0_neg) | (u8::from(dpp.src1_neg) << 1);
            (
                self.emit_dpp16_src_u32(dpp),
                abs,
                neg,
                dpp.row_mask,
                dpp.bank_mask,
            )
        } else {
            let dpp = decode_dpp8(src0, w1);
            (self.emit_dpp8_src_u32(dpp), 0, 0, 0xF, 0xF)
        };

        let write_cond = self.emit_dpp_write_cond(row_mask, bank_mask, dpp_val.in_bounds);
        let old_dst_f = if write_cond.is_some() {
            Some(self.load_vgpr_f32(vdst))
        } else {
            None
        };

        self.active_dpp_src0_u32 = Some(dpp_val.val_u32);
        let handled = self.translate_vop2(
            op,
            vdst,
            DPP_SRC0_SENTINEL,
            256 + u16::from(vsrc1),
            None,
            None,
            0,
            false,
            abs,
            neg,
            None,
        );
        self.active_dpp_src0_u32 = None;

        if handled
            && let (Some(cond), Some(old_f)) = (write_cond, old_dst_f)
        {
            let new_f = self.load_vgpr_f32(vdst);
            let merged = self.emit_select(cond, new_f, old_f);
            self.store_vgpr_f32(vdst, merged);
        }
        handled
    }

    /// Lower a `VOPC` instruction with DPP16 (`0xFA`) or DPP8/DPP8FI (`0xE9 | 0xEA`).
    pub(super) fn translate_vopc_dpp(&mut self, op: u8, vsrc1: u8, src0: u16, w1: u32) -> bool {
        let (dpp_val, abs, neg, row_mask, bank_mask) = if src0 == 0xFA {
            let dpp = decode_dpp16(w1);
            let abs = u8::from(dpp.src0_abs) | (u8::from(dpp.src1_abs) << 1);
            let neg = u8::from(dpp.src0_neg) | (u8::from(dpp.src1_neg) << 1);
            (
                self.emit_dpp16_src_u32(dpp),
                abs,
                neg,
                dpp.row_mask,
                dpp.bank_mask,
            )
        } else {
            let dpp = decode_dpp8(src0, w1);
            (self.emit_dpp8_src_u32(dpp), 0, 0, 0xF, 0xF)
        };

        let write_cond = self.emit_dpp_write_cond(row_mask, bank_mask, dpp_val.in_bounds);
        let is_cmpx = (op & 0x10) != 0;
        let old_exec = if write_cond.is_some() && is_cmpx {
            self.exec_local.map(|l| self.load_local(l))
        } else {
            None
        };
        let old_vcc_bool = if write_cond.is_some() && !is_cmpx && !self.vcc_is_u32 {
            self.vcc_local.map(|_| self.load_vcc())
        } else {
            None
        };
        let old_vcc_u32 = if write_cond.is_some() && !is_cmpx && self.vcc_is_u32 {
            let lo = self.vcc_local.map(|l| self.load_local(l));
            let hi = if !self.is_wave32 {
                self.vcc_hi_local.map(|l| self.load_local(l))
            } else {
                None
            };
            lo.map(|l| (l, hi))
        } else {
            None
        };

        self.active_dpp_src0_u32 = Some(dpp_val.val_u32);
        let handled = self.translate_vopc(
            op,
            DPP_SRC0_SENTINEL,
            256 + u16::from(vsrc1),
            None,
            abs,
            neg,
            0,
            vopc_sdwab_sdst(op, src0, Some(w1)),
        );
        self.active_dpp_src0_u32 = None;

        if handled && let Some(cond) = write_cond {
            if is_cmpx {
                if let (Some(exec_local), Some(old_e)) = (self.exec_local, old_exec) {
                    let new_e = self.load_local(exec_local);
                    let merged = self.emit_select(cond, new_e, old_e);
                    self.store_local(exec_local, merged);
                }
            } else if let Some(old_v) = old_vcc_bool {
                let new_v = self.load_vcc();
                let merged = self.emit_select(cond, new_v, old_v);
                self.store_vcc(merged);
            } else if let (Some(vcc_local), Some((old_lo, old_hi))) = (self.vcc_local, old_vcc_u32)
            {
                if self.subgroups_active() {
                    let cond_ballot = self.emit_wave_ballot(cond);
                    let cond_lo = self.emit_expr(Expression::AccessIndex {
                        base: cond_ballot,
                        index: 0,
                    });
                    let not_cond_lo = self.emit_bit_not(cond_lo);
                    let new_lo = self.load_local(vcc_local);
                    let keep_old_lo = self.emit_bin(BinaryOperator::And, old_lo, not_cond_lo);
                    let take_new_lo = self.emit_bin(BinaryOperator::And, new_lo, cond_lo);
                    let merged_lo =
                        self.emit_bin(BinaryOperator::InclusiveOr, take_new_lo, keep_old_lo);
                    self.store_local(vcc_local, merged_lo);
                    if let (Some(hi_local), Some(old_hi_val)) = (self.vcc_hi_local, old_hi) {
                        let cond_hi = self.emit_expr(Expression::AccessIndex {
                            base: cond_ballot,
                            index: 1,
                        });
                        let not_cond_hi = self.emit_bit_not(cond_hi);
                        let new_hi = self.load_local(hi_local);
                        let keep_old_hi =
                            self.emit_bin(BinaryOperator::And, old_hi_val, not_cond_hi);
                        let take_new_hi = self.emit_bin(BinaryOperator::And, new_hi, cond_hi);
                        let merged_hi =
                            self.emit_bin(BinaryOperator::InclusiveOr, take_new_hi, keep_old_hi);
                        self.store_local(hi_local, merged_hi);
                    }
                } else {
                    let new_lo = self.load_local(vcc_local);
                    let merged_lo = self.emit_select(cond, new_lo, old_lo);
                    self.store_local(vcc_local, merged_lo);
                }
            }
        }
        handled
    }
}
