//! AMD RDNA2 (GFX10.3) `VOP_SDWA` / `VOP_SDWAB` (`src0 == 0xF9`) sub-dword addressing
//! decoding and WGSL/Naga IR lowering for `VOP1`, `VOP2`, and `VOPC`.

use naga::{BinaryOperator, Expression, Handle};

use crate::rdna2::vop2_is_madk;

use super::ir_state::IrEmitter;
use super::isa_helpers::vopc_sdwab_sdst;

/// Reserved operand sentinel routed through [`IrEmitter::active_sdwa_src0`] during SDWA lowering.
pub(super) const SDWA_SRC0_SENTINEL: u16 = 0xFF00;

/// Reserved operand sentinel routed through [`IrEmitter::active_sdwa_src1`] during SDWA lowering.
pub(super) const SDWA_SRC1_SENTINEL: u16 = 0xFF01;

/// Decoded per-source SDWA selection and modifier fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SdwaOperand {
    /// True 9-bit RDNA2 operand (`0..=255` for SGPR/inline-const when `s == 1`, `256..=511` for VGPR).
    pub(super) src: u16,
    /// 3-bit sub-dword selector: `0..=3` = `BYTE_0..3`, `4` = `WORD_0`, `5` = `WORD_1`, `6` = `DWORD`.
    pub(super) sel: u8,
    /// Integer sign-extension flag (`src*_sext`).
    pub(super) sext: bool,
    /// Float negate modifier (`src*_neg`).
    pub(super) neg: bool,
    /// Float absolute-value modifier (`src*_abs`).
    pub(super) abs: bool,
}

/// Complete decoded GFX10.3 `VOP_SDWA` / `VOP_SDWAB` 32-bit extension dword (`w1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SdwaInfo {
    pub(super) src0: SdwaOperand,
    pub(super) src1: SdwaOperand,
    /// Destination sub-dword selector (`VOP_SDWA` `w1[10:8]`; unused for `VOP_SDWAB`).
    pub(super) dst_sel: u8,
    /// Destination unused-bits policy (`0` = `PAD`, `1` = `SEXT`, `2` = `PRESERVE`).
    pub(super) dst_unused: u8,
    /// Output clamp modifier (`VOP_SDWA` `w1[13]`).
    pub(super) clamp: bool,
    /// Float output multiplier modifier (`VOP_SDWA` `w1[15:14]`).
    pub(super) omod: u8,
}

/// Decode the true 9-bit `src0` operand from a GFX10.3 SDWA extension word `w1`.
#[inline]
pub(super) const fn sdwa_src0_operand(w1: u32) -> u16 {
    let raw = (w1 & 0xFF) as u16;
    if ((w1 >> 23) & 1) != 0 {
        raw
    } else {
        256 + raw
    }
}

/// Resolve the effective `src0` operand for a `VOP1` instruction, unwrapping SDWA (`0xF9`)
/// and DPP16/DPP8 (`0xFA` / `0xE9` / `0xEA`) extension words to their true operand code.
#[inline]
pub(super) const fn effective_vop1_src0(src0: u16, literal: Option<u32>) -> u16 {
    if let Some(w1) = literal {
        if src0 == 0xF9 {
            return sdwa_src0_operand(w1);
        }
        if matches!(src0, 0xE9 | 0xEA | 0xFA) {
            return 256 + ((w1 & 0xFF) as u16);
        }
    }
    src0
}

/// Resolve the effective `(src0, src1, literal)` operands for a `VOP2` instruction, unwrapping
/// SDWA (`0xF9`) and DPP16/DPP8 (`0xFA` / `0xE9` / `0xEA`) extension words on non-`*mk`/`*ak` ops.
#[inline]
pub(super) const fn effective_vop2_srcs(
    op: u8,
    src0: u16,
    vsrc1: u8,
    literal: Option<u32>,
) -> (u16, u16, Option<u32>) {
    if !vop2_is_madk(op) && let Some(w1) = literal {
        if src0 == 0xF9 {
            return (sdwa_src0_operand(w1), sdwa_src1_operand(w1, vsrc1), None);
        }
        if matches!(src0, 0xE9 | 0xEA | 0xFA) {
            return (256 + ((w1 & 0xFF) as u16), 256 + (vsrc1 as u16), None);
        }
    }
    (src0, 256 + (vsrc1 as u16), literal)
}

/// Decode the true 9-bit `src1` operand from a GFX10.3 SDWA extension word `w1` and `vsrc1`.
#[inline]
pub(super) const fn sdwa_src1_operand(w1: u32, vsrc1: u8) -> u16 {
    let raw = vsrc1 as u16;
    if ((w1 >> 31) & 1) != 0 {
        raw
    } else {
        256 + raw
    }
}

/// Decode all GFX10.3 `VOP_SDWA` / `VOP_SDWAB` fields from `w1` (and `vsrc1` for VOP2/VOPC).
#[inline]
pub(super) const fn decode_sdwa(w1: u32, vsrc1: u8) -> SdwaInfo {
    SdwaInfo {
        src0: SdwaOperand {
            src: sdwa_src0_operand(w1),
            sel: ((w1 >> 16) & 0x7) as u8,
            sext: ((w1 >> 19) & 1) != 0,
            neg: ((w1 >> 20) & 1) != 0,
            abs: ((w1 >> 21) & 1) != 0,
        },
        src1: SdwaOperand {
            src: sdwa_src1_operand(w1, vsrc1),
            sel: ((w1 >> 24) & 0x7) as u8,
            sext: ((w1 >> 27) & 1) != 0,
            neg: ((w1 >> 28) & 1) != 0,
            abs: ((w1 >> 29) & 1) != 0,
        },
        dst_sel: ((w1 >> 8) & 0x7) as u8,
        dst_unused: ((w1 >> 11) & 0x3) as u8,
        clamp: ((w1 >> 13) & 1) != 0,
        omod: ((w1 >> 14) & 0x3) as u8,
    }
}

impl IrEmitter {
    /// Extract a bit-exact sub-dword operand (`BYTE_0..3`, `WORD_0`, `WORD_1`, `DWORD`) from a
    /// 32-bit `u32` expression, applying zero-extension (`sext == false`) or signed shift-based
    /// sign-extension (`sext == true`, all shifts strictly `< 32`).
    pub(super) fn emit_sdwa_extract_u32(
        &mut self,
        raw_u: Handle<Expression>,
        sel: u8,
        sext: bool,
    ) -> Handle<Expression> {
        match sel {
            0..=3 => {
                let shift = u32::from(sel) * 8;
                if sext {
                    let raw_i = self.bitcast_u32_to_i32(raw_u);
                    let shifted_left = if shift == 24 {
                        raw_i
                    } else {
                        let lsh = self.lit_u32(24 - shift);
                        self.emit_bin(BinaryOperator::ShiftLeft, raw_i, lsh)
                    };
                    let rsh = self.lit_u32(24);
                    let sar = self.emit_bin(BinaryOperator::ShiftRight, shifted_left, rsh);
                    self.bitcast_i32_to_u32(sar)
                } else if shift == 0 {
                    let mask = self.lit_u32(0xFF);
                    self.emit_bin(BinaryOperator::And, raw_u, mask)
                } else if shift == 24 {
                    let sh = self.lit_u32(24);
                    self.emit_bin(BinaryOperator::ShiftRight, raw_u, sh)
                } else {
                    let sh = self.lit_u32(shift);
                    let shifted = self.emit_bin(BinaryOperator::ShiftRight, raw_u, sh);
                    let mask = self.lit_u32(0xFF);
                    self.emit_bin(BinaryOperator::And, shifted, mask)
                }
            }
            4 => {
                // WORD_0 (bits [15:0])
                if sext {
                    let raw_i = self.bitcast_u32_to_i32(raw_u);
                    let sh16 = self.lit_u32(16);
                    let shl = self.emit_bin(BinaryOperator::ShiftLeft, raw_i, sh16);
                    let sar = self.emit_bin(BinaryOperator::ShiftRight, shl, sh16);
                    self.bitcast_i32_to_u32(sar)
                } else {
                    let mask = self.lit_u32(0xFFFF);
                    self.emit_bin(BinaryOperator::And, raw_u, mask)
                }
            }
            5 => {
                // WORD_1 (bits [31:16])
                let sh16 = self.lit_u32(16);
                if sext {
                    let raw_i = self.bitcast_u32_to_i32(raw_u);
                    let sar = self.emit_bin(BinaryOperator::ShiftRight, raw_i, sh16);
                    self.bitcast_i32_to_u32(sar)
                } else {
                    self.emit_bin(BinaryOperator::ShiftRight, raw_u, sh16)
                }
            }
            _ => raw_u,
        }
    }

    /// Apply GFX10.3 `VOP_SDWA` destination sub-dword placement (`dst_sel`) and unused-bit policy
    /// (`0` = `PAD`, `1` = `SEXT`, `2` = `PRESERVE`) to a 32-bit `new_u` result.
    pub(super) fn emit_sdwa_apply_dst(
        &mut self,
        new_u: Handle<Expression>,
        old_u: Option<Handle<Expression>>,
        dst_sel: u8,
        dst_unused: u8,
    ) -> Handle<Expression> {
        let (width, shift, field_mask) = match dst_sel {
            0..=3 => (8u32, u32::from(dst_sel) * 8, 0xFFu32),
            4 => (16u32, 0u32, 0xFFFFu32),
            5 => (16u32, 16u32, 0xFFFFu32),
            _ => return new_u,
        };
        match dst_unused {
            0 => {
                // UNUSED_PAD: zero all bits outside the selected sub-word.
                let mask = self.lit_u32(field_mask);
                let masked = self.emit_bin(BinaryOperator::And, new_u, mask);
                if shift == 0 {
                    masked
                } else {
                    let sh = self.lit_u32(shift);
                    self.emit_bin(BinaryOperator::ShiftLeft, masked, sh)
                }
            }
            1 => {
                // UNUSED_SEXT: sign-extend the sub-word's MSB into higher bits, zero lower bits.
                let lsh = 32 - width;
                let rsh = lsh - shift;
                if rsh == 0 {
                    let sh = self.lit_u32(shift);
                    self.emit_bin(BinaryOperator::ShiftLeft, new_u, sh)
                } else {
                    let new_i = self.bitcast_u32_to_i32(new_u);
                    let lsh_lit = self.lit_u32(lsh);
                    let rsh_lit = self.lit_u32(rsh);
                    let shl = self.emit_bin(BinaryOperator::ShiftLeft, new_i, lsh_lit);
                    let sar = self.emit_bin(BinaryOperator::ShiftRight, shl, rsh_lit);
                    let sext_u = self.bitcast_i32_to_u32(sar);
                    if shift == 0 {
                        sext_u
                    } else {
                        let clear_lo = self.lit_u32(!((1u32 << shift) - 1));
                        self.emit_bin(BinaryOperator::And, sext_u, clear_lo)
                    }
                }
            }
            _ => {
                // UNUSED_PRESERVE: preserve old destination bits outside the selected sub-word.
                let mask = self.lit_u32(field_mask);
                let masked = self.emit_bin(BinaryOperator::And, new_u, mask);
                let placed = if shift == 0 {
                    masked
                } else {
                    let sh = self.lit_u32(shift);
                    self.emit_bin(BinaryOperator::ShiftLeft, masked, sh)
                };
                let keep_mask = self.lit_u32(!(field_mask << shift));
                let prev = old_u.unwrap_or_else(|| self.lit_u32(0));
                let preserved = self.emit_bin(BinaryOperator::And, prev, keep_mask);
                self.emit_bin(BinaryOperator::InclusiveOr, preserved, placed)
            }
        }
    }

    /// Lower a `VOP1` instruction with SDWA (`src0 == 0xF9`, `literal == Some(w1)`).
    pub(super) fn translate_vop1_sdwa(&mut self, op: u8, vdst: u8, w1: u32) -> bool {
        let sdwa = decode_sdwa(w1, 0);
        let apply_dst = sdwa.dst_sel < 6 && !matches!(op, 0x00 | 0x02 | 0x1B | 0x41 | 0x65);
        let old_dst_u = if apply_dst && sdwa.dst_unused >= 2 {
            let old_f = self.load_vgpr_f32(vdst);
            Some(self.bitcast_f32_to_u32(old_f))
        } else {
            None
        };

        self.active_sdwa_src0 = Some(sdwa.src0);
        self.active_sdwa_src1 = None;
        let handled = self.translate_vop1(
            op,
            vdst,
            SDWA_SRC0_SENTINEL,
            None,
            sdwa.omod,
            sdwa.clamp,
            sdwa.src0.abs,
            sdwa.src0.neg,
        );
        self.active_sdwa_src0 = None;

        if handled && apply_dst {
            let new_f = self.load_vgpr_f32(vdst);
            let new_u = self.bitcast_f32_to_u32(new_f);
            let merged = self.emit_sdwa_apply_dst(new_u, old_dst_u, sdwa.dst_sel, sdwa.dst_unused);
            self.store_vgpr_u32(vdst, merged);
        }
        handled
    }

    /// Lower a `VOP2` instruction with SDWA (`src0 == 0xF9`, `literal == Some(w1)`).
    pub(super) fn translate_vop2_sdwa(&mut self, op: u8, vdst: u8, vsrc1: u8, w1: u32) -> bool {
        if vop2_is_madk(op) {
            return false;
        }
        let sdwa = decode_sdwa(w1, vsrc1);
        let apply_dst = sdwa.dst_sel < 6;
        let old_dst_u = if apply_dst && sdwa.dst_unused >= 2 {
            let old_f = self.load_vgpr_f32(vdst);
            Some(self.bitcast_f32_to_u32(old_f))
        } else {
            None
        };

        let abs = u8::from(sdwa.src0.abs) | (u8::from(sdwa.src1.abs) << 1);
        let neg = u8::from(sdwa.src0.neg) | (u8::from(sdwa.src1.neg) << 1);
        self.active_sdwa_src0 = Some(sdwa.src0);
        self.active_sdwa_src1 = Some(sdwa.src1);
        let handled = self.translate_vop2(
            op,
            vdst,
            SDWA_SRC0_SENTINEL,
            SDWA_SRC1_SENTINEL,
            None,
            None,
            sdwa.omod,
            sdwa.clamp,
            abs,
            neg,
            None,
        );
        self.active_sdwa_src0 = None;
        self.active_sdwa_src1 = None;

        if handled && apply_dst {
            let new_f = self.load_vgpr_f32(vdst);
            let new_u = self.bitcast_f32_to_u32(new_f);
            let merged = self.emit_sdwa_apply_dst(new_u, old_dst_u, sdwa.dst_sel, sdwa.dst_unused);
            self.store_vgpr_u32(vdst, merged);
        }
        handled
    }

    /// Lower a `VOPC` instruction with `VOP_SDWAB` (`src0 == 0xF9`, `literal == Some(w1)`).
    pub(super) fn translate_vopc_sdwa(&mut self, op: u8, vsrc1: u8, w1: u32) -> bool {
        let sdwa = decode_sdwa(w1, vsrc1);
        let abs = u8::from(sdwa.src0.abs) | (u8::from(sdwa.src1.abs) << 1);
        let neg = u8::from(sdwa.src0.neg) | (u8::from(sdwa.src1.neg) << 1);
        let sdst_override = vopc_sdwab_sdst(op, 0xF9, Some(w1));

        self.active_sdwa_src0 = Some(sdwa.src0);
        self.active_sdwa_src1 = Some(sdwa.src1);
        let handled = self.translate_vopc(
            op,
            SDWA_SRC0_SENTINEL,
            SDWA_SRC1_SENTINEL,
            None,
            abs,
            neg,
            0,
            sdst_override,
        );
        self.active_sdwa_src0 = None;
        self.active_sdwa_src1 = None;
        handled
    }
}
