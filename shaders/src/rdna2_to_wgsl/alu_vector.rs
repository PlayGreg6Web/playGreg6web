
use naga::{
    BinaryOperator, Expression, Handle, Literal, MathFunction, ScalarKind, Statement,
    UnaryOperator, VectorSize,
};

use crate::convert::ShaderStage;
use crate::rdna2::{decode_vop3_interp_attr, vop2_is_co_ci, vop2_is_madk};

use super::ir_state::IrEmitter;
use super::isa_helpers::Shift64Kind;
use super::origin_lattice::decode_const_lane_index;
use super::types::MAX_INTER_STAGE_LOCATIONS;

impl IrEmitter {
    // -- VALU: VOP1 / VOPC / VOP2 / VOP3 / VOP3P --

    #[allow(clippy::too_many_arguments)]
    pub(super) fn translate_vop1(
        &mut self,
        op: u8,
        vdst: u8,
        src0: u16,
        literal: Option<u32>,
        omod: u8,
        clamp: bool,
        abs0: bool,
        neg0: bool,
    ) -> bool {
        match op {
            // v_nop / v_pipeflush / v_clrexcp
            0x00 | 0x1B | 0x41 => true,
            // v_mov_b32
            0x01 => {
                let val = if abs0 || neg0 || omod != 0 || clamp {
                    let f = self.read_src_f32(src0, literal, abs0, neg0);
                    self.apply_float_out_mods(f, omod, clamp)
                } else {
                    self.read_src_f32(src0, literal, false, false)
                };
                self.store_vgpr_f32(vdst, val);
                true
            }
            // v_readfirstlane_b32 sdst, vsrc0
            0x02 => {
                let u = self.read_src_u32(src0, literal);
                let out = if self.subgroups_active() {
                    if self.exec_local.is_some() {
                        self.emit_wave_readfirstlane_exec(u)
                    } else {
                        self.emit_wave_broadcast_first(u)
                    }
                } else {
                    u
                };
                self.store_sgpr_u32(vdst & 0x7F, out);
                true
            }
            // v_cvt_f32_i32
            0x05 => {
                let s = self.read_src_i32(src0, literal);
                let f = self.emit_expr(Expression::As {
                    expr: s,
                    kind: ScalarKind::Float,
                    convert: Some(4),
                });
                let out = self.apply_float_out_mods(f, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_cvt_f32_u32
            0x06 => {
                let u = self.read_src_u32(src0, literal);
                let f = self.emit_expr(Expression::As {
                    expr: u,
                    kind: ScalarKind::Float,
                    convert: Some(4),
                });
                let out = self.apply_float_out_mods(f, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_cvt_u32_f32
            0x07 => {
                // Apply source modifiers to the bits before classification so a
                // floating-point NaN operation cannot hide a NaN from the guard.
                let mut bits = self.read_src_u32(src0, literal);
                if abs0 {
                    let mask = self.lit_u32(0x7fff_ffff);
                    bits = self.emit_bin(BinaryOperator::And, bits, mask);
                }
                if neg0 {
                    let sign = self.lit_u32(0x8000_0000);
                    bits = self.emit_bin(BinaryOperator::ExclusiveOr, bits, sign);
                }
                let f = self.bitcast_u32_to_f32(bits);
                let magnitude_mask = self.lit_u32(0x7fff_ffff);
                let magnitude = self.emit_bin(BinaryOperator::And, bits, magnitude_mask);
                let infinity = self.lit_u32(0x7f80_0000);
                let is_nan = self.emit_bin(BinaryOperator::Greater, magnitude, infinity);
                let sign_mask = self.lit_u32(0x8000_0000);
                let sign = self.emit_bin(BinaryOperator::And, bits, sign_mask);
                let zero_u = self.lit_u32(0);
                let negative = self.emit_bin(BinaryOperator::NotEqual, sign, zero_u);
                let limit = self.lit_u32(0x4f80_0000); // 2^32
                let overflow = self.emit_bin(BinaryOperator::GreaterEqual, magnitude, limit);
                let invalid = self.emit_bin(BinaryOperator::LogicalOr, negative, overflow);
                // Do not execute a WGSL conversion on an out-of-range or NaN value.
                let zero_f = self.lit_f32(0.0);
                let safe = self.emit_select(invalid, zero_f, f);
                let u = self.emit_expr(Expression::As {
                    expr: safe,
                    kind: ScalarKind::Uint,
                    convert: Some(4),
                });
                let max_u = self.lit_u32(u32::MAX);
                let saturated = self.emit_select(overflow, max_u, u);
                let nonnegative = self.emit_select(negative, zero_u, saturated);
                let result = self.emit_select(is_nan, zero_u, nonnegative);
                self.store_vgpr_u32(vdst, result);
                true
            }
            // v_cvt_i32_f32
            0x08 => {
                let mut bits = self.read_src_u32(src0, literal);
                if abs0 {
                    let mask = self.lit_u32(0x7fff_ffff);
                    bits = self.emit_bin(BinaryOperator::And, bits, mask);
                }
                if neg0 {
                    let sign = self.lit_u32(0x8000_0000);
                    bits = self.emit_bin(BinaryOperator::ExclusiveOr, bits, sign);
                }
                let f = self.bitcast_u32_to_f32(bits);
                let magnitude_mask = self.lit_u32(0x7fff_ffff);
                let magnitude = self.emit_bin(BinaryOperator::And, bits, magnitude_mask);
                let infinity = self.lit_u32(0x7f80_0000);
                let is_nan = self.emit_bin(BinaryOperator::Greater, magnitude, infinity);
                let sign_mask = self.lit_u32(0x8000_0000);
                let sign = self.emit_bin(BinaryOperator::And, bits, sign_mask);
                let zero_u = self.lit_u32(0);
                let negative = self.emit_bin(BinaryOperator::NotEqual, sign, zero_u);
                let limit = self.lit_u32(0x4f00_0000); // 2^31
                let overflow = self.emit_bin(BinaryOperator::GreaterEqual, magnitude, limit);
                let zero_f = self.lit_f32(0.0);
                let safe = self.emit_select(overflow, zero_f, f);
                let i = self.emit_expr(Expression::As {
                    expr: safe,
                    kind: ScalarKind::Sint,
                    convert: Some(4),
                });
                let min_i = self.lit_i32(i32::MIN);
                let max_i = self.lit_i32(i32::MAX);
                let bound = self.emit_select(negative, min_i, max_i);
                let saturated = self.emit_select(overflow, bound, i);
                let zero_i = self.lit_i32(0);
                let result = self.emit_select(is_nan, zero_i, saturated);
                self.store_vgpr_i32(vdst, result);
                true
            }
            // v_cvt_f16_f32: convert f32 -> f16 stored in low 16 bits of vdst
            0x0A => {
                let f = self.read_src_f32(src0, literal, abs0, neg0);
                let out = self.apply_float_out_mods(f, omod, clamp);
                self.store_vgpr_f16_lo(vdst, out);
                true
            }
            // v_cvt_f32_f16: convert low 16 bits f16 -> f32
            0x0B => {
                let f = self.read_src_mixed_f16_or_f32(src0, literal, true, false, abs0, neg0);
                let out = self.apply_float_out_mods(f, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_cvt_rpi_i32_f32 / v_cvt_flr_i32_f32
            0x0C | 0x0D => {
                let f = self.read_src_f32(src0, literal, abs0, neg0);
                let floored = self.emit_expr(Expression::Math {
                    fun: MathFunction::Floor,
                    arg: f,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                // RPI rounds to nearest, with exact half ties towards +infinity.
                // Adding 0.5 in f32 first can round a value just below a tie up to
                // the next integer before floor() sees it (e.g. 0x3effffff).
                let rounded = if op == 0x0C {
                    let frac = self.emit_bin(BinaryOperator::Subtract, f, floored);
                    let half = self.lit_f32(0.5);
                    let round_up = self.emit_bin(BinaryOperator::GreaterEqual, frac, half);
                    let one = self.lit_f32(1.0);
                    let next = self.emit_bin(BinaryOperator::Add, floored, one);
                    let finite_rounded = self.emit_select(round_up, next, floored);

                    // Keep the existing exceptional/out-of-range conversion path:
                    // the ISA's RPI entry does not specify those results. In
                    // particular, do not infer its NaN behavior from CVT_I32_F32.
                    let bits = self.bitcast_f32_to_u32(f);
                    let magnitude_mask = self.lit_u32(0x7fff_ffff);
                    let magnitude = self.emit_bin(BinaryOperator::And, bits, magnitude_mask);
                    let limit = self.lit_u32(0x4f00_0000); // |f| >= 2^31, Inf, NaN
                    let outside = self.emit_bin(BinaryOperator::GreaterEqual, magnitude, limit);
                    let old_input = self.emit_bin(BinaryOperator::Add, f, half);
                    let old_rounded = self.emit_expr(Expression::Math {
                        fun: MathFunction::Floor,
                        arg: old_input,
                        arg1: None,
                        arg2: None,
                        arg3: None,
                    });
                    self.emit_select(outside, old_rounded, finite_rounded)
                } else {
                    floored
                };
                let i = self.emit_expr(Expression::As {
                    expr: rounded,
                    kind: ScalarKind::Sint,
                    convert: Some(4),
                });
                self.store_vgpr_i32(vdst, i);
                true
            }
            // v_cvt_off_f32_i4: f32(sext4(src0[3:0])) * (1.0 / 16.0)
            0x0E => {
                let raw = self.read_src_i32(src0, literal);
                let sh28 = self.lit_u32(28);
                let shl = self.emit_bin(BinaryOperator::ShiftLeft, raw, sh28);
                let i4 = self.emit_bin(BinaryOperator::ShiftRight, shl, sh28);
                let f = self.emit_expr(Expression::As {
                    expr: i4,
                    kind: ScalarKind::Float,
                    convert: Some(4),
                });
                let scale = self.lit_f32(0.0625);
                let scaled = self.emit_bin(BinaryOperator::Multiply, f, scale);
                let out = self.apply_float_out_mods(scaled, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_cvt_f32_ubyte0..3: extract byte k as f32
            0x11..=0x14 => {
                let u = self.read_src_u32(src0, literal);
                let shift_bits = u32::from(op - 0x11) * 8;
                let shifted = if shift_bits > 0 {
                    let sh = self.lit_u32(shift_bits);
                    self.emit_expr(Expression::Binary {
                        op: BinaryOperator::ShiftRight,
                        left: u,
                        right: sh,
                    })
                } else {
                    u
                };
                let mask = self.lit_u32(0xFF);
                let byte_u = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::And,
                    left: shifted,
                    right: mask,
                });
                let f = self.emit_expr(Expression::As {
                    expr: byte_u,
                    kind: ScalarKind::Float,
                    convert: Some(4),
                });
                let out = self.apply_float_out_mods(f, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_fract_f32 / v_trunc_f32 / v_ceil_f32 / v_rndne_f32 / v_floor_f32 /
            // v_exp_f32 / v_log_f32 / v_rsq_f32 / v_sqrt_f32
            0x20 | 0x21 | 0x22 | 0x23 | 0x24 | 0x25 | 0x27 | 0x2E | 0x33 => {
                let f = self.read_src_f32(src0, literal, abs0, neg0);
                let fun = match op {
                    0x20 => MathFunction::Fract,
                    0x21 => MathFunction::Trunc,
                    0x22 => MathFunction::Ceil,
                    0x23 => MathFunction::Round,
                    0x24 => MathFunction::Floor,
                    0x25 => MathFunction::Exp2,
                    0x27 => MathFunction::Log2,
                    0x2E => MathFunction::InverseSqrt,
                    _ => MathFunction::Sqrt,
                };
                let res = self.emit_expr(Expression::Math {
                    fun,
                    arg: f,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_rcp_f32 / v_rcp_iflag_f32
            0x2A | 0x2B => {
                let one = self.lit_f32(1.0);
                let f = self.read_src_f32(src0, literal, abs0, neg0);
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Divide,
                    left: one,
                    right: f,
                });
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_sin_f32 / v_cos_f32 (input is in turns: angle = x * 2*pi)
            0x35 | 0x36 => {
                let f = self.read_src_f32(src0, literal, abs0, neg0);
                let tau = self.lit_f32(std::f32::consts::TAU);
                let rad = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Multiply,
                    left: f,
                    right: tau,
                });
                let fun = if op == 0x35 {
                    MathFunction::Sin
                } else {
                    MathFunction::Cos
                };
                let res = self.emit_expr(Expression::Math {
                    fun,
                    arg: rad,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_not_b32
            0x37 => {
                let u = self.read_src_u32(src0, literal);
                let res = self.emit_expr(Expression::Unary {
                    op: UnaryOperator::BitwiseNot,
                    expr: u,
                });
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_bfrev_b32
            0x38 => {
                let u = self.read_src_u32(src0, literal);
                let res = self.emit_expr(Expression::Math {
                    fun: MathFunction::ReverseBits,
                    arg: u,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_ffbh_u32: count leading zeros from MSB; -1 (0xFFFFFFFF) when src0 == 0
            0x39 => {
                let u = self.read_src_u32(src0, literal);
                let clz = self.emit_expr(Expression::Math {
                    fun: MathFunction::CountLeadingZeros,
                    arg: u,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let zero = self.lit_u32(0);
                let is_zero = self.emit_bin(BinaryOperator::Equal, u, zero);
                let neg_one = self.lit_u32(0xFFFF_FFFF);
                let res = self.emit_select(is_zero, neg_one, clz);
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_ffbl_b32: find first 1 bit from LSB; -1 (0xFFFFFFFF) when src0 == 0
            0x3A => {
                let u = self.read_src_u32(src0, literal);
                let ctz = self.emit_expr(Expression::Math {
                    fun: MathFunction::CountTrailingZeros,
                    arg: u,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let zero = self.lit_u32(0);
                let is_zero = self.emit_bin(BinaryOperator::Equal, u, zero);
                let neg_one = self.lit_u32(0xFFFF_FFFF);
                let res = self.emit_select(is_zero, neg_one, ctz);
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_ffbh_i32: count leading bits matching MSB sign bit; -1 when 0 or -1
            0x3B => {
                let u = self.read_src_u32(src0, literal);
                let res = self.emit_ffbh_i32(u);
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_frexp_exp_i32_f32: signed IEEE-754 binary32 exponent (0 for 0/Inf/NaN)
            0x3F => {
                let f = self.read_src_f32(src0, literal, abs0, neg0);
                let exp_i = self.emit_frexp_exp_f32(f);
                self.store_vgpr_i32(vdst, exp_i);
                true
            }
            // v_frexp_mant_f32: IEEE-754 binary32 mantissa in (-1,-0.5] U [0.5,1)
            0x40 => {
                let f = self.read_src_f32(src0, literal, abs0, neg0);
                let mant = self.emit_frexp_mant_f32(f);
                let out = self.apply_float_out_mods(mant, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_cvt_f16_u16: unsigned low 16-bit int -> f16 in vdst[15:0]
            0x50 => {
                let raw = self.read_src_u32(src0, literal);
                let mask16 = self.lit_u32(0xFFFF);
                let u16_val = self.emit_bin(BinaryOperator::And, raw, mask16);
                let f = self.emit_expr(Expression::As {
                    expr: u16_val,
                    kind: ScalarKind::Float,
                    convert: Some(4),
                });
                let out = self.apply_float_out_mods(f, omod, clamp);
                self.store_vgpr_f16_lo(vdst, out);
                true
            }
            // v_cvt_f16_i16: signed low 16-bit int -> f16 in vdst[15:0]
            0x51 => {
                let raw = self.read_src_i32(src0, literal);
                let sh16 = self.lit_u32(16);
                let shl = self.emit_bin(BinaryOperator::ShiftLeft, raw, sh16);
                let i16_val = self.emit_bin(BinaryOperator::ShiftRight, shl, sh16);
                let f = self.emit_expr(Expression::As {
                    expr: i16_val,
                    kind: ScalarKind::Float,
                    convert: Some(4),
                });
                let out = self.apply_float_out_mods(f, omod, clamp);
                self.store_vgpr_f16_lo(vdst, out);
                true
            }
            // v_cvt_u16_f16: f16 in src0[15:0] -> u16 in vdst[15:0] (NaN -> 0)
            0x52 => {
                let f = self.read_src_mixed_f16_or_f32(src0, literal, true, false, abs0, neg0);
                let safe = self.emit_sanitize_nan_f32(f);
                let lo = self.lit_f32(0.0);
                let hi = self.lit_f32(65535.0);
                let clamped = self.emit_expr(Expression::Math {
                    fun: MathFunction::Clamp,
                    arg: safe,
                    arg1: Some(lo),
                    arg2: Some(hi),
                    arg3: None,
                });
                let u = self.emit_expr(Expression::As {
                    expr: clamped,
                    kind: ScalarKind::Uint,
                    convert: Some(4),
                });
                self.store_vgpr_u16_lo(vdst, u);
                true
            }
            // v_cvt_i16_f16: f16 in src0[15:0] -> i16 in vdst[15:0] (NaN -> 0)
            0x53 => {
                let f = self.read_src_mixed_f16_or_f32(src0, literal, true, false, abs0, neg0);
                let safe = self.emit_sanitize_nan_f32(f);
                let lo = self.lit_f32(-32768.0);
                let hi = self.lit_f32(32767.0);
                let clamped = self.emit_expr(Expression::Math {
                    fun: MathFunction::Clamp,
                    arg: safe,
                    arg1: Some(lo),
                    arg2: Some(hi),
                    arg3: None,
                });
                let i = self.emit_expr(Expression::As {
                    expr: clamped,
                    kind: ScalarKind::Sint,
                    convert: Some(4),
                });
                let u = self.bitcast_i32_to_u32(i);
                self.store_vgpr_u16_lo(vdst, u);
                true
            }
            // v_rcp_f16 (emulated via f32 + pack2x16float, zero `enable f16;`)
            0x54 => {
                let one = self.lit_f32(1.0);
                let f = self.read_src_mixed_f16_or_f32(src0, literal, true, false, abs0, neg0);
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Divide,
                    left: one,
                    right: f,
                });
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f16_lo(vdst, out);
                true
            }
            // v_sqrt_f16 / v_rsq_f16 / v_log_f16 / v_exp_f16 / v_floor_f16 / v_ceil_f16 /
            // v_trunc_f16 / v_rndne_f16 / v_fract_f16
            0x55 | 0x56 | 0x57 | 0x58 | 0x5B | 0x5C | 0x5D | 0x5E | 0x5F => {
                let f = self.read_src_mixed_f16_or_f32(src0, literal, true, false, abs0, neg0);
                let fun = match op {
                    0x55 => MathFunction::Sqrt,
                    0x56 => MathFunction::InverseSqrt,
                    0x57 => MathFunction::Log2,
                    0x58 => MathFunction::Exp2,
                    0x5B => MathFunction::Floor,
                    0x5C => MathFunction::Ceil,
                    0x5D => MathFunction::Trunc,
                    0x5E => MathFunction::Round,
                    _ => MathFunction::Fract,
                };
                let res = self.emit_expr(Expression::Math {
                    fun,
                    arg: f,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f16_lo(vdst, out);
                true
            }
            // v_frexp_mant_f16: f16 mantissa in (-1,-0.5] U [0.5,1) stored in vdst[15:0]
            0x59 => {
                let f = self.read_src_mixed_f16_or_f32(src0, literal, true, false, abs0, neg0);
                let mant = self.emit_frexp_mant_f32(f);
                let out = self.apply_float_out_mods(mant, omod, clamp);
                self.store_vgpr_f16_lo(vdst, out);
                true
            }
            // v_frexp_exp_i16_f16: signed f16 exponent stored in vdst[15:0]
            0x5A => {
                let f = self.read_src_mixed_f16_or_f32(src0, literal, true, false, abs0, neg0);
                let exp_i = self.emit_frexp_exp_f32(f);
                let exp_u = self.bitcast_i32_to_u32(exp_i);
                self.store_vgpr_u16_lo(vdst, exp_u);
                true
            }
            // v_sin_f16 / v_cos_f16 (input in turns: angle = x * 2*pi)
            0x60 | 0x61 => {
                let f = self.read_src_mixed_f16_or_f32(src0, literal, true, false, abs0, neg0);
                let tau = self.lit_f32(std::f32::consts::TAU);
                let rad = self.emit_bin(BinaryOperator::Multiply, f, tau);
                let fun = if op == 0x60 {
                    MathFunction::Sin
                } else {
                    MathFunction::Cos
                };
                let res = self.emit_expr(Expression::Math {
                    fun,
                    arg: rad,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f16_lo(vdst, out);
                true
            }
            // v_sat_pk_u8_i16: saturate 2 packed i16 lanes to [0, 255] and pack into vdst[15:0]
            0x62 => {
                let raw_i = self.read_src_i32(src0, literal);
                let sh16 = self.lit_u32(16);
                let lo_shl = self.emit_bin(BinaryOperator::ShiftLeft, raw_i, sh16);
                let lo_i = self.emit_bin(BinaryOperator::ShiftRight, lo_shl, sh16);
                let hi_i = self.emit_bin(BinaryOperator::ShiftRight, raw_i, sh16);
                let c0 = self.lit_i32(0);
                let c255 = self.lit_i32(255);
                let lo_cl = self.emit_expr(Expression::Math {
                    fun: MathFunction::Clamp,
                    arg: lo_i,
                    arg1: Some(c0),
                    arg2: Some(c255),
                    arg3: None,
                });
                let hi_cl = self.emit_expr(Expression::Math {
                    fun: MathFunction::Clamp,
                    arg: hi_i,
                    arg1: Some(c0),
                    arg2: Some(c255),
                    arg3: None,
                });
                let lo_u = self.bitcast_i32_to_u32(lo_cl);
                let hi_u = self.bitcast_i32_to_u32(hi_cl);
                let sh8 = self.lit_u32(8);
                let hi_sh = self.emit_bin(BinaryOperator::ShiftLeft, hi_u, sh8);
                let packed16 = self.emit_bin(BinaryOperator::InclusiveOr, lo_u, hi_sh);
                self.store_vgpr_u16_lo(vdst, packed16);
                true
            }
            // v_cvt_norm_i16_f16 / v_cvt_norm_u16_f16: NaN-safe SNORM16/UNORM16 in vdst[15:0]
            0x63 | 0x64 => {
                let f = self.read_src_mixed_f16_or_f32(src0, literal, true, false, abs0, neg0);
                let u = self.emit_f32_to_norm16(f, op == 0x63);
                self.store_vgpr_u16_lo(vdst, u);
                true
            }
            // v_swap_b32: atomically swap v[vdst] and v[vsrc0]
            0x65 => {
                if (256..=511).contains(&src0) {
                    let vsrc = (src0 - 256) as u8;
                    if vsrc != vdst {
                        let old_dst = self.load_vgpr_f32(vdst);
                        let old_src = self.load_vgpr_f32(vsrc);
                        self.store_vgpr_f32(vdst, old_src);
                        self.store_vgpr_f32(vsrc, old_dst);
                    }
                } else {
                    let val = self.read_src_f32(src0, literal, false, false);
                    self.store_vgpr_f32(vdst, val);
                }
                true
            }
            _ => false,
        }
    }

    /// Store the low 16 bits of `val_u32` into `v[reg][15:0]`, preserving `v[reg][31:16]`.
    pub(super) fn store_vgpr_u16_lo(&mut self, reg: u8, val_u32: Handle<Expression>) {
        let mask_lo = self.lit_u32(0x0000_FFFF);
        let mask_hi = self.lit_u32(0xFFFF_0000);
        let new_lo = self.emit_bin(BinaryOperator::And, val_u32, mask_lo);
        let old_f = self.load_vgpr_f32(reg);
        let old_u = self.bitcast_f32_to_u32(old_f);
        let preserved_hi = self.emit_bin(BinaryOperator::And, old_u, mask_hi);
        let combined = self.emit_bin(BinaryOperator::InclusiveOr, preserved_hi, new_lo);
        self.store_vgpr_u32(reg, combined);
    }

    /// Store the low 16 bits of `val_u32` into `v[reg][31:16]`, preserving `v[reg][15:0]`.
    pub(super) fn store_vgpr_u16_hi(&mut self, reg: u8, val_u32: Handle<Expression>) {
        let mask_lo = self.lit_u32(0x0000_FFFF);
        let sh16 = self.lit_u32(16);
        let new_hi = self.emit_bin(BinaryOperator::ShiftLeft, val_u32, sh16);
        let old_f = self.load_vgpr_f32(reg);
        let old_u = self.bitcast_f32_to_u32(old_f);
        let preserved_lo = self.emit_bin(BinaryOperator::And, old_u, mask_lo);
        let combined = self.emit_bin(BinaryOperator::InclusiveOr, preserved_lo, new_hi);
        self.store_vgpr_u32(reg, combined);
    }

    /// Count leading bits matching the MSB sign bit of a 32-bit word (`s_flbit_i32` / `v_ffbh_i32`).
    /// Returns `0xFFFF_FFFFu` (`-1`) when all 32 bits match (`0` or `-1`).
    pub(super) fn emit_ffbh_i32(&mut self, u: Handle<Expression>) -> Handle<Expression> {
        let i = self.bitcast_u32_to_i32(u);
        let c31 = self.lit_u32(31);
        let sign_i = self.emit_bin(BinaryOperator::ShiftRight, i, c31);
        let sign_mask = self.bitcast_i32_to_u32(sign_i);
        let norm = self.emit_bin(BinaryOperator::ExclusiveOr, u, sign_mask);
        let clz = self.emit_expr(Expression::Math {
            fun: MathFunction::CountLeadingZeros,
            arg: norm,
            arg1: None,
            arg2: None,
            arg3: None,
        });
        let zero = self.lit_u32(0);
        let is_zero = self.emit_bin(BinaryOperator::Equal, norm, zero);
        let neg_one = self.lit_u32(0xFFFF_FFFF);
        self.emit_select(is_zero, neg_one, clz)
    }

    /// Signed 32-bit bitfield extract (`s_bfe_i32` / `v_bfe_i32`) with all WGSL shifts `< 32`.
    pub(super) fn emit_bfe_i32(
        &mut self,
        src0_i: Handle<Expression>,
        offset: Handle<Expression>,
        width: Handle<Expression>,
    ) -> Handle<Expression> {
        if let (Expression::Literal(Literal::U32(off)), Expression::Literal(Literal::U32(w))) = (
            &self.func.expressions[offset],
            &self.func.expressions[width],
        ) {
            let (off, w) = (*off & 31, *w & 0x7F);
            if w == 0 {
                return self.lit_i32(0);
            }
            if off + w >= 32 {
                return if off == 0 {
                    src0_i
                } else {
                    let off_lit = self.lit_u32(off);
                    self.emit_bin(BinaryOperator::ShiftRight, src0_i, off_lit)
                };
            }
            let lsh = self.lit_u32(32 - (off + w));
            let rsh = self.lit_u32(32 - w);
            let shl = self.emit_bin(BinaryOperator::ShiftLeft, src0_i, lsh);
            return self.emit_bin(BinaryOperator::ShiftRight, shl, rsh);
        }
        let c32 = self.lit_u32(32);
        let mask31 = self.lit_u32(31);
        let zero_u = self.lit_u32(0);
        let zero_i = self.lit_i32(0);
        let sum = self.emit_bin(BinaryOperator::Add, offset, width);
        let is_wide = self.emit_bin(BinaryOperator::GreaterEqual, sum, c32);
        let is_zero = self.emit_bin(BinaryOperator::Equal, width, zero_u);
        let wide_val = self.emit_bin(BinaryOperator::ShiftRight, src0_i, offset);
        let lsh_raw = self.emit_bin(BinaryOperator::Subtract, c32, sum);
        let lsh = self.emit_bin(BinaryOperator::And, lsh_raw, mask31);
        let rsh_raw = self.emit_bin(BinaryOperator::Subtract, c32, width);
        let rsh = self.emit_bin(BinaryOperator::And, rsh_raw, mask31);
        let shl = self.emit_bin(BinaryOperator::ShiftLeft, src0_i, lsh);
        let narrow_val = self.emit_bin(BinaryOperator::ShiftRight, shl, rsh);
        let non_zero = self.emit_select(is_wide, wide_val, narrow_val);
        self.emit_select(is_zero, zero_i, non_zero)
    }

    /// IEEE-754 binary32 `frexp` exponent as `i32` (`0` for `0`, `Inf`, `NaN`; handles subnormals).
    pub(super) fn emit_frexp_exp_f32(&mut self, f: Handle<Expression>) -> Handle<Expression> {
        let bits = self.bitcast_f32_to_u32(f);
        let s23 = self.lit_u32(23);
        let exp_mask = self.lit_u32(0xFF);
        let mant_mask = self.lit_u32(0x007F_FFFF);
        let zero_u = self.lit_u32(0);
        let zero_i = self.lit_i32(0);
        let exp_sh = self.emit_bin(BinaryOperator::ShiftRight, bits, s23);
        let exp = self.emit_bin(BinaryOperator::And, exp_sh, exp_mask);
        let mant = self.emit_bin(BinaryOperator::And, bits, mant_mask);
        let exp_is_zero = self.emit_bin(BinaryOperator::Equal, exp, zero_u);
        let exp_is_max = self.emit_bin(BinaryOperator::Equal, exp, exp_mask);
        let mant_is_zero = self.emit_bin(BinaryOperator::Equal, mant, zero_u);
        let mant_nonzero = self.emit_bin(BinaryOperator::NotEqual, mant, zero_u);
        let is_zero_val = self.emit_bin(BinaryOperator::LogicalAnd, exp_is_zero, mant_is_zero);
        let is_special = self.emit_bin(BinaryOperator::LogicalOr, exp_is_max, is_zero_val);
        let is_subnormal = self.emit_bin(BinaryOperator::LogicalAnd, exp_is_zero, mant_nonzero);

        let exp_i = self.bitcast_u32_to_i32(exp);
        let bias = self.lit_i32(126);
        let norm_exp = self.emit_bin(BinaryOperator::Subtract, exp_i, bias);

        let clz = self.emit_expr(Expression::Math {
            fun: MathFunction::CountLeadingZeros,
            arg: mant,
            arg1: None,
            arg2: None,
            arg3: None,
        });
        let clz_i = self.bitcast_u32_to_i32(clz);
        let sub_base = self.lit_i32(-117);
        let sub_exp = self.emit_bin(BinaryOperator::Subtract, sub_base, clz_i);

        let finite_exp = self.emit_select(is_subnormal, sub_exp, norm_exp);
        self.emit_select(is_special, zero_i, finite_exp)
    }

    /// IEEE-754 binary32 `frexp` mantissa as `f32` in `(-1, -0.5] U [0.5, 1)` (preserves `0/Inf/NaN`).
    pub(super) fn emit_frexp_mant_f32(&mut self, f: Handle<Expression>) -> Handle<Expression> {
        let bits = self.bitcast_f32_to_u32(f);
        let s23 = self.lit_u32(23);
        let exp_mask = self.lit_u32(0xFF);
        let mant_mask = self.lit_u32(0x007F_FFFF);
        let sign_mask = self.lit_u32(0x8000_0000);
        let sign_mant_mask = self.lit_u32(0x807F_FFFF);
        let half_exp_bits = self.lit_u32(0x3F00_0000);
        let zero_u = self.lit_u32(0);
        let exp_sh = self.emit_bin(BinaryOperator::ShiftRight, bits, s23);
        let exp = self.emit_bin(BinaryOperator::And, exp_sh, exp_mask);
        let mant = self.emit_bin(BinaryOperator::And, bits, mant_mask);
        let exp_is_zero = self.emit_bin(BinaryOperator::Equal, exp, zero_u);
        let exp_is_max = self.emit_bin(BinaryOperator::Equal, exp, exp_mask);
        let mant_is_zero = self.emit_bin(BinaryOperator::Equal, mant, zero_u);
        let mant_nonzero = self.emit_bin(BinaryOperator::NotEqual, mant, zero_u);
        let is_zero_val = self.emit_bin(BinaryOperator::LogicalAnd, exp_is_zero, mant_is_zero);
        let is_special = self.emit_bin(BinaryOperator::LogicalOr, exp_is_max, is_zero_val);
        let is_subnormal = self.emit_bin(BinaryOperator::LogicalAnd, exp_is_zero, mant_nonzero);

        let norm_kept = self.emit_bin(BinaryOperator::And, bits, sign_mant_mask);
        let norm_bits = self.emit_bin(BinaryOperator::InclusiveOr, norm_kept, half_exp_bits);

        let clz = self.emit_expr(Expression::Math {
            fun: MathFunction::CountLeadingZeros,
            arg: mant,
            arg1: None,
            arg2: None,
            arg3: None,
        });
        let c8 = self.lit_u32(8);
        let mask31 = self.lit_u32(31);
        let sub_sh_raw = self.emit_bin(BinaryOperator::Subtract, clz, c8);
        let sub_sh = self.emit_bin(BinaryOperator::And, sub_sh_raw, mask31);
        let sub_m_sh = self.emit_bin(BinaryOperator::ShiftLeft, mant, sub_sh);
        let sub_m = self.emit_bin(BinaryOperator::And, sub_m_sh, mant_mask);
        let sign_bit = self.emit_bin(BinaryOperator::And, bits, sign_mask);
        let sub_s = self.emit_bin(BinaryOperator::InclusiveOr, sign_bit, half_exp_bits);
        let sub_bits = self.emit_bin(BinaryOperator::InclusiveOr, sub_s, sub_m);

        let finite_bits = self.emit_select(is_subnormal, sub_bits, norm_bits);
        let res_bits = self.emit_select(is_special, bits, finite_bits);
        self.bitcast_u32_to_f32(res_bits)
    }

    /// Evaluate any of the 16 IEEE-754 floating-point comparison condition codes (NaN-aware):
    ///   0=f, 1=lt, 2=eq, 3=le, 4=gt, 5=lg, 6=ge, 7=o,
    ///   8=u, 9=nge, 10=nlg, 11=ngt, 12=nle, 13=neq, 14=nlt, 15=tru
    pub(super) fn emit_float_cmp(
        &mut self,
        cc: u8,
        l: Handle<Expression>,
        r: Handle<Expression>,
    ) -> Handle<Expression> {
        match cc {
            0 => self.lit_bool(false),
            1 => self.emit_bin(BinaryOperator::Less, l, r),
            2 => self.emit_bin(BinaryOperator::Equal, l, r),
            3 => self.emit_bin(BinaryOperator::LessEqual, l, r),
            4 => self.emit_bin(BinaryOperator::Greater, l, r),
            5 => {
                let lt = self.emit_bin(BinaryOperator::Less, l, r);
                let gt = self.emit_bin(BinaryOperator::Greater, l, r);
                self.emit_bin(BinaryOperator::LogicalOr, lt, gt)
            }
            6 => self.emit_bin(BinaryOperator::GreaterEqual, l, r),
            7 => {
                let lo = self.emit_bin(BinaryOperator::Equal, l, l);
                let ro = self.emit_bin(BinaryOperator::Equal, r, r);
                self.emit_bin(BinaryOperator::LogicalAnd, lo, ro)
            }
            8 => {
                let lu = self.emit_bin(BinaryOperator::NotEqual, l, l);
                let ru = self.emit_bin(BinaryOperator::NotEqual, r, r);
                self.emit_bin(BinaryOperator::LogicalOr, lu, ru)
            }
            9 => {
                // nge: !(l >= r) — true when l < r or either operand is NaN
                let ge = self.emit_bin(BinaryOperator::GreaterEqual, l, r);
                self.emit_expr(Expression::Unary {
                    op: UnaryOperator::LogicalNot,
                    expr: ge,
                })
            }
            10 => {
                // nlg: !(l < r || l > r) — true when l == r or either operand is NaN
                let lt = self.emit_bin(BinaryOperator::Less, l, r);
                let gt = self.emit_bin(BinaryOperator::Greater, l, r);
                let lg = self.emit_bin(BinaryOperator::LogicalOr, lt, gt);
                self.emit_expr(Expression::Unary {
                    op: UnaryOperator::LogicalNot,
                    expr: lg,
                })
            }
            11 => {
                // ngt: !(l > r) — true when l <= r or either operand is NaN
                let gt = self.emit_bin(BinaryOperator::Greater, l, r);
                self.emit_expr(Expression::Unary {
                    op: UnaryOperator::LogicalNot,
                    expr: gt,
                })
            }
            12 => {
                // nle: !(l <= r) — true when l > r or either operand is NaN
                let le = self.emit_bin(BinaryOperator::LessEqual, l, r);
                self.emit_expr(Expression::Unary {
                    op: UnaryOperator::LogicalNot,
                    expr: le,
                })
            }
            13 => self.emit_bin(BinaryOperator::NotEqual, l, r),
            14 => {
                // nlt: !(l < r) — true when l >= r or either operand is NaN
                let lt = self.emit_bin(BinaryOperator::Less, l, r);
                self.emit_expr(Expression::Unary {
                    op: UnaryOperator::LogicalNot,
                    expr: lt,
                })
            }
            _ => self.lit_bool(true),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn translate_vopc(
        &mut self,
        op: u8,
        src0: u16,
        src1: u16,
        literal: Option<u32>,
        abs: u8,
        neg: u8,
        op_sel: u8,
        sdst_override: Option<u8>,
    ) -> bool {
        let cmp = match op {
            // f32 comparisons: 0x00..=0x0F (v_cmp_*_f32) and 0x10..=0x1F (v_cmpx_*_f32)
            0x00..=0x1F => {
                let cc = op & 0xF;
                let l = self.read_src_f32(src0, literal, (abs & 1) != 0, (neg & 1) != 0);
                let r = self.read_src_f32(src1, literal, (abs & 2) != 0, (neg & 2) != 0);
                self.emit_float_cmp(cc, l, r)
            }
            // f16 comparisons: GFX10.3 (0xC8..=0xCF, 0xD8..=0xDF, 0xE8..=0xEF, 0xF8..=0xFF)
            // plus legacy/compat 0x40..=0x5F
            0x40..=0x5F | 0xC8..=0xCF | 0xD8..=0xDF | 0xE8..=0xEF | 0xF8..=0xFF => {
                let cc = if op <= 0x5F {
                    op & 0xF
                } else if op >= 0xE8 {
                    8 + (op & 0x7)
                } else {
                    op & 0x7
                };
                let l = self.read_src_mixed_f16_or_f32(
                    src0,
                    literal,
                    true,
                    (op_sel & 1) != 0,
                    (abs & 1) != 0,
                    (neg & 1) != 0,
                );
                let r = self.read_src_mixed_f16_or_f32(
                    src1,
                    literal,
                    true,
                    (op_sel & 2) != 0,
                    (abs & 2) != 0,
                    (neg & 2) != 0,
                );
                self.emit_float_cmp(cc, l, r)
            }
            // i16 comparisons: GFX10.3 (0x89..=0x8E, 0x99..=0x9E) and compat (0x60..=0x67, 0x70..=0x77)
            0x60..=0x67 | 0x70..=0x77 | 0x89..=0x8E | 0x99..=0x9E => {
                let cc = op & 0x7;
                let s16 = self.lit_u32(16);
                let l_raw = self.read_src_i32(src0, literal);
                let l = if (op_sel & 1) != 0 {
                    self.emit_bin(BinaryOperator::ShiftRight, l_raw, s16)
                } else {
                    let shl = self.emit_bin(BinaryOperator::ShiftLeft, l_raw, s16);
                    self.emit_bin(BinaryOperator::ShiftRight, shl, s16)
                };
                let r_raw = self.read_src_i32(src1, literal);
                let r = if (op_sel & 2) != 0 {
                    self.emit_bin(BinaryOperator::ShiftRight, r_raw, s16)
                } else {
                    let shl = self.emit_bin(BinaryOperator::ShiftLeft, r_raw, s16);
                    self.emit_bin(BinaryOperator::ShiftRight, shl, s16)
                };
                self.emit_int_cmp(cc, l, r)
            }
            // u16 comparisons: GFX10.3 (0xA9..=0xAE, 0xB9..=0xBE) and compat (0x68..=0x6F, 0x78..=0x7F)
            0x68..=0x6F | 0x78..=0x7F | 0xA9..=0xAE | 0xB9..=0xBE => {
                let cc = op & 0x7;
                let s16 = self.lit_u32(16);
                let mask16 = self.lit_u32(0xFFFF);
                let l_raw = self.read_src_u32(src0, literal);
                let l = if (op_sel & 1) != 0 {
                    self.emit_bin(BinaryOperator::ShiftRight, l_raw, s16)
                } else {
                    self.emit_bin(BinaryOperator::And, l_raw, mask16)
                };
                let r_raw = self.read_src_u32(src1, literal);
                let r = if (op_sel & 2) != 0 {
                    self.emit_bin(BinaryOperator::ShiftRight, r_raw, s16)
                } else {
                    self.emit_bin(BinaryOperator::And, r_raw, mask16)
                };
                self.emit_int_cmp(cc, l, r)
            }
            // i32 comparisons: 0x80..=0x87 / 0x90..=0x97
            0x80..=0x87 | 0x90..=0x97 => {
                let cc = op & 0x7;
                let l = self.read_src_i32(src0, literal);
                let r = self.read_src_i32(src1, literal);
                self.emit_int_cmp(cc, l, r)
            }
            // i64 / u64 comparisons: 0xA0..=0xA7 / 0xB0..=0xB7 (i64) and 0xE0..=0xE7 / 0xF0..=0xF7 (u64)
            0xA0..=0xA7 | 0xB0..=0xB7 | 0xE0..=0xE7 | 0xF0..=0xF7 => {
                let cc = op & 0x7;
                let is_signed = op < 0xE0;
                let (l_lo, l_hi) = self.read_vsrc_pair(src0, literal);
                let (r_lo, r_hi) = self.read_vsrc_pair(src1, literal);
                self.emit_int64_cmp(cc, is_signed, l_lo, l_hi, r_lo, r_hi)
            }
            // u32 comparisons: 0xC0..=0xC7 / 0xD0..=0xD7
            0xC0..=0xC7 | 0xD0..=0xD7 => {
                let cc = op & 0x7;
                let l = self.read_src_u32(src0, literal);
                let r = self.read_src_u32(src1, literal);
                self.emit_int_cmp(cc, l, r)
            }
            // v_cmp_class_f32 / v_cmpx_class_f32: IEEE-754 class of src0 tested against the
            // src1 class mask (bits 0..9). Source modifiers act on the raw sign bit.
            0x88 | 0x98 => {
                let mut bits = self.read_src_u32(src0, literal);
                if (abs & 1) != 0 {
                    let clear_sign = self.lit_u32(0x7FFF_FFFF);
                    bits = self.emit_bin(BinaryOperator::And, bits, clear_sign);
                }
                if (neg & 1) != 0 {
                    let sign = self.lit_u32(0x8000_0000);
                    bits = self.emit_bin(BinaryOperator::ExclusiveOr, bits, sign);
                }
                let mask = self.read_src_u32(src1, literal);
                self.emit_f32_class_test(bits, mask)
            }
            // v_cmp_class_f16 / v_cmpx_class_f16: IEEE-754 binary16 class of src0 (respecting
            // op_sel[0], abs[0], neg[0]) tested against the 10-bit class mask in src1.
            0x8F | 0x9F => {
                let mut bits16 = if let Some(hbits) = Self::inline_f16_bits(src0) {
                    self.lit_u32(if (op_sel & 1) != 0 { 0 } else { hbits })
                } else {
                    let raw = self.read_src_u32(src0, literal);
                    if (op_sel & 1) != 0 {
                        let s16 = self.lit_u32(16);
                        self.emit_bin(BinaryOperator::ShiftRight, raw, s16)
                    } else {
                        let mask16 = self.lit_u32(0xFFFF);
                        self.emit_bin(BinaryOperator::And, raw, mask16)
                    }
                };
                if (abs & 1) != 0 {
                    let clear_sign = self.lit_u32(0x7FFF);
                    bits16 = self.emit_bin(BinaryOperator::And, bits16, clear_sign);
                }
                if (neg & 1) != 0 {
                    let sign = self.lit_u32(0x8000);
                    bits16 = self.emit_bin(BinaryOperator::ExclusiveOr, bits16, sign);
                }
                let mask = self.read_src_u32(src1, literal);
                self.emit_f16_class_test(bits16, mask)
            }
            _ => return false,
        };

        let is_cmpx = (op & 0x10) != 0;
        if is_cmpx {
            // GFX10.3 `v_cmpx_*` writes ONLY `EXEC` (`exec_mask &= cmp_bit`) and never writes
            // an SGPR destination (even in VOP3 `_e64` form where bits `[7:0]` encode `0`).
            if let Some(local) = self.exec_local {
                let old_exec = self.load_local(local);
                let cmp_bit = self.bool_to_u32(cmp);
                let new_exec = self.emit_bin(BinaryOperator::And, old_exec, cmp_bit);
                self.store_local(local, new_exec);
            }
        } else {
            match sdst_override {
                Some(sd) => self.store_lane_mask(sd, cmp),
                None => self.store_lane_mask(106, cmp),
            }
        }
        true
    }

    pub(super) fn emit_int_cmp(
        &mut self,
        cc: u8,
        left: Handle<Expression>,
        right: Handle<Expression>,
    ) -> Handle<Expression> {
        match cc {
            0 => self.lit_bool(false),
            1 => self.emit_expr(Expression::Binary {
                op: BinaryOperator::Less,
                left,
                right,
            }),
            2 => self.emit_expr(Expression::Binary {
                op: BinaryOperator::Equal,
                left,
                right,
            }),
            3 => self.emit_expr(Expression::Binary {
                op: BinaryOperator::LessEqual,
                left,
                right,
            }),
            4 => self.emit_expr(Expression::Binary {
                op: BinaryOperator::Greater,
                left,
                right,
            }),
            5 => self.emit_expr(Expression::Binary {
                op: BinaryOperator::NotEqual,
                left,
                right,
            }),
            6 => self.emit_expr(Expression::Binary {
                op: BinaryOperator::GreaterEqual,
                left,
                right,
            }),
            _ => self.lit_bool(true),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn translate_vop2(
        &mut self,
        op: u8,
        vdst: u8,
        src0: u16,
        src1: u16,
        cond_src: Option<u16>,
        literal: Option<u32>,
        omod: u8,
        clamp: bool,
        abs: u8,
        neg: u8,
        carry_sdst: Option<u8>,
    ) -> bool {
        let abs0 = (abs & 1) != 0;
        let neg0 = (neg & 1) != 0;
        let abs1 = (abs & 2) != 0;
        let neg1 = (neg & 2) != 0;

        match op {
            // v_cndmask_b32 vdst, src0, src1, cond (cond ? src1 : src0)
            // GFX10.3 VOP2 opcode 0x00 and 0x01 (and VOP3 0x100 / 0x101).
            0x00 | 0x01 => {
                let reject = self.read_src_f32(src0, literal, abs0, neg0);
                let accept = self.read_src_f32(src1, literal, abs1, neg1);
                let cond = match cond_src {
                    Some(106) | None => self.load_vcc(),
                    Some(csrc) if self.subgroups_active() => self.read_lane_mask_bit(csrc, literal),
                    Some(csrc) => {
                        let cu = self.read_src_u32(csrc, literal);
                        let zero = self.lit_u32(0);
                        self.emit_expr(Expression::Binary {
                            op: BinaryOperator::NotEqual,
                            left: cu,
                            right: zero,
                        })
                    }
                };
                let res = self.emit_expr(Expression::Select {
                    condition: cond,
                    accept,
                    reject,
                });
                self.store_vgpr_f32(vdst, res);
                true
            }
            // v_dot2c_f32_f16: vdst = dot(unpack(src0), unpack(src1)) + vdst
            0x02 => {
                let a = self.read_src_pk_f16(src0, literal, false, true, neg0, neg0);
                let b = self.read_src_pk_f16(src1, literal, false, true, neg1, neg1);
                let acc = self.load_vgpr_f32(vdst);
                let d = self.emit_expr(Expression::Math {
                    fun: MathFunction::Dot,
                    arg: a,
                    arg1: Some(b),
                    arg2: None,
                    arg3: None,
                });
                let sum = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Add,
                    left: d,
                    right: acc,
                });
                let out = self.apply_float_out_mods(sum, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_add_f32
            0x03 => {
                let l = self.read_src_f32(src0, literal, abs0, neg0);
                let r = self.read_src_f32(src1, literal, abs1, neg1);
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Add,
                    left: l,
                    right: r,
                });
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_sub_f32
            0x04 => {
                let l = self.read_src_f32(src0, literal, abs0, neg0);
                let r = self.read_src_f32(src1, literal, abs1, neg1);
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Subtract,
                    left: l,
                    right: r,
                });
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_subrev_f32: src1 - src0
            0x05 => {
                let l = self.read_src_f32(src0, literal, abs0, neg0);
                let r = self.read_src_f32(src1, literal, abs1, neg1);
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Subtract,
                    left: r,
                    right: l,
                });
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_fmac_legacy_f32 (0x06: 0 * Inf = 0 -> c) / v_fmac_f32 (0x2B): vdst = fma(src0, src1, vdst)
            0x06 | 0x2B => {
                let a = self.read_src_f32(src0, literal, abs0, neg0);
                let b = self.read_src_f32(src1, literal, abs1, neg1);
                let c = self.load_vgpr_f32(vdst);
                let raw = self.emit_expr(Expression::Math {
                    fun: MathFunction::Fma,
                    arg: a,
                    arg1: Some(b),
                    arg2: Some(c),
                    arg3: None,
                });
                let res = if op == 0x06 {
                    let zero = self.lit_f32(0.0);
                    let a_zero = self.emit_bin(BinaryOperator::Equal, a, zero);
                    let b_zero = self.emit_bin(BinaryOperator::Equal, b, zero);
                    let either_zero = self.emit_bin(BinaryOperator::LogicalOr, a_zero, b_zero);
                    self.emit_select(either_zero, c, raw)
                } else {
                    raw
                };
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_mul_legacy_f32 / v_mul_f32
            0x07 | 0x08 => {
                let l = self.read_src_f32(src0, literal, abs0, neg0);
                let r = self.read_src_f32(src1, literal, abs1, neg1);
                let prod = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Multiply,
                    left: l,
                    right: r,
                });
                let res = if op == 0x07 {
                    let zero = self.lit_f32(0.0);
                    let l_zero = self.emit_expr(Expression::Binary {
                        op: BinaryOperator::Equal,
                        left: l,
                        right: zero,
                    });
                    let r_zero = self.emit_expr(Expression::Binary {
                        op: BinaryOperator::Equal,
                        left: r,
                        right: zero,
                    });
                    let either_zero = self.emit_expr(Expression::Binary {
                        op: BinaryOperator::LogicalOr,
                        left: l_zero,
                        right: r_zero,
                    });
                    self.emit_expr(Expression::Select {
                        condition: either_zero,
                        accept: zero,
                        reject: prod,
                    })
                } else {
                    prod
                };
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_mul_i32_i24: sign-extend low 24 bits and multiply
            0x09 => {
                let l_raw = self.read_src_i32(src0, literal);
                let r_raw = self.read_src_i32(src1, literal);
                let sh8 = self.lit_u32(8);
                let l_sh = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::ShiftLeft,
                    left: l_raw,
                    right: sh8,
                });
                let l = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::ShiftRight,
                    left: l_sh,
                    right: sh8,
                });
                let r_sh = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::ShiftLeft,
                    left: r_raw,
                    right: sh8,
                });
                let r = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::ShiftRight,
                    left: r_sh,
                    right: sh8,
                });
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Multiply,
                    left: l,
                    right: r,
                });
                self.store_vgpr_i32(vdst, res);
                true
            }
            // v_mul_u32_u24: mask low 24 bits and multiply
            0x0B => {
                let l_raw = self.read_src_u32(src0, literal);
                let r_raw = self.read_src_u32(src1, literal);
                let mask24 = self.lit_u32(0x00FF_FFFF);
                let l = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::And,
                    left: l_raw,
                    right: mask24,
                });
                let r = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::And,
                    left: r_raw,
                    right: mask24,
                });
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Multiply,
                    left: l,
                    right: r,
                });
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_dot4c_i32_i8: vdst = sum_{k=0..4}(sext8(src0.b[k]) * sext8(src1.b[k])) + vdst
            0x0D => {
                let a = self.read_src_u32(src0, literal);
                let b = self.read_src_u32(src1, literal);
                let acc_f = self.load_vgpr_f32(vdst);
                let acc = self.bitcast_f32_to_i32(acc_f);
                let res = self.emit_dot4_i32_i8(a, b, acc, clamp);
                self.store_vgpr_i32(vdst, res);
                true
            }
            // v_dot8c_i32_i4: vdst = sum_{k=0..8}(sext4(src0.n[k]) * sext4(src1.n[k])) + vdst
            0x0E => {
                let a = self.read_src_u32(src0, literal);
                let b = self.read_src_u32(src1, literal);
                let acc_f = self.load_vgpr_f32(vdst);
                let acc = self.bitcast_f32_to_i32(acc_f);
                let res = self.emit_dot8_i32_i4(a, b, acc, clamp);
                self.store_vgpr_i32(vdst, res);
                true
            }
            // v_min_f32 / v_max_f32
            0x0F | 0x10 => {
                let l = self.read_src_f32(src0, literal, abs0, neg0);
                let r = self.read_src_f32(src1, literal, abs1, neg1);
                let fun = if op == 0x0F {
                    MathFunction::Min
                } else {
                    MathFunction::Max
                };
                let res = self.emit_expr(Expression::Math {
                    fun,
                    arg: l,
                    arg1: Some(r),
                    arg2: None,
                    arg3: None,
                });
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_min_i32 / v_max_i32
            0x11 | 0x12 => {
                let l = self.read_src_i32(src0, literal);
                let r = self.read_src_i32(src1, literal);
                let fun = if op == 0x11 {
                    MathFunction::Min
                } else {
                    MathFunction::Max
                };
                let res = self.emit_expr(Expression::Math {
                    fun,
                    arg: l,
                    arg1: Some(r),
                    arg2: None,
                    arg3: None,
                });
                self.store_vgpr_i32(vdst, res);
                true
            }
            // v_min_u32 / v_max_u32
            0x13 | 0x14 => {
                let l = self.read_src_u32(src0, literal);
                let r = self.read_src_u32(src1, literal);
                let fun = if op == 0x13 {
                    MathFunction::Min
                } else {
                    MathFunction::Max
                };
                let res = self.emit_expr(Expression::Math {
                    fun,
                    arg: l,
                    arg1: Some(r),
                    arg2: None,
                    arg3: None,
                });
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_mul_hi_i32_i24 / v_mul_hi_u32_u24: bits [47:32] of the 24x24-bit product
            0x0A | 0x0C => {
                let l_raw = self.read_src_u32(src0, literal);
                let r_raw = self.read_src_u32(src1, literal);
                let res = if op == 0x0C {
                    let mask24 = self.lit_u32(0x00FF_FFFF);
                    let l = self.emit_bin(BinaryOperator::And, l_raw, mask24);
                    let r = self.emit_bin(BinaryOperator::And, r_raw, mask24);
                    self.emit_mul_hi_u32(l, r)
                } else {
                    let sh8 = self.lit_u32(8);
                    let l_i = self.bitcast_u32_to_i32(l_raw);
                    let r_i = self.bitcast_u32_to_i32(r_raw);
                    let l_shl = self.emit_bin(BinaryOperator::ShiftLeft, l_i, sh8);
                    let r_shl = self.emit_bin(BinaryOperator::ShiftLeft, r_i, sh8);
                    let l_sext = self.emit_bin(BinaryOperator::ShiftRight, l_shl, sh8);
                    let r_sext = self.emit_bin(BinaryOperator::ShiftRight, r_shl, sh8);
                    let l = self.bitcast_i32_to_u32(l_sext);
                    let r = self.bitcast_i32_to_u32(r_sext);
                    self.emit_mul_hi_i32(l, r)
                };
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_lshrrev_b32 / v_lshlrev_b32: src1 >>/<< (src0 & 31)
            0x16 | 0x1A => {
                let sh_raw = self.read_src_u32(src0, literal);
                let val = self.read_src_u32(src1, literal);
                let mask = self.lit_u32(31);
                let sh = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::And,
                    left: sh_raw,
                    right: mask,
                });
                let bin = if op == 0x16 {
                    BinaryOperator::ShiftRight
                } else {
                    BinaryOperator::ShiftLeft
                };
                let res = self.emit_expr(Expression::Binary {
                    op: bin,
                    left: val,
                    right: sh,
                });
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_ashrrev_i32: i32(src1) >> (src0 & 31)
            0x18 => {
                let sh_raw = self.read_src_u32(src0, literal);
                let val = self.read_src_i32(src1, literal);
                let mask = self.lit_u32(31);
                let sh = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::And,
                    left: sh_raw,
                    right: mask,
                });
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::ShiftRight,
                    left: val,
                    right: sh,
                });
                self.store_vgpr_i32(vdst, res);
                true
            }
            // v_and_b32 / v_or_b32 / v_xor_b32
            0x1B..=0x1D => {
                let l = self.read_src_u32(src0, literal);
                let r = self.read_src_u32(src1, literal);
                let bin = match op {
                    0x1B => BinaryOperator::And,
                    0x1C => BinaryOperator::InclusiveOr,
                    _ => BinaryOperator::ExclusiveOr,
                };
                let res = self.emit_expr(Expression::Binary {
                    op: bin,
                    left: l,
                    right: r,
                });
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_xnor_b32: ~(src0 ^ src1)
            0x1E => {
                let l = self.read_src_u32(src0, literal);
                let r = self.read_src_u32(src1, literal);
                let x = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::ExclusiveOr,
                    left: l,
                    right: r,
                });
                let res = self.emit_expr(Expression::Unary {
                    op: UnaryOperator::BitwiseNot,
                    expr: x,
                });
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_mac_f32 (GFX10.1): vdst = src0 * src1 + vdst (unfused)
            0x1F => {
                let a = self.read_src_f32(src0, literal, abs0, neg0);
                let b = self.read_src_f32(src1, literal, abs1, neg1);
                let c = self.load_vgpr_f32(vdst);
                let prod = self.emit_bin(BinaryOperator::Multiply, a, b);
                let res = self.emit_bin(BinaryOperator::Add, prod, c);
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_madmk_f32 (GFX10.1): vdst = src0 * K + src1 (unfused, mandatory K literal)
            // v_madak_f32 (GFX10.1): vdst = src0 * src1 + K (unfused, mandatory K literal)
            // On GFX10, src0 == 0xFF legally reuses the mandatory trailing literal K.
            0x20 | 0x21 => {
                let a = self.read_src_f32(src0, literal, abs0, neg0);
                let b = self.read_src_f32(src1, literal, abs1, neg1);
                let k = self.lit_f32_from_bits(literal.unwrap_or(0));
                let res = if op == 0x20 {
                    let prod = self.emit_bin(BinaryOperator::Multiply, a, k);
                    self.emit_bin(BinaryOperator::Add, prod, b)
                } else {
                    let prod = self.emit_bin(BinaryOperator::Multiply, a, b);
                    self.emit_bin(BinaryOperator::Add, prod, k)
                };
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_add_co_ci_u32 / v_sub_co_ci_u32 / v_subrev_co_ci_u32:
            //   carry-in from VCC (VOP2) or src2 (VOP3B); carry/borrow-out to VCC or sdst.
            0x28..=0x2A => {
                let a = self.read_src_u32(src0, literal);
                let b = self.read_src_u32(src1, literal);
                let cin_bool = match cond_src {
                    Some(csrc) => self.read_lane_mask_bit(csrc, literal),
                    None => self.load_vcc(),
                };
                let cin = self.bool_to_u32(cin_bool);
                let (res, carry) = if op == 0x28 {
                    let s1 = self.emit_bin(BinaryOperator::Add, a, b);
                    let c1 = self.emit_bin(BinaryOperator::Less, s1, a);
                    let s2 = self.emit_bin(BinaryOperator::Add, s1, cin);
                    let c2 = self.emit_bin(BinaryOperator::Less, s2, s1);
                    let c = self.emit_bin(BinaryOperator::LogicalOr, c1, c2);
                    (s2, c)
                } else {
                    let (x, y) = if op == 0x29 { (a, b) } else { (b, a) };
                    let d1 = self.emit_bin(BinaryOperator::Subtract, x, y);
                    let b1 = self.emit_bin(BinaryOperator::Less, x, y);
                    let d2 = self.emit_bin(BinaryOperator::Subtract, d1, cin);
                    let b2 = self.emit_bin(BinaryOperator::Less, d1, cin);
                    let c = self.emit_bin(BinaryOperator::LogicalOr, b1, b2);
                    (d2, c)
                };
                self.store_vgpr_u32(vdst, res);
                self.store_lane_mask(carry_sdst.unwrap_or(106), carry);
                true
            }
            // v_add_nc_u32 / v_sub_nc_u32 / v_subrev_nc_u32
            0x25 | 0x26 | 0x27 => {
                let l = self.read_src_u32(src0, literal);
                let r = self.read_src_u32(src1, literal);
                let (left, right, bin) = match op {
                    0x25 => (l, r, BinaryOperator::Add),
                    0x26 => (l, r, BinaryOperator::Subtract),
                    _ => (r, l, BinaryOperator::Subtract),
                };
                let res = self.emit_expr(Expression::Binary {
                    op: bin,
                    left,
                    right,
                });
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_fmamk_f32: vdst = fma(src0, K, src1) (src0 == 0xFF reuses literal K)
            0x2C => {
                let a = self.read_src_f32(src0, literal, abs0, neg0);
                let k = self.lit_f32_from_bits(literal.unwrap_or(0));
                let c = self.read_src_f32(src1, literal, abs1, neg1);
                let res = self.emit_expr(Expression::Math {
                    fun: MathFunction::Fma,
                    arg: a,
                    arg1: Some(k),
                    arg2: Some(c),
                    arg3: None,
                });
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_fmaak_f32: vdst = fma(src0, src1, K) (src0 == 0xFF reuses literal K)
            0x2D => {
                let a = self.read_src_f32(src0, literal, abs0, neg0);
                let b = self.read_src_f32(src1, literal, abs1, neg1);
                let k = self.lit_f32_from_bits(literal.unwrap_or(0));
                let res = self.emit_expr(Expression::Math {
                    fun: MathFunction::Fma,
                    arg: a,
                    arg1: Some(b),
                    arg2: Some(k),
                    arg3: None,
                });
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_cvt_pkrtz_f16_f32: pack2x16float(vec2<f32>(src0, src1))
            0x2F => {
                let a_raw = self.read_src_f32(src0, literal, abs0, neg0);
                let b_raw = self.read_src_f32(src1, literal, abs1, neg1);
                let a = self.apply_float_out_mods(a_raw, omod, clamp);
                let b = self.apply_float_out_mods(b_raw, omod, clamp);
                let pair = self.emit_expr(Expression::Compose {
                    ty: self.types.vec2_f32_ty,
                    components: vec![a, b],
                });
                let packed = self.emit_expr(Expression::Math {
                    fun: MathFunction::Pack2x16float,
                    arg: pair,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                self.store_vgpr_u32(vdst, packed);
                true
            }
            // v_add_f16 / v_sub_f16 / v_subrev_f16 / v_mul_f16 (f32 math + pack2x16float, no `enable f16;`)
            0x32..=0x35 => {
                let a = self.read_src_mixed_f16_or_f32(src0, literal, true, false, abs0, neg0);
                let b = self.read_src_mixed_f16_or_f32(src1, literal, true, false, abs1, neg1);
                let (left, right, bin) = match op {
                    0x32 => (a, b, BinaryOperator::Add),
                    0x33 => (a, b, BinaryOperator::Subtract),
                    0x34 => (b, a, BinaryOperator::Subtract),
                    _ => (a, b, BinaryOperator::Multiply),
                };
                let res = self.emit_expr(Expression::Binary {
                    op: bin,
                    left,
                    right,
                });
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f16_lo(vdst, out);
                true
            }
            // v_fmac_f16: vdst.lo = fma(src0.lo, src1.lo, vdst.lo)
            0x36 => {
                let a = self.read_src_mixed_f16_or_f32(src0, literal, true, false, abs0, neg0);
                let b = self.read_src_mixed_f16_or_f32(src1, literal, true, false, abs1, neg1);
                let c = self.read_src_mixed_f16_or_f32(
                    256 + u16::from(vdst),
                    None,
                    true,
                    false,
                    false,
                    false,
                );
                let res = self.emit_expr(Expression::Math {
                    fun: MathFunction::Fma,
                    arg: a,
                    arg1: Some(b),
                    arg2: Some(c),
                    arg3: None,
                });
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f16_lo(vdst, out);
                true
            }
            // v_fmamk_f16: vdst.lo = fma(src0.lo, K_f16, src1.lo) (src0 == 0xFF reuses literal K)
            0x37 => {
                let a = self.read_src_mixed_f16_or_f32(src0, literal, true, false, abs0, neg0);
                let k = self.lit_f16_from_u32_lo(literal.unwrap_or(0));
                let c = self.read_src_mixed_f16_or_f32(src1, literal, true, false, abs1, neg1);
                let res = self.emit_expr(Expression::Math {
                    fun: MathFunction::Fma,
                    arg: a,
                    arg1: Some(k),
                    arg2: Some(c),
                    arg3: None,
                });
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f16_lo(vdst, out);
                true
            }
            // v_fmaak_f16: vdst.lo = fma(src0.lo, src1.lo, K_f16) (src0 == 0xFF reuses literal K)
            0x38 => {
                let a = self.read_src_mixed_f16_or_f32(src0, literal, true, false, abs0, neg0);
                let b = self.read_src_mixed_f16_or_f32(src1, literal, true, false, abs1, neg1);
                let k = self.lit_f16_from_u32_lo(literal.unwrap_or(0));
                let res = self.emit_expr(Expression::Math {
                    fun: MathFunction::Fma,
                    arg: a,
                    arg1: Some(b),
                    arg2: Some(k),
                    arg3: None,
                });
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f16_lo(vdst, out);
                true
            }
            // v_max_f16 / v_min_f16
            0x39 | 0x3A => {
                let a = self.read_src_mixed_f16_or_f32(src0, literal, true, false, abs0, neg0);
                let b = self.read_src_mixed_f16_or_f32(src1, literal, true, false, abs1, neg1);
                let fun = if op == 0x39 {
                    MathFunction::Max
                } else {
                    MathFunction::Min
                };
                let res = self.emit_expr(Expression::Math {
                    fun,
                    arg: a,
                    arg1: Some(b),
                    arg2: None,
                    arg3: None,
                });
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f16_lo(vdst, out);
                true
            }
            // v_ldexp_f16: vdst.lo = ldexp(f16(src0.lo), sext16(src1.lo))
            0x3B => {
                let mut a =
                    self.read_src_mixed_f16_or_f32(src0, literal, true, false, abs0, neg0);
                let exp_raw = self.read_src_i32(src1, literal);
                let sh16 = self.lit_u32(16);
                let exp_shl = self.emit_bin(BinaryOperator::ShiftLeft, exp_raw, sh16);
                let exp_i16 = self.emit_bin(BinaryOperator::ShiftRight, exp_shl, sh16);
                let lo_e = self.lit_i32(-64);
                let hi_e = self.lit_i32(64);
                let exp_clamped = self.emit_expr(Expression::Math {
                    fun: MathFunction::Clamp,
                    arg: exp_i16,
                    arg1: Some(lo_e),
                    arg2: Some(hi_e),
                    arg3: None,
                });
                if self.is_const_expr(a) && self.is_const_expr(exp_clamped) {
                    a = self.call_pg6_rt_f32(a);
                }
                let res = self.emit_expr(Expression::Math {
                    fun: MathFunction::Ldexp,
                    arg: a,
                    arg1: Some(exp_clamped),
                    arg2: None,
                    arg3: None,
                });
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f16_lo(vdst, out);
                true
            }
            // v_pk_fmac_f16: packed 2xf16 fma(src0, src1, vdst) via unpack2x16float/pack2x16float
            0x3C => {
                let a = self.read_src_pk_f16(src0, literal, false, true, neg0, neg0);
                let b = self.read_src_pk_f16(src1, literal, false, true, neg1, neg1);
                let c = self.read_src_pk_f16(
                    256 + u16::from(vdst),
                    None,
                    false,
                    true,
                    false,
                    false,
                );
                let mut res = self.emit_expr(Expression::Math {
                    fun: MathFunction::Fma,
                    arg: a,
                    arg1: Some(b),
                    arg2: Some(c),
                    arg3: None,
                });
                if clamp {
                    let z = self.lit_f32(0.0);
                    let o = self.lit_f32(1.0);
                    let lo = self.emit_expr(Expression::Splat {
                        size: VectorSize::Bi,
                        value: z,
                    });
                    let hi = self.emit_expr(Expression::Splat {
                        size: VectorSize::Bi,
                        value: o,
                    });
                    res = self.emit_expr(Expression::Math {
                        fun: MathFunction::Clamp,
                        arg: res,
                        arg1: Some(lo),
                        arg2: Some(hi),
                        arg3: None,
                    });
                }
                let packed = self.emit_expr(Expression::Math {
                    fun: MathFunction::Pack2x16float,
                    arg: res,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                self.store_vgpr_u32(vdst, packed);
                true
            }
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn translate_vop3(
        &mut self,
        op: u16,
        vdst: u8,
        sdst: Option<u8>,
        src0: u16,
        src1: u16,
        src2: u16,
        clamp: bool,
        omod: u8,
        abs: u8,
        neg: u8,
        op_sel: u8,
        literal: Option<u32>,
    ) -> bool {
        // VOPC promoted to VOP3 (0x000..=0x0FF)
        if op <= 0x0FF {
            let vopc_op = op as u8;
            // On GFX10.3 (RDNA2), `v_cmpx_*_e64` writes only `EXEC`; bits `[7:0]` are `0`
            // and never specify an SGPR destination.
            let sdst_override = if (vopc_op & 0x10) != 0 {
                None
            } else {
                Some(vdst)
            };
            return self.translate_vopc(
                vopc_op,
                src0,
                src1,
                literal,
                abs,
                neg,
                op_sel,
                sdst_override,
            );
        }
        // VOP2 promoted to VOP3 (0x100..=0x13F)
        if (0x100..=0x13F).contains(&op) {
            let v2_op = (op - 0x100) as u8;
            if vop2_is_madk(v2_op) {
                // *mk*/*ak* forms are VOP2-only (inline K literal); no VOP3 encoding exists.
                return false;
            }
            let cond = if matches!(v2_op, 0x00 | 0x01) || vop2_is_co_ci(v2_op) {
                Some(src2)
            } else {
                None
            };
            return self.translate_vop2(
                v2_op, vdst, src0, src1, cond, literal, omod, clamp, abs, neg, sdst,
            );
        }
        // VOP1 promoted to VOP3 (0x180..=0x1FF)
        if (0x180..=0x1FF).contains(&op) {
            let v1_op = (op - 0x180) as u8;
            return self.translate_vop1(
                v1_op,
                vdst,
                src0,
                literal,
                omod,
                clamp,
                (abs & 1) != 0,
                (neg & 1) != 0,
            );
        }

        let abs0 = (abs & 1) != 0;
        let neg0 = (neg & 1) != 0;
        let abs1 = (abs & 2) != 0;
        let neg1 = (neg & 2) != 0;
        let abs2 = (abs & 4) != 0;
        let neg2 = (neg & 4) != 0;

        match op {
            // v_mad_legacy_f32 (0x140: 0 * Inf = 0 -> c) / v_mad_f32 / v_fma_f32
            0x140 | 0x141 | 0x14B => {
                let a = self.read_src_f32(src0, literal, abs0, neg0);
                let b = self.read_src_f32(src1, literal, abs1, neg1);
                let c = self.read_src_f32(src2, literal, abs2, neg2);
                let raw = self.emit_expr(Expression::Math {
                    fun: MathFunction::Fma,
                    arg: a,
                    arg1: Some(b),
                    arg2: Some(c),
                    arg3: None,
                });
                let res = if op == 0x140 {
                    let zero = self.lit_f32(0.0);
                    let a_zero = self.emit_bin(BinaryOperator::Equal, a, zero);
                    let b_zero = self.emit_bin(BinaryOperator::Equal, b, zero);
                    let either_zero = self.emit_bin(BinaryOperator::LogicalOr, a_zero, b_zero);
                    self.emit_select(either_zero, c, raw)
                } else {
                    raw
                };
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_mad_i32_i24: sext24(src0) * sext24(src1) + src2
            0x142 => {
                let a_raw = self.read_src_i32(src0, literal);
                let b_raw = self.read_src_i32(src1, literal);
                let c = self.read_src_i32(src2, literal);
                let sh8 = self.lit_u32(8);
                let a_sh = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::ShiftLeft,
                    left: a_raw,
                    right: sh8,
                });
                let a = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::ShiftRight,
                    left: a_sh,
                    right: sh8,
                });
                let b_sh = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::ShiftLeft,
                    left: b_raw,
                    right: sh8,
                });
                let b = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::ShiftRight,
                    left: b_sh,
                    right: sh8,
                });
                let prod = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Multiply,
                    left: a,
                    right: b,
                });
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Add,
                    left: prod,
                    right: c,
                });
                self.store_vgpr_i32(vdst, res);
                true
            }
            // v_mad_u32_u24: (src0 & 0xFFFFFF) * (src1 & 0xFFFFFF) + src2
            0x143 => {
                let a_raw = self.read_src_u32(src0, literal);
                let b_raw = self.read_src_u32(src1, literal);
                let c = self.read_src_u32(src2, literal);
                let mask24 = self.lit_u32(0x00FF_FFFF);
                let a = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::And,
                    left: a_raw,
                    right: mask24,
                });
                let b = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::And,
                    left: b_raw,
                    right: mask24,
                });
                let prod = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Multiply,
                    left: a,
                    right: b,
                });
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Add,
                    left: prod,
                    right: c,
                });
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_cubeid_f32 (0x144), v_cubesc_f32 (0x145), v_cubetc_f32 (0x146), v_cubema_f32 (0x147):
            // Standard AMD GFX10.3 cubemap face/coordinate math on (x = src0, y = src1, z = src2).
            0x144..=0x147 => {
                let x = self.read_src_f32(src0, literal, abs0, neg0);
                let y = self.read_src_f32(src1, literal, abs1, neg1);
                let z = self.read_src_f32(src2, literal, abs2, neg2);
                let ax = self.emit_expr(Expression::Math {
                    fun: MathFunction::Abs,
                    arg: x,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let ay = self.emit_expr(Expression::Math {
                    fun: MathFunction::Abs,
                    arg: y,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let az = self.emit_expr(Expression::Math {
                    fun: MathFunction::Abs,
                    arg: z,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let az_ge_ax = self.emit_bin(BinaryOperator::GreaterEqual, az, ax);
                let az_ge_ay = self.emit_bin(BinaryOperator::GreaterEqual, az, ay);
                let z_major = self.emit_bin(BinaryOperator::LogicalAnd, az_ge_ax, az_ge_ay);
                let y_major = self.emit_bin(BinaryOperator::GreaterEqual, ay, ax);
                let zero = self.lit_f32(0.0);
                let res = match op {
                    // v_cubeid_f32: +X=0, -X=1, +Y=2, -Y=3, +Z=4, -Z=5
                    0x144 => {
                        let x_neg = self.emit_bin(BinaryOperator::Less, x, zero);
                        let y_neg = self.emit_bin(BinaryOperator::Less, y, zero);
                        let z_neg = self.emit_bin(BinaryOperator::Less, z, zero);
                        let f0 = self.lit_f32(0.0);
                        let f1 = self.lit_f32(1.0);
                        let f2 = self.lit_f32(2.0);
                        let f3 = self.lit_f32(3.0);
                        let f4 = self.lit_f32(4.0);
                        let f5 = self.lit_f32(5.0);
                        let x_id = self.emit_select(x_neg, f1, f0);
                        let y_id = self.emit_select(y_neg, f3, f2);
                        let z_id = self.emit_select(z_neg, f5, f4);
                        let xy_id = self.emit_select(y_major, y_id, x_id);
                        self.emit_select(z_major, z_id, xy_id)
                    }
                    // v_cubesc_f32: z_major -> (z<0 ? -x : x), y_major -> x, x_major -> (x<0 ? z : -z)
                    0x145 => {
                        let x_neg = self.emit_bin(BinaryOperator::Less, x, zero);
                        let z_neg = self.emit_bin(BinaryOperator::Less, z, zero);
                        let neg_x = self.emit_expr(Expression::Unary {
                            op: UnaryOperator::Negate,
                            expr: x,
                        });
                        let neg_z = self.emit_expr(Expression::Unary {
                            op: UnaryOperator::Negate,
                            expr: z,
                        });
                        let x_sc = self.emit_select(x_neg, z, neg_z);
                        let z_sc = self.emit_select(z_neg, neg_x, x);
                        let xy_sc = self.emit_select(y_major, x, x_sc);
                        self.emit_select(z_major, z_sc, xy_sc)
                    }
                    // v_cubetc_f32: z_major -> -y, y_major -> (y<0 ? -z : z), x_major -> -y
                    0x146 => {
                        let y_neg = self.emit_bin(BinaryOperator::Less, y, zero);
                        let neg_y = self.emit_expr(Expression::Unary {
                            op: UnaryOperator::Negate,
                            expr: y,
                        });
                        let neg_z = self.emit_expr(Expression::Unary {
                            op: UnaryOperator::Negate,
                            expr: z,
                        });
                        let y_tc = self.emit_select(y_neg, neg_z, z);
                        let xy_tc = self.emit_select(y_major, y_tc, neg_y);
                        self.emit_select(z_major, neg_y, xy_tc)
                    }
                    // v_cubema_f32: 2.0 * signed major axis
                    _ => {
                        let two = self.lit_f32(2.0);
                        let xy_ma = self.emit_select(y_major, y, x);
                        let ma = self.emit_select(z_major, z, xy_ma);
                        self.emit_bin(BinaryOperator::Multiply, two, ma)
                    }
                };
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_bfe_u32: unsigned bitfield extract (offset = src1[4:0], width = src2[4:0])
            0x148 => {
                let s0 = self.read_src_u32(src0, literal);
                let s1 = self.read_src_u32(src1, literal);
                let s2 = self.read_src_u32(src2, literal);
                let res = if let (
                    Expression::Literal(Literal::U32(off_raw)),
                    Expression::Literal(Literal::U32(w_raw)),
                ) = (&self.func.expressions[s1], &self.func.expressions[s2])
                {
                    let off = *off_raw & 31;
                    let w = *w_raw & 31;
                    if w == 0 {
                        self.lit_u32(0)
                    } else {
                        let shifted = if off == 0 {
                            s0
                        } else {
                            let off_lit = self.lit_u32(off);
                            self.emit_bin(BinaryOperator::ShiftRight, s0, off_lit)
                        };
                        if off + w >= 32 {
                            shifted
                        } else {
                            let mask = self.lit_u32((1u32 << w) - 1);
                            self.emit_bin(BinaryOperator::And, shifted, mask)
                        }
                    }
                } else {
                    let mask31 = self.lit_u32(31);
                    let offset = self.emit_bin(BinaryOperator::And, s1, mask31);
                    let width = self.emit_bin(BinaryOperator::And, s2, mask31);
                    let shifted = self.emit_bin(BinaryOperator::ShiftRight, s0, offset);
                    let one = self.lit_u32(1);
                    let one_shl = self.emit_bin(BinaryOperator::ShiftLeft, one, width);
                    let bit_mask = self.emit_bin(BinaryOperator::Subtract, one_shl, one);
                    let extracted = self.emit_bin(BinaryOperator::And, shifted, bit_mask);
                    let zero = self.lit_u32(0);
                    let is_zero = self.emit_bin(BinaryOperator::Equal, width, zero);
                    self.emit_select(is_zero, zero, extracted)
                };
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_bfe_i32: signed bitfield extract (offset = src1[4:0], width = src2[4:0])
            0x149 => {
                let s0_i = self.read_src_i32(src0, literal);
                let s1 = self.read_src_u32(src1, literal);
                let s2 = self.read_src_u32(src2, literal);
                let mask31 = self.lit_u32(31);
                let offset = self.emit_bin(BinaryOperator::And, s1, mask31);
                let width = self.emit_bin(BinaryOperator::And, s2, mask31);
                let res_i = self.emit_bfe_i32(s0_i, offset, width);
                self.store_vgpr_i32(vdst, res_i);
                true
            }
            // v_bfi_b32: (src0 & src1) | (~src0 & src2)
            0x14A => {
                let mask = self.read_src_u32(src0, literal);
                let a = self.read_src_u32(src1, literal);
                let b = self.read_src_u32(src2, literal);
                let nmask = self.emit_expr(Expression::Unary {
                    op: UnaryOperator::BitwiseNot,
                    expr: mask,
                });
                let lhs = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::And,
                    left: mask,
                    right: a,
                });
                let rhs = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::And,
                    left: nmask,
                    right: b,
                });
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::InclusiveOr,
                    left: lhs,
                    right: rhs,
                });
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_lerp_u8: per-byte average ((src0.b[k] + src1.b[k] + (src2.b[k] & 1)) >> 1)
            0x14D => {
                let a = self.read_src_u32(src0, literal);
                let b = self.read_src_u32(src1, literal);
                let c = self.read_src_u32(src2, literal);
                let mask_ff = self.lit_u32(0xFF);
                let one = self.lit_u32(1);
                let mut res = None;
                for k in 0..4u32 {
                    let sh = if k == 0 { None } else { Some(self.lit_u32(k * 8)) };
                    let a_k = match (k, sh) {
                        (0, _) => self.emit_bin(BinaryOperator::And, a, mask_ff),
                        (3, Some(sh)) => self.emit_bin(BinaryOperator::ShiftRight, a, sh),
                        (_, Some(sh)) => {
                            let tmp = self.emit_bin(BinaryOperator::ShiftRight, a, sh);
                            self.emit_bin(BinaryOperator::And, tmp, mask_ff)
                        }
                        _ => unreachable!(),
                    };
                    let b_k = match (k, sh) {
                        (0, _) => self.emit_bin(BinaryOperator::And, b, mask_ff),
                        (3, Some(sh)) => self.emit_bin(BinaryOperator::ShiftRight, b, sh),
                        (_, Some(sh)) => {
                            let tmp = self.emit_bin(BinaryOperator::ShiftRight, b, sh);
                            self.emit_bin(BinaryOperator::And, tmp, mask_ff)
                        }
                        _ => unreachable!(),
                    };
                    let c_k = match sh {
                        None => self.emit_bin(BinaryOperator::And, c, one),
                        Some(sh) => {
                            let tmp = self.emit_bin(BinaryOperator::ShiftRight, c, sh);
                            self.emit_bin(BinaryOperator::And, tmp, one)
                        }
                    };
                    let ab = self.emit_bin(BinaryOperator::Add, a_k, b_k);
                    let abc = self.emit_bin(BinaryOperator::Add, ab, c_k);
                    // a_k <= 255, b_k <= 255, c_k <= 1 => (a_k + b_k + c_k) >> 1 <= 255 (no & 0xFF needed).
                    let avg = self.emit_bin(BinaryOperator::ShiftRight, abc, one);
                    let placed = match sh {
                        None => avg,
                        Some(sh) => self.emit_bin(BinaryOperator::ShiftLeft, avg, sh),
                    };
                    res = Some(match res {
                        None => placed,
                        Some(acc) => self.emit_bin(BinaryOperator::InclusiveOr, acc, placed),
                    });
                }
                if let Some(out) = res {
                    self.store_vgpr_u32(vdst, out);
                }
                true
            }
            // v_alignbit_b32 (0x14E) / v_alignbyte_b32 (0x14F):
            //   funnel shift right of (src0:src1) by (src2 & 31) bits or ((src2 & 3) * 8) bits
            0x14E | 0x14F => {
                let hi = self.read_src_u32(src0, literal);
                let mut lo = self.read_src_u32(src1, literal);
                // On RDNA2 these VOP3 source modifiers operate on the sign
                // bit even though alignment treats the operand as raw bits.
                if abs1 {
                    let mask = self.lit_u32(0x7fff_ffff);
                    lo = self.emit_bin(BinaryOperator::And, lo, mask);
                }
                if neg1 {
                    let sign = self.lit_u32(0x8000_0000);
                    lo = self.emit_bin(BinaryOperator::ExclusiveOr, lo, sign);
                }
                let sh_raw = self.read_src_u32(src2, literal);
                let mask31 = self.lit_u32(31);
                let sh = if op == 0x14E {
                    self.emit_bin(BinaryOperator::And, sh_raw, mask31)
                } else {
                    let mask3 = self.lit_u32(3);
                    let sh3 = self.lit_u32(3);
                    let bytes = self.emit_bin(BinaryOperator::And, sh_raw, mask3);
                    self.emit_bin(BinaryOperator::ShiftLeft, bytes, sh3)
                };
                let res = if let Expression::Literal(Literal::U32(s)) = self.func.expressions[sh] {
                    let s = s & 31;
                    if s == 0 {
                        lo
                    } else {
                        let inv_lit = self.lit_u32(32 - s);
                        let hi_part = self.emit_bin(BinaryOperator::ShiftLeft, hi, inv_lit);
                        let lo_part = self.emit_bin(BinaryOperator::ShiftRight, lo, sh);
                        self.emit_bin(BinaryOperator::InclusiveOr, hi_part, lo_part)
                    }
                } else {
                    let zero = self.lit_u32(0);
                    let is_zero = self.emit_bin(BinaryOperator::Equal, sh, zero);
                    let c32 = self.lit_u32(32);
                    let inv_sh_raw = self.emit_bin(BinaryOperator::Subtract, c32, sh);
                    let inv_sh = self.emit_bin(BinaryOperator::And, inv_sh_raw, mask31);
                    let hi_part = self.emit_bin(BinaryOperator::ShiftLeft, hi, inv_sh);
                    let lo_part = self.emit_bin(BinaryOperator::ShiftRight, lo, sh);
                    let shifted = self.emit_bin(BinaryOperator::InclusiveOr, hi_part, lo_part);
                    self.emit_select(is_zero, lo, shifted)
                };
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_min3_f32 / v_max3_f32
            0x151 | 0x154 => {
                let a = self.read_src_f32(src0, literal, abs0, neg0);
                let b = self.read_src_f32(src1, literal, abs1, neg1);
                let c = self.read_src_f32(src2, literal, abs2, neg2);
                let fun = if op == 0x151 {
                    MathFunction::Min
                } else {
                    MathFunction::Max
                };
                let ab = self.emit_expr(Expression::Math {
                    fun,
                    arg: a,
                    arg1: Some(b),
                    arg2: None,
                    arg3: None,
                });
                let res = self.emit_expr(Expression::Math {
                    fun,
                    arg: ab,
                    arg1: Some(c),
                    arg2: None,
                    arg3: None,
                });
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_med3_f32: clamp(a, min(b, c), max(b, c))
            0x157 => {
                let a = self.read_src_f32(src0, literal, abs0, neg0);
                let b = self.read_src_f32(src1, literal, abs1, neg1);
                let c = self.read_src_f32(src2, literal, abs2, neg2);
                let lo = self.emit_expr(Expression::Math {
                    fun: MathFunction::Min,
                    arg: b,
                    arg1: Some(c),
                    arg2: None,
                    arg3: None,
                });
                let hi = self.emit_expr(Expression::Math {
                    fun: MathFunction::Max,
                    arg: b,
                    arg1: Some(c),
                    arg2: None,
                    arg3: None,
                });
                let res = self.emit_expr(Expression::Math {
                    fun: MathFunction::Clamp,
                    arg: a,
                    arg1: Some(lo),
                    arg2: Some(hi),
                    arg3: None,
                });
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_min3_i32 / v_max3_i32 / v_med3_i32
            0x152 | 0x155 | 0x158 => {
                let a = self.read_src_i32(src0, literal);
                let b = self.read_src_i32(src1, literal);
                let c = self.read_src_i32(src2, literal);
                let res = if op == 0x158 {
                    let lo = self.emit_expr(Expression::Math {
                        fun: MathFunction::Min,
                        arg: b,
                        arg1: Some(c),
                        arg2: None,
                        arg3: None,
                    });
                    let hi = self.emit_expr(Expression::Math {
                        fun: MathFunction::Max,
                        arg: b,
                        arg1: Some(c),
                        arg2: None,
                        arg3: None,
                    });
                    self.emit_expr(Expression::Math {
                        fun: MathFunction::Clamp,
                        arg: a,
                        arg1: Some(lo),
                        arg2: Some(hi),
                        arg3: None,
                    })
                } else {
                    let fun = if op == 0x152 {
                        MathFunction::Min
                    } else {
                        MathFunction::Max
                    };
                    let ab = self.emit_expr(Expression::Math {
                        fun,
                        arg: a,
                        arg1: Some(b),
                        arg2: None,
                        arg3: None,
                    });
                    self.emit_expr(Expression::Math {
                        fun,
                        arg: ab,
                        arg1: Some(c),
                        arg2: None,
                        arg3: None,
                    })
                };
                self.store_vgpr_i32(vdst, res);
                true
            }
            // v_min3_u32 / v_max3_u32 / v_med3_u32
            0x153 | 0x156 | 0x159 => {
                let a = self.read_src_u32(src0, literal);
                let b = self.read_src_u32(src1, literal);
                let c = self.read_src_u32(src2, literal);
                let res = if op == 0x159 {
                    let lo = self.emit_expr(Expression::Math {
                        fun: MathFunction::Min,
                        arg: b,
                        arg1: Some(c),
                        arg2: None,
                        arg3: None,
                    });
                    let hi = self.emit_expr(Expression::Math {
                        fun: MathFunction::Max,
                        arg: b,
                        arg1: Some(c),
                        arg2: None,
                        arg3: None,
                    });
                    self.emit_expr(Expression::Math {
                        fun: MathFunction::Clamp,
                        arg: a,
                        arg1: Some(lo),
                        arg2: Some(hi),
                        arg3: None,
                    })
                } else {
                    let fun = if op == 0x153 {
                        MathFunction::Min
                    } else {
                        MathFunction::Max
                    };
                    let ab = self.emit_expr(Expression::Math {
                        fun,
                        arg: a,
                        arg1: Some(b),
                        arg2: None,
                        arg3: None,
                    });
                    self.emit_expr(Expression::Math {
                        fun,
                        arg: ab,
                        arg1: Some(c),
                        arg2: None,
                        arg3: None,
                    })
                };
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_sad_u8 (0x15A) / v_sad_hi_u8 (0x15B) / v_msad_u8 (0x165):
            //   sum of absolute differences over 4 unsigned bytes + src2 (shifted <<16 for sad_hi)
            0x15A | 0x15B | 0x165 => {
                let a = self.read_src_u32(src0, literal);
                let b = self.read_src_u32(src1, literal);
                let c = self.read_src_u32(src2, literal);
                let mask_ff = self.lit_u32(0xFF);
                let zero = if op == 0x165 {
                    Some(self.lit_u32(0))
                } else {
                    None
                };
                let mut acc = None;
                for k in 0..4u32 {
                    let sh = if k == 0 { None } else { Some(self.lit_u32(k * 8)) };
                    let a_k = match (k, sh) {
                        (0, _) => self.emit_bin(BinaryOperator::And, a, mask_ff),
                        (3, Some(sh)) => self.emit_bin(BinaryOperator::ShiftRight, a, sh),
                        (_, Some(sh)) => {
                            let tmp = self.emit_bin(BinaryOperator::ShiftRight, a, sh);
                            self.emit_bin(BinaryOperator::And, tmp, mask_ff)
                        }
                        _ => unreachable!(),
                    };
                    let b_k = match (k, sh) {
                        (0, _) => self.emit_bin(BinaryOperator::And, b, mask_ff),
                        (3, Some(sh)) => self.emit_bin(BinaryOperator::ShiftRight, b, sh),
                        (_, Some(sh)) => {
                            let tmp = self.emit_bin(BinaryOperator::ShiftRight, b, sh);
                            self.emit_bin(BinaryOperator::And, tmp, mask_ff)
                        }
                        _ => unreachable!(),
                    };
                    let a_ge_b = self.emit_bin(BinaryOperator::GreaterEqual, a_k, b_k);
                    let ab = self.emit_bin(BinaryOperator::Subtract, a_k, b_k);
                    let ba = self.emit_bin(BinaryOperator::Subtract, b_k, a_k);
                    let diff = self.emit_select(a_ge_b, ab, ba);
                    let term = if let Some(z) = zero {
                        let b_zero = self.emit_bin(BinaryOperator::Equal, b_k, z);
                        self.emit_select(b_zero, z, diff)
                    } else {
                        diff
                    };
                    acc = Some(match acc {
                        None => term,
                        Some(prev) => self.emit_bin(BinaryOperator::Add, prev, term),
                    });
                }
                let acc = acc.unwrap_or_else(|| self.lit_u32(0));
                let sad = if op == 0x15B {
                    let sh16 = self.lit_u32(16);
                    self.emit_bin(BinaryOperator::ShiftLeft, acc, sh16)
                } else {
                    acc
                };
                let res = self.emit_add_sat_u32(sad, c, clamp);
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_sad_u16: |a.lo - b.lo| + |a.hi - b.hi| + c
            0x15C => {
                let a = self.read_src_u32(src0, literal);
                let b = self.read_src_u32(src1, literal);
                let c = self.read_src_u32(src2, literal);
                let mask16 = self.lit_u32(0xFFFF);
                let sh16 = self.lit_u32(16);
                let a0 = self.emit_bin(BinaryOperator::And, a, mask16);
                let b0 = self.emit_bin(BinaryOperator::And, b, mask16);
                let a1 = self.emit_bin(BinaryOperator::ShiftRight, a, sh16);
                let b1 = self.emit_bin(BinaryOperator::ShiftRight, b, sh16);
                let ge0 = self.emit_bin(BinaryOperator::GreaterEqual, a0, b0);
                let ab0 = self.emit_bin(BinaryOperator::Subtract, a0, b0);
                let ba0 = self.emit_bin(BinaryOperator::Subtract, b0, a0);
                let d0 = self.emit_select(ge0, ab0, ba0);
                let ge1 = self.emit_bin(BinaryOperator::GreaterEqual, a1, b1);
                let ab1 = self.emit_bin(BinaryOperator::Subtract, a1, b1);
                let ba1 = self.emit_bin(BinaryOperator::Subtract, b1, a1);
                let d1 = self.emit_select(ge1, ab1, ba1);
                let sad = self.emit_bin(BinaryOperator::Add, d0, d1);
                let res = self.emit_add_sat_u32(sad, c, clamp);
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_sad_u32: |src0 - src1| + src2
            0x15D => {
                let a = self.read_src_u32(src0, literal);
                let b = self.read_src_u32(src1, literal);
                let c = self.read_src_u32(src2, literal);
                let ge = self.emit_bin(BinaryOperator::GreaterEqual, a, b);
                let ab = self.emit_bin(BinaryOperator::Subtract, a, b);
                let ba = self.emit_bin(BinaryOperator::Subtract, b, a);
                let diff = self.emit_select(ge, ab, ba);
                let res = self.emit_add_sat_u32(diff, c, clamp);
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_cvt_pk_u8_f32: clamp f32 src0 to [0, 255] (NaN -> 0), convert to u8, pack into byte (src1 & 3) of src2
            0x15E => {
                let f = self.read_src_f32(src0, literal, abs0, neg0);
                let safe = self.emit_sanitize_nan_f32(f);
                let lo = self.lit_f32(0.0);
                let hi = self.lit_f32(255.0);
                let clamped = self.emit_expr(Expression::Math {
                    fun: MathFunction::Clamp,
                    arg: safe,
                    arg1: Some(lo),
                    arg2: Some(hi),
                    arg3: None,
                });
                let u_raw = self.emit_expr(Expression::As {
                    expr: clamped,
                    kind: ScalarKind::Uint,
                    convert: Some(4),
                });
                let mask_ff = self.lit_u32(0xFF);
                let byte_val = self.emit_bin(BinaryOperator::And, u_raw, mask_ff);
                let s1 = self.read_src_u32(src1, literal);
                let mask3 = self.lit_u32(3);
                let byte_idx = self.emit_bin(BinaryOperator::And, s1, mask3);
                let sh3 = self.lit_u32(3);
                let shift = self.emit_bin(BinaryOperator::ShiftLeft, byte_idx, sh3);
                let shifted_byte = self.emit_bin(BinaryOperator::ShiftLeft, byte_val, shift);
                let byte_mask = self.emit_bin(BinaryOperator::ShiftLeft, mask_ff, shift);
                let inv_mask = self.emit_bit_not(byte_mask);
                let s2 = self.read_src_u32(src2, literal);
                let cleared = self.emit_bin(BinaryOperator::And, s2, inv_mask);
                let res = self.emit_bin(BinaryOperator::InclusiveOr, cleared, shifted_byte);
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_div_fixup_f32: IEEE-754 float division completion (src0 = pre-quotient, src1 = den, src2 = num)
            0x15F => {
                let den = self.read_src_f32(src1, literal, abs1, neg1);
                let num = self.read_src_f32(src2, literal, abs2, neg2);
                let res = self.emit_bin(BinaryOperator::Divide, num, den);
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_div_fmas_f32: fma(src0, src1, src2) * (vcc ? 2^32 : 1.0)
            0x163 => {
                let a = self.read_src_f32(src0, literal, abs0, neg0);
                let b = self.read_src_f32(src1, literal, abs1, neg1);
                let c = self.read_src_f32(src2, literal, abs2, neg2);
                let mut res = self.emit_expr(Expression::Math {
                    fun: MathFunction::Fma,
                    arg: a,
                    arg1: Some(b),
                    arg2: Some(c),
                    arg3: None,
                });
                if self.vcc_local.is_some() {
                    let vcc = self.load_vcc();
                    let scale_hi = self.lit_f32(4_294_967_296.0);
                    let scale_one = self.lit_f32(1.0);
                    let scale = self.emit_select(vcc, scale_hi, scale_one);
                    res = self.emit_bin(BinaryOperator::Multiply, res, scale);
                }
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_mul_lo_u32
            0x169 => {
                let a = self.read_src_u32(src0, literal);
                let b = self.read_src_u32(src1, literal);
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Multiply,
                    left: a,
                    right: b,
                });
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_div_scale_f32 (VOP3B): pass-through operand with unscaled carry flag (sdst = 0)
            0x16D => {
                let a = self.read_src_f32(src0, literal, abs0, neg0);
                self.store_vgpr_f32(vdst, a);
                if let Some(sd) = sdst {
                    let f = self.lit_bool(false);
                    self.store_lane_mask(sd, f);
                }
                true
            }
            // v_add_co_u32 / v_sub_co_u32 / v_subrev_co_u32 (VOP3B with carry-out in sdst)
            0x30F | 0x310 | 0x319 => {
                let a = self.read_src_u32(src0, literal);
                let b = self.read_src_u32(src1, literal);
                let (res, carry) = match op {
                    0x30F => {
                        let sum = self.emit_expr(Expression::Binary {
                            op: BinaryOperator::Add,
                            left: a,
                            right: b,
                        });
                        let c = self.emit_expr(Expression::Binary {
                            op: BinaryOperator::Less,
                            left: sum,
                            right: a,
                        });
                        (sum, c)
                    }
                    0x310 => {
                        let diff = self.emit_expr(Expression::Binary {
                            op: BinaryOperator::Subtract,
                            left: a,
                            right: b,
                        });
                        let c = self.emit_expr(Expression::Binary {
                            op: BinaryOperator::Less,
                            left: a,
                            right: b,
                        });
                        (diff, c)
                    }
                    _ => {
                        let diff = self.emit_expr(Expression::Binary {
                            op: BinaryOperator::Subtract,
                            left: b,
                            right: a,
                        });
                        let c = self.emit_expr(Expression::Binary {
                            op: BinaryOperator::Less,
                            left: b,
                            right: a,
                        });
                        (diff, c)
                    }
                };
                self.store_vgpr_u32(vdst, res);
                if let Some(sd) = sdst {
                    self.store_lane_mask(sd, carry);
                }
                true
            }
            // v_pack_b32_f16: pack selected f16 half of src0 into [15:0] and src1 into [31:16],
            // applying per-source op_sel, abs (clear bit 15), and neg (flip bit 15) bit-exactly.
            0x311 => {
                let read_f16_bits =
                    |this: &mut Self, src: u16, hi_half: bool, abs_m: bool, neg_m: bool| {
                        if let Some(mut bits) = Self::inline_f16_bits(src) {
                            if abs_m {
                                bits &= 0x7FFF;
                            }
                            if neg_m {
                                bits ^= 0x8000;
                            }
                            this.lit_u32(bits)
                        } else {
                            let mut bits = this.read_src_u16_half(src, literal, hi_half);
                            if abs_m {
                                let mask = this.lit_u32(0x7FFF);
                                bits = this.emit_bin(BinaryOperator::And, bits, mask);
                            }
                            if neg_m {
                                let sign = this.lit_u32(0x8000);
                                bits = this.emit_bin(BinaryOperator::ExclusiveOr, bits, sign);
                            }
                            bits
                        }
                    };
                let lo = read_f16_bits(self, src0, (op_sel & 1) != 0, abs0, neg0);
                let hi = read_f16_bits(self, src1, (op_sel & 2) != 0, abs1, neg1);
                self.pack_u16_pair_and_store(vdst, lo, hi);
                true
            }
            // v_mul_hi_u32 / v_mul_hi_i32: exact high 32 bits of the 32x32 product (u32-only WGSL)
            0x16A | 0x16C => {
                let a = self.read_src_u32(src0, literal);
                let b = self.read_src_u32(src1, literal);
                let res = if op == 0x16A {
                    self.emit_mul_hi_u32(a, b)
                } else {
                    self.emit_mul_hi_i32(a, b)
                };
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_xor3_b32: src0 ^ src1 ^ src2 (GFX10.3 VOP3 0x178)
            0x178 => {
                let a = self.read_src_u32(src0, literal);
                let b = self.read_src_u32(src1, literal);
                let c = self.read_src_u32(src2, literal);
                let ab = self.emit_bin(BinaryOperator::ExclusiveOr, a, b);
                let res = self.emit_bin(BinaryOperator::ExclusiveOr, ab, c);
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_lshlrev_b64 / v_lshrrev_b64 / v_ashrrev_i64:
            //   vdst[0:1] = src1[0:1] <</>>/>>> (src0 & 63) on u32 register pairs
            0x2FF..=0x301 => {
                let amount = self.read_src_u32(src0, literal);
                let (lo, hi) = self.read_vsrc_pair(src1, literal);
                let kind = match op {
                    0x2FF => Shift64Kind::Left,
                    0x300 => Shift64Kind::LogicalRight,
                    _ => Shift64Kind::ArithmeticRight,
                };
                let (rlo, rhi) = self.emit_shift64(kind, lo, hi, amount);
                self.store_vgpr_u32(vdst, rlo);
                if vdst < 255 {
                    self.store_vgpr_u32(vdst + 1, rhi);
                }
                true
            }
            // GFX10.3 16-bit integer 2-operand VOP3 ALU:
            //   v_add_nc_u16 (0x303), v_sub_nc_u16 (0x304), v_mul_lo_u16 (0x305),
            //   v_max_u16 (0x309), v_max_i16 (0x30A), v_min_u16 (0x30B), v_min_i16 (0x30C),
            //   v_add_nc_i16 (0x30D), v_sub_nc_i16 (0x30E),
            //   v_lshlrev_b16 (0x314), v_lshrrev_b16 (0x315), v_ashrrev_i16 (0x316)
            0x303..=0x305 | 0x309..=0x30E | 0x314..=0x316 => {
                self.emit_vop3_int16_alu(op, vdst, src0, src1, clamp, op_sel, literal);
                true
            }
            // v_mad_u16: u16(src0) * u16(src1) + u16(src2) with op_sel & optional u16 saturation clamp
            0x340 => {
                let a = self.read_src_u16_half(src0, literal, (op_sel & 1) != 0);
                let b = self.read_src_u16_half(src1, literal, (op_sel & 2) != 0);
                let c = self.read_src_u16_half(src2, literal, (op_sel & 4) != 0);
                let prod = self.emit_bin(BinaryOperator::Multiply, a, b);
                let mut res = self.emit_bin(BinaryOperator::Add, prod, c);
                if clamp {
                    let max_u16 = self.lit_u32(0xFFFF);
                    res = self.emit_expr(Expression::Math {
                        fun: MathFunction::Min,
                        arg: res,
                        arg1: Some(max_u16),
                        arg2: None,
                        arg3: None,
                    });
                }
                if (op_sel & 8) != 0 {
                    self.store_vgpr_u16_hi(vdst, res);
                } else {
                    self.store_vgpr_u16_lo(vdst, res);
                }
                true
            }
            // v_interp_p1ll_f16 (0x342), v_interp_p1lv_f16 (0x343), v_interp_p2_f16 (0x35A):
            // GFX10.3 VOP3 16-bit fragment attribute interpolation.
            // src0 packs {high[8], attrchan[7:6], attr[5:0]}; op_sel[3] selects dst lo/hi f16 half on p2.
            0x342 | 0x343 | 0x35A => {
                if self.stage != ShaderStage::Fragment {
                    return false;
                }
                let Some(arg_idx) = self.frag_in_arg else {
                    return false;
                };
                let (attr, attrchan, high) = decode_vop3_interp_attr(src0);
                let clamped_attr = attr % MAX_INTER_STAGE_LOCATIONS;
                let chan = attrchan & 0x3;
                let Some(&member_idx) = self.frag_attr_member_index.get(&clamped_attr) else {
                    return false;
                };
                let frag_in = self.raw_expr(Expression::FunctionArgument(arg_idx));
                let attr_vec = self.emit_expr(Expression::AccessIndex {
                    base: frag_in,
                    index: member_idx,
                });
                let comp = self.emit_expr(Expression::AccessIndex {
                    base: attr_vec,
                    index: u32::from(chan),
                });
                let val = if high {
                    let bits = self.bitcast_f32_to_u32(comp);
                    let pair = self.emit_expr(Expression::Math {
                        fun: MathFunction::Unpack2x16float,
                        arg: bits,
                        arg1: None,
                        arg2: None,
                        arg3: None,
                    });
                    self.emit_expr(Expression::AccessIndex {
                        base: pair,
                        index: 1,
                    })
                } else if self
                    .frag_attr_f16_high_channels
                    .contains(&(clamped_attr, chan))
                {
                    let bits = self.bitcast_f32_to_u32(comp);
                    let pair = self.emit_expr(Expression::Math {
                        fun: MathFunction::Unpack2x16float,
                        arg: bits,
                        arg1: None,
                        arg2: None,
                        arg3: None,
                    });
                    self.emit_expr(Expression::AccessIndex {
                        base: pair,
                        index: 0,
                    })
                } else {
                    comp
                };
                let out = self.apply_float_out_mods(val, omod, clamp);
                if op == 0x35A {
                    if (op_sel & 0x8) != 0 {
                        self.store_vgpr_f16_hi(vdst, out);
                    } else {
                        self.store_vgpr_f16_lo(vdst, out);
                    }
                } else {
                    self.store_vgpr_f32(vdst, out);
                }
                true
            }
            // v_perm_b32: byte permute over 8-byte concat (src0=bytes[4..7], src1=bytes[0..3]) via src2
            0x344 => {
                let s0 = self.read_src_u32(src0, literal);
                let s1 = self.read_src_u32(src1, literal);
                let s2 = self.read_src_u32(src2, literal);
                let res = if let (
                    Expression::Literal(Literal::U32(v0)),
                    Expression::Literal(Literal::U32(v1)),
                    Expression::Literal(Literal::U32(v2)),
                ) = (
                    &self.func.expressions[s0],
                    &self.func.expressions[s1],
                    &self.func.expressions[s2],
                ) {
                    let mut folded = 0u32;
                    for k in 0..4u32 {
                        let sel = (*v2 >> (k * 8)) & 0xFF;
                        let byte_v = if sel < 8 {
                            let src_word = if (sel & 4) != 0 { *v0 } else { *v1 };
                            (src_word >> ((sel & 3) * 8)) & 0xFF
                        } else if sel < 12 {
                            let sign_word = if (sel & 2) != 0 { *v0 } else { *v1 };
                            let sign_pos = if (sel & 1) != 0 { 31 } else { 15 };
                            if ((sign_word >> sign_pos) & 1) != 0 {
                                0xFF
                            } else {
                                0
                            }
                        } else if sel == 12 {
                            0
                        } else {
                            0xFF
                        };
                        folded |= byte_v << (k * 8);
                    }
                    self.lit_u32(folded)
                } else if let Expression::Literal(Literal::U32(sel_word)) =
                    self.func.expressions[s2]
                {
                    let b = [
                        sel_word & 0xFF,
                        (sel_word >> 8) & 0xFF,
                        (sel_word >> 16) & 0xFF,
                        (sel_word >> 24) & 0xFF,
                    ];
                    if b == [0, 1, 2, 3] {
                        s1
                    } else if b == [4, 5, 6, 7] {
                        s0
                    } else if b.iter().all(|&x| x >= 12) {
                        let mut c = 0u32;
                        for (k, &x) in b.iter().enumerate() {
                            if x != 12 {
                                c |= 0xFFu32 << (k * 8);
                            }
                        }
                        self.lit_u32(c)
                    } else if b[0] < 8 && b[1] == 12 && b[2] == 12 && b[3] == 12 {
                        // Single zero-extended byte extract: `(word >> (lane * 8)) & 0xFFu`.
                        let word = if (b[0] & 4) != 0 { s0 } else { s1 };
                        let lane = b[0] & 3;
                        let shifted = if lane == 0 {
                            word
                        } else {
                            let sh = self.lit_u32(lane * 8);
                            self.emit_bin(BinaryOperator::ShiftRight, word, sh)
                        };
                        if lane == 3 {
                            shifted
                        } else {
                            let m = self.lit_u32(0xFF);
                            self.emit_bin(BinaryOperator::And, shifted, m)
                        }
                    } else {
                        self.call_pg6_byte_perm(s0, s1, s2)
                    }
                } else {
                    self.call_pg6_byte_perm(s0, s1, s2)
                };
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_xad_u32: (src0 ^ src1) + src2
            0x345 => {
                let a = self.read_src_u32(src0, literal);
                let b = self.read_src_u32(src1, literal);
                let c = self.read_src_u32(src2, literal);
                let x = self.emit_bin(BinaryOperator::ExclusiveOr, a, b);
                let res = self.emit_bin(BinaryOperator::Add, x, c);
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_lshl_add_u32: (src0 << (src1 & 31)) + src2
            0x346 => {
                let a = self.read_src_u32(src0, literal);
                let b = self.read_src_u32(src1, literal);
                let c = self.read_src_u32(src2, literal);
                let mask = self.lit_u32(31);
                let sh = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::And,
                    left: b,
                    right: mask,
                });
                let shifted = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::ShiftLeft,
                    left: a,
                    right: sh,
                });
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Add,
                    left: shifted,
                    right: c,
                });
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_add_lshl_u32: (src0 + src1) << (src2 & 31)
            0x347 => {
                let a = self.read_src_u32(src0, literal);
                let b = self.read_src_u32(src1, literal);
                let c = self.read_src_u32(src2, literal);
                let sum = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Add,
                    left: a,
                    right: b,
                });
                let mask = self.lit_u32(31);
                let sh = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::And,
                    left: c,
                    right: mask,
                });
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::ShiftLeft,
                    left: sum,
                    right: sh,
                });
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_fma_f16: vdst.{lo,hi} = fma(src0.{lo,hi}, src1.{lo,hi}, src2.{lo,hi}) per op_sel
            0x34B => {
                let a = self.read_src_mixed_f16_or_f32(
                    src0,
                    literal,
                    true,
                    (op_sel & 1) != 0,
                    abs0,
                    neg0,
                );
                let b = self.read_src_mixed_f16_or_f32(
                    src1,
                    literal,
                    true,
                    (op_sel & 2) != 0,
                    abs1,
                    neg1,
                );
                let c = self.read_src_mixed_f16_or_f32(
                    src2,
                    literal,
                    true,
                    (op_sel & 4) != 0,
                    abs2,
                    neg2,
                );
                let res = self.emit_expr(Expression::Math {
                    fun: MathFunction::Fma,
                    arg: a,
                    arg1: Some(b),
                    arg2: Some(c),
                    arg3: None,
                });
                let out = self.apply_float_out_mods(res, omod, clamp);
                if (op_sel & 8) != 0 {
                    self.store_vgpr_f16_hi(vdst, out);
                } else {
                    self.store_vgpr_f16_lo(vdst, out);
                }
                true
            }
            // GFX10.3 16-bit 3-operand min3 / max3 / med3:
            //   0x351..=0x353: v_min3_{f16,i16,u16}
            //   0x354..=0x356: v_max3_{f16,i16,u16}
            //   0x357..=0x359: v_med3_{f16,i16,u16}
            0x351..=0x359 => {
                self.emit_vop3_minmaxmed3_16(
                    op, vdst, src0, src1, src2, clamp, omod, abs, neg, op_sel, literal,
                );
                true
            }
            // v_mad_i16: i16(src0) * i16(src1) + i16(src2) with op_sel & optional i16 saturation clamp
            0x35E => {
                let a = self.read_src_i16_half(src0, literal, (op_sel & 1) != 0);
                let b = self.read_src_i16_half(src1, literal, (op_sel & 2) != 0);
                let c = self.read_src_i16_half(src2, literal, (op_sel & 4) != 0);
                let prod = self.emit_bin(BinaryOperator::Multiply, a, b);
                let mut res = self.emit_bin(BinaryOperator::Add, prod, c);
                if clamp {
                    let lo_i16 = self.lit_i32(-32768);
                    let hi_i16 = self.lit_i32(32767);
                    res = self.emit_expr(Expression::Math {
                        fun: MathFunction::Clamp,
                        arg: res,
                        arg1: Some(lo_i16),
                        arg2: Some(hi_i16),
                        arg3: None,
                    });
                }
                let res_u = self.bitcast_i32_to_u32(res);
                if (op_sel & 8) != 0 {
                    self.store_vgpr_u16_hi(vdst, res_u);
                } else {
                    self.store_vgpr_u16_lo(vdst, res_u);
                }
                true
            }
            // v_readlane_b32 sdst, vsrc0, ssrc1: read a lane of vsrc0 into scalar sdst.
            // Constant lanes read per-(vgpr, lane) spill locals when present (falling back to
            // hardware `subgroupShuffle` under `WaveEmulMode::Subgroups` or v[vsrc0]); dynamic
            // lanes select across known constant lane slots before subgroup/fallback read.
            0x360 => {
                let val = if (256..=511).contains(&src0) {
                    let vsrc = (src0 - 256) as u8;
                    if let Some(lane) = decode_const_lane_index(src1, literal) {
                        if let Some(&slot_local) = self.lane_spill_locals.get(&(vsrc, lane)) {
                            self.load_local(slot_local)
                        } else if self.subgroups_active() {
                            let src_val = self.read_src_u32(src0, literal);
                            let lane_lit = self.lit_u32(u32::from(lane));
                            let safe_lane = self.mask_subgroup_shuffle_lane(lane_lit);
                            self.emit_wave_shuffle(src_val, safe_lane)
                        } else {
                            self.read_src_u32(src0, literal)
                        }
                    } else if let Some(slot_len) = self
                        .vgpr_lane_slots
                        .get(&vsrc)
                        .map(Vec::len)
                        .filter(|&len| len > 0)
                    {
                        let raw_lane = self.read_src_u32(src1, literal);
                        let mask63 = self.lit_u32(63);
                        let lane_idx = self.emit_bin(BinaryOperator::And, raw_lane, mask63);
                        let src_val = self.read_src_u32(src0, literal);
                        let mut acc = if self.subgroups_active() {
                            let safe_lane = self.mask_subgroup_shuffle_lane(lane_idx);
                            self.emit_wave_shuffle(src_val, safe_lane)
                        } else {
                            src_val
                        };
                        for i in 0..slot_len {
                            let (slot_lane, slot_local) = self.vgpr_lane_slots[&vsrc][i];
                            let target = self.lit_u32(u32::from(slot_lane));
                            let is_match = self.emit_bin(BinaryOperator::Equal, lane_idx, target);
                            let slot_val = self.load_local(slot_local);
                            acc = self.emit_select(is_match, slot_val, acc);
                        }
                        acc
                    } else if self.subgroups_active() {
                        let src_val = self.read_src_u32(src0, literal);
                        let raw_lane = self.read_src_u32(src1, literal);
                        let mask63 = self.lit_u32(63);
                        let lane_idx = self.emit_bin(BinaryOperator::And, raw_lane, mask63);
                        let safe_lane = self.mask_subgroup_shuffle_lane(lane_idx);
                        self.emit_wave_shuffle(src_val, safe_lane)
                    } else {
                        self.read_src_u32(src0, literal)
                    }
                } else {
                    self.read_src_u32(src0, literal)
                };
                self.store_sgpr_u32(vdst & 0x7F, val);
                true
            }
            // v_writelane_b32 vdst, ssrc0, ssrc1: write scalar data into a lane of vdst.
            // Constant lanes write dedicated per-(vgpr, lane) spill locals so multi-lane SGPR
            // spills into the same VGPR never clobber one another; lane 0 also mirrors to v[vdst].
            0x361 => {
                let val = self.read_src_u32(src0, literal);
                if let Some(lane) = decode_const_lane_index(src1, literal) {
                    if let Some(&slot_local) = self.lane_spill_locals.get(&(vdst, lane)) {
                        self.store_local(slot_local, val);
                    }
                    if lane == 0
                        && let Some(&v_local) = self.vgpr_locals.get(&vdst)
                    {
                        let f = self.bitcast_u32_to_f32(val);
                        self.store_local(v_local, f);
                    }
                } else if let Some(&v_local) = self.vgpr_locals.get(&vdst) {
                    let f = self.bitcast_u32_to_f32(val);
                    self.store_local(v_local, f);
                }
                true
            }
            // v_ldexp_f32: src0 * 2^i32(src1) with abs0/neg0/omod/clamp.
            // WGSL `ldexp(f32, i32)` is indeterminate for e > 128 (bias+1) and may flush to zero for
            // e <= -127, and const-eval rejects overflow. Fast-path constant exponents in [-126, 126]
            // to a single `ldexp`; otherwise clamp to [-278, 278] and split into 3 steps each strictly
            // inside [-126, 126] so subnormal/overflow/INT_MIN/INT_MAX/Inf/-0.0/NaN are all exact.
            0x362 => {
                let mut a = self.read_src_f32(src0, literal, abs0, neg0);
                let exp_raw = self.read_src_i32(src1, literal);
                let res = if let Expression::Literal(Literal::I32(c)) =
                    self.func.expressions[exp_raw]
                    && (-126..=126).contains(&c)
                {
                    if self.is_const_expr(a) {
                        a = self.call_pg6_rt_f32(a);
                    }
                    self.emit_expr(Expression::Math {
                        fun: MathFunction::Ldexp,
                        arg: a,
                        arg1: Some(exp_raw),
                        arg2: None,
                        arg3: None,
                    })
                } else {
                    let lo_tot = self.lit_i32(-278);
                    let hi_tot = self.lit_i32(278);
                    let e_tot = self.emit_expr(Expression::Math {
                        fun: MathFunction::Clamp,
                        arg: exp_raw,
                        arg1: Some(lo_tot),
                        arg2: Some(hi_tot),
                        arg3: None,
                    });
                    let lo_step = self.lit_i32(-126);
                    let hi_step = self.lit_i32(126);
                    let e1 = self.emit_expr(Expression::Math {
                        fun: MathFunction::Clamp,
                        arg: e_tot,
                        arg1: Some(lo_step),
                        arg2: Some(hi_step),
                        arg3: None,
                    });
                    let rem1 = self.emit_bin(BinaryOperator::Subtract, e_tot, e1);
                    let e2 = self.emit_expr(Expression::Math {
                        fun: MathFunction::Clamp,
                        arg: rem1,
                        arg1: Some(lo_step),
                        arg2: Some(hi_step),
                        arg3: None,
                    });
                    let e3 = self.emit_bin(BinaryOperator::Subtract, rem1, e2);
                    if self.is_const_expr(a) && self.is_const_expr(exp_raw) {
                        a = self.call_pg6_rt_f32(a);
                    }
                    let s1 = self.emit_expr(Expression::Math {
                        fun: MathFunction::Ldexp,
                        arg: a,
                        arg1: Some(e1),
                        arg2: None,
                        arg3: None,
                    });
                    let s2 = self.emit_expr(Expression::Math {
                        fun: MathFunction::Ldexp,
                        arg: s1,
                        arg1: Some(e2),
                        arg2: None,
                        arg3: None,
                    });
                    self.emit_expr(Expression::Math {
                        fun: MathFunction::Ldexp,
                        arg: s2,
                        arg1: Some(e3),
                        arg2: None,
                        arg3: None,
                    })
                };
                let out = self.apply_float_out_mods(res, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_bfm_b32: ((1u << (src0 & 31u)) - 1u) << (src1 & 31u)
            // GFX10.3 reads only src0[4:0] (width) and src1[4:0] (offset), so width == 0 or 32 yields 0.
            0x363 => {
                let a = self.read_src_u32(src0, literal);
                let b = self.read_src_u32(src1, literal);
                let res = if let (
                    Expression::Literal(Literal::U32(w_raw)),
                    Expression::Literal(Literal::U32(o_raw)),
                ) = (&self.func.expressions[a], &self.func.expressions[b])
                {
                    let w = *w_raw & 31;
                    let o = *o_raw & 31;
                    let base = (1u32 << w).wrapping_sub(1);
                    self.lit_u32(base.wrapping_shl(o))
                } else {
                    let mask31 = self.lit_u32(31);
                    let width = self.emit_bin(BinaryOperator::And, a, mask31);
                    let offset = self.emit_bin(BinaryOperator::And, b, mask31);
                    let one = self.lit_u32(1);
                    let sh_w = self.emit_bin(BinaryOperator::ShiftLeft, one, width);
                    let base_mask = self.emit_bin(BinaryOperator::Subtract, sh_w, one);
                    self.emit_bin(BinaryOperator::ShiftLeft, base_mask, offset)
                };
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_add_f64: f32-emulated addition into dst VGPR pair (low = f32 sum, high = 0)
            0x364 => {
                let a = self.read_src_f32(src0, literal, abs0, neg0);
                let b = self.read_src_f32(src1, literal, abs1, neg1);
                let sum = self.emit_bin(BinaryOperator::Add, a, b);
                let out = self.apply_float_out_mods(sum, omod, clamp);
                self.store_vgpr_f32(vdst, out);
                if vdst < 255 {
                    let zero = self.lit_u32(0);
                    self.store_vgpr_u32(vdst + 1, zero);
                }
                true
            }
            // v_mbcnt_lo_u32_b32 (0x365) / v_mbcnt_hi_u32_b32 (0x366):
            // Count set bits in `src0` for wave lanes strictly below this invocation's lane (`0..63`),
            // plus `src1` accumulator. Core RDNA2 mesh/compute wave-prefix-sum primitive.
            0x365 | 0x366 => {
                let a = self.read_src_u32(src0, literal);
                let b = self.read_src_u32(src1, literal);
                let mask63 = self.lit_u32(63);
                let mask31 = self.lit_u32(31);
                let c32 = self.lit_u32(32);
                let one = self.lit_u32(1);
                let zero = self.lit_u32(0);
                let all_ones = self.lit_u32(0xFFFF_FFFF);
                // Wave64 thread-ID idiom (`v_mbcnt_{lo,hi} v, -1, ...`) computes `0..63` across
                // a 64-thread workgroup; on Wave32 GPUs (NVIDIA / Apple Silicon) `sg_lane` wraps
                // modulo 32 for threads 32..63, so use `local_invocation_index & 63u` when `src0`
                // is literal `-1` (`0xFFFF_FFFF`) in a Wave64 compute/mesh shader.
                let is_all_ones_mask =
                    src0 == 193 || (src0 == 255 && literal == Some(0xFFFF_FFFF));
                let use_workgroup_lane =
                    self.stage == ShaderStage::Compute && !self.is_wave32 && is_all_ones_mask;
                let lane = if self.subgroups_active() && !use_workgroup_lane {
                    let sg_lane = self.emit_subgroup_invocation_id();
                    self.emit_bin(BinaryOperator::And, sg_lane, mask63)
                } else {
                    let local_idx = self.emit_compute_local_index();
                    self.emit_bin(BinaryOperator::And, local_idx, mask63)
                };
                let in_hi = self.emit_bin(BinaryOperator::GreaterEqual, lane, c32);
                let bit_mask = if op == 0x365 {
                    let sh = self.emit_bin(BinaryOperator::And, lane, mask31);
                    let sh_bit = self.emit_bin(BinaryOperator::ShiftLeft, one, sh);
                    let lo_mask = self.emit_bin(BinaryOperator::Subtract, sh_bit, one);
                    self.emit_select(in_hi, all_ones, lo_mask)
                } else {
                    // `(lane - 32u) & 31u == lane & 31u` for all u32.
                    let sh = self.emit_bin(BinaryOperator::And, lane, mask31);
                    let sh_bit = self.emit_bin(BinaryOperator::ShiftLeft, one, sh);
                    let hi_mask = self.emit_bin(BinaryOperator::Subtract, sh_bit, one);
                    self.emit_select(in_hi, hi_mask, zero)
                };
                let masked = self.emit_bin(BinaryOperator::And, a, bit_mask);
                let cnt = self.emit_expr(Expression::Math {
                    fun: MathFunction::CountOneBits,
                    arg: masked,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let res = self.emit_bin(BinaryOperator::Add, cnt, b);
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_cvt_pknorm_i16_f32 (0x368) / v_cvt_pknorm_u16_f32 (0x369):
            //   pack 2x SNORM16 (round(clamp(f, -1, 1) * 32767)) or UNORM16
            //   (round(clamp(f, 0, 1) * 65535)) from f32 src0 (lo) and src1 (hi), NaN -> 0.
            0x368 | 0x369 => {
                let is_signed = op == 0x368;
                let f0 = self.read_src_f32(src0, literal, abs0, neg0);
                let f1 = self.read_src_f32(src1, literal, abs1, neg1);
                let u0 = self.emit_f32_to_norm16(f0, is_signed);
                let u1 = self.emit_f32_to_norm16(f1, is_signed);
                self.pack_u16_pair_and_store(vdst, u0, u1);
                true
            }
            // v_cvt_pk_u16_u32: saturate src0 and src1 to [0, 0xFFFF] and pack into (lo, hi) u16.
            0x36A => {
                let a = self.read_src_u32(src0, literal);
                let b = self.read_src_u32(src1, literal);
                let max_u16 = self.lit_u32(0xFFFF);
                let lo = self.emit_expr(Expression::Math {
                    fun: MathFunction::Min,
                    arg: a,
                    arg1: Some(max_u16),
                    arg2: None,
                    arg3: None,
                });
                let hi = self.emit_expr(Expression::Math {
                    fun: MathFunction::Min,
                    arg: b,
                    arg1: Some(max_u16),
                    arg2: None,
                    arg3: None,
                });
                self.pack_u16_pair_and_store(vdst, lo, hi);
                true
            }
            // v_cvt_pk_i16_i32: saturate i32 src0 and src1 to [-32768, 32767] and pack into (lo, hi) i16.
            0x36B => {
                let a = self.read_src_i32(src0, literal);
                let b = self.read_src_i32(src1, literal);
                let lo_i16 = self.lit_i32(-32768);
                let hi_i16 = self.lit_i32(32767);
                let lo_i = self.emit_expr(Expression::Math {
                    fun: MathFunction::Clamp,
                    arg: a,
                    arg1: Some(lo_i16),
                    arg2: Some(hi_i16),
                    arg3: None,
                });
                let hi_i = self.emit_expr(Expression::Math {
                    fun: MathFunction::Clamp,
                    arg: b,
                    arg1: Some(lo_i16),
                    arg2: Some(hi_i16),
                    arg3: None,
                });
                let lo_u = self.bitcast_i32_to_u32(lo_i);
                let hi_u = self.bitcast_i32_to_u32(hi_i);
                self.pack_u16_pair_and_store(vdst, lo_u, hi_u);
                true
            }
            // v_add3_u32
            0x36D => {
                let a = self.read_src_u32(src0, literal);
                let b = self.read_src_u32(src1, literal);
                let c = self.read_src_u32(src2, literal);
                let ab = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Add,
                    left: a,
                    right: b,
                });
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Add,
                    left: ab,
                    right: c,
                });
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_lshl_or_b32: (src0 << (src1 & 31)) | src2 (GFX10.3 VOP3 0x36F; 0x36E retained for compat)
            0x36E | 0x36F => {
                let a = self.read_src_u32(src0, literal);
                let b = self.read_src_u32(src1, literal);
                let c = self.read_src_u32(src2, literal);
                let mask = self.lit_u32(31);
                let sh = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::And,
                    left: b,
                    right: mask,
                });
                let shifted = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::ShiftLeft,
                    left: a,
                    right: sh,
                });
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::InclusiveOr,
                    left: shifted,
                    right: c,
                });
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_and_or_b32: (src0 & src1) | src2 (GFX10.3 VOP3 0x371)
            0x371 => {
                let a = self.read_src_u32(src0, literal);
                let b = self.read_src_u32(src1, literal);
                let c = self.read_src_u32(src2, literal);
                let ab = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::And,
                    left: a,
                    right: b,
                });
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::InclusiveOr,
                    left: ab,
                    right: c,
                });
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_or3_b32: src0 | src1 | src2 (GFX10.3 VOP3 0x372; 0x370 retained for compat)
            0x370 | 0x372 => {
                let a = self.read_src_u32(src0, literal);
                let b = self.read_src_u32(src1, literal);
                let c = self.read_src_u32(src2, literal);
                let ab = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::InclusiveOr,
                    left: a,
                    right: b,
                });
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::InclusiveOr,
                    left: ab,
                    right: c,
                });
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_mad_u32_u16: u16(src0) * u16(src1) + u32(src2) with op_sel[0..1] & optional u32 saturation clamp
            0x373 => {
                let a = self.read_src_u16_half(src0, literal, (op_sel & 1) != 0);
                let b = self.read_src_u16_half(src1, literal, (op_sel & 2) != 0);
                let c = self.read_src_u32(src2, literal);
                let prod = self.emit_bin(BinaryOperator::Multiply, a, b);
                let res = self.emit_add_sat_u32(prod, c, clamp);
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_permlane16_b32 (0x377) / v_permlanex16_b32 (0x378):
            // 16-lane row nibble-indexed cross-lane permute (`0x377` same 16-lane row, `0x378`
            // opposite 16-lane row in the same 32-lane half).
            0x377 | 0x378 => {
                let val = self.read_src_u32(src0, literal);
                let s1 = self.read_src_u32(src1, literal);
                let s2 = self.read_src_u32(src2, literal);
                let compute_permlane_src = |this: &mut Self, lane: Handle<Expression>| {
                    let mask15 = this.lit_u32(15);
                    let mask7 = this.lit_u32(7);
                    let c8 = this.lit_u32(8);
                    let sh2 = this.lit_u32(2);
                    let row_mask = this.lit_u32(0xFFFF_FFF0);
                    let row_lane = this.emit_bin(BinaryOperator::And, lane, mask15);
                    let in_hi_half = this.emit_bin(BinaryOperator::GreaterEqual, row_lane, c8);
                    let sel_word = this.emit_select(in_hi_half, s2, s1);
                    let idx_in_word = this.emit_bin(BinaryOperator::And, row_lane, mask7);
                    let bit_shift = this.emit_bin(BinaryOperator::ShiftLeft, idx_in_word, sh2);
                    let shifted = this.emit_bin(BinaryOperator::ShiftRight, sel_word, bit_shift);
                    let target_in_row = this.emit_bin(BinaryOperator::And, shifted, mask15);
                    let row_base_raw = this.emit_bin(BinaryOperator::And, lane, row_mask);
                    let row_base = if op == 0x378 {
                        let c16 = this.lit_u32(16);
                        this.emit_bin(BinaryOperator::ExclusiveOr, row_base_raw, c16)
                    } else {
                        row_base_raw
                    };
                    let mask63 = this.lit_u32(63);
                    let src_raw = this.emit_bin(BinaryOperator::InclusiveOr, row_base, target_in_row);
                    this.emit_bin(BinaryOperator::And, src_raw, mask63)
                };
                if self.subgroups_active() {
                    let sg_lane = self.emit_subgroup_invocation_id();
                    let src_lane = compute_permlane_src(self, sg_lane);
                    let safe_lane = self.mask_subgroup_shuffle_lane(src_lane);
                    let shuffled = self.emit_wave_shuffle(val, safe_lane);
                    let fi = (op_sel & 1) != 0;
                    let bound_ctrl = (op_sel & 2) != 0;
                    // GFX10.3 `op_sel[0]` (`fi`): fetch inactive lanes when set; when clear,
                    // inactive source lanes are treated as OOB. `op_sel[1]` (`bound_ctrl`):
                    // write `0u` on OOB/invalid lane when set, else preserve previous `vdst`.
                    let sg_size = self.emit_subgroup_size();
                    let in_sg = self.emit_bin(BinaryOperator::Less, src_lane, sg_size);
                    let valid = if !fi && self.exec_local.is_some() && !self.exec_known_one {
                        let exec_u = self.load_exec();
                        let target_exec = self.emit_wave_shuffle(exec_u, safe_lane);
                        let zero = self.lit_u32(0);
                        let target_active =
                            self.emit_bin(BinaryOperator::NotEqual, target_exec, zero);
                        self.emit_bin(BinaryOperator::LogicalAnd, in_sg, target_active)
                    } else {
                        in_sg
                    };
                    let res = if bound_ctrl {
                        let zero = self.lit_u32(0);
                        self.emit_select(valid, shuffled, zero)
                    } else {
                        let old_f = self.load_vgpr_f32(vdst);
                        let old_vdst = self.bitcast_f32_to_u32(old_f);
                        self.emit_select(valid, shuffled, old_vdst)
                    };
                    self.store_vgpr_u32(vdst, res);
                } else if !self.in_nonuniform_cf()
                    && let Some(wave_lds) = self.wave_lds_global
                {
                    let wave_ptr = self.raw_expr(Expression::GlobalVariable(wave_lds));
                    let local_idx = self.emit_compute_local_index();
                    let mask255 = self.lit_u32(255);
                    let mask63 = self.lit_u32(63);
                    let wave_base_mask = self.lit_u32(0xFFFF_FFC0);
                    let slot = self.emit_bin(BinaryOperator::And, local_idx, mask255);
                    let wave_base = self.emit_bin(BinaryOperator::And, slot, wave_base_mask);
                    let lane = self.emit_bin(BinaryOperator::And, slot, mask63);
                    let my_ptr = self.emit_expr(Expression::Access {
                        base: wave_ptr,
                        index: slot,
                    });
                    self.push_stmt(Statement::Store {
                        pointer: my_ptr,
                        value: val,
                    });
                    self.push_stmt(Statement::ControlBarrier(naga::Barrier::WORK_GROUP));
                    let src_lane = compute_permlane_src(self, lane);
                    let target_slot_raw =
                        self.emit_bin(BinaryOperator::InclusiveOr, wave_base, src_lane);
                    let target_slot = self.emit_bin(BinaryOperator::And, target_slot_raw, mask255);
                    let src_ptr = self.emit_expr(Expression::Access {
                        base: wave_ptr,
                        index: target_slot,
                    });
                    let res = self.emit_expr(Expression::Load { pointer: src_ptr });
                    self.push_stmt(Statement::ControlBarrier(naga::Barrier::WORK_GROUP));
                    self.store_vgpr_u32(vdst, res);
                } else {
                    self.store_vgpr_u32(vdst, val);
                }
                true
            }
            _ => false,
        }
    }

    /// Extract one unsigned 16-bit half (`hi_half == false` -> `[15:0]`, `true` -> `[31:16]`) as `u32`.
    pub(super) fn read_src_u16_half(
        &mut self,
        src: u16,
        literal: Option<u32>,
        hi_half: bool,
    ) -> Handle<Expression> {
        let u = self.read_src_u32(src, literal);
        if hi_half {
            let sh16 = self.lit_u32(16);
            self.emit_bin(BinaryOperator::ShiftRight, u, sh16)
        } else {
            let mask16 = self.lit_u32(0xFFFF);
            self.emit_bin(BinaryOperator::And, u, mask16)
        }
    }

    /// Extract one signed 16-bit half (`hi_half == false` -> `[15:0]`, `true` -> `[31:16]`) as `i32`.
    pub(super) fn read_src_i16_half(
        &mut self,
        src: u16,
        literal: Option<u32>,
        hi_half: bool,
    ) -> Handle<Expression> {
        let i = self.read_src_i32(src, literal);
        let sh16 = self.lit_u32(16);
        if hi_half {
            self.emit_bin(BinaryOperator::ShiftRight, i, sh16)
        } else {
            let shl = self.emit_bin(BinaryOperator::ShiftLeft, i, sh16);
            self.emit_bin(BinaryOperator::ShiftRight, shl, sh16)
        }
    }

    /// Extract packed 2x`u16` lanes as `(lo, hi)` `u32` values respecting `op_sel` / `op_sel_hi`.
    pub(super) fn read_pk_u16_lanes(
        &mut self,
        src: u16,
        literal: Option<u32>,
        sel_lo: bool,
        sel_hi: bool,
    ) -> (Handle<Expression>, Handle<Expression>) {
        let u = self.read_src_u32(src, literal);
        let lo_raw = if !sel_lo || !sel_hi {
            let mask16 = self.lit_u32(0xFFFF);
            Some(self.emit_bin(BinaryOperator::And, u, mask16))
        } else {
            None
        };
        let hi_raw = if sel_lo || sel_hi {
            let sh16 = self.lit_u32(16);
            Some(self.emit_bin(BinaryOperator::ShiftRight, u, sh16))
        } else {
            None
        };
        (
            if sel_lo { hi_raw.unwrap() } else { lo_raw.unwrap() },
            if sel_hi { hi_raw.unwrap() } else { lo_raw.unwrap() },
        )
    }

    /// Extract packed 2x`i16` lanes as `(lo, hi)` sign-extended `i32` values respecting `op_sel` / `op_sel_hi`.
    pub(super) fn read_pk_i16_lanes(
        &mut self,
        src: u16,
        literal: Option<u32>,
        sel_lo: bool,
        sel_hi: bool,
    ) -> (Handle<Expression>, Handle<Expression>) {
        let i = self.read_src_i32(src, literal);
        let sh16 = self.lit_u32(16);
        let lo_raw = if !sel_lo || !sel_hi {
            let lo_shl = self.emit_bin(BinaryOperator::ShiftLeft, i, sh16);
            Some(self.emit_bin(BinaryOperator::ShiftRight, lo_shl, sh16))
        } else {
            None
        };
        let hi_raw = if sel_lo || sel_hi {
            Some(self.emit_bin(BinaryOperator::ShiftRight, i, sh16))
        } else {
            None
        };
        (
            if sel_lo { hi_raw.unwrap() } else { lo_raw.unwrap() },
            if sel_hi { hi_raw.unwrap() } else { lo_raw.unwrap() },
        )
    }

    /// Store `val_u32[15:0]` into `v[vdst][31:16]` when `op_sel[3]` is set, else `v[vdst][15:0]`,
    /// preserving the untouched half.
    pub(super) fn store_vgpr_u16_sel(
        &mut self,
        vdst: u8,
        op_sel: u8,
        val_u32: Handle<Expression>,
    ) {
        if (op_sel & 8) != 0 {
            self.store_vgpr_u16_hi(vdst, val_u32);
        } else {
            self.store_vgpr_u16_lo(vdst, val_u32);
        }
    }

    /// Replace IEEE-754 `NaN` with `+0.0` via bit classification so downstream `clamp` and
    /// float-to-integer conversions never see an unguarded `NaN` (matches RDNA2 `NaN -> 0`).
    pub(super) fn emit_sanitize_nan_f32(&mut self, f: Handle<Expression>) -> Handle<Expression> {
        if let Expression::Literal(Literal::F32(v)) = self.func.expressions[f] {
            return if v.is_nan() { self.lit_f32(0.0) } else { f };
        }
        let bits = self.bitcast_f32_to_u32(f);
        let mag_mask = self.lit_u32(0x7FFF_FFFF);
        let mag = self.emit_bin(BinaryOperator::And, bits, mag_mask);
        let inf = self.lit_u32(0x7F80_0000);
        let is_nan = self.emit_bin(BinaryOperator::Greater, mag, inf);
        let zero = self.lit_f32(0.0);
        self.emit_select(is_nan, zero, f)
    }

    /// Convert an `f32` value to a 16-bit normalized integer (`SNORM16` in `[-32767, 32767]` when
    /// `is_signed`, or `UNORM16` in `[0, 65535]` otherwise), mapping `NaN -> 0` bit-exactly.
    pub(super) fn emit_f32_to_norm16(
        &mut self,
        f: Handle<Expression>,
        is_signed: bool,
    ) -> Handle<Expression> {
        if let Expression::Literal(Literal::F32(v)) = self.func.expressions[f] {
            if v.is_nan() {
                return self.lit_u32(0);
            }
            let bits = if is_signed {
                ((v.clamp(-1.0, 1.0) * 32767.0).round_ties_even() as i32 as u32) & 0xFFFF
            } else {
                ((v.clamp(0.0, 1.0) * 65535.0).round_ties_even() as u32) & 0xFFFF
            };
            return self.lit_u32(bits);
        }
        let safe = self.emit_sanitize_nan_f32(f);
        let lo = self.lit_f32(if is_signed { -1.0 } else { 0.0 });
        let hi = self.lit_f32(1.0);
        let scale = self.lit_f32(if is_signed { 32767.0 } else { 65535.0 });
        let clamped = self.emit_expr(Expression::Math {
            fun: MathFunction::Clamp,
            arg: safe,
            arg1: Some(lo),
            arg2: Some(hi),
            arg3: None,
        });
        let scaled = self.emit_bin(BinaryOperator::Multiply, clamped, scale);
        let rounded = self.emit_expr(Expression::Math {
            fun: MathFunction::Round,
            arg: scaled,
            arg1: None,
            arg2: None,
            arg3: None,
        });
        if is_signed {
            let i = self.emit_expr(Expression::As {
                expr: rounded,
                kind: ScalarKind::Sint,
                convert: Some(4),
            });
            self.bitcast_i32_to_u32(i)
        } else {
            self.emit_expr(Expression::As {
                expr: rounded,
                kind: ScalarKind::Uint,
                convert: Some(4),
            })
        }
    }

    /// Exact 64-bit integer comparison on `(lo, hi)` `u32` register pairs for all 8 VOPC condition
    /// codes (`0=f, 1=lt, 2=eq, 3=le, 4=gt, 5=ne, 6=ge, 7=t`). High dwords compare as `i32` when
    /// `is_signed`; low dwords always compare unsigned (`u32`).
    pub(super) fn emit_int64_cmp(
        &mut self,
        cc: u8,
        is_signed: bool,
        l_lo: Handle<Expression>,
        l_hi: Handle<Expression>,
        r_lo: Handle<Expression>,
        r_hi: Handle<Expression>,
    ) -> Handle<Expression> {
        match cc {
            0 => self.lit_bool(false),
            2 => {
                let eq_lo = self.emit_bin(BinaryOperator::Equal, l_lo, r_lo);
                let eq_hi = self.emit_bin(BinaryOperator::Equal, l_hi, r_hi);
                self.emit_bin(BinaryOperator::LogicalAnd, eq_lo, eq_hi)
            }
            5 => {
                let ne_lo = self.emit_bin(BinaryOperator::NotEqual, l_lo, r_lo);
                let ne_hi = self.emit_bin(BinaryOperator::NotEqual, l_hi, r_hi);
                self.emit_bin(BinaryOperator::LogicalOr, ne_lo, ne_hi)
            }
            1 | 3 | 4 | 6 => {
                let (hi_op, lo_op) = match cc {
                    1 => (BinaryOperator::Less, BinaryOperator::Less),
                    3 => (BinaryOperator::Less, BinaryOperator::LessEqual),
                    4 => (BinaryOperator::Greater, BinaryOperator::Greater),
                    _ => (BinaryOperator::Greater, BinaryOperator::GreaterEqual),
                };
                let (hi_l, hi_r) = if is_signed {
                    (
                        self.bitcast_u32_to_i32(l_hi),
                        self.bitcast_u32_to_i32(r_hi),
                    )
                } else {
                    (l_hi, r_hi)
                };
                let hi_strict = self.emit_bin(hi_op, hi_l, hi_r);
                let hi_eq = self.emit_bin(BinaryOperator::Equal, l_hi, r_hi);
                let lo_cmp = self.emit_bin(lo_op, l_lo, r_lo);
                let tie = self.emit_bin(BinaryOperator::LogicalAnd, hi_eq, lo_cmp);
                self.emit_bin(BinaryOperator::LogicalOr, hi_strict, tie)
            }
            _ => self.lit_bool(true),
        }
    }

    /// Lower GFX10.3 2-operand 16-bit integer VOP3 ops (`0x303..=0x305`, `0x309..=0x30E`,
    /// `0x314..=0x316`) with exact `op_sel[0,1,3]`, destination half preservation, shift-by-`&15`
    /// masking, and optional 16-bit integer saturation (`clamp`).
    #[allow(clippy::too_many_arguments)]
    fn emit_vop3_int16_alu(
        &mut self,
        op: u16,
        vdst: u8,
        src0: u16,
        src1: u16,
        clamp: bool,
        op_sel: u8,
        literal: Option<u32>,
    ) {
        let hi0 = (op_sel & 1) != 0;
        let hi1 = (op_sel & 2) != 0;
        let res_u = match op {
            // v_add_nc_u16 / v_sub_nc_u16 / v_mul_lo_u16 / v_max_u16 / v_min_u16
            0x303 | 0x304 | 0x305 | 0x309 | 0x30B => {
                let a = self.read_src_u16_half(src0, literal, hi0);
                let b = self.read_src_u16_half(src1, literal, hi1);
                match op {
                    0x303 => {
                        let sum = self.emit_bin(BinaryOperator::Add, a, b);
                        if clamp {
                            let max_u16 = self.lit_u32(0xFFFF);
                            self.emit_expr(Expression::Math {
                                fun: MathFunction::Min,
                                arg: sum,
                                arg1: Some(max_u16),
                                arg2: None,
                                arg3: None,
                            })
                        } else {
                            sum
                        }
                    }
                    0x304 => {
                        let diff = self.emit_bin(BinaryOperator::Subtract, a, b);
                        if clamp {
                            let underflow = self.emit_bin(BinaryOperator::Less, a, b);
                            let zero = self.lit_u32(0);
                            self.emit_select(underflow, zero, diff)
                        } else {
                            diff
                        }
                    }
                    0x305 => self.emit_bin(BinaryOperator::Multiply, a, b),
                    0x309 => self.emit_expr(Expression::Math {
                        fun: MathFunction::Max,
                        arg: a,
                        arg1: Some(b),
                        arg2: None,
                        arg3: None,
                    }),
                    _ => self.emit_expr(Expression::Math {
                        fun: MathFunction::Min,
                        arg: a,
                        arg1: Some(b),
                        arg2: None,
                        arg3: None,
                    }),
                }
            }
            // v_max_i16 / v_min_i16 / v_add_nc_i16 / v_sub_nc_i16
            0x30A | 0x30C | 0x30D | 0x30E => {
                let a = self.read_src_i16_half(src0, literal, hi0);
                let b = self.read_src_i16_half(src1, literal, hi1);
                let mut res_i = match op {
                    0x30A => self.emit_expr(Expression::Math {
                        fun: MathFunction::Max,
                        arg: a,
                        arg1: Some(b),
                        arg2: None,
                        arg3: None,
                    }),
                    0x30C => self.emit_expr(Expression::Math {
                        fun: MathFunction::Min,
                        arg: a,
                        arg1: Some(b),
                        arg2: None,
                        arg3: None,
                    }),
                    0x30D => self.emit_bin(BinaryOperator::Add, a, b),
                    _ => self.emit_bin(BinaryOperator::Subtract, a, b),
                };
                if clamp && matches!(op, 0x30D | 0x30E) {
                    let lo_i16 = self.lit_i32(-32768);
                    let hi_i16 = self.lit_i32(32767);
                    res_i = self.emit_expr(Expression::Math {
                        fun: MathFunction::Clamp,
                        arg: res_i,
                        arg1: Some(lo_i16),
                        arg2: Some(hi_i16),
                        arg3: None,
                    });
                }
                self.bitcast_i32_to_u32(res_i)
            }
            // v_lshlrev_b16 (0x314) / v_lshrrev_b16 (0x315): u16(src1) <</>> (src0[3:0])
            0x314 | 0x315 => {
                let sh_raw = self.read_src_u16_half(src0, literal, hi0);
                let val = self.read_src_u16_half(src1, literal, hi1);
                let mask15 = self.lit_u32(15);
                let sh = self.emit_bin(BinaryOperator::And, sh_raw, mask15);
                let bin = if op == 0x314 {
                    BinaryOperator::ShiftLeft
                } else {
                    BinaryOperator::ShiftRight
                };
                self.emit_bin(bin, val, sh)
            }
            // v_ashrrev_i16 (0x316): i16(src1) >> (src0[3:0])
            _ => {
                let sh_raw = self.read_src_u16_half(src0, literal, hi0);
                let val = self.read_src_i16_half(src1, literal, hi1);
                let mask15 = self.lit_u32(15);
                let sh = self.emit_bin(BinaryOperator::And, sh_raw, mask15);
                let res_i = self.emit_bin(BinaryOperator::ShiftRight, val, sh);
                self.bitcast_i32_to_u32(res_i)
            }
        };
        self.store_vgpr_u16_sel(vdst, op_sel, res_u);
    }

    /// Lower GFX10.3 3-operand 16-bit `v_{min3,max3,med3}_{f16,i16,u16}` (`0x351..=0x359`).
    /// Float median uses symmetric `min(max(a, b), max(min(a, b), c))` so single-NaN returns the
    /// min of the two non-NaN operands (matching GFX10.3 IEEE minNum/maxNum).
    #[allow(clippy::too_many_arguments)]
    fn emit_vop3_minmaxmed3_16(
        &mut self,
        op: u16,
        vdst: u8,
        src0: u16,
        src1: u16,
        src2: u16,
        clamp: bool,
        omod: u8,
        abs: u8,
        neg: u8,
        op_sel: u8,
        literal: Option<u32>,
    ) {
        let hi0 = (op_sel & 1) != 0;
        let hi1 = (op_sel & 2) != 0;
        let hi2 = (op_sel & 4) != 0;
        let kind = (op - 0x351) % 3; // 0 = f16, 1 = i16, 2 = u16
        let mode = (op - 0x351) / 3; // 0 = min3, 1 = max3, 2 = med3
        let (a, b, c) = match kind {
            0 => (
                self.read_src_mixed_f16_or_f32(
                    src0,
                    literal,
                    true,
                    hi0,
                    (abs & 1) != 0,
                    (neg & 1) != 0,
                ),
                self.read_src_mixed_f16_or_f32(
                    src1,
                    literal,
                    true,
                    hi1,
                    (abs & 2) != 0,
                    (neg & 2) != 0,
                ),
                self.read_src_mixed_f16_or_f32(
                    src2,
                    literal,
                    true,
                    hi2,
                    (abs & 4) != 0,
                    (neg & 4) != 0,
                ),
            ),
            1 => (
                self.read_src_i16_half(src0, literal, hi0),
                self.read_src_i16_half(src1, literal, hi1),
                self.read_src_i16_half(src2, literal, hi2),
            ),
            _ => (
                self.read_src_u16_half(src0, literal, hi0),
                self.read_src_u16_half(src1, literal, hi1),
                self.read_src_u16_half(src2, literal, hi2),
            ),
        };
        let res = match mode {
            0 | 1 => {
                let fun = if mode == 0 {
                    MathFunction::Min
                } else {
                    MathFunction::Max
                };
                let ab = self.emit_expr(Expression::Math {
                    fun,
                    arg: a,
                    arg1: Some(b),
                    arg2: None,
                    arg3: None,
                });
                self.emit_expr(Expression::Math {
                    fun,
                    arg: ab,
                    arg1: Some(c),
                    arg2: None,
                    arg3: None,
                })
            }
            _ => {
                let min_ab = self.emit_expr(Expression::Math {
                    fun: MathFunction::Min,
                    arg: a,
                    arg1: Some(b),
                    arg2: None,
                    arg3: None,
                });
                let max_ab = self.emit_expr(Expression::Math {
                    fun: MathFunction::Max,
                    arg: a,
                    arg1: Some(b),
                    arg2: None,
                    arg3: None,
                });
                let max_min_c = self.emit_expr(Expression::Math {
                    fun: MathFunction::Max,
                    arg: min_ab,
                    arg1: Some(c),
                    arg2: None,
                    arg3: None,
                });
                self.emit_expr(Expression::Math {
                    fun: MathFunction::Min,
                    arg: max_ab,
                    arg1: Some(max_min_c),
                    arg2: None,
                    arg3: None,
                })
            }
        };
        match kind {
            0 => {
                let out = self.apply_float_out_mods(res, omod, clamp);
                if (op_sel & 8) != 0 {
                    self.store_vgpr_f16_hi(vdst, out);
                } else {
                    self.store_vgpr_f16_lo(vdst, out);
                }
            }
            1 => {
                let res_u = self.bitcast_i32_to_u32(res);
                self.store_vgpr_u16_sel(vdst, op_sel, res_u);
            }
            _ => self.store_vgpr_u16_sel(vdst, op_sel, res),
        }
    }

    /// Pack two 16-bit lane values `(lo, hi)` (as `u32`) into a 32-bit VGPR.
    pub(super) fn pack_u16_pair_and_store(
        &mut self,
        vdst: u8,
        lo: Handle<Expression>,
        hi: Handle<Expression>,
    ) {
        let mask16 = self.lit_u32(0xFFFF);
        let sh16 = self.lit_u32(16);
        let lo_m = self.emit_bin(BinaryOperator::And, lo, mask16);
        let hi_sh = self.emit_bin(BinaryOperator::ShiftLeft, hi, sh16);
        let packed = self.emit_bin(BinaryOperator::InclusiveOr, lo_m, hi_sh);
        self.store_vgpr_u32(vdst, packed);
    }

    /// Unsigned 32-bit addition with optional saturation to `u32::MAX` (`clamp`).
    pub(super) fn emit_add_sat_u32(
        &mut self,
        a: Handle<Expression>,
        b: Handle<Expression>,
        clamp: bool,
    ) -> Handle<Expression> {
        let sum = self.emit_bin(BinaryOperator::Add, a, b);
        if !clamp {
            return sum;
        }
        let ovf = self.emit_bin(BinaryOperator::Less, sum, a);
        let max_u = self.lit_u32(u32::MAX);
        self.emit_select(ovf, max_u, sum)
    }

    /// Signed 32-bit addition with optional saturation to `[i32::MIN, i32::MAX]` (`clamp`).
    pub(super) fn emit_add_sat_i32(
        &mut self,
        a: Handle<Expression>,
        b: Handle<Expression>,
        clamp: bool,
    ) -> Handle<Expression> {
        let sum = self.emit_bin(BinaryOperator::Add, a, b);
        if !clamp {
            return sum;
        }
        let zero = self.lit_i32(0);
        let a_pos = self.emit_bin(BinaryOperator::Greater, a, zero);
        let b_pos = self.emit_bin(BinaryOperator::Greater, b, zero);
        let sum_neg = self.emit_bin(BinaryOperator::Less, sum, zero);
        let ab_pos = self.emit_bin(BinaryOperator::LogicalAnd, a_pos, b_pos);
        let pos_ovf = self.emit_bin(BinaryOperator::LogicalAnd, ab_pos, sum_neg);

        let a_neg = self.emit_bin(BinaryOperator::Less, a, zero);
        let b_neg = self.emit_bin(BinaryOperator::Less, b, zero);
        let sum_ge0 = self.emit_bin(BinaryOperator::GreaterEqual, sum, zero);
        let ab_neg = self.emit_bin(BinaryOperator::LogicalAnd, a_neg, b_neg);
        let neg_ovf = self.emit_bin(BinaryOperator::LogicalAnd, ab_neg, sum_ge0);

        let max_i = self.lit_i32(i32::MAX);
        let min_i = self.lit_i32(i32::MIN);
        let clamped_neg = self.emit_select(neg_ovf, min_i, sum);
        self.emit_select(pos_ovf, max_i, clamped_neg)
    }

    /// Signed 4x8-bit integer dot-product with `i32` accumulate (`v_dot4_i32_i8` / `v_dot4c_i32_i8`).
    pub(super) fn emit_dot4_i32_i8(
        &mut self,
        a_u: Handle<Expression>,
        b_u: Handle<Expression>,
        acc: Handle<Expression>,
        clamp: bool,
    ) -> Handle<Expression> {
        let a_i = self.bitcast_u32_to_i32(a_u);
        let b_i = self.bitcast_u32_to_i32(b_u);
        let sh24 = self.lit_u32(24);
        let mut dot = None;
        for k in 0..4u32 {
            let lsh = 24 - k * 8;
            let (ak, bk) = if lsh == 0 {
                (
                    self.emit_bin(BinaryOperator::ShiftRight, a_i, sh24),
                    self.emit_bin(BinaryOperator::ShiftRight, b_i, sh24),
                )
            } else {
                let sh = self.lit_u32(lsh);
                let ta = self.emit_bin(BinaryOperator::ShiftLeft, a_i, sh);
                let tb = self.emit_bin(BinaryOperator::ShiftLeft, b_i, sh);
                (
                    self.emit_bin(BinaryOperator::ShiftRight, ta, sh24),
                    self.emit_bin(BinaryOperator::ShiftRight, tb, sh24),
                )
            };
            let prod = self.emit_bin(BinaryOperator::Multiply, ak, bk);
            dot = Some(match dot {
                None => prod,
                Some(prev) => self.emit_bin(BinaryOperator::Add, prev, prod),
            });
        }
        let dot = dot.unwrap_or_else(|| self.lit_i32(0));
        self.emit_add_sat_i32(dot, acc, clamp)
    }

    /// Signed 8x4-bit integer dot-product with `i32` accumulate (`v_dot8_i32_i4` / `v_dot8c_i32_i4`).
    pub(super) fn emit_dot8_i32_i4(
        &mut self,
        a_u: Handle<Expression>,
        b_u: Handle<Expression>,
        acc: Handle<Expression>,
        clamp: bool,
    ) -> Handle<Expression> {
        let a_i = self.bitcast_u32_to_i32(a_u);
        let b_i = self.bitcast_u32_to_i32(b_u);
        let sh28 = self.lit_u32(28);
        let mut dot = None;
        for k in 0..8u32 {
            let lsh = 28 - k * 4;
            let (ak, bk) = if lsh == 0 {
                (
                    self.emit_bin(BinaryOperator::ShiftRight, a_i, sh28),
                    self.emit_bin(BinaryOperator::ShiftRight, b_i, sh28),
                )
            } else {
                let sh = self.lit_u32(lsh);
                let ta = self.emit_bin(BinaryOperator::ShiftLeft, a_i, sh);
                let tb = self.emit_bin(BinaryOperator::ShiftLeft, b_i, sh);
                (
                    self.emit_bin(BinaryOperator::ShiftRight, ta, sh28),
                    self.emit_bin(BinaryOperator::ShiftRight, tb, sh28),
                )
            };
            let prod = self.emit_bin(BinaryOperator::Multiply, ak, bk);
            dot = Some(match dot {
                None => prod,
                Some(prev) => self.emit_bin(BinaryOperator::Add, prev, prod),
            });
        }
        let dot = dot.unwrap_or_else(|| self.lit_i32(0));
        self.emit_add_sat_i32(dot, acc, clamp)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn translate_vop3p(
        &mut self,
        op: u8,
        vdst: u8,
        src0: u16,
        src1: u16,
        src2: u16,
        clamp: bool,
        op_sel: u8,
        op_sel_hi: u8,
        neg_lo: u8,
        neg_hi: u8,
        literal: Option<u32>,
    ) -> bool {
        let read_pk = |this: &mut Self, s: u16, idx: u8| {
            let bit = 1u8 << idx;
            this.read_src_pk_f16(
                s,
                literal,
                (op_sel & bit) != 0,
                (op_sel_hi & bit) != 0,
                (neg_lo & bit) != 0,
                (neg_hi & bit) != 0,
            )
        };
        let pack_and_store = |this: &mut Self, mut vec2_val: Handle<Expression>| {
            if clamp {
                let z = this.lit_f32(0.0);
                let o = this.lit_f32(1.0);
                let lo = this.emit_expr(Expression::Splat {
                    size: VectorSize::Bi,
                    value: z,
                });
                let hi = this.emit_expr(Expression::Splat {
                    size: VectorSize::Bi,
                    value: o,
                });
                vec2_val = this.emit_expr(Expression::Math {
                    fun: MathFunction::Clamp,
                    arg: vec2_val,
                    arg1: Some(lo),
                    arg2: Some(hi),
                    arg3: None,
                });
            }
            let packed = this.emit_expr(Expression::Math {
                fun: MathFunction::Pack2x16float,
                arg: vec2_val,
                arg1: None,
                arg2: None,
                arg3: None,
            });
            this.store_vgpr_u32(vdst, packed);
        };

        match op {
            // v_pk_mad_i16: packed 2xi16 a * b + c (optional i16 clamp)
            0x00 => {
                let (a0, a1) =
                    self.read_pk_i16_lanes(src0, literal, (op_sel & 1) != 0, (op_sel_hi & 1) != 0);
                let (b0, b1) =
                    self.read_pk_i16_lanes(src1, literal, (op_sel & 2) != 0, (op_sel_hi & 2) != 0);
                let (c0, c1) =
                    self.read_pk_i16_lanes(src2, literal, (op_sel & 4) != 0, (op_sel_hi & 4) != 0);
                let p0 = self.emit_bin(BinaryOperator::Multiply, a0, b0);
                let p1 = self.emit_bin(BinaryOperator::Multiply, a1, b1);
                let mut r0 = self.emit_bin(BinaryOperator::Add, p0, c0);
                let mut r1 = self.emit_bin(BinaryOperator::Add, p1, c1);
                if clamp {
                    let lo_i16 = self.lit_i32(-32768);
                    let hi_i16 = self.lit_i32(32767);
                    r0 = self.emit_expr(Expression::Math {
                        fun: MathFunction::Clamp,
                        arg: r0,
                        arg1: Some(lo_i16),
                        arg2: Some(hi_i16),
                        arg3: None,
                    });
                    r1 = self.emit_expr(Expression::Math {
                        fun: MathFunction::Clamp,
                        arg: r1,
                        arg1: Some(lo_i16),
                        arg2: Some(hi_i16),
                        arg3: None,
                    });
                }
                let u0 = self.bitcast_i32_to_u32(r0);
                let u1 = self.bitcast_i32_to_u32(r1);
                self.pack_u16_pair_and_store(vdst, u0, u1);
                true
            }
            // v_pk_mul_lo_u16: packed 2xu16 (a * b) & 0xFFFF
            0x01 => {
                let (a0, a1) =
                    self.read_pk_u16_lanes(src0, literal, (op_sel & 1) != 0, (op_sel_hi & 1) != 0);
                let (b0, b1) =
                    self.read_pk_u16_lanes(src1, literal, (op_sel & 2) != 0, (op_sel_hi & 2) != 0);
                let r0 = self.emit_bin(BinaryOperator::Multiply, a0, b0);
                let r1 = self.emit_bin(BinaryOperator::Multiply, a1, b1);
                self.pack_u16_pair_and_store(vdst, r0, r1);
                true
            }
            // v_pk_add_i16 (0x02) / v_pk_sub_i16 (0x03): packed 2xi16 add/sub (optional i16 clamp)
            0x02 | 0x03 => {
                let (a0, a1) =
                    self.read_pk_i16_lanes(src0, literal, (op_sel & 1) != 0, (op_sel_hi & 1) != 0);
                let (b0, b1) =
                    self.read_pk_i16_lanes(src1, literal, (op_sel & 2) != 0, (op_sel_hi & 2) != 0);
                let bin = if op == 0x02 {
                    BinaryOperator::Add
                } else {
                    BinaryOperator::Subtract
                };
                let mut r0 = self.emit_bin(bin, a0, b0);
                let mut r1 = self.emit_bin(bin, a1, b1);
                if clamp {
                    let lo_i16 = self.lit_i32(-32768);
                    let hi_i16 = self.lit_i32(32767);
                    r0 = self.emit_expr(Expression::Math {
                        fun: MathFunction::Clamp,
                        arg: r0,
                        arg1: Some(lo_i16),
                        arg2: Some(hi_i16),
                        arg3: None,
                    });
                    r1 = self.emit_expr(Expression::Math {
                        fun: MathFunction::Clamp,
                        arg: r1,
                        arg1: Some(lo_i16),
                        arg2: Some(hi_i16),
                        arg3: None,
                    });
                }
                let u0 = self.bitcast_i32_to_u32(r0);
                let u1 = self.bitcast_i32_to_u32(r1);
                self.pack_u16_pair_and_store(vdst, u0, u1);
                true
            }
            // v_pk_lshlrev_b16 (0x04) / v_pk_lshrrev_b16 (0x05): packed 2xu16 src1 <</>> (src0 & 15)
            0x04 | 0x05 => {
                let (a0, a1) =
                    self.read_pk_u16_lanes(src0, literal, (op_sel & 1) != 0, (op_sel_hi & 1) != 0);
                let (b0, b1) =
                    self.read_pk_u16_lanes(src1, literal, (op_sel & 2) != 0, (op_sel_hi & 2) != 0);
                let mask15 = self.lit_u32(15);
                let sh0 = self.emit_bin(BinaryOperator::And, a0, mask15);
                let sh1 = self.emit_bin(BinaryOperator::And, a1, mask15);
                let bin = if op == 0x04 {
                    BinaryOperator::ShiftLeft
                } else {
                    BinaryOperator::ShiftRight
                };
                let r0 = self.emit_bin(bin, b0, sh0);
                let r1 = self.emit_bin(bin, b1, sh1);
                self.pack_u16_pair_and_store(vdst, r0, r1);
                true
            }
            // v_pk_ashrrev_i16: packed 2xi16 i16(src1) >> (src0 & 15)
            0x06 => {
                let (a0, a1) =
                    self.read_pk_u16_lanes(src0, literal, (op_sel & 1) != 0, (op_sel_hi & 1) != 0);
                let (b0, b1) =
                    self.read_pk_i16_lanes(src1, literal, (op_sel & 2) != 0, (op_sel_hi & 2) != 0);
                let mask15 = self.lit_u32(15);
                let sh0 = self.emit_bin(BinaryOperator::And, a0, mask15);
                let sh1 = self.emit_bin(BinaryOperator::And, a1, mask15);
                let r0 = self.emit_bin(BinaryOperator::ShiftRight, b0, sh0);
                let r1 = self.emit_bin(BinaryOperator::ShiftRight, b1, sh1);
                let u0 = self.bitcast_i32_to_u32(r0);
                let u1 = self.bitcast_i32_to_u32(r1);
                self.pack_u16_pair_and_store(vdst, u0, u1);
                true
            }
            // v_pk_max_i16 (0x07) / v_pk_min_i16 (0x08)
            0x07 | 0x08 => {
                let (a0, a1) =
                    self.read_pk_i16_lanes(src0, literal, (op_sel & 1) != 0, (op_sel_hi & 1) != 0);
                let (b0, b1) =
                    self.read_pk_i16_lanes(src1, literal, (op_sel & 2) != 0, (op_sel_hi & 2) != 0);
                let fun = if op == 0x07 {
                    MathFunction::Max
                } else {
                    MathFunction::Min
                };
                let r0 = self.emit_expr(Expression::Math {
                    fun,
                    arg: a0,
                    arg1: Some(b0),
                    arg2: None,
                    arg3: None,
                });
                let r1 = self.emit_expr(Expression::Math {
                    fun,
                    arg: a1,
                    arg1: Some(b1),
                    arg2: None,
                    arg3: None,
                });
                let u0 = self.bitcast_i32_to_u32(r0);
                let u1 = self.bitcast_i32_to_u32(r1);
                self.pack_u16_pair_and_store(vdst, u0, u1);
                true
            }
            // v_pk_mad_u16: packed 2xu16 a * b + c (optional u16 clamp)
            0x09 => {
                let (a0, a1) =
                    self.read_pk_u16_lanes(src0, literal, (op_sel & 1) != 0, (op_sel_hi & 1) != 0);
                let (b0, b1) =
                    self.read_pk_u16_lanes(src1, literal, (op_sel & 2) != 0, (op_sel_hi & 2) != 0);
                let (c0, c1) =
                    self.read_pk_u16_lanes(src2, literal, (op_sel & 4) != 0, (op_sel_hi & 4) != 0);
                let p0 = self.emit_bin(BinaryOperator::Multiply, a0, b0);
                let p1 = self.emit_bin(BinaryOperator::Multiply, a1, b1);
                let mut r0 = self.emit_bin(BinaryOperator::Add, p0, c0);
                let mut r1 = self.emit_bin(BinaryOperator::Add, p1, c1);
                if clamp {
                    let max_u16 = self.lit_u32(0xFFFF);
                    r0 = self.emit_expr(Expression::Math {
                        fun: MathFunction::Min,
                        arg: r0,
                        arg1: Some(max_u16),
                        arg2: None,
                        arg3: None,
                    });
                    r1 = self.emit_expr(Expression::Math {
                        fun: MathFunction::Min,
                        arg: r1,
                        arg1: Some(max_u16),
                        arg2: None,
                        arg3: None,
                    });
                }
                self.pack_u16_pair_and_store(vdst, r0, r1);
                true
            }
            // v_pk_add_u16 (0x0A) / v_pk_sub_u16 (0x0B): packed 2xu16 add/sub (optional u16 clamp)
            0x0A | 0x0B => {
                let (a0, a1) =
                    self.read_pk_u16_lanes(src0, literal, (op_sel & 1) != 0, (op_sel_hi & 1) != 0);
                let (b0, b1) =
                    self.read_pk_u16_lanes(src1, literal, (op_sel & 2) != 0, (op_sel_hi & 2) != 0);
                let (r0, r1) = if op == 0x0A {
                    let mut s0 = self.emit_bin(BinaryOperator::Add, a0, b0);
                    let mut s1 = self.emit_bin(BinaryOperator::Add, a1, b1);
                    if clamp {
                        let max_u16 = self.lit_u32(0xFFFF);
                        s0 = self.emit_expr(Expression::Math {
                            fun: MathFunction::Min,
                            arg: s0,
                            arg1: Some(max_u16),
                            arg2: None,
                            arg3: None,
                        });
                        s1 = self.emit_expr(Expression::Math {
                            fun: MathFunction::Min,
                            arg: s1,
                            arg1: Some(max_u16),
                            arg2: None,
                            arg3: None,
                        });
                    }
                    (s0, s1)
                } else if clamp {
                    let zero = self.lit_u32(0);
                    let d0 = self.emit_bin(BinaryOperator::Subtract, a0, b0);
                    let d1 = self.emit_bin(BinaryOperator::Subtract, a1, b1);
                    let lt0 = self.emit_bin(BinaryOperator::Less, a0, b0);
                    let lt1 = self.emit_bin(BinaryOperator::Less, a1, b1);
                    (
                        self.emit_select(lt0, zero, d0),
                        self.emit_select(lt1, zero, d1),
                    )
                } else {
                    (
                        self.emit_bin(BinaryOperator::Subtract, a0, b0),
                        self.emit_bin(BinaryOperator::Subtract, a1, b1),
                    )
                };
                self.pack_u16_pair_and_store(vdst, r0, r1);
                true
            }
            // v_pk_max_u16 (0x0C) / v_pk_min_u16 (0x0D)
            0x0C | 0x0D => {
                let (a0, a1) =
                    self.read_pk_u16_lanes(src0, literal, (op_sel & 1) != 0, (op_sel_hi & 1) != 0);
                let (b0, b1) =
                    self.read_pk_u16_lanes(src1, literal, (op_sel & 2) != 0, (op_sel_hi & 2) != 0);
                let fun = if op == 0x0C {
                    MathFunction::Max
                } else {
                    MathFunction::Min
                };
                let r0 = self.emit_expr(Expression::Math {
                    fun,
                    arg: a0,
                    arg1: Some(b0),
                    arg2: None,
                    arg3: None,
                });
                let r1 = self.emit_expr(Expression::Math {
                    fun,
                    arg: a1,
                    arg1: Some(b1),
                    arg2: None,
                    arg3: None,
                });
                self.pack_u16_pair_and_store(vdst, r0, r1);
                true
            }
            // v_pk_fma_f16
            0x0E => {
                let a = read_pk(self, src0, 0);
                let b = read_pk(self, src1, 1);
                let c = read_pk(self, src2, 2);
                let res = self.emit_expr(Expression::Math {
                    fun: MathFunction::Fma,
                    arg: a,
                    arg1: Some(b),
                    arg2: Some(c),
                    arg3: None,
                });
                pack_and_store(self, res);
                true
            }
            // v_pk_add_f16 / v_pk_mul_f16
            0x0F | 0x10 => {
                let a = read_pk(self, src0, 0);
                let b = read_pk(self, src1, 1);
                let bin = if op == 0x0F {
                    BinaryOperator::Add
                } else {
                    BinaryOperator::Multiply
                };
                let res = self.emit_expr(Expression::Binary {
                    op: bin,
                    left: a,
                    right: b,
                });
                pack_and_store(self, res);
                true
            }
            // v_pk_min_f16 / v_pk_max_f16
            0x11 | 0x12 => {
                let a = read_pk(self, src0, 0);
                let b = read_pk(self, src1, 1);
                let fun = if op == 0x11 {
                    MathFunction::Min
                } else {
                    MathFunction::Max
                };
                let res = self.emit_expr(Expression::Math {
                    fun,
                    arg: a,
                    arg1: Some(b),
                    arg2: None,
                    arg3: None,
                });
                pack_and_store(self, res);
                true
            }
            // v_dot2_f32_f16: dot(unpack(src0), unpack(src1)) + src2
            0x13 => {
                let a = read_pk(self, src0, 0);
                let b = read_pk(self, src1, 1);
                let c = self.read_src_f32(src2, literal, false, (neg_lo & 4) != 0);
                let d = self.emit_expr(Expression::Math {
                    fun: MathFunction::Dot,
                    arg: a,
                    arg1: Some(b),
                    arg2: None,
                    arg3: None,
                });
                let sum = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Add,
                    left: d,
                    right: c,
                });
                let out = self.apply_float_out_mods(sum, 0, clamp);
                self.store_vgpr_f32(vdst, out);
                true
            }
            // v_dot2_i32_i16: sext16(src0.lo)*sext16(src1.lo) + sext16(src0.hi)*sext16(src1.hi) + src2
            0x14 => {
                let (a0, a1) = self.read_pk_i16_lanes(src0, literal, false, true);
                let (b0, b1) = self.read_pk_i16_lanes(src1, literal, false, true);
                let c = self.read_src_i32(src2, literal);
                let p0 = self.emit_bin(BinaryOperator::Multiply, a0, b0);
                let p1 = self.emit_bin(BinaryOperator::Multiply, a1, b1);
                let dot = self.emit_add_sat_i32(p0, p1, clamp);
                let res = self.emit_add_sat_i32(dot, c, clamp);
                self.store_vgpr_i32(vdst, res);
                true
            }
            // v_dot2_u32_u16: zext16(src0.lo)*zext16(src1.lo) + zext16(src0.hi)*zext16(src1.hi) + src2
            0x15 => {
                let (a0, a1) = self.read_pk_u16_lanes(src0, literal, false, true);
                let (b0, b1) = self.read_pk_u16_lanes(src1, literal, false, true);
                let c = self.read_src_u32(src2, literal);
                let p0 = self.emit_bin(BinaryOperator::Multiply, a0, b0);
                let p1 = self.emit_bin(BinaryOperator::Multiply, a1, b1);
                let dot = self.emit_add_sat_u32(p0, p1, clamp);
                let res = self.emit_add_sat_u32(dot, c, clamp);
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_dot4_i32_i8: sum_{k=0..4}(sext8(src0.b[k]) * sext8(src1.b[k])) + src2
            0x16 => {
                let a = self.read_src_u32(src0, literal);
                let b = self.read_src_u32(src1, literal);
                let c = self.read_src_i32(src2, literal);
                let res = self.emit_dot4_i32_i8(a, b, c, clamp);
                self.store_vgpr_i32(vdst, res);
                true
            }
            // v_dot4_u32_u8: sum_{k=0..4}(zext8(src0.b[k]) * zext8(src1.b[k])) + src2
            0x17 => {
                let a = self.read_src_u32(src0, literal);
                let b = self.read_src_u32(src1, literal);
                let c = self.read_src_u32(src2, literal);
                let mask_ff = self.lit_u32(0xFF);
                let mut dot = None;
                for k in 0..4u32 {
                    let sh = if k == 0 { None } else { Some(self.lit_u32(k * 8)) };
                    let (ak, bk) = match (k, sh) {
                        (0, _) => (
                            self.emit_bin(BinaryOperator::And, a, mask_ff),
                            self.emit_bin(BinaryOperator::And, b, mask_ff),
                        ),
                        (3, Some(sh)) => (
                            self.emit_bin(BinaryOperator::ShiftRight, a, sh),
                            self.emit_bin(BinaryOperator::ShiftRight, b, sh),
                        ),
                        (_, Some(sh)) => {
                            let ta = self.emit_bin(BinaryOperator::ShiftRight, a, sh);
                            let tb = self.emit_bin(BinaryOperator::ShiftRight, b, sh);
                            (
                                self.emit_bin(BinaryOperator::And, ta, mask_ff),
                                self.emit_bin(BinaryOperator::And, tb, mask_ff),
                            )
                        }
                        _ => unreachable!(),
                    };
                    let prod = self.emit_bin(BinaryOperator::Multiply, ak, bk);
                    dot = Some(match dot {
                        None => prod,
                        Some(prev) => self.emit_bin(BinaryOperator::Add, prev, prod),
                    });
                }
                let dot = dot.unwrap_or_else(|| self.lit_u32(0));
                let res = self.emit_add_sat_u32(dot, c, clamp);
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_dot8_i32_i4: sum_{k=0..8}(sext4(src0.n[k]) * sext4(src1.n[k])) + src2
            0x18 => {
                let a = self.read_src_u32(src0, literal);
                let b = self.read_src_u32(src1, literal);
                let c = self.read_src_i32(src2, literal);
                let res = self.emit_dot8_i32_i4(a, b, c, clamp);
                self.store_vgpr_i32(vdst, res);
                true
            }
            // v_dot8_u32_u4: sum_{k=0..8}(zext4(src0.n[k]) * zext4(src1.n[k])) + src2
            0x19 => {
                let a = self.read_src_u32(src0, literal);
                let b = self.read_src_u32(src1, literal);
                let c = self.read_src_u32(src2, literal);
                let mask_f = self.lit_u32(0xF);
                let mut dot = None;
                for k in 0..8u32 {
                    let sh = if k == 0 { None } else { Some(self.lit_u32(k * 4)) };
                    let (ak, bk) = match (k, sh) {
                        (0, _) => (
                            self.emit_bin(BinaryOperator::And, a, mask_f),
                            self.emit_bin(BinaryOperator::And, b, mask_f),
                        ),
                        (7, Some(sh)) => (
                            self.emit_bin(BinaryOperator::ShiftRight, a, sh),
                            self.emit_bin(BinaryOperator::ShiftRight, b, sh),
                        ),
                        (_, Some(sh)) => {
                            let ta = self.emit_bin(BinaryOperator::ShiftRight, a, sh);
                            let tb = self.emit_bin(BinaryOperator::ShiftRight, b, sh);
                            (
                                self.emit_bin(BinaryOperator::And, ta, mask_f),
                                self.emit_bin(BinaryOperator::And, tb, mask_f),
                            )
                        }
                        _ => unreachable!(),
                    };
                    let prod = self.emit_bin(BinaryOperator::Multiply, ak, bk);
                    dot = Some(match dot {
                        None => prod,
                        Some(prev) => self.emit_bin(BinaryOperator::Add, prev, prod),
                    });
                }
                let dot = dot.unwrap_or_else(|| self.lit_u32(0));
                let res = self.emit_add_sat_u32(dot, c, clamp);
                self.store_vgpr_u32(vdst, res);
                true
            }
            // v_fma_mix_f32 (0x20), v_fma_mixlo_f16 (0x21), v_fma_mixhi_f16 (0x22):
            //   op_sel_hi[i]: 0 = f32 source, 1 = f16 source
            //   op_sel[i]:    when f16 source, 0 = lo 16 bits, 1 = hi 16 bits
            //   neg_hi[i]:    abs modifier
            //   neg_lo[i]:    neg modifier
            0x20..=0x22 => {
                let a = self.read_src_mixed_f16_or_f32(
                    src0,
                    literal,
                    (op_sel_hi & 1) != 0,
                    (op_sel & 1) != 0,
                    (neg_hi & 1) != 0,
                    (neg_lo & 1) != 0,
                );
                let b = self.read_src_mixed_f16_or_f32(
                    src1,
                    literal,
                    (op_sel_hi & 2) != 0,
                    (op_sel & 2) != 0,
                    (neg_hi & 2) != 0,
                    (neg_lo & 2) != 0,
                );
                let c = self.read_src_mixed_f16_or_f32(
                    src2,
                    literal,
                    (op_sel_hi & 4) != 0,
                    (op_sel & 4) != 0,
                    (neg_hi & 4) != 0,
                    (neg_lo & 4) != 0,
                );
                let fma_res = self.emit_expr(Expression::Math {
                    fun: MathFunction::Fma,
                    arg: a,
                    arg1: Some(b),
                    arg2: Some(c),
                    arg3: None,
                });
                let out = self.apply_float_out_mods(fma_res, 0, clamp);
                match op {
                    0x20 => self.store_vgpr_f32(vdst, out),
                    0x21 => self.store_vgpr_f16_lo(vdst, out),
                    _ => self.store_vgpr_f16_hi(vdst, out),
                }
                true
            }
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests_wave3_valu_bitexact {
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    use crate::rdna2_to_wgsl::{
        Rdna2StageOverride, Rdna2TranslateOptions, translate_rdna2_to_wgsl,
    };
    use crate::wave_emul::interp::{Memory, Val, run_compute};

    fn words_to_bytes(words: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(words.len() * 4);
        for &w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn enc_sopp(op: u8, simm16: i16) -> u32 {
        (0b1011_1111_1u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16 as u16)
    }

    fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
        (0b1011_1110_1u32 << 23)
            | (u32::from(sdst & 0x7F) << 16)
            | (u32::from(op) << 8)
            | u32::from(ssrc0)
    }

    fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
        (0b0111_111u32 << 25)
            | (u32::from(vdst) << 17)
            | (u32::from(op) << 9)
            | u32::from(src0 & 0x1FF)
    }

    fn enc_vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
        (0b0111_110u32 << 25)
            | (u32::from(op) << 17)
            | (u32::from(vsrc1) << 9)
            | u32::from(src0 & 0x1FF)
    }

    #[allow(clippy::too_many_arguments)]
    fn enc_vop3a(
        op: u16,
        vdst: u8,
        src0: u16,
        src1: u16,
        src2: u16,
        clamp: bool,
        omod: u8,
        abs: u8,
        neg: u8,
        op_sel: u8,
    ) -> [u32; 2] {
        let w0 = (0b1101_01u32 << 26)
            | (u32::from(op & 0x3FF) << 16)
            | (u32::from(clamp) << 15)
            | (u32::from(op_sel & 0xF) << 11)
            | (u32::from(abs & 0x7) << 8)
            | u32::from(vdst);
        let w1 = (u32::from(neg & 0x7) << 29)
            | (u32::from(omod & 0x3) << 27)
            | (u32::from(src2 & 0x1FF) << 18)
            | (u32::from(src1 & 0x1FF) << 9)
            | u32::from(src0 & 0x1FF);
        [w0, w1]
    }

    fn enc_smem(op: u8, sdata: u8, sbase: u8, soffset: u8, offset: u32) -> [u32; 2] {
        let w0 = (0b1111_01u32 << 26)
            | (u32::from(op) << 18)
            | (u32::from(sdata & 0x7F) << 6)
            | u32::from(sbase & 0x3F);
        let w1 = (u32::from(soffset & 0x7F) << 25) | (offset & 0x001F_FFFF);
        [w0, w1]
    }

    fn enc_mubuf(op: u8, offset: u16, vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
        let w0 = (0b1110_00u32 << 26)
            | (u32::from(op & 0x7F) << 18)
            | u32::from(offset & 0x0FFF);
        let w1 = (u32::from(srsrc & 0x1F) << 16) | (u32::from(vdata) << 8) | u32::from(vaddr);
        [w0, w1]
    }

    fn validate_wgsl_roundtrip(wgsl: &str) -> naga::Module {
        let module = naga::front::wgsl::parse_str(wgsl)
            .unwrap_or_else(|e| panic!("WGSL parse failed:\n{wgsl}\nerror: {e}"));
        Validator::new(
            ValidationFlags::all(),
            Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("Naga validation failed:\n{wgsl}\nerror: {e:#?}"));
        module
    }

    /// Test-only WGSL rewriter that replaces builtins unimplemented in `wave_emul::interp`
    /// (`clamp`, `round`, `unpack2x16float`, `pack2x16float`) with bit-exact WGSL helpers
    /// *after* the unmodified production WGSL has already passed strict Naga validation.
    fn polyfill_wgsl_for_interp(wgsl: &str) -> String {
        fn split_top_level_args(s: &str) -> Vec<String> {
            let mut args = Vec::new();
            let mut depth = 0usize;
            let mut start = 0usize;
            for (i, ch) in s.char_indices() {
                match ch {
                    '(' => depth += 1,
                    ')' => depth = depth.saturating_sub(1),
                    ',' if depth == 0 => {
                        args.push(s[start..i].trim().to_string());
                        start = i + 1;
                    }
                    _ => {}
                }
            }
            args.push(s[start..].trim().to_string());
            args
        }

        fn rewrite_call(src: &str, name: &str, f: &dyn Fn(&[String]) -> String) -> String {
            let needle = format!("{name}(");
            let mut out = src.to_string();
            loop {
                // Find the innermost occurrence so nested calls rewrite cleanly.
                let mut found = None;
                let mut search_from = 0usize;
                while let Some(rel) = out[search_from..].find(&needle) {
                    let pos = search_from + rel;
                    let prev_ok = pos == 0
                        || !out.as_bytes()[pos - 1].is_ascii_alphanumeric()
                            && out.as_bytes()[pos - 1] != b'_';
                    if prev_ok {
                        found = Some(pos);
                    }
                    search_from = pos + needle.len();
                }
                let Some(pos) = found else { break };
                let after = &out[pos + needle.len()..];
                let mut depth = 1usize;
                let mut end = 0usize;
                for (i, ch) in after.char_indices() {
                    match ch {
                        '(' => depth += 1,
                        ')' => {
                            depth -= 1;
                            if depth == 0 {
                                end = i;
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                let args = split_top_level_args(&after[..end]);
                let repl = f(&args);
                out = format!("{}{repl}{}", &out[..pos], &after[end + 1..]);
            }
            out
        }

        let mut s = wgsl.to_string();
        let needs_round = s.contains("round(");
        let needs_unpack = s.contains("unpack2x16float(");
        let needs_pack = s.contains("pack2x16float(");
        s = rewrite_call(&s, "clamp", &|a| {
            format!("min(max({}, {}), {})", a[0], a[1], a[2])
        });
        s = rewrite_call(&s, "abs", &|a| {
            format!("bitcast<f32>((bitcast<u32>({}) & 2147483647u))", a[0])
        });
        if needs_round {
            s = rewrite_call(&s, "round", &|a| format!("pg6_test_round({})", a[0]));
        }
        if needs_unpack {
            s = rewrite_call(&s, "unpack2x16float", &|a| {
                format!("pg6_test_unpack2x16f({})", a[0])
            });
        }
        if needs_pack {
            s = rewrite_call(&s, "pack2x16float", &|a| {
                format!("pg6_test_pack2x16f({})", a[0])
            });
        }

        let mut helpers = String::new();
        if needs_round {
            // Exact round-to-nearest-even for |x| <= 65535.0 (covers all SNORM16/UNORM16 inputs).
            helpers.push_str(
                "fn pg6_test_round(x: f32) -> f32 {\n\
                 let is_neg = (x < 0.0);\n\
                 let ax = select(x, -x, is_neg);\n\
                 let ti = i32(ax);\n\
                 let tf = f32(ti);\n\
                 let frac = (ax - tf);\n\
                 let is_odd = ((ti & 1i) != 0i);\n\
                 let up = ((frac > 0.5) || ((frac == 0.5) && is_odd));\n\
                 let r = select(tf, (tf + 1.0), up);\n\
                 return select(r, -r, is_neg);\n\
                 }\n",
            );
        }
        if needs_unpack {
            helpers.push_str(
                "fn pg6_test_f16_to_f32(h: u32) -> f32 {\n\
                 let sign = ((h & 32768u) << 16u);\n\
                 let exp = ((h >> 10u) & 31u);\n\
                 let mant = (h & 1023u);\n\
                 if (exp == 0u) {\n\
                   if (mant == 0u) { return bitcast<f32>(sign); }\n\
                   var m = mant;\n\
                   var e = 113u;\n\
                   loop {\n\
                     if ((m & 1024u) != 0u) { break; }\n\
                     m = (m << 1u);\n\
                     e = (e - 1u);\n\
                   }\n\
                   return bitcast<f32>((sign | (e << 23u)) | ((m & 1023u) << 13u));\n\
                 }\n\
                 if (exp == 31u) {\n\
                   return bitcast<f32>((sign | 2139095040u) | (mant << 13u));\n\
                 }\n\
                 return bitcast<f32>((sign | ((exp + 112u) << 23u)) | (mant << 13u));\n\
                 }\n\
                 fn pg6_test_unpack2x16f(u: u32) -> vec2<f32> {\n\
                 return vec2<f32>(pg6_test_f16_to_f32(u & 65535u), pg6_test_f16_to_f32(u >> 16u));\n\
                 }\n",
            );
        }
        if needs_pack {
            helpers.push_str(
                "fn pg6_test_f32_to_f16(v: f32) -> u32 {\n\
                 let b = bitcast<u32>(v);\n\
                 let sign = ((b >> 16u) & 32768u);\n\
                 let exp = i32((b >> 23u) & 255u);\n\
                 let mant = (b & 8388607u);\n\
                 if (exp == 255i) {\n\
                   return (sign | 31744u) | select(0u, 512u, (mant != 0u));\n\
                 }\n\
                 let he = (exp - 112i);\n\
                 if (he >= 31i) { return (sign | 31744u); }\n\
                 if (he <= 0i) { return sign; }\n\
                 return (sign | (u32(he) << 10u)) | (mant >> 13u);\n\
                 }\n\
                 fn pg6_test_pack2x16f(v: vec2<f32>) -> u32 {\n\
                 return (pg6_test_f32_to_f16(v.x) & 65535u) | (pg6_test_f32_to_f16(v.y) << 16u);\n\
                 }\n",
            );
        }
        if !helpers.is_empty() {
            if let Some(idx) = s.find("@compute") {
                s.insert_str(idx, &helpers);
            }
        }
        s
    }

    fn compile_vec_probe(body: &[u32]) -> (naga::Module, String, String) {
        let mut words = Vec::new();
        words.push(enc_sop1(0x03, 10, 4));
        words.push(enc_sop1(0x03, 11, 128));
        words.extend_from_slice(&enc_smem(0x02, 16, 5, 0x7D, 0));
        words.push(enc_vop1(0x01, 1, 128));
        for i in 0..5u8 {
            words.extend_from_slice(&enc_mubuf(0x0C, u16::from(i) * 4, 2 + i, 1, 4));
        }
        for i in 0..4u8 {
            words.push(enc_vop1(0x02, 20 + i, 256 + u16::from(2 + i)));
        }
        words.push(enc_vop1(0x01, 7, 128));
        words.extend_from_slice(body);
        words.extend_from_slice(&enc_mubuf(0x1C, 20, 6, 1, 4));
        words.extend_from_slice(&enc_mubuf(0x1C, 24, 7, 1, 4));
        words.push(enc_sopp(0x01, 0));

        let opts = Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            workgroup_size: [1, 1, 1],
            ..Default::default()
        };
        let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &opts)
            .unwrap_or_else(|e| panic!("translation failed: {e}"));
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        let _orig = validate_wgsl_roundtrip(&out.wgsl);
        let poly_wgsl = polyfill_wgsl_for_interp(&out.wgsl);
        let module = validate_wgsl_roundtrip(&poly_wgsl);
        let buf_name = module
            .global_variables
            .iter()
            .find_map(|(_, g)| {
                (g.space
                    == naga::AddressSpace::Storage {
                        access: naga::StorageAccess::LOAD | naga::StorageAccess::STORE,
                    })
                .then(|| g.name.clone())
                .flatten()
            })
            .expect("read_write storage buffer");
        (module, buf_name, out.wgsl)
    }

    fn run_vec_probe(
        module: &naga::Module,
        buf_name: &str,
        in0: u32,
        in1: u32,
        in2: u32,
        in3: u32,
        dst_init: u32,
    ) -> (u32, u32) {
        let mem = Memory::new(module);
        let data = vec![
            Val::U(in0),
            Val::U(in1),
            Val::U(in2),
            Val::U(in3),
            Val::U(dst_init),
            Val::U(0),
            Val::U(0),
            Val::U(0),
        ];
        mem.set(module, buf_name, Val::C(data));
        run_compute(module, &mem, "cs_main", [1, 1, 1]);
        let out = mem.get(module, buf_name);
        let c = out.comps();
        (c[5].u(), c[6].u())
    }

    fn f32_to_f16_bits(v: f32) -> u16 {
        let b = v.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp = ((b >> 23) & 0xFF) as i32;
        let mant = b & 0x007F_FFFF;
        if exp == 0xFF {
            return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
        }
        let half_exp = exp - 127 + 15;
        if half_exp >= 31 {
            return sign | 0x7C00;
        }
        if half_exp <= 0 {
            return sign;
        }
        sign | ((half_exp as u16) << 10) | ((mant >> 13) as u16)
    }

    fn f16_bits_to_f32(h: u16) -> f32 {
        let sign = u32::from(h & 0x8000) << 16;
        let exp = u32::from((h >> 10) & 0x1F);
        let mant = u32::from(h & 0x03FF);
        let bits = if exp == 0 {
            if mant == 0 {
                sign
            } else {
                let mut m = mant;
                let mut e = 127 - 14;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                sign | (e << 23) | ((m & 0x03FF) << 13)
            }
        } else if exp == 31 {
            sign | 0x7F80_0000 | (mant << 13)
        } else {
            sign | ((exp + 127 - 15) << 23) | (mant << 13)
        };
        f32::from_bits(bits)
    }

    fn ref_int64_cmp(cc: u8, is_signed: bool, a: u64, b: u64) -> bool {
        if is_signed {
            let (sa, sb) = (a as i64, b as i64);
            match cc {
                0 => false,
                1 => sa < sb,
                2 => sa == sb,
                3 => sa <= sb,
                4 => sa > sb,
                5 => sa != sb,
                6 => sa >= sb,
                _ => true,
            }
        } else {
            match cc {
                0 => false,
                1 => a < b,
                2 => a == b,
                3 => a <= b,
                4 => a > b,
                5 => a != b,
                6 => a >= b,
                _ => true,
            }
        }
    }

    fn ref_snorm16(f: f32) -> u16 {
        if f.is_nan() {
            0
        } else {
            (f.clamp(-1.0, 1.0) * 32767.0).round_ties_even() as i32 as i16 as u16
        }
    }

    fn ref_unorm16(f: f32) -> u16 {
        if f.is_nan() {
            0
        } else {
            (f.clamp(0.0, 1.0) * 65535.0).round_ties_even() as u32 as u16
        }
    }

    #[test]
    fn vopc_64bit_i64_and_u64_all_condition_codes_bit_exact() {
        let pairs: &[(u64, u64)] = &[
            (0, 0),
            (0, 1),
            (1, 0),
            (u64::MAX, 0),
            (0, u64::MAX),
            (i64::MIN as u64, i64::MAX as u64),
            (i64::MAX as u64, i64::MIN as u64),
            (i64::MIN as u64, i64::MIN as u64),
            (0x0000_0000_7FFF_FFFF, 0x0000_0000_8000_0000),
            (0x0000_0000_8000_0000, 0x0000_0000_7FFF_FFFF),
            (0xFFFF_FFFF_7FFF_FFFF, 0xFFFF_FFFF_8000_0000),
            (0xFFFF_FFFF_8000_0000, 0xFFFF_FFFF_7FFF_FFFF),
            (0x1234_5678_9ABC_DEF0, 0x1234_5678_9ABC_DEF0),
            (0x1234_5678_9ABC_DEF0, 0x1234_5678_9ABC_DEF1),
        ];

        for (base_op, is_signed) in [(0xA0u8, true), (0xE0u8, false)] {
            for cc in 0..8u8 {
                let op = base_op + cc;
                let mut body = Vec::new();
                body.push(enc_vopc(op, 20, 4));
                body.extend_from_slice(&enc_vop3a(
                    0x101, 6, 128, 129, 106, false, 0, 0, 0, 0,
                ));
                body.extend_from_slice(&enc_vop3a(
                    u16::from(op),
                    26,
                    256 + 2,
                    256 + 4,
                    0,
                    false,
                    0,
                    0,
                    0,
                    0,
                ));
                body.extend_from_slice(&enc_vop3a(
                    0x101, 7, 128, 129, 26, false, 0, 0, 0, 0,
                ));

                let (module, buf, _wgsl) = compile_vec_probe(&body);
                for &(a, b) in pairs {
                    let (got_vopc, got_vop3) = run_vec_probe(
                        &module,
                        &buf,
                        a as u32,
                        (a >> 32) as u32,
                        b as u32,
                        (b >> 32) as u32,
                        0,
                    );
                    let expected = u32::from(ref_int64_cmp(cc, is_signed, a, b));
                    assert_eq!(got_vopc, expected, "VOPC 0x{op:02X} a=0x{a:016X} b=0x{b:016X}");
                    assert_eq!(got_vop3, expected, "VOP3 0x{op:02X} a=0x{a:016X} b=0x{b:016X}");
                }
            }
        }
    }

    #[test]
    fn vopc_64bit_cmpx_updates_exec_mask_i64_and_u64() {
        for (op, is_signed, cc) in [(0xB5u8, true, 5u8), (0xF1u8, false, 1u8)] {
            let body = [
                enc_sop1(0x04, 26, 126),
                enc_vopc(op, 20, 4),
                enc_vop1(0x01, 6, 126),
                enc_sop1(0x04, 126, 26),
            ];
            let (module, buf, _wgsl) = compile_vec_probe(&body);
            for &(a, b) in &[
                (0u64, 0u64),
                (0x0000_0001_0000_0000, 0x0000_0001_0000_0000),
                (0x0000_0001_0000_0000, 0x0000_0002_0000_0000),
                (0xFFFF_FFFF_FFFF_FFFF, 0x0000_0000_0000_0000),
                (0x0000_0000_FFFF_FFFF, 0x0000_0001_0000_0000),
            ] {
                let (got_exec, _) = run_vec_probe(
                    &module,
                    &buf,
                    a as u32,
                    (a >> 32) as u32,
                    b as u32,
                    (b >> 32) as u32,
                    0,
                );
                let expected = u32::from(ref_int64_cmp(cc, is_signed, a, b));
                assert_eq!(got_exec, expected, "v_cmpx 0x{op:02X} a=0x{a:016X} b=0x{b:016X}");
            }
        }
    }

    #[test]
    fn vop3_cvt_pknorm_i16_u16_and_pk_i16_i32_bit_exact() {
        let mut body = Vec::new();
        body.extend_from_slice(&enc_vop3a(0x368, 6, 256 + 2, 256 + 3, 0, false, 0, 0, 0, 0));
        body.extend_from_slice(&enc_vop3a(0x369, 7, 256 + 2, 256 + 3, 0, false, 0, 0, 0, 0));
        let (module, buf, _wgsl) = compile_vec_probe(&body);

        let vals: &[f32] = &[
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            2.5,
            -2.5,
            1.0 / 32767.0,
            -1.0 / 32767.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7FC0_0000),
            f32::from_bits(0xFFC0_0001),
        ];
        for &a in vals {
            for &b in &[0.0f32, -1.0, 1.0, 0.5, f32::from_bits(0x7FC0_0000)] {
                let (got_i16, got_u16) =
                    run_vec_probe(&module, &buf, a.to_bits(), b.to_bits(), 0, 0, 0);
                let exp_i16 = u32::from(ref_snorm16(a)) | (u32::from(ref_snorm16(b)) << 16);
                let exp_u16 = u32::from(ref_unorm16(a)) | (u32::from(ref_unorm16(b)) << 16);
                assert_eq!(got_i16, exp_i16, "0x368({a:?}, {b:?})");
                assert_eq!(got_u16, exp_u16, "0x369({a:?}, {b:?})");
            }
        }

        // Source modifiers (abs0 + neg1) and inline constant 0.0 (src1 = 128)
        let mut mod_body = Vec::new();
        mod_body.extend_from_slice(&enc_vop3a(0x368, 6, 256 + 2, 256 + 3, 0, false, 0, 1, 2, 0));
        mod_body.extend_from_slice(&enc_vop3a(0x368, 7, 256 + 2, 128, 0, false, 0, 0, 0, 0));
        let (m2, b2, _) = compile_vec_probe(&mod_body);
        let (got_mod, got_zero_hi) = run_vec_probe(
            &m2,
            &b2,
            (-0.5f32).to_bits(),
            (1.0f32).to_bits(),
            0,
            0,
            0,
        );
        assert_eq!(
            got_mod,
            u32::from(ref_snorm16(0.5)) | (u32::from(ref_snorm16(-1.0)) << 16)
        );
        assert_eq!(got_zero_hi, u32::from(ref_snorm16(-0.5)));

        // v_cvt_pk_i16_i32 (0x36B)
        let pk_body = enc_vop3a(0x36B, 6, 256 + 2, 256 + 3, 0, false, 0, 0, 0, 0);
        let (m3, b3, _) = compile_vec_probe(&pk_body);
        for &(a, b) in &[
            (0i32, 0i32),
            (-1, 1),
            (i32::MIN, i32::MAX),
            (-32769, 32768),
            (-32768, 32767),
        ] {
            let (got, _) = run_vec_probe(&m3, &b3, a as u32, b as u32, 0, 0, 0);
            let lo = a.clamp(-32768, 32767) as i16 as u16;
            let hi = b.clamp(-32768, 32767) as i16 as u16;
            assert_eq!(got, u32::from(lo) | (u32::from(hi) << 16));
        }
    }

    #[test]
    fn vop1_f16_and_vop3_u8_conversions_nan_safe() {
        let f16_nan = 0x7E00u32;
        let f16_half = u32::from(f32_to_f16_bits(0.5));
        let f16_neg1 = u32::from(f32_to_f16_bits(-1.0));
        let f16_neg_zero = 0x8000u32;

        for (vop1_op, input_h, exp_lo) in [
            (0x52u8, f16_nan, 0u16),
            (0x52u8, f16_neg1, 0u16),
            (0x52u8, f16_neg_zero, 0u16),
            (0x53u8, f16_nan, 0u16),
            (0x53u8, f16_neg1, (-1i16) as u16),
            (0x63u8, f16_nan, 0u16),
            (0x63u8, f16_neg1, (-32767i16) as u16),
            (0x64u8, f16_nan, 0u16),
            (0x64u8, f16_half, ref_unorm16(0.5)),
        ] {
            let body = [enc_vop1(vop1_op, 6, 256 + 2)];
            let (module, buf, _) = compile_vec_probe(&body);
            let (got, _) = run_vec_probe(&module, &buf, input_h, 0, 0, 0, 0xCAFE_1234);
            assert_eq!(got, 0xCAFE_0000 | u32::from(exp_lo));
        }

        let body = enc_vop3a(0x15E, 6, 256 + 2, 256 + 3, 256 + 4, false, 0, 0, 0, 0);
        let (module, buf, _) = compile_vec_probe(&body);
        let (got_nan, _) = run_vec_probe(&module, &buf, 0x7FC0_0000, 1, 0xAABB_CCDD, 0, 0);
        assert_eq!(got_nan, 0xAABB_00DD);
        let (got_ok, _) = run_vec_probe(&module, &buf, 200.0f32.to_bits(), 2, 0xAABB_CCDD, 0, 0);
        assert_eq!(got_ok, 0xAAC8_CCDD);
    }

    #[test]
    fn vop3_int16_alu_family_op_sel_clamp_and_shift_masking_bit_exact() {
        let dst_seed = 0xDEAD_BEEFu32;
        let ops: &[(u16, bool)] = &[
            (0x303, false),
            (0x303, true),
            (0x304, false),
            (0x304, true),
            (0x305, false),
            (0x309, false),
            (0x30A, false),
            (0x30B, false),
            (0x30C, false),
            (0x30D, false),
            (0x30D, true),
            (0x30E, false),
            (0x30E, true),
            (0x314, false),
            (0x315, false),
            (0x316, false),
        ];
        let sample_pairs: &[(u16, u16)] = &[
            (0x0000, 0x0000),
            (0xFFFF, 0x0001),
            (0x0003, 0x0007),
            (0x8000, 0x7FFF),
            (0x7FFF, 0x8000),
            (0x8000, 0x8000),
            (0x0013, 0x8001),
            (0x0024, 0xF0F0),
            (0x000F, 0x8000),
            (0x1234, 0x5678),
        ];
        let ref_eval = |op: u16, clamp: bool, a: u16, b: u16| -> u16 {
            let (ai, bi) = (a as i16, b as i16);
            match op {
                0x303 => if clamp { a.saturating_add(b) } else { a.wrapping_add(b) },
                0x304 => if clamp { a.saturating_sub(b) } else { a.wrapping_sub(b) },
                0x305 => a.wrapping_mul(b),
                0x309 => a.max(b),
                0x30A => ai.max(bi) as u16,
                0x30B => a.min(b),
                0x30C => ai.min(bi) as u16,
                0x30D => if clamp { ai.saturating_add(bi) as u16 } else { ai.wrapping_add(bi) as u16 },
                0x30E => if clamp { ai.saturating_sub(bi) as u16 } else { ai.wrapping_sub(bi) as u16 },
                0x314 => b.wrapping_shl(u32::from(a & 15)),
                0x315 => b.wrapping_shr(u32::from(a & 15)),
                0x316 => bi.wrapping_shr(u32::from(a & 15)) as u16,
                _ => unreachable!(),
            }
        };

        for &(op, clamp) in ops {
            let mut body = Vec::new();
            body.push(enc_vop1(0x01, 7, 256 + 6));
            body.extend_from_slice(&enc_vop3a(
                op,
                6,
                256 + 2,
                256 + 3,
                0,
                clamp,
                0,
                0,
                0,
                0x0,
            ));
            body.extend_from_slice(&enc_vop3a(
                op,
                7,
                256 + 2,
                256 + 3,
                0,
                clamp,
                0,
                0,
                0,
                0xB,
            ));
            let (module, buf, _) = compile_vec_probe(&body);
            for &(a, b) in sample_pairs {
                let a_hi = a.wrapping_add(5);
                let b_hi = b.wrapping_add(9);
                let v2 = u32::from(a) | (u32::from(a_hi) << 16);
                let v3 = u32::from(b) | (u32::from(b_hi) << 16);
                let (got_lo, got_hi) = run_vec_probe(&module, &buf, v2, v3, 0, 0, dst_seed);
                let exp_lo = (dst_seed & 0xFFFF_0000) | u32::from(ref_eval(op, clamp, a, b));
                let exp_hi =
                    (dst_seed & 0x0000_FFFF) | (u32::from(ref_eval(op, clamp, a_hi, b_hi)) << 16);
                assert_eq!(got_lo, exp_lo, "VOP3 0x{op:03X} clamp={clamp} lo");
                assert_eq!(got_hi, exp_hi, "VOP3 0x{op:03X} clamp={clamp} hi");
            }
        }
    }

    #[test]
    fn vop3_minmaxmed3_16_f16_i16_u16_bit_exact() {
        let dst_seed = 0x1357_2468u32;
        let int_triples: &[(u16, u16, u16)] = &[
            (0x8000, 0x7FFF, 0x0000),
            (0xFFFF, 0x0000, 0x8000),
            (0x0005, 0x0001, 0x0003),
            (0xFFFE, 0xFFFD, 0xFFFF),
            (0x1234, 0x1234, 0x0001),
        ];
        for op in [0x352u16, 0x353, 0x355, 0x356, 0x358, 0x359] {
            let mut body = Vec::new();
            body.push(enc_vop1(0x01, 7, 256 + 6));
            body.extend_from_slice(&enc_vop3a(
                op,
                6,
                256 + 2,
                256 + 3,
                256 + 4,
                false,
                0,
                0,
                0,
                0x0,
            ));
            body.extend_from_slice(&enc_vop3a(
                op,
                7,
                256 + 2,
                256 + 3,
                256 + 4,
                false,
                0,
                0,
                0,
                0xF,
            ));
            let (module, buf, _) = compile_vec_probe(&body);
            let is_signed = matches!(op, 0x352 | 0x355 | 0x358);
            let sorted_idx = match (op - 0x351) / 3 {
                0 => 0usize, // min3
                1 => 2usize, // max3
                _ => 1usize, // med3
            };
            let ref_int = |a: u16, b: u16, c: u16| -> u16 {
                if is_signed {
                    let mut v = [a as i16, b as i16, c as i16];
                    v.sort();
                    v[sorted_idx] as u16
                } else {
                    let mut v = [a, b, c];
                    v.sort();
                    v[sorted_idx]
                }
            };
            for &(a, b, c) in int_triples {
                let v2 = u32::from(a) | (u32::from(c) << 16);
                let v3 = u32::from(b) | (u32::from(a) << 16);
                let v4 = u32::from(c) | (u32::from(b) << 16);
                let (got_lo, got_hi) = run_vec_probe(&module, &buf, v2, v3, v4, 0, dst_seed);
                assert_eq!(
                    got_lo,
                    (dst_seed & 0xFFFF_0000) | u32::from(ref_int(a, b, c)),
                    "0x{op:03X} lo"
                );
                assert_eq!(
                    got_hi,
                    (dst_seed & 0x0000_FFFF) | (u32::from(ref_int(c, a, b)) << 16),
                    "0x{op:03X} hi"
                );
            }
        }

        for op in [0x351u16, 0x354, 0x357] {
            let mut body = Vec::new();
            body.push(enc_vop1(0x01, 7, 256 + 6));
            body.extend_from_slice(&enc_vop3a(
                op,
                6,
                256 + 2,
                256 + 3,
                256 + 4,
                false,
                0,
                0,
                0,
                0x0,
            ));
            body.extend_from_slice(&enc_vop3a(
                op,
                7,
                256 + 2,
                256 + 3,
                256 + 4,
                true,
                0,
                0,
                1,
                0xF,
            ));
            let (module, buf, _) = compile_vec_probe(&body);
            let a = f32_to_f16_bits(-2.0);
            let b = f32_to_f16_bits(0.5);
            let c = f32_to_f16_bits(3.0);
            let v2 = u32::from(a) | (u32::from(a) << 16);
            let v3 = u32::from(b) | (u32::from(b) << 16);
            let v4 = u32::from(c) | (u32::from(c) << 16);
            let (got_lo, got_hi) = run_vec_probe(&module, &buf, v2, v3, v4, 0, dst_seed);
            let (exp_lo_f, exp_hi_f) = match op {
                0x351 => (-2.0f32, 0.5f32),
                0x354 => (3.0f32, 1.0f32),
                _ => (0.5f32, 1.0f32),
            };
            assert_eq!(got_lo & 0xFFFF_0000, dst_seed & 0xFFFF_0000);
            assert_eq!(f16_bits_to_f32((got_lo & 0xFFFF) as u16), exp_lo_f);
            assert_eq!(got_hi & 0x0000_FFFF, dst_seed & 0x0000_FFFF);
            assert_eq!(f16_bits_to_f32((got_hi >> 16) as u16), exp_hi_f);
        }
    }
}
