#![forbid(unsafe_code)]

//! Fragment `ds_swizzle_b32` (`QuadPerm`) lowering via core WebGPU 1.0 `dpdxFine`/`dpdyFine`
//! + `@builtin(position)` parity, and lossless `RGB9E5_SHAREDEXP` packing for 3-channel
//! (`dmask=0x7`) float `image_store` writes to `r32uint`-aliased storage textures.

use std::fmt::Write as _;

use naga::{
    BinaryOperator, DerivativeAxis, DerivativeControl, Expression, Function, FunctionArgument,
    FunctionResult, Handle, Literal, MathFunction, Range, ScalarKind, Span, Statement, Type,
    UnaryOperator, VectorSize,
};

use crate::rdna2::{Rdna2SwizzleMode, decode_ds_swizzle_offset};

use super::ir_state::IrEmitter;
use super::isa_helpers::checked_vgpr_reg;

/// Diagnostic counters for translation fallbacks that could otherwise hide degraded quality.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TranslateFallbackStats {
    /// Implicit-LOD / bias / compare texture samples downgraded to explicit level 0 (non-fragment stages).
    pub sample_lod0_downgrades: usize,
    /// DPP16/DPP8 instructions that fell back to self-lane (`raw_u`) because no cross-lane backend applied.
    pub dpp_self_lane_fallbacks: usize,
    /// Fragment `ds_swizzle_b32` instructions that fell back to self-lane (e.g. missing `@builtin(position)`).
    pub swizzle_self_lane_fallbacks: usize,
}

impl TranslateFallbackStats {
    #[inline]
    pub const fn is_zero(self) -> bool {
        self.sample_lod0_downgrades == 0
            && self.dpp_self_lane_fallbacks == 0
            && self.swizzle_self_lane_fallbacks == 0
    }

    pub(crate) fn write_json(&self, out: &mut String) {
        let _ = writeln!(
            out,
            "  \"fallback_stats\": {{\"sample_lod0_downgrades\": {}, \"dpp_self_lane_fallbacks\": {}, \"swizzle_self_lane_fallbacks\": {}}},",
            self.sample_lod0_downgrades,
            self.dpp_self_lane_fallbacks,
            self.swizzle_self_lane_fallbacks
        );
    }
}

const FN_PACK_RGB9E5: &str = "pg6_pack_rgb9e5";

/// Decode a `ds_swizzle_b32` 16-bit immediate as a 4-lane intra-quad permutation `[l0, l1, l2, l3]`
/// whenever the swizzle stays strictly inside each 2x2 pixel quad:
/// - `QDMode` (`bit 15 == 1`): always a 4-lane quad permute (`lanes[q]` for `q in 0..4`).
/// - `BitMode` (`bit 15 == 0`): strictly intra-quad iff bits `[4:2]` are preserved identically
///   (`(and_mask & 0x1C) == 0x1C`, `(or_mask & 0x1C) == 0`, `(xor_mask & 0x1C) == 0`), e.g.
///   XOR-1/2/3 swaps or quad broadcasts.
pub(super) const fn decode_fragment_quad_swizzle(imm16: u16) -> Option<[u8; 4]> {
    match decode_ds_swizzle_offset(imm16) {
        Rdna2SwizzleMode::QuadPerm { lanes } => Some(lanes),
        Rdna2SwizzleMode::BitMode {
            and_mask,
            or_mask,
            xor_mask,
        } => {
            if (and_mask & 0x1C) == 0x1C && (or_mask & 0x1C) == 0 && (xor_mask & 0x1C) == 0 {
                Some([
                    (((0 & and_mask) | or_mask) ^ xor_mask) & 3,
                    (((1 & and_mask) | or_mask) ^ xor_mask) & 3,
                    (((2 & and_mask) | or_mask) ^ xor_mask) & 3,
                    (((3 & and_mask) | or_mask) ^ xor_mask) & 3,
                ])
            } else {
                None
            }
        }
    }
}

impl IrEmitter {
    /// Lower any 32-bit Fragment-stage intra-quad lane permutation (`lanes[q]` for `q in 0..4`)
    /// without `subgroups` using core WebGPU 1.0 `dpdxFine` / `dpdyFine` and `@builtin(position)`
    /// quad parity.
    ///
    /// Splits `val_u32` into two exact 16-bit integer lanes `vec2<f32>(f32(u & 0xFFFFu), f32(u >> 16u))`
    /// before taking derivatives and repacks the result to `u32`. Because every integer in
    /// `-65535..=+65535` is exact in IEEE-754 `f32`, this is 100% bit-exact for ALL 32-bit
    /// bit patterns — including `f16` in low 16 bits (`0x0000XXXX`, which would otherwise flush
    /// to zero as an `f32` subnormal under GPU FTZ!), packed `2xf16`, `f32` (including `NaN`/`Inf`/`-0.0`),
    /// and integer registers.
    ///
    /// Fragment modules emit `diagnostic(off, derivative_uniformity);`, so derivatives remain valid
    /// in ALL fragment control flow (uniform, nested `if`/`loop`, and post-`discard`).
    pub(super) fn emit_fragment_quad_perm_u32(
        &mut self,
        val_u32: Handle<Expression>,
        lanes: [u8; 4],
    ) -> Option<Handle<Expression>> {
        let rels = [
            lanes[0] ^ 0,
            lanes[1] ^ 1,
            lanes[2] ^ 2,
            lanes[3] ^ 3,
        ];
        if rels == [0, 0, 0, 0] {
            return Some(val_u32);
        }
        let pos_arg = self.frag_pos_arg?;

        let mask16 = self.lit_u32(0xFFFF);
        let sh16 = self.lit_u32(16);
        let lo_u = self.emit_bin(BinaryOperator::And, val_u32, mask16);
        let hi_u = self.emit_bin(BinaryOperator::ShiftRight, val_u32, sh16);
        let lo_f = self.emit_expr(Expression::As {
            expr: lo_u,
            kind: ScalarKind::Float,
            convert: Some(4),
        });
        let hi_f = self.emit_expr(Expression::As {
            expr: hi_u,
            kind: ScalarKind::Float,
            convert: Some(4),
        });
        let val = self.emit_expr(Expression::Compose {
            ty: self.types.vec2_f32_ty,
            components: vec![lo_f, hi_f],
        });

        let needs_x = rels.iter().any(|&r| r == 1 || r == 3);
        let needs_y = rels.iter().any(|&r| r == 2);
        let needs_diag = rels.iter().any(|&r| r == 3);
        let needs_px = needs_x || rels[0] != rels[1] || rels[2] != rels[3];
        let needs_py = needs_y || needs_diag || rels[0] != rels[2] || rels[1] != rels[3];

        let pos = self.raw_expr(Expression::FunctionArgument(pos_arg));
        let one = self.lit_u32(1);
        let zero = self.lit_u32(0);

        let is_odd_x = if needs_px {
            let pos_x = self.emit_expr(Expression::AccessIndex {
                base: pos,
                index: 0,
            });
            let ix = self.emit_expr(Expression::As {
                expr: pos_x,
                kind: ScalarKind::Uint,
                convert: Some(4),
            });
            let px = self.emit_bin(BinaryOperator::And, ix, one);
            Some(self.emit_bin(BinaryOperator::NotEqual, px, zero))
        } else {
            None
        };

        let is_odd_y = if needs_py {
            let pos_y = self.emit_expr(Expression::AccessIndex {
                base: pos,
                index: 1,
            });
            let iy = self.emit_expr(Expression::As {
                expr: pos_y,
                kind: ScalarKind::Uint,
                convert: Some(4),
            });
            let py = self.emit_bin(BinaryOperator::And, iy, one);
            Some(self.emit_bin(BinaryOperator::NotEqual, py, zero))
        } else {
            None
        };

        let other_x = if needs_x {
            let dx = self.emit_expr(Expression::Derivative {
                axis: DerivativeAxis::X,
                ctrl: DerivativeControl::Fine,
                expr: val,
            });
            let neg_dx = self.emit_expr(Expression::Unary {
                op: UnaryOperator::Negate,
                expr: dx,
            });
            let step_x = self.emit_select(is_odd_x.unwrap(), neg_dx, dx);
            Some(self.emit_bin(BinaryOperator::Add, val, step_x))
        } else {
            None
        };

        let other_y = if needs_y {
            let dy = self.emit_expr(Expression::Derivative {
                axis: DerivativeAxis::Y,
                ctrl: DerivativeControl::Fine,
                expr: val,
            });
            let neg_dy = self.emit_expr(Expression::Unary {
                op: UnaryOperator::Negate,
                expr: dy,
            });
            let step_y = self.emit_select(is_odd_y.unwrap(), neg_dy, dy);
            Some(self.emit_bin(BinaryOperator::Add, val, step_y))
        } else {
            None
        };

        let diag = if needs_diag {
            let ox = other_x.unwrap();
            let dy_ox = self.emit_expr(Expression::Derivative {
                axis: DerivativeAxis::Y,
                ctrl: DerivativeControl::Fine,
                expr: ox,
            });
            let neg_dy_ox = self.emit_expr(Expression::Unary {
                op: UnaryOperator::Negate,
                expr: dy_ox,
            });
            let step_diag = self.emit_select(is_odd_y.unwrap(), neg_dy_ox, dy_ox);
            Some(self.emit_bin(BinaryOperator::Add, ox, step_diag))
        } else {
            None
        };

        let pick_rel = |rel: u8| -> Handle<Expression> {
            match rel {
                1 => other_x.unwrap(),
                2 => other_y.unwrap(),
                3 => diag.unwrap(),
                _ => val,
            }
        };

        let v0 = pick_rel(rels[0]);
        let v1 = pick_rel(rels[1]);
        let v2 = pick_rel(rels[2]);
        let v3 = pick_rel(rels[3]);

        let top = if rels[0] == rels[1] {
            v0
        } else {
            self.emit_select(is_odd_x.unwrap(), v1, v0)
        };
        let bot = if rels[2] == rels[3] {
            v2
        } else {
            self.emit_select(is_odd_x.unwrap(), v3, v2)
        };
        let res = if rels[0] == rels[2] && rels[1] == rels[3] {
            top
        } else {
            self.emit_select(is_odd_y.unwrap(), bot, top)
        };

        let zero_f = self.lit_f32(0.0);
        let max16_f = self.lit_f32(65535.0);
        let zero_v = self.emit_expr(Expression::Splat {
            size: VectorSize::Bi,
            value: zero_f,
        });
        let max16_v = self.emit_expr(Expression::Splat {
            size: VectorSize::Bi,
            value: max16_f,
        });
        let clamped = self.emit_expr(Expression::Math {
            fun: MathFunction::Clamp,
            arg: res,
            arg1: Some(zero_v),
            arg2: Some(max16_v),
            arg3: None,
        });
        let res_lo_f = self.emit_expr(Expression::AccessIndex {
            base: clamped,
            index: 0,
        });
        let res_hi_f = self.emit_expr(Expression::AccessIndex {
            base: clamped,
            index: 1,
        });
        let res_lo_u = self.emit_expr(Expression::As {
            expr: res_lo_f,
            kind: ScalarKind::Uint,
            convert: Some(4),
        });
        let res_hi_u = self.emit_expr(Expression::As {
            expr: res_hi_f,
            kind: ScalarKind::Uint,
            convert: Some(4),
        });
        let res_hi_sh = self.emit_bin(BinaryOperator::ShiftLeft, res_hi_u, sh16);
        Some(self.emit_bin(BinaryOperator::InclusiveOr, res_lo_u, res_hi_sh))
    }

    /// Lower a Fragment-stage intra-quad `ds_swizzle_b32` without `subgroups` using core
    /// WebGPU 1.0 `dpdxFine` / `dpdyFine` and `@builtin(position)` quad parity.
    pub(super) fn translate_fragment_quad_swizzle(
        &mut self,
        offset0: u8,
        offset1: u8,
        addr: u8,
        vdst: u8,
    ) -> bool {
        let imm16 = u16::from(offset0) | (u16::from(offset1) << 8);
        let Some(lanes) = decode_fragment_quad_swizzle(imm16) else {
            return false;
        };
        let raw_u = self.load_vgpr_offset_u32(addr, 0);
        if let Some(res_u) = self.emit_fragment_quad_perm_u32(raw_u, lanes) {
            self.store_vgpr_u32(vdst, res_u);
        } else {
            self.fallback_stats.swizzle_self_lane_fallbacks += 1;
            self.store_vgpr_u32(vdst, raw_u);
        }
        true
    }

    /// Build a `vec4<u32>(pg6_pack_rgb9e5(r, g, b), 0u, 0u, 0u)` value for a 3-channel
    /// (`dmask=0x7`) float `image_store` targeting an `r32uint`-aliased UAV texture
    /// (`DXGI_FORMAT_R9G9B9E5_SHAREDEXP` backed by `r32uint` with runtime `rgb9e5_twin`).
    pub(super) fn build_rgb9e5_store_value(
        &mut self,
        vdata: u8,
        d16: bool,
    ) -> Handle<Expression> {
        let (r, g, b) = if d16 {
            let pair0 = if checked_vgpr_reg(vdata, 0).is_some() {
                let raw0 = self.load_vgpr_offset_u32(vdata, 0);
                Some(self.emit_expr(Expression::Math {
                    fun: MathFunction::Unpack2x16float,
                    arg: raw0,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                }))
            } else {
                None
            };
            let r = match pair0 {
                Some(p) => self.emit_expr(Expression::AccessIndex { base: p, index: 0 }),
                None => self.lit_f32(0.0),
            };
            let g = match pair0 {
                Some(p) => self.emit_expr(Expression::AccessIndex { base: p, index: 1 }),
                None => self.lit_f32(0.0),
            };
            let b = if checked_vgpr_reg(vdata, 1).is_some() {
                let raw1 = self.load_vgpr_offset_u32(vdata, 1);
                let pair1 = self.emit_expr(Expression::Math {
                    fun: MathFunction::Unpack2x16float,
                    arg: raw1,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                self.emit_expr(Expression::AccessIndex {
                    base: pair1,
                    index: 0,
                })
            } else {
                self.lit_f32(0.0)
            };
            (r, g, b)
        } else {
            let r = self.load_vgpr_offset_f32(vdata, 0);
            let g = self.load_vgpr_offset_f32(vdata, 1);
            let b = self.load_vgpr_offset_f32(vdata, 2);
            (r, g, b)
        };
        let packed = self.call_pg6_pack_rgb9e5(r, g, b);
        let zero = self.lit_u32(0);
        self.emit_expr(Expression::Compose {
            ty: self.types.vec4_u32_ty,
            components: vec![packed, zero, zero, zero],
        })
    }

    fn call_pg6_pack_rgb9e5(
        &mut self,
        r: Handle<Expression>,
        g: Handle<Expression>,
        b: Handle<Expression>,
    ) -> Handle<Expression> {
        let helper = self.ensure_pg6_pack_rgb9e5();
        let res = self.raw_expr(Expression::CallResult(helper));
        self.push_stmt(Statement::Call {
            function: helper,
            arguments: vec![r, g, b],
            result: Some(res),
        });
        res
    }

    /// Lazily append pure module-scope helper `pg6_pack_rgb9e5(r: f32, g: f32, b: f32) -> u32`.
    ///
    /// Bit-exact Khronos / DXGI `R9G9B9E5_SHAREDEXP` encoder (matches runtime `rgb9e5_twin`
    /// unpacker: `ldexp(1.0, i32((b >> 27u) & 31u) - 24)` with 9-bit R/G/B mantissas):
    /// - Sanitizes `NaN`, `-0.0`, and negative values to `0.0`, clamps `+Inf` / large values to
    ///   `65408.0 = (511/512) * 2^16`.
    /// - Uses IEEE-754 exponent extraction + exact power-of-2 bitcast scale (`(151u - exp) << 23u`)
    ///   with rounding-overflow adjustment (`max_m >= 512u` -> `exp + 1u`) so every finite input
    ///   encodes without `ldexp`/`log2` precision drift or division.
    fn ensure_pg6_pack_rgb9e5(&mut self) -> Handle<Function> {
        if let Some((handle, _)) = self
            .module
            .functions
            .iter()
            .find(|(_, f)| f.name.as_deref() == Some(FN_PACK_RGB9E5))
        {
            return handle;
        }
        let f32_ty: Handle<Type> = self.types.f32_ty;
        let u32_ty: Handle<Type> = self.types.u32_ty;
        let mut func = Function {
            name: Some(FN_PACK_RGB9E5.to_string()),
            arguments: vec![
                FunctionArgument {
                    name: Some("r".to_string()),
                    ty: f32_ty,
                    binding: None,
                },
                FunctionArgument {
                    name: Some("g".to_string()),
                    ty: f32_ty,
                    binding: None,
                },
                FunctionArgument {
                    name: Some("b".to_string()),
                    ty: f32_ty,
                    binding: None,
                },
            ],
            result: Some(FunctionResult {
                ty: u32_ty,
                binding: None,
            }),
            ..Function::default()
        };

        let emit = |func: &mut Function, expr: Expression| -> Handle<Expression> {
            let h = func.expressions.append(expr, Span::UNDEFINED);
            func.body
                .push(Statement::Emit(Range::new_from_bounds(h, h)), Span::UNDEFINED);
            h
        };
        let lit_f32 = |func: &mut Function, v: f32| -> Handle<Expression> {
            func.expressions
                .append(Expression::Literal(Literal::F32(v)), Span::UNDEFINED)
        };
        let lit_u32 = |func: &mut Function, v: u32| -> Handle<Expression> {
            func.expressions
                .append(Expression::Literal(Literal::U32(v)), Span::UNDEFINED)
        };

        let arg_r = func
            .expressions
            .append(Expression::FunctionArgument(0), Span::UNDEFINED);
        let arg_g = func
            .expressions
            .append(Expression::FunctionArgument(1), Span::UNDEFINED);
        let arg_b = func
            .expressions
            .append(Expression::FunctionArgument(2), Span::UNDEFINED);

        let f_zero = lit_f32(&mut func, 0.0);
        let f_half = lit_f32(&mut func, 0.5);
        let f_max = lit_f32(&mut func, 65408.0);
        let u_zero = lit_u32(&mut func, 0);
        let u_one = lit_u32(&mut func, 1);
        let u_9 = lit_u32(&mut func, 9);
        let u_18 = lit_u32(&mut func, 18);
        let u_23 = lit_u32(&mut func, 23);
        let u_27 = lit_u32(&mut func, 27);
        let u_111 = lit_u32(&mut func, 111);
        let u_151 = lit_u32(&mut func, 151);
        let u_255 = lit_u32(&mut func, 255);
        let u_511 = lit_u32(&mut func, 511);
        let u_512 = lit_u32(&mut func, 512);

        let clamp_ch = |func: &mut Function, x: Handle<Expression>| -> Handle<Expression> {
            let gt0 = emit(
                func,
                Expression::Binary {
                    op: BinaryOperator::Greater,
                    left: x,
                    right: f_zero,
                },
            );
            let capped = emit(
                func,
                Expression::Math {
                    fun: MathFunction::Min,
                    arg: x,
                    arg1: Some(f_max),
                    arg2: None,
                    arg3: None,
                },
            );
            emit(
                func,
                Expression::Select {
                    condition: gt0,
                    accept: capped,
                    reject: f_zero,
                },
            )
        };

        let rc = clamp_ch(&mut func, arg_r);
        let gc = clamp_ch(&mut func, arg_g);
        let bc = clamp_ch(&mut func, arg_b);

        let max_gb = emit(
            &mut func,
            Expression::Math {
                fun: MathFunction::Max,
                arg: gc,
                arg1: Some(bc),
                arg2: None,
                arg3: None,
            },
        );
        let max_rgb = emit(
            &mut func,
            Expression::Math {
                fun: MathFunction::Max,
                arg: rc,
                arg1: Some(max_gb),
                arg2: None,
                arg3: None,
            },
        );

        let max_bits = emit(
            &mut func,
            Expression::As {
                expr: max_rgb,
                kind: ScalarKind::Uint,
                convert: None,
            },
        );
        let shifted_exp = emit(
            &mut func,
            Expression::Binary {
                op: BinaryOperator::ShiftRight,
                left: max_bits,
                right: u_23,
            },
        );
        let raw_exp = emit(
            &mut func,
            Expression::Binary {
                op: BinaryOperator::And,
                left: shifted_exp,
                right: u_255,
            },
        );
        let above_min = emit(
            &mut func,
            Expression::Binary {
                op: BinaryOperator::Greater,
                left: raw_exp,
                right: u_111,
            },
        );
        let sub_exp = emit(
            &mut func,
            Expression::Binary {
                op: BinaryOperator::Subtract,
                left: raw_exp,
                right: u_111,
            },
        );
        let exp_p = emit(
            &mut func,
            Expression::Select {
                condition: above_min,
                accept: sub_exp,
                reject: u_zero,
            },
        );

        let scale_exp_p = emit(
            &mut func,
            Expression::Binary {
                op: BinaryOperator::Subtract,
                left: u_151,
                right: exp_p,
            },
        );
        let scale_bits_p = emit(
            &mut func,
            Expression::Binary {
                op: BinaryOperator::ShiftLeft,
                left: scale_exp_p,
                right: u_23,
            },
        );
        let inv_scale_p = emit(
            &mut func,
            Expression::As {
                expr: scale_bits_p,
                kind: ScalarKind::Float,
                convert: None,
            },
        );
        let max_scaled = emit(
            &mut func,
            Expression::Binary {
                op: BinaryOperator::Multiply,
                left: max_rgb,
                right: inv_scale_p,
            },
        );
        let max_rounded = emit(
            &mut func,
            Expression::Binary {
                op: BinaryOperator::Add,
                left: max_scaled,
                right: f_half,
            },
        );
        let max_m = emit(
            &mut func,
            Expression::As {
                expr: max_rounded,
                kind: ScalarKind::Uint,
                convert: Some(4),
            },
        );
        let needs_bump = emit(
            &mut func,
            Expression::Binary {
                op: BinaryOperator::GreaterEqual,
                left: max_m,
                right: u_512,
            },
        );
        let exp_plus = emit(
            &mut func,
            Expression::Binary {
                op: BinaryOperator::Add,
                left: exp_p,
                right: u_one,
            },
        );
        let exp_s = emit(
            &mut func,
            Expression::Select {
                condition: needs_bump,
                accept: exp_plus,
                reject: exp_p,
            },
        );

        let scale_exp_s = emit(
            &mut func,
            Expression::Binary {
                op: BinaryOperator::Subtract,
                left: u_151,
                right: exp_s,
            },
        );
        let scale_bits_s = emit(
            &mut func,
            Expression::Binary {
                op: BinaryOperator::ShiftLeft,
                left: scale_exp_s,
                right: u_23,
            },
        );
        let inv_scale_s = emit(
            &mut func,
            Expression::As {
                expr: scale_bits_s,
                kind: ScalarKind::Float,
                convert: None,
            },
        );

        let quant = |func: &mut Function, ch: Handle<Expression>| -> Handle<Expression> {
            let prod = emit(
                func,
                Expression::Binary {
                    op: BinaryOperator::Multiply,
                    left: ch,
                    right: inv_scale_s,
                },
            );
            let biased = emit(
                func,
                Expression::Binary {
                    op: BinaryOperator::Add,
                    left: prod,
                    right: f_half,
                },
            );
            let q = emit(
                func,
                Expression::As {
                    expr: biased,
                    kind: ScalarKind::Uint,
                    convert: Some(4),
                },
            );
            emit(
                func,
                Expression::Math {
                    fun: MathFunction::Min,
                    arg: q,
                    arg1: Some(u_511),
                    arg2: None,
                    arg3: None,
                },
            )
        };

        let rm = quant(&mut func, rc);
        let gm = quant(&mut func, gc);
        let bm = quant(&mut func, bc);

        let gm_sh = emit(
            &mut func,
            Expression::Binary {
                op: BinaryOperator::ShiftLeft,
                left: gm,
                right: u_9,
            },
        );
        let bm_sh = emit(
            &mut func,
            Expression::Binary {
                op: BinaryOperator::ShiftLeft,
                left: bm,
                right: u_18,
            },
        );
        let exp_sh = emit(
            &mut func,
            Expression::Binary {
                op: BinaryOperator::ShiftLeft,
                left: exp_s,
                right: u_27,
            },
        );
        let rg = emit(
            &mut func,
            Expression::Binary {
                op: BinaryOperator::InclusiveOr,
                left: rm,
                right: gm_sh,
            },
        );
        let rgb = emit(
            &mut func,
            Expression::Binary {
                op: BinaryOperator::InclusiveOr,
                left: rg,
                right: bm_sh,
            },
        );
        let packed = emit(
            &mut func,
            Expression::Binary {
                op: BinaryOperator::InclusiveOr,
                left: rgb,
                right: exp_sh,
            },
        );

        func.body
            .push(Statement::Return { value: Some(packed) }, Span::UNDEFINED);
        self.module.functions.append(func, Span::UNDEFINED)
    }
}
