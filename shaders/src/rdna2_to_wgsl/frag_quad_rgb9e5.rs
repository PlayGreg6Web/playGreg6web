#![forbid(unsafe_code)]

//! Fragment `ds_swizzle_b32` (`QuadPerm`) lowering via core WebGPU 1.0 `dpdxFine`/`dpdyFine`
//! + `@builtin(position)` parity, and lossless `RGB9E5_SHAREDEXP` packing for 3-channel
//! (`dmask=0x7`) float `image_store` writes to `r32uint`-aliased storage textures.

use naga::{
    BinaryOperator, DerivativeAxis, DerivativeControl, Expression, Function, FunctionArgument,
    FunctionResult, Handle, Literal, MathFunction, Range, ScalarKind, Span, Statement, Type,
    UnaryOperator,
};

use crate::rdna2::{Rdna2SwizzleMode, decode_ds_swizzle_offset};

use super::ir_state::IrEmitter;
use super::isa_helpers::checked_vgpr_reg;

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
    /// Lower a Fragment-stage intra-quad `ds_swizzle_b32` without `subgroups` using core
    /// WebGPU 1.0 `dpdxFine` / `dpdyFine` and `@builtin(position)` quad parity.
    ///
    /// For a 2x2 pixel quad (`lane = (py << 1) | px`, `px = u32(frag_pos.x) & 1u`,
    /// `py = u32(frag_pos.y) & 1u`), `dpdxFine(v)` equals `v1 - v0` (top row) / `v3 - v2`
    /// (bottom row) and `dpdyFine(v)` equals `v2 - v0` (left col) / `v3 - v1` (right col):
    /// - horizontal neighbor (`q ^ 1`): `v + select(dx, -dx, px != 0u)`
    /// - vertical neighbor (`q ^ 2`): `v + select(dy, -dy, py != 0u)`
    /// - diagonal neighbor (`q ^ 3`): `other_x + select(dy_ox, -dy_ox, py != 0u)` where
    ///   `dy_ox = dpdyFine(other_x)`
    ///
    /// Per WGSL §16.4 uniformity, derivatives are only emitted in uniform control flow
    /// (`!self.in_nonuniform_cf()`); non-uniform control flow safely falls back to self-lane.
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
        let val = self.load_vgpr_f32(addr);
        let rels = [
            lanes[0] ^ 0,
            lanes[1] ^ 1,
            lanes[2] ^ 2,
            lanes[3] ^ 3,
        ];
        if rels == [0, 0, 0, 0] {
            self.store_vgpr_f32(vdst, val);
            return true;
        }
        let Some(pos_arg) = self.frag_pos_arg else {
            self.store_vgpr_f32(vdst, val);
            return true;
        };
        if self.in_nonuniform_cf() {
            self.store_vgpr_f32(vdst, val);
            return true;
        }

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

        self.store_vgpr_f32(vdst, res);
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
