#![forbid(unsafe_code)]

//! Lazy module-scope helper outlining for heavy fixed-formula ALU and cubemap
//! face-reconstruction operations.
//!
//! Compile-time literal inputs stay inline (or fold directly in Rust) so constant
//! propagation still fires without runtime overhead. Runtime inputs emit calls to
//! pure, loop-free `pg6_*` module-scope helpers that are lazily appended to
//! `self.module.functions` at most once per shader and looked up by name (no extra
//! cache fields required on `IrEmitter`).

use naga::{
    BinaryOperator, Expression, Function, FunctionArgument, FunctionResult, Handle, Literal,
    MathFunction, Range, ScalarKind, Span, Statement, Type, UnaryOperator,
};

use super::ir_state::IrEmitter;

const FN_CVT_U32_F32: &str = "pg6_cvt_u32_f32";
const FN_CVT_I32_F32: &str = "pg6_cvt_i32_f32";
const FN_CVT_RPI_I32_F32: &str = "pg6_cvt_rpi_i32_f32";
const FN_CVT_FLR_I32_F32: &str = "pg6_cvt_flr_i32_f32";
const FN_BFE_I32: &str = "pg6_bfe_i32";
const FN_FREXP_EXP_F32: &str = "pg6_frexp_exp_f32";
const FN_FREXP_MANT_F32: &str = "pg6_frexp_mant_f32";
const FN_CUBE_FACE_VEC: &str = "pg6_cube_face_vec";
const FN_PKRTZ_F16_F32: &str = "pg6_pkrtz_f16_f32";

/// Small builder for straight-line pure module-scope helper functions.
struct PureHelperBuilder {
    func: Function,
}

impl PureHelperBuilder {
    fn new(name: &str, args: Vec<(&str, Handle<Type>)>, ret_ty: Handle<Type>) -> Self {
        let func = Function {
            name: Some(name.to_string()),
            arguments: args
                .into_iter()
                .map(|(arg_name, ty)| FunctionArgument {
                    name: Some(arg_name.to_string()),
                    ty,
                    binding: None,
                })
                .collect(),
            result: Some(FunctionResult {
                ty: ret_ty,
                binding: None,
            }),
            ..Function::default()
        };
        Self { func }
    }

    fn arg(&mut self, idx: u32) -> Handle<Expression> {
        self.func
            .expressions
            .append(Expression::FunctionArgument(idx), Span::UNDEFINED)
    }

    fn lit_u32(&mut self, value: u32) -> Handle<Expression> {
        self.func
            .expressions
            .append(Expression::Literal(Literal::U32(value)), Span::UNDEFINED)
    }

    fn lit_i32(&mut self, value: i32) -> Handle<Expression> {
        self.func
            .expressions
            .append(Expression::Literal(Literal::I32(value)), Span::UNDEFINED)
    }

    fn lit_f32(&mut self, value: f32) -> Handle<Expression> {
        self.func
            .expressions
            .append(Expression::Literal(Literal::F32(value)), Span::UNDEFINED)
    }

    fn emit(&mut self, expr: Expression) -> Handle<Expression> {
        let h = self.func.expressions.append(expr, Span::UNDEFINED);
        self.func
            .body
            .push(Statement::Emit(Range::new_from_bounds(h, h)), Span::UNDEFINED);
        h
    }

    fn bin(
        &mut self,
        op: BinaryOperator,
        left: Handle<Expression>,
        right: Handle<Expression>,
    ) -> Handle<Expression> {
        self.emit(Expression::Binary { op, left, right })
    }

    fn sel(
        &mut self,
        condition: Handle<Expression>,
        accept: Handle<Expression>,
        reject: Handle<Expression>,
    ) -> Handle<Expression> {
        self.emit(Expression::Select {
            condition,
            accept,
            reject,
        })
    }

    fn neg(&mut self, expr: Handle<Expression>) -> Handle<Expression> {
        self.emit(Expression::Unary {
            op: UnaryOperator::Negate,
            expr,
        })
    }

    fn as_expr(
        &mut self,
        expr: Handle<Expression>,
        kind: ScalarKind,
        convert: Option<naga::Bytes>,
    ) -> Handle<Expression> {
        self.emit(Expression::As {
            expr,
            kind,
            convert,
        })
    }

    fn math1(&mut self, fun: MathFunction, arg: Handle<Expression>) -> Handle<Expression> {
        self.emit(Expression::Math {
            fun,
            arg,
            arg1: None,
            arg2: None,
            arg3: None,
        })
    }

    fn math2(
        &mut self,
        fun: MathFunction,
        arg: Handle<Expression>,
        arg1: Handle<Expression>,
    ) -> Handle<Expression> {
        self.emit(Expression::Math {
            fun,
            arg,
            arg1: Some(arg1),
            arg2: None,
            arg3: None,
        })
    }

    fn finish(mut self, value: Handle<Expression>) -> Function {
        self.func
            .body
            .push(Statement::Return { value: Some(value) }, Span::UNDEFINED);
        self.func
    }
}

/// Bit-exact Rust evaluator matching `v_cvt_u32_f32` inline semantics.
#[inline]
pub(super) fn eval_cvt_u32_f32_bits(bits: u32) -> u32 {
    let magnitude = bits & 0x7fff_ffff;
    if magnitude > 0x7f80_0000 {
        return 0;
    }
    if (bits & 0x8000_0000) != 0 {
        return 0;
    }
    if magnitude >= 0x4f80_0000 {
        return u32::MAX;
    }
    f32::from_bits(bits) as u32
}

/// Bit-exact Rust evaluator matching `v_cvt_i32_f32` inline semantics.
#[inline]
pub(super) fn eval_cvt_i32_f32_bits(bits: u32) -> i32 {
    let magnitude = bits & 0x7fff_ffff;
    if magnitude > 0x7f80_0000 {
        return 0;
    }
    let negative = (bits & 0x8000_0000) != 0;
    if magnitude >= 0x4f00_0000 {
        return if negative { i32::MIN } else { i32::MAX };
    }
    f32::from_bits(bits) as i32
}

/// Bit-exact Rust evaluator for in-range finite `v_cvt_rpi_i32_f32` (`|f| < 2^31`).
#[inline]
pub(super) fn eval_cvt_rpi_i32_f32_in_range(f: f32) -> i32 {
    let floored = f.floor();
    let frac = f - floored;
    let rounded = if frac >= 0.5 { floored + 1.0 } else { floored };
    rounded as i32
}

/// Bit-exact Rust evaluator matching `emit_frexp_exp_f32` (`0` for `0`, `Inf`, `NaN`).
#[inline]
pub(super) fn eval_frexp_exp_f32_bits(bits: u32) -> i32 {
    let exp = (bits >> 23) & 0xFF;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF || (exp == 0 && mant == 0) {
        0
    } else if exp == 0 {
        -117i32 - (mant.leading_zeros() as i32)
    } else {
        (exp as i32) - 126
    }
}

/// Bit-exact Rust evaluator matching `emit_frexp_mant_f32` (preserves `0`, `Inf`, `NaN`).
#[inline]
pub(super) fn eval_frexp_mant_f32_bits(bits: u32) -> u32 {
    let exp = (bits >> 23) & 0xFF;
    let mant = bits & 0x007F_FFFF;
    if exp == 0xFF || (exp == 0 && mant == 0) {
        bits
    } else if exp == 0 {
        let clz = mant.leading_zeros();
        let sub_sh = clz.wrapping_sub(8) & 31;
        let sub_m = (mant << sub_sh) & 0x007F_FFFF;
        (bits & 0x8000_0000) | 0x3F00_0000 | sub_m
    } else {
        (bits & 0x807F_FFFF) | 0x3F00_0000
    }
}

impl IrEmitter {
    fn find_outlined_helper(&self, name: &str) -> Option<Handle<Function>> {
        self.module
            .functions
            .iter()
            .find_map(|(h, f)| (f.name.as_deref() == Some(name)).then_some(h))
    }

    fn try_const_f32(&self, h: Handle<Expression>) -> Option<f32> {
        match self.func.expressions[h] {
            Expression::Literal(Literal::F32(v)) => Some(v),
            Expression::Unary {
                op: UnaryOperator::Negate,
                expr,
            } => self.try_const_f32(expr).map(|v| -v),
            Expression::Math {
                fun: MathFunction::Abs,
                arg,
                ..
            } => self.try_const_f32(arg).map(f32::abs),
            _ => None,
        }
    }

    fn call_outlined_helper(
        &mut self,
        func_handle: Handle<Function>,
        arguments: Vec<Handle<Expression>>,
    ) -> Handle<Expression> {
        let res = self
            .func
            .expressions
            .append(Expression::CallResult(func_handle), Span::UNDEFINED);
        self.func.body.push(
            Statement::Call {
                function: func_handle,
                arguments,
                result: Some(res),
            },
            Span::UNDEFINED,
        );
        res
    }

    fn read_cvt_f32_src_bits(
        &mut self,
        src0: u16,
        literal: Option<u32>,
        abs0: bool,
        neg0: bool,
    ) -> Handle<Expression> {
        // Apply source modifiers to the raw bits before classification so a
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
        bits
    }

    // -----------------------------------------------------------------------
    // 1. pg6_cvt_u32_f32(f: f32) -> u32
    // -----------------------------------------------------------------------

    fn ensure_helper_cvt_u32_f32(&mut self) -> Handle<Function> {
        if let Some(h) = self.find_outlined_helper(FN_CVT_U32_F32) {
            return h;
        }
        let mut b = PureHelperBuilder::new(
            FN_CVT_U32_F32,
            vec![("f", self.types.f32_ty)],
            self.types.u32_ty,
        );
        let f = b.arg(0);
        let bits = b.as_expr(f, ScalarKind::Uint, None);
        let magnitude_mask = b.lit_u32(0x7fff_ffff);
        let magnitude = b.bin(BinaryOperator::And, bits, magnitude_mask);
        let infinity = b.lit_u32(0x7f80_0000);
        let is_nan = b.bin(BinaryOperator::Greater, magnitude, infinity);
        let sign_mask = b.lit_u32(0x8000_0000);
        let sign = b.bin(BinaryOperator::And, bits, sign_mask);
        let zero_u = b.lit_u32(0);
        let negative = b.bin(BinaryOperator::NotEqual, sign, zero_u);
        let limit = b.lit_u32(0x4f80_0000); // 2^32
        let overflow = b.bin(BinaryOperator::GreaterEqual, magnitude, limit);
        let invalid = b.bin(BinaryOperator::LogicalOr, negative, overflow);
        let zero_f = b.lit_f32(0.0);
        let safe = b.sel(invalid, zero_f, f);
        let u = b.as_expr(safe, ScalarKind::Uint, Some(4));
        let max_u = b.lit_u32(u32::MAX);
        let saturated = b.sel(overflow, max_u, u);
        let nonnegative = b.sel(negative, zero_u, saturated);
        let result = b.sel(is_nan, zero_u, nonnegative);
        let func = b.finish(result);
        self.module.functions.append(func, Span::UNDEFINED)
    }

    pub(super) fn emit_cvt_u32_f32_src(
        &mut self,
        src0: u16,
        literal: Option<u32>,
        abs0: bool,
        neg0: bool,
    ) -> Handle<Expression> {
        let bits = self.read_cvt_f32_src_bits(src0, literal, abs0, neg0);
        if let Expression::Literal(Literal::U32(raw)) = self.func.expressions[bits] {
            return self.lit_u32(eval_cvt_u32_f32_bits(raw));
        }
        let f = self.bitcast_u32_to_f32(bits);
        let helper = self.ensure_helper_cvt_u32_f32();
        self.call_helper_1(helper, f)
    }

    // -----------------------------------------------------------------------
    // 2. pg6_cvt_i32_f32(f: f32) -> i32
    // -----------------------------------------------------------------------

    fn ensure_helper_cvt_i32_f32(&mut self) -> Handle<Function> {
        if let Some(h) = self.find_outlined_helper(FN_CVT_I32_F32) {
            return h;
        }
        let mut b = PureHelperBuilder::new(
            FN_CVT_I32_F32,
            vec![("f", self.types.f32_ty)],
            self.types.i32_ty,
        );
        let f = b.arg(0);
        let bits = b.as_expr(f, ScalarKind::Uint, None);
        let magnitude_mask = b.lit_u32(0x7fff_ffff);
        let magnitude = b.bin(BinaryOperator::And, bits, magnitude_mask);
        let infinity = b.lit_u32(0x7f80_0000);
        let is_nan = b.bin(BinaryOperator::Greater, magnitude, infinity);
        let sign_mask = b.lit_u32(0x8000_0000);
        let sign = b.bin(BinaryOperator::And, bits, sign_mask);
        let zero_u = b.lit_u32(0);
        let negative = b.bin(BinaryOperator::NotEqual, sign, zero_u);
        let limit = b.lit_u32(0x4f00_0000); // 2^31
        let overflow = b.bin(BinaryOperator::GreaterEqual, magnitude, limit);
        let zero_f = b.lit_f32(0.0);
        let safe = b.sel(overflow, zero_f, f);
        let i = b.as_expr(safe, ScalarKind::Sint, Some(4));
        let min_i = b.lit_i32(i32::MIN);
        let max_i = b.lit_i32(i32::MAX);
        let bound = b.sel(negative, min_i, max_i);
        let saturated = b.sel(overflow, bound, i);
        let zero_i = b.lit_i32(0);
        let result = b.sel(is_nan, zero_i, saturated);
        let func = b.finish(result);
        self.module.functions.append(func, Span::UNDEFINED)
    }

    pub(super) fn emit_cvt_i32_f32_src(
        &mut self,
        src0: u16,
        literal: Option<u32>,
        abs0: bool,
        neg0: bool,
    ) -> Handle<Expression> {
        let bits = self.read_cvt_f32_src_bits(src0, literal, abs0, neg0);
        if let Expression::Literal(Literal::U32(raw)) = self.func.expressions[bits] {
            return self.lit_i32(eval_cvt_i32_f32_bits(raw));
        }
        let f = self.bitcast_u32_to_f32(bits);
        let helper = self.ensure_helper_cvt_i32_f32();
        self.call_helper_1(helper, f)
    }

    // -----------------------------------------------------------------------
    // 3. pg6_cvt_rpi_i32_f32(f: f32) -> i32 & pg6_cvt_flr_i32_f32(f: f32) -> i32
    // -----------------------------------------------------------------------

    fn ensure_helper_cvt_rpi_i32_f32(&mut self) -> Handle<Function> {
        if let Some(h) = self.find_outlined_helper(FN_CVT_RPI_I32_F32) {
            return h;
        }
        let mut b = PureHelperBuilder::new(
            FN_CVT_RPI_I32_F32,
            vec![("f", self.types.f32_ty)],
            self.types.i32_ty,
        );
        let f = b.arg(0);
        let floored = b.math1(MathFunction::Floor, f);
        let frac = b.bin(BinaryOperator::Subtract, f, floored);
        let half = b.lit_f32(0.5);
        let round_up = b.bin(BinaryOperator::GreaterEqual, frac, half);
        let one = b.lit_f32(1.0);
        let next = b.bin(BinaryOperator::Add, floored, one);
        let finite_rounded = b.sel(round_up, next, floored);

        let bits = b.as_expr(f, ScalarKind::Uint, None);
        let magnitude_mask = b.lit_u32(0x7fff_ffff);
        let magnitude = b.bin(BinaryOperator::And, bits, magnitude_mask);
        let limit = b.lit_u32(0x4f00_0000); // |f| >= 2^31, Inf, NaN
        let outside = b.bin(BinaryOperator::GreaterEqual, magnitude, limit);
        let old_input = b.bin(BinaryOperator::Add, f, half);
        let old_rounded = b.math1(MathFunction::Floor, old_input);
        let rounded = b.sel(outside, old_rounded, finite_rounded);
        let result = b.as_expr(rounded, ScalarKind::Sint, Some(4));
        let func = b.finish(result);
        self.module.functions.append(func, Span::UNDEFINED)
    }

    fn ensure_helper_cvt_flr_i32_f32(&mut self) -> Handle<Function> {
        if let Some(h) = self.find_outlined_helper(FN_CVT_FLR_I32_F32) {
            return h;
        }
        let mut b = PureHelperBuilder::new(
            FN_CVT_FLR_I32_F32,
            vec![("f", self.types.f32_ty)],
            self.types.i32_ty,
        );
        let f = b.arg(0);
        let floored = b.math1(MathFunction::Floor, f);
        let result = b.as_expr(floored, ScalarKind::Sint, Some(4));
        let func = b.finish(result);
        self.module.functions.append(func, Span::UNDEFINED)
    }

    pub(super) fn emit_cvt_rpi_i32_f32(&mut self, f: Handle<Expression>) -> Handle<Expression> {
        if let Some(fv) = self.try_const_f32(f)
            && (fv.to_bits() & 0x7fff_ffff) < 0x4f00_0000
        {
            return self.lit_i32(eval_cvt_rpi_i32_f32_in_range(fv));
        }
        let helper = self.ensure_helper_cvt_rpi_i32_f32();
        self.call_helper_1(helper, f)
    }

    pub(super) fn emit_cvt_flr_i32_f32(&mut self, f: Handle<Expression>) -> Handle<Expression> {
        if let Some(fv) = self.try_const_f32(f)
            && ((fv.to_bits() & 0x7fff_ffff) < 0x4f00_0000 || fv == -2_147_483_648.0)
        {
            return self.lit_i32(fv.floor() as i32);
        }
        let helper = self.ensure_helper_cvt_flr_i32_f32();
        self.call_helper_1(helper, f)
    }

    // -----------------------------------------------------------------------
    // 4. pg6_bfe_i32(src: u32, off: u32, width: u32) -> u32
    // -----------------------------------------------------------------------

    fn ensure_helper_bfe_i32(&mut self) -> Handle<Function> {
        if let Some(h) = self.find_outlined_helper(FN_BFE_I32) {
            return h;
        }
        let mut b = PureHelperBuilder::new(
            FN_BFE_I32,
            vec![
                ("src", self.types.u32_ty),
                ("off", self.types.u32_ty),
                ("width", self.types.u32_ty),
            ],
            self.types.u32_ty,
        );
        let src = b.arg(0);
        let off = b.arg(1);
        let width = b.arg(2);
        let src_i = b.as_expr(src, ScalarKind::Sint, None);
        let c32 = b.lit_u32(32);
        let mask31 = b.lit_u32(31);
        let zero_u = b.lit_u32(0);
        let zero_i = b.lit_i32(0);
        // Clamp width to <= 32 and mask off to 0..31 so all shifts stay < 32 and
        // `off_m + w` never overflows even for arbitrary `off >= 32` or `width >= 32`.
        let off_m = b.bin(BinaryOperator::And, off, mask31);
        let w = b.math2(MathFunction::Min, width, c32);
        let sum = b.bin(BinaryOperator::Add, off_m, w);
        let is_wide = b.bin(BinaryOperator::GreaterEqual, sum, c32);
        let is_zero = b.bin(BinaryOperator::Equal, w, zero_u);
        let wide_val = b.bin(BinaryOperator::ShiftRight, src_i, off_m);
        let lsh_raw = b.bin(BinaryOperator::Subtract, c32, sum);
        let lsh = b.bin(BinaryOperator::And, lsh_raw, mask31);
        let rsh_raw = b.bin(BinaryOperator::Subtract, c32, w);
        let rsh = b.bin(BinaryOperator::And, rsh_raw, mask31);
        let shl = b.bin(BinaryOperator::ShiftLeft, src_i, lsh);
        let narrow_val = b.bin(BinaryOperator::ShiftRight, shl, rsh);
        let non_zero = b.sel(is_wide, wide_val, narrow_val);
        let res_i = b.sel(is_zero, zero_i, non_zero);
        let res_u = b.as_expr(res_i, ScalarKind::Uint, None);
        let func = b.finish(res_u);
        self.module.functions.append(func, Span::UNDEFINED)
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
        let src_u = self.bitcast_i32_to_u32(src0_i);
        let helper = self.ensure_helper_bfe_i32();
        let res_u = self.call_outlined_helper(helper, vec![src_u, offset, width]);
        self.bitcast_u32_to_i32(res_u)
    }

    // -----------------------------------------------------------------------
    // 5. pg6_frexp_exp_f32(f: f32) -> u32 & pg6_frexp_mant_f32(f: f32) -> f32
    // -----------------------------------------------------------------------

    fn ensure_helper_frexp_exp_f32(&mut self) -> Handle<Function> {
        if let Some(h) = self.find_outlined_helper(FN_FREXP_EXP_F32) {
            return h;
        }
        let mut b = PureHelperBuilder::new(
            FN_FREXP_EXP_F32,
            vec![("f", self.types.f32_ty)],
            self.types.u32_ty,
        );
        let f = b.arg(0);
        let bits = b.as_expr(f, ScalarKind::Uint, None);
        let s23 = b.lit_u32(23);
        let exp_mask = b.lit_u32(0xFF);
        let mant_mask = b.lit_u32(0x007F_FFFF);
        let zero_u = b.lit_u32(0);
        let zero_i = b.lit_i32(0);
        let exp_sh = b.bin(BinaryOperator::ShiftRight, bits, s23);
        let exp = b.bin(BinaryOperator::And, exp_sh, exp_mask);
        let mant = b.bin(BinaryOperator::And, bits, mant_mask);
        let exp_is_zero = b.bin(BinaryOperator::Equal, exp, zero_u);
        let exp_is_max = b.bin(BinaryOperator::Equal, exp, exp_mask);
        let mant_is_zero = b.bin(BinaryOperator::Equal, mant, zero_u);
        let mant_nonzero = b.bin(BinaryOperator::NotEqual, mant, zero_u);
        let is_zero_val = b.bin(BinaryOperator::LogicalAnd, exp_is_zero, mant_is_zero);
        let is_special = b.bin(BinaryOperator::LogicalOr, exp_is_max, is_zero_val);
        let is_subnormal = b.bin(BinaryOperator::LogicalAnd, exp_is_zero, mant_nonzero);

        let exp_i = b.as_expr(exp, ScalarKind::Sint, None);
        let bias = b.lit_i32(126);
        let norm_exp = b.bin(BinaryOperator::Subtract, exp_i, bias);

        let clz = b.math1(MathFunction::CountLeadingZeros, mant);
        let clz_i = b.as_expr(clz, ScalarKind::Sint, None);
        let sub_base = b.lit_i32(-117);
        let sub_exp = b.bin(BinaryOperator::Subtract, sub_base, clz_i);

        let finite_exp = b.sel(is_subnormal, sub_exp, norm_exp);
        let res_i = b.sel(is_special, zero_i, finite_exp);
        let res_u = b.as_expr(res_i, ScalarKind::Uint, None);
        let func = b.finish(res_u);
        self.module.functions.append(func, Span::UNDEFINED)
    }

    fn ensure_helper_frexp_mant_f32(&mut self) -> Handle<Function> {
        if let Some(h) = self.find_outlined_helper(FN_FREXP_MANT_F32) {
            return h;
        }
        let mut b = PureHelperBuilder::new(
            FN_FREXP_MANT_F32,
            vec![("f", self.types.f32_ty)],
            self.types.f32_ty,
        );
        let f = b.arg(0);
        let bits = b.as_expr(f, ScalarKind::Uint, None);
        let s23 = b.lit_u32(23);
        let exp_mask = b.lit_u32(0xFF);
        let mant_mask = b.lit_u32(0x007F_FFFF);
        let sign_mask = b.lit_u32(0x8000_0000);
        let sign_mant_mask = b.lit_u32(0x807F_FFFF);
        let half_exp_bits = b.lit_u32(0x3F00_0000);
        let zero_u = b.lit_u32(0);
        let exp_sh = b.bin(BinaryOperator::ShiftRight, bits, s23);
        let exp = b.bin(BinaryOperator::And, exp_sh, exp_mask);
        let mant = b.bin(BinaryOperator::And, bits, mant_mask);
        let exp_is_zero = b.bin(BinaryOperator::Equal, exp, zero_u);
        let exp_is_max = b.bin(BinaryOperator::Equal, exp, exp_mask);
        let mant_is_zero = b.bin(BinaryOperator::Equal, mant, zero_u);
        let mant_nonzero = b.bin(BinaryOperator::NotEqual, mant, zero_u);
        let is_zero_val = b.bin(BinaryOperator::LogicalAnd, exp_is_zero, mant_is_zero);
        let is_special = b.bin(BinaryOperator::LogicalOr, exp_is_max, is_zero_val);
        let is_subnormal = b.bin(BinaryOperator::LogicalAnd, exp_is_zero, mant_nonzero);

        let norm_kept = b.bin(BinaryOperator::And, bits, sign_mant_mask);
        let norm_bits = b.bin(BinaryOperator::InclusiveOr, norm_kept, half_exp_bits);

        let clz = b.math1(MathFunction::CountLeadingZeros, mant);
        let c8 = b.lit_u32(8);
        let mask31 = b.lit_u32(31);
        let sub_sh_raw = b.bin(BinaryOperator::Subtract, clz, c8);
        let sub_sh = b.bin(BinaryOperator::And, sub_sh_raw, mask31);
        let sub_m_sh = b.bin(BinaryOperator::ShiftLeft, mant, sub_sh);
        let sub_m = b.bin(BinaryOperator::And, sub_m_sh, mant_mask);
        let sign_bit = b.bin(BinaryOperator::And, bits, sign_mask);
        let sub_s = b.bin(BinaryOperator::InclusiveOr, sign_bit, half_exp_bits);
        let sub_bits = b.bin(BinaryOperator::InclusiveOr, sub_s, sub_m);

        let finite_bits = b.sel(is_subnormal, sub_bits, norm_bits);
        let res_bits = b.sel(is_special, bits, finite_bits);
        let res_f = b.as_expr(res_bits, ScalarKind::Float, None);
        let func = b.finish(res_f);
        self.module.functions.append(func, Span::UNDEFINED)
    }

    /// IEEE-754 binary32 `frexp` exponent as `i32` (`0` for `0`, `Inf`, `NaN`; handles subnormals).
    pub(super) fn emit_frexp_exp_f32(&mut self, f: Handle<Expression>) -> Handle<Expression> {
        if let Some(fv) = self.try_const_f32(f) {
            return self.lit_i32(eval_frexp_exp_f32_bits(fv.to_bits()));
        }
        let helper = self.ensure_helper_frexp_exp_f32();
        let res_u = self.call_helper_1(helper, f);
        self.bitcast_u32_to_i32(res_u)
    }

    /// IEEE-754 binary32 `frexp` mantissa as `f32` in `(-1, -0.5] U [0.5, 1)` (preserves `0/Inf/NaN`).
    pub(super) fn emit_frexp_mant_f32(&mut self, f: Handle<Expression>) -> Handle<Expression> {
        if let Some(fv) = self.try_const_f32(f) {
            return self.lit_f32_from_bits(eval_frexp_mant_f32_bits(fv.to_bits()));
        }
        let helper = self.ensure_helper_frexp_mant_f32();
        self.call_helper_1(helper, f)
    }

    // -----------------------------------------------------------------------
    // 6. pg6_cube_face_vec(face_u: u32, s: f32, t: f32, m: f32) -> vec3<f32>
    // -----------------------------------------------------------------------

    fn ensure_helper_cube_face_vec(&mut self) -> Handle<Function> {
        if let Some(h) = self.find_outlined_helper(FN_CUBE_FACE_VEC) {
            return h;
        }
        let vec3_f32_ty = self.types.vec3_f32_ty;
        let mut b = PureHelperBuilder::new(
            FN_CUBE_FACE_VEC,
            vec![
                ("face_u", self.types.u32_ty),
                ("s", self.types.f32_ty),
                ("t", self.types.f32_ty),
                ("m", self.types.f32_ty),
            ],
            vec3_f32_ty,
        );
        let face_u = b.arg(0);
        let s = b.arg(1);
        let t = b.arg(2);
        let pos_m = b.arg(3);
        let neg_s = b.neg(s);
        let neg_t = b.neg(t);
        // `0.0 - m` produces `-1.0` when `m == 1.0` and `+0.0` when `m == 0.0` (IEEE-754),
        // preserving exact sign-bit identity with the inline `(0.0, 0.0)` / `(1.0, -1.0)` paths.
        let zero_f = b.lit_f32(0.0);
        let neg_m = b.bin(BinaryOperator::Subtract, zero_f, pos_m);

        let c0 = b.lit_u32(0);
        let c1 = b.lit_u32(1);
        let c2 = b.lit_u32(2);
        let c3 = b.lit_u32(3);
        let c4 = b.lit_u32(4);
        let is_f0 = b.bin(BinaryOperator::Equal, face_u, c0);
        let is_f1 = b.bin(BinaryOperator::Equal, face_u, c1);
        let is_f2 = b.bin(BinaryOperator::Equal, face_u, c2);
        let is_f3 = b.bin(BinaryOperator::Equal, face_u, c3);
        let is_f4 = b.bin(BinaryOperator::Equal, face_u, c4);
        let le_f4 = b.bin(BinaryOperator::LessEqual, face_u, c4);

        // dx: 0->+m, 1->-m, 2/3/4->+s, 5->-s
        let x_2345 = b.sel(le_f4, s, neg_s);
        let x_1 = b.sel(is_f1, neg_m, x_2345);
        let dx = b.sel(is_f0, pos_m, x_1);

        // dy: 2->+m, 3->-m, 0/1/4/5->-t
        let y_3 = b.sel(is_f3, neg_m, neg_t);
        let dy = b.sel(is_f2, pos_m, y_3);

        // dz: 0->-s, 1->+s, 2->+t, 3->-t, 4->+m, 5->-m
        let z_45 = b.sel(is_f4, pos_m, neg_m);
        let z_3 = b.sel(is_f3, neg_t, z_45);
        let z_2 = b.sel(is_f2, t, z_3);
        let z_1 = b.sel(is_f1, s, z_2);
        let dz = b.sel(is_f0, neg_s, z_1);

        let vec = b.emit(Expression::Compose {
            ty: vec3_f32_ty,
            components: vec![dx, dy, dz],
        });
        let func = b.finish(vec);
        self.module.functions.append(func, Span::UNDEFINED)
    }

    /// Map RDNA2 cubemap face (`face_u` in `0..=5`) and signed face coordinates `(s, t)` to a 3D
    /// direction vector (when `is_position == true`, major axis `+/-1.0`) or 3D direction gradient
    /// (when `is_position == false`, major axis `0.0`).
    ///
    /// Exact algebraic inverse of `v_cube{id,sc,tc,ma}_f32` in `alu_vector.rs` and D3D12/WebGPU:
    ///   0 (+X): (+m, -t, -s)
    ///   1 (-X): (-m, -t, +s)
    ///   2 (+Y): (+s, +m, +t)
    ///   3 (-Y): (+s, -m, -t)
    ///   4 (+Z): (+s, -t, +m)
    ///   5 (-Z): (-s, -t, -m)
    pub(super) fn emit_rdna2_cube_face_vec(
        &mut self,
        face_u: Handle<Expression>,
        s: Handle<Expression>,
        t: Handle<Expression>,
        is_position: bool,
    ) -> Handle<Expression> {
        if let Expression::Literal(Literal::U32(face)) = self.func.expressions[face_u] {
            let (pos_m, neg_m) = if is_position {
                (self.lit_f32(1.0), self.lit_f32(-1.0))
            } else {
                let zero = self.lit_f32(0.0);
                (zero, zero)
            };
            let neg_s = self.emit_expr(Expression::Unary {
                op: UnaryOperator::Negate,
                expr: s,
            });
            let neg_t = self.emit_expr(Expression::Unary {
                op: UnaryOperator::Negate,
                expr: t,
            });
            let (dx, dy, dz) = match face {
                0 => (pos_m, neg_t, neg_s),
                1 => (neg_m, neg_t, s),
                2 => (s, pos_m, t),
                3 => (s, neg_m, neg_t),
                4 => (s, neg_t, pos_m),
                _ => (neg_s, neg_t, neg_m),
            };
            return self.emit_expr(Expression::Compose {
                ty: self.types.vec3_f32_ty,
                components: vec![dx, dy, dz],
            });
        }
        let m = self.lit_f32(if is_position { 1.0 } else { 0.0 });
        let helper = self.ensure_helper_cube_face_vec();
        self.call_outlined_helper(helper, vec![face_u, s, t, m])
    }

    /// Build `fn pg6_pkrtz_f16_f32(a: f32, b: f32) -> u32`:
    /// Exact AMD RDNA2 `v_cvt_pkrtz_f16_f32` saturation + `pack2x16float`.
    /// Clamps finite inputs with `|x| > 65504.0` (`0x477fe000`) to `±65504.0` so finite values
    /// never overflow to `±Inf` under WGSL `pack2x16float`, while preserving true `±Inf`, `NaN`,
    /// `-0.0`, and all `|x| <= 65504.0` verbatim.
    fn ensure_helper_pkrtz_f16_f32(&mut self) -> Handle<Function> {
        if let Some(h) = self.find_outlined_helper(FN_PKRTZ_F16_F32) {
            return h;
        }
        let f32_ty = self.types.f32_ty;
        let u32_ty = self.types.u32_ty;
        let vec2_f32_ty = self.types.vec2_f32_ty;
        let mut b = PureHelperBuilder::new(
            FN_PKRTZ_F16_F32,
            vec![("a", f32_ty), ("b", f32_ty)],
            u32_ty,
        );
        let arg_a = b.arg(0);
        let arg_b = b.arg(1);
        let abs_mask = b.lit_u32(0x7fff_ffff);
        let sign_mask = b.lit_u32(0x8000_0000);
        let max_f16_bits = b.lit_u32(0x477f_e000); // 65504.0f
        let inf_bits = b.lit_u32(0x7f80_0000); // +Inf

        let clamp_finite = |b: &mut PureHelperBuilder, x: Handle<Expression>| -> Handle<Expression> {
            let bits = b.as_expr(x, ScalarKind::Uint, None);
            let abs_b = b.bin(BinaryOperator::And, bits, abs_mask);
            let gt_max = b.bin(BinaryOperator::Greater, abs_b, max_f16_bits);
            let lt_inf = b.bin(BinaryOperator::Less, abs_b, inf_bits);
            let fin_ovf = b.bin(BinaryOperator::And, gt_max, lt_inf);
            let sign = b.bin(BinaryOperator::And, bits, sign_mask);
            let sat_bits = b.bin(BinaryOperator::InclusiveOr, sign, max_f16_bits);
            let sat_f = b.as_expr(sat_bits, ScalarKind::Float, None);
            b.sel(fin_ovf, sat_f, x)
        };

        let a_sat = clamp_finite(&mut b, arg_a);
        let b_sat = clamp_finite(&mut b, arg_b);
        let pair = b.emit(Expression::Compose {
            ty: vec2_f32_ty,
            components: vec![a_sat, b_sat],
        });
        let packed = b.math1(MathFunction::Pack2x16float, pair);
        let func = b.finish(packed);
        self.module.functions.append(func, Span::UNDEFINED)
    }

    /// Lower `v_cvt_pkrtz_f16_f32` via `pg6_pkrtz_f16_f32(a, b)` so finite `|x| > 65504.0`
    /// saturates to `±65504.0` (`0x7BFF`/`0xFBFF`) instead of producing `±Inf`, while true
    /// `±Inf`, `NaN`, and `-0.0` are preserved bit-exactly.
    pub(super) fn emit_cvt_pkrtz_f16_f32(
        &mut self,
        a: Handle<Expression>,
        b: Handle<Expression>,
    ) -> Handle<Expression> {
        let helper = self.ensure_helper_pkrtz_f16_f32();
        self.call_outlined_helper(helper, vec![a, b])
    }
}
