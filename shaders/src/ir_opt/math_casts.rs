//! Bit-exact literal bitcasts, numeric `As` conversions, and `Expression::Math` constant
//! folding and algebraic/idempotent identities.

use naga::{
    Arena, Expression, Function, Handle, Literal, MathFunction, Scalar, ScalarKind, TypeInner,
    UnaryOperator, VectorSize,
};

use super::ModuleContext;
use super::ir_helpers::is_safe_wgsl_f32_literal;
use super::simplify::{Rewrite, RewriteKind};
use super::type_infer::value_shape;

pub(super) fn fold_literal_bitcast(lit: Literal, target_kind: ScalarKind) -> Option<Literal> {
    match (lit, target_kind) {
        (Literal::U32(u), ScalarKind::Sint) => Some(Literal::I32(u as i32)),
        (Literal::I32(i), ScalarKind::Uint) => Some(Literal::U32(i as u32)),
        (Literal::F32(f), ScalarKind::Uint) => Some(Literal::U32(f.to_bits())),
        (Literal::F32(f), ScalarKind::Sint) => Some(Literal::I32(f.to_bits() as i32)),
        (Literal::U32(u), ScalarKind::Float) => {
            let f = f32::from_bits(u);
            is_safe_wgsl_f32_literal(f).then_some(Literal::F32(f))
        }
        (Literal::I32(i), ScalarKind::Float) => {
            let f = f32::from_bits(i as u32);
            is_safe_wgsl_f32_literal(f).then_some(Literal::F32(f))
        }
        _ => None,
    }
}

/// Bit-exact WGSL numeric `Expression::As { convert: Some(target_width) }` conversion folding
/// on scalar literals:
/// * `i32 <-> u32`: exact two's-complement bit-preserving wrap (`v as u32` / `v as i32`).
/// * `bool -> u32/i32/f32`: `false -> 0`, `true -> 1`.
/// * `u32/i32 -> bool`: `!= 0`.
/// * `u32/i32 -> f32`: IEEE-754 round-to-nearest-ties-to-even (`val as f32`).
/// * Finite `f32 -> u32/i32`: strictly when finite and within exact representable integer range
///   (`0.0..=4294967040.0` for `u32`, `-2147483648.0..=2147483520.0` for `i32`); NEVER folds
///   `NaN`, `±Inf`, negative-to-`u32`, or out-of-range floats.
pub(super) fn fold_literal_as_convert(
    lit: Literal,
    target_kind: ScalarKind,
    target_width: u8,
) -> Option<Literal> {
    const MAX_EXACT_U32_F32: f32 = 4294967040.0_f32; // 0xFFFF_FF00u32 as f32 (largest f32 < 2^32)
    const MIN_EXACT_I32_F32: f32 = -2147483648.0_f32; // i32::MIN as f32 (-2^31)
    const MAX_EXACT_I32_F32: f32 = 2147483520.0_f32; // 0x7FFF_FF80i32 as f32 (largest f32 < 2^31)

    match (lit, target_kind, target_width) {
        (Literal::I32(v), ScalarKind::Uint, 4) => Some(Literal::U32(v as u32)),
        (Literal::U32(v), ScalarKind::Sint, 4) => Some(Literal::I32(v as i32)),
        (Literal::Bool(b), ScalarKind::Uint, 4) => Some(Literal::U32(u32::from(b))),
        (Literal::Bool(b), ScalarKind::Sint, 4) => Some(Literal::I32(i32::from(b))),
        (Literal::Bool(b), ScalarKind::Float, 4) => Some(Literal::F32(if b { 1.0 } else { 0.0 })),
        (Literal::U32(v), ScalarKind::Bool, w) if w == Scalar::BOOL.width => {
            Some(Literal::Bool(v != 0))
        }
        (Literal::I32(v), ScalarKind::Bool, w) if w == Scalar::BOOL.width => {
            Some(Literal::Bool(v != 0))
        }
        (Literal::U32(v), ScalarKind::Float, 4) => {
            let f = v as f32;
            is_safe_wgsl_f32_literal(f).then_some(Literal::F32(f))
        }
        (Literal::I32(v), ScalarKind::Float, 4) => {
            let f = v as f32;
            is_safe_wgsl_f32_literal(f).then_some(Literal::F32(f))
        }
        (Literal::F32(v), ScalarKind::Uint, 4) => {
            if v.is_finite() && (0.0_f32..=MAX_EXACT_U32_F32).contains(&v) {
                Some(Literal::U32(v as u32))
            } else {
                None
            }
        }
        (Literal::F32(v), ScalarKind::Sint, 4) => {
            if v.is_finite() && (MIN_EXACT_I32_F32..=MAX_EXACT_I32_F32).contains(&v) {
                Some(Literal::I32(v as i32))
            } else {
                None
            }
        }
        _ => None,
    }
}

#[inline]
fn is_finite_non_neg_zero(f: f32) -> bool {
    f.is_finite() && f.to_bits() != 0x8000_0000
}

#[inline]
fn extract_uniform_splat_literal(
    exprs: &Arena<Expression>,
    h: Handle<Expression>,
) -> Option<(VectorSize, Literal)> {
    if let Expression::Splat { size, value } = exprs[h]
        && let Expression::Literal(lit) = exprs[value]
    {
        Some((size, lit))
    } else {
        None
    }
}

/// Bit-exact WGSL constant folding for scalar `Expression::Math` literals (`u32`, `i32`, and
/// strictly finite non-NaN `f32`).
fn fold_literal_math(
    fun: MathFunction,
    a0: Literal,
    a1: Option<Literal>,
    a2: Option<Literal>,
    a3: Option<Literal>,
) -> Option<Literal> {
    match (fun, a0, a1, a2, a3) {
        // ---- Unsigned integer (`u32`) ----
        (MathFunction::Abs, Literal::U32(x), None, None, None) => Some(Literal::U32(x)),
        (MathFunction::Min, Literal::U32(a), Some(Literal::U32(b)), None, None) => {
            Some(Literal::U32(a.min(b)))
        }
        (MathFunction::Max, Literal::U32(a), Some(Literal::U32(b)), None, None) => {
            Some(Literal::U32(a.max(b)))
        }
        (
            MathFunction::Clamp,
            Literal::U32(x),
            Some(Literal::U32(lo)),
            Some(Literal::U32(hi)),
            None,
        ) if lo <= hi => Some(Literal::U32(x.clamp(lo, hi))),
        (MathFunction::CountOneBits, Literal::U32(x), None, None, None) => {
            Some(Literal::U32(x.count_ones()))
        }
        (MathFunction::CountLeadingZeros, Literal::U32(x), None, None, None) => {
            Some(Literal::U32(x.leading_zeros()))
        }
        (MathFunction::CountTrailingZeros, Literal::U32(x), None, None, None) => {
            Some(Literal::U32(x.trailing_zeros()))
        }
        (MathFunction::ReverseBits, Literal::U32(x), None, None, None) => {
            Some(Literal::U32(x.reverse_bits()))
        }
        (MathFunction::FirstLeadingBit, Literal::U32(x), None, None, None) => {
            let out = if x == 0 {
                u32::MAX
            } else {
                31 - x.leading_zeros()
            };
            Some(Literal::U32(out))
        }
        (MathFunction::FirstTrailingBit, Literal::U32(x), None, None, None) => {
            let out = if x == 0 {
                u32::MAX
            } else {
                x.trailing_zeros()
            };
            Some(Literal::U32(out))
        }
        (
            MathFunction::ExtractBits,
            Literal::U32(e),
            Some(Literal::U32(offset)),
            Some(Literal::U32(count)),
            None,
        ) if offset <= 32 && count <= 32 && offset.checked_add(count).is_some_and(|s| s <= 32) => {
            let out = if count == 0 {
                0u32
            } else if count == 32 {
                e
            } else {
                (e >> offset) & ((1u32 << count) - 1)
            };
            Some(Literal::U32(out))
        }
        (
            MathFunction::InsertBits,
            Literal::U32(e),
            Some(Literal::U32(newbits)),
            Some(Literal::U32(offset)),
            Some(Literal::U32(count)),
        ) if offset <= 32 && count <= 32 && offset.checked_add(count).is_some_and(|s| s <= 32) => {
            let out = if count == 0 {
                e
            } else if count == 32 {
                newbits
            } else {
                let mask = ((1u32 << count) - 1) << offset;
                (e & !mask) | ((newbits << offset) & mask)
            };
            Some(Literal::U32(out))
        }

        // ---- Signed integer (`i32`) ----
        // WGSL spec: `abs(i32::MIN)` wraps to `i32::MIN`.
        (MathFunction::Abs, Literal::I32(x), None, None, None) => {
            Some(Literal::I32(x.wrapping_abs()))
        }
        (MathFunction::Min, Literal::I32(a), Some(Literal::I32(b)), None, None) => {
            Some(Literal::I32(a.min(b)))
        }
        (MathFunction::Max, Literal::I32(a), Some(Literal::I32(b)), None, None) => {
            Some(Literal::I32(a.max(b)))
        }
        (
            MathFunction::Clamp,
            Literal::I32(x),
            Some(Literal::I32(lo)),
            Some(Literal::I32(hi)),
            None,
        ) if lo <= hi => Some(Literal::I32(x.clamp(lo, hi))),
        (MathFunction::CountOneBits, Literal::I32(x), None, None, None) => {
            Some(Literal::I32(x.count_ones() as i32))
        }
        (MathFunction::CountLeadingZeros, Literal::I32(x), None, None, None) => {
            Some(Literal::I32(x.leading_zeros() as i32))
        }
        (MathFunction::CountTrailingZeros, Literal::I32(x), None, None, None) => {
            Some(Literal::I32(x.trailing_zeros() as i32))
        }
        (MathFunction::ReverseBits, Literal::I32(x), None, None, None) => {
            Some(Literal::I32(x.reverse_bits()))
        }
        (MathFunction::FirstLeadingBit, Literal::I32(x), None, None, None) => {
            let out = if x == 0 || x == -1 {
                -1i32
            } else {
                let v = if x < 0 { !x } else { x };
                (31 - v.leading_zeros()) as i32
            };
            Some(Literal::I32(out))
        }
        (MathFunction::FirstTrailingBit, Literal::I32(x), None, None, None) => {
            let out = if x == 0 {
                -1i32
            } else {
                x.trailing_zeros() as i32
            };
            Some(Literal::I32(out))
        }
        (
            MathFunction::ExtractBits,
            Literal::I32(e),
            Some(Literal::U32(offset)),
            Some(Literal::U32(count)),
            None,
        ) if offset <= 32 && count <= 32 && offset.checked_add(count).is_some_and(|s| s <= 32) => {
            let out = if count == 0 {
                0i32
            } else if count == 32 {
                e
            } else {
                let shl = 32 - offset - count;
                let shr = 32 - count;
                e.wrapping_shl(shl) >> shr
            };
            Some(Literal::I32(out))
        }
        (
            MathFunction::InsertBits,
            Literal::I32(e),
            Some(Literal::I32(newbits)),
            Some(Literal::U32(offset)),
            Some(Literal::U32(count)),
        ) if offset <= 32 && count <= 32 && offset.checked_add(count).is_some_and(|s| s <= 32) => {
            let out = if count == 0 {
                e
            } else if count == 32 {
                newbits
            } else {
                let mask = ((1u32 << count) - 1) << offset;
                (((e as u32) & !mask) | (((newbits as u32) << offset) & mask)) as i32
            };
            Some(Literal::I32(out))
        }

        // ---- Finite non-NaN `f32` ----
        // `abs(-0.0)` is unambiguously `+0.0`; all other float folds reject `-0.0` inputs and
        // require a safe finite WGSL literal result (`is_safe_wgsl_f32_literal`).
        (MathFunction::Abs, Literal::F32(a), None, None, None) if a.is_finite() => {
            let out = a.abs();
            is_safe_wgsl_f32_literal(out).then_some(Literal::F32(out))
        }
        (MathFunction::Floor, Literal::F32(a), None, None, None) if is_finite_non_neg_zero(a) => {
            let out = a.floor();
            is_safe_wgsl_f32_literal(out).then_some(Literal::F32(out))
        }
        (MathFunction::Ceil, Literal::F32(a), None, None, None) if is_finite_non_neg_zero(a) => {
            let out = a.ceil();
            is_safe_wgsl_f32_literal(out).then_some(Literal::F32(out))
        }
        (MathFunction::Trunc, Literal::F32(a), None, None, None) if is_finite_non_neg_zero(a) => {
            let out = a.trunc();
            is_safe_wgsl_f32_literal(out).then_some(Literal::F32(out))
        }
        (MathFunction::Saturate, Literal::F32(a), None, None, None)
            if is_finite_non_neg_zero(a) =>
        {
            let out = a.clamp(0.0_f32, 1.0_f32);
            is_safe_wgsl_f32_literal(out).then_some(Literal::F32(out))
        }
        (MathFunction::Min, Literal::F32(a), Some(Literal::F32(b)), None, None)
            if is_finite_non_neg_zero(a) && is_finite_non_neg_zero(b) =>
        {
            let out = a.min(b);
            is_safe_wgsl_f32_literal(out).then_some(Literal::F32(out))
        }
        (MathFunction::Max, Literal::F32(a), Some(Literal::F32(b)), None, None)
            if is_finite_non_neg_zero(a) && is_finite_non_neg_zero(b) =>
        {
            let out = a.max(b);
            is_safe_wgsl_f32_literal(out).then_some(Literal::F32(out))
        }
        (
            MathFunction::Clamp,
            Literal::F32(x),
            Some(Literal::F32(lo)),
            Some(Literal::F32(hi)),
            None,
        ) if is_finite_non_neg_zero(x)
            && is_finite_non_neg_zero(lo)
            && is_finite_non_neg_zero(hi)
            && lo <= hi =>
        {
            let out = x.clamp(lo, hi);
            is_safe_wgsl_f32_literal(out).then_some(Literal::F32(out))
        }
        (
            MathFunction::Fma,
            Literal::F32(a),
            Some(Literal::F32(b)),
            Some(Literal::F32(c)),
            None,
        ) if is_finite_non_neg_zero(a)
            && is_finite_non_neg_zero(b)
            && is_finite_non_neg_zero(c) =>
        {
            let out = a.mul_add(b, c);
            is_safe_wgsl_f32_literal(out).then_some(Literal::F32(out))
        }
        _ => None,
    }
}

/// Convert a finite `f32` to IEEE-754 binary16 (`f16`) bits using round-to-nearest-ties-to-even.
///
/// Preserves signed zero (`+0.0 -> 0x0000`, `-0.0 -> 0x8000`) and returns `None` for `NaN`,
/// `±Inf`, values overflowing `f16` (`|f| > 65504.0`), and non-zero values in the `f16`
/// subnormal/underflow range (`0 < |f| < 2^-14`, avoiding GPU FTZ divergence).
pub(super) fn f32_to_f16_exact_rne(f: f32) -> Option<u16> {
    if !f.is_finite() {
        return None;
    }
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs_bits = bits & 0x7FFF_FFFF;
    if abs_bits == 0 {
        return Some(sign);
    }
    const MIN_NORMAL_F16_IN_F32_BITS: u32 = 0x3880_0000; // 2^-14
    const MAX_FINITE_F16_IN_F32_BITS: u32 = 0x477F_E000; // 65504.0
    if !(MIN_NORMAL_F16_IN_F32_BITS..=MAX_FINITE_F16_IN_F32_BITS).contains(&abs_bits) {
        return None;
    }
    let exp_f16 = ((abs_bits >> 23) & 0xFF) - 112; // 1..=30
    let mant_f32 = abs_bits & 0x007F_FFFF;
    let mant_f16 = mant_f32 >> 13;
    let rem = mant_f32 & 0x1FFF;
    let round_up = rem > 0x1000 || (rem == 0x1000 && (mant_f16 & 1) != 0);
    let combined = ((exp_f16 << 10) | mant_f16) + u32::from(round_up);
    debug_assert!(combined <= 0x7BFF);
    Some(sign | (combined as u16))
}

/// Convert an IEEE-754 binary16 (`f16`) half lane to a safe WGSL `f32` literal (`+0.0` or finite
/// normal `f16`). Returns `None` for `NaN`, `±Inf`, `f16` subnormals, and `-0.0`.
pub(super) fn f16_to_f32_exact_safe(h: u16) -> Option<f32> {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1F);
    let mant = u32::from(h & 0x03FF);
    if exp == 0x1F {
        return None;
    }
    if exp == 0 {
        if mant != 0 {
            return None;
        }
        return (sign == 0).then_some(0.0_f32);
    }
    let f = f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13));
    is_safe_wgsl_f32_literal(f).then_some(f)
}

fn extract_f32_const(
    ctx: &ModuleContext<'_>,
    exprs: &Arena<Expression>,
    h: Handle<Expression>,
) -> Option<f32> {
    match exprs[h] {
        Expression::Literal(Literal::F32(f)) => Some(f),
        Expression::ZeroValue(ty) if ctx.types[ty].inner == TypeInner::Scalar(Scalar::F32) => {
            Some(0.0_f32)
        }
        Expression::Unary {
            op: UnaryOperator::Negate,
            expr: inner,
        } => match exprs[inner] {
            Expression::Literal(Literal::F32(f)) => Some(f32::from_bits(f.to_bits() ^ 0x8000_0000)),
            Expression::ZeroValue(ty) if ctx.types[ty].inner == TypeInner::Scalar(Scalar::F32) => {
                Some(-0.0_f32)
            }
            _ => None,
        },
        _ => None,
    }
}

fn extract_vec2_f32_const(
    ctx: &ModuleContext<'_>,
    exprs: &Arena<Expression>,
    h: Handle<Expression>,
) -> Option<(f32, f32)> {
    const VEC2_F32: TypeInner = TypeInner::Vector {
        size: VectorSize::Bi,
        scalar: Scalar::F32,
    };
    match &exprs[h] {
        Expression::Compose { ty, components }
            if ctx.types[*ty].inner == VEC2_F32 && components.len() == 2 =>
        {
            Some((
                extract_f32_const(ctx, exprs, components[0])?,
                extract_f32_const(ctx, exprs, components[1])?,
            ))
        }
        Expression::Splat {
            size: VectorSize::Bi,
            value,
        } => {
            let v = extract_f32_const(ctx, exprs, *value)?;
            Some((v, v))
        }
        Expression::ZeroValue(ty) if ctx.types[*ty].inner == VEC2_F32 => Some((0.0_f32, 0.0_f32)),
        _ => None,
    }
}

/// Bit-exact `Expression::Math` constant folding and algebraic/idempotent simplification.
///
/// Negative safety guards (strictly NEVER folded):
/// * `fma(a, 0.0, c)` (breaks on `a = Inf/NaN` or `c = -0.0`)
/// * `mix(x, x, t)` (breaks on `t = NaN`)
/// * non-constant float `min(f, f)` / `max(f, f)` / `clamp(f, c, c)`
/// * `clamp` with `low > high`, `extractBits`/`insertBits` with `offset + count > 32`
/// * any discarding identity (`min(x, 0u)`, `max(x, u32::MAX)`, `clamp(x, c, c)`) when `x` is impure
/// * runtime `pack2x16float(unpack2x16float(u))` and `NaN`/±Inf/subnormal `f16` edge cases
#[allow(clippy::too_many_arguments)]
pub(super) fn simplify_math_expr(
    ctx: &ModuleContext<'_>,
    fun: MathFunction,
    arg: Handle<Expression>,
    arg1: Option<Handle<Expression>>,
    arg2: Option<Handle<Expression>>,
    arg3: Option<Handle<Expression>>,
    result_ty: Option<&TypeInner>,
    resolved: &[Option<TypeInner>],
    pure: &[bool],
    known_zero: &[u32],
    func: &Function,
    safe_to_become_literal: &impl Fn(Literal) -> bool,
    safe_to_redirect_to: &impl Fn(Handle<Expression>) -> bool,
) -> Option<Rewrite> {
    let exprs = &func.expressions;

    // 1. Scalar literal constant folding (all present args are bare `Expression::Literal`).
    if let Expression::Literal(l0) = exprs[arg] {
        let l1 = match arg1 {
            None => Some(None),
            Some(h1) => match exprs[h1] {
                Expression::Literal(l) => Some(Some(l)),
                _ => None,
            },
        };
        let l2 = match arg2 {
            None => Some(None),
            Some(h2) => match exprs[h2] {
                Expression::Literal(l) => Some(Some(l)),
                _ => None,
            },
        };
        let l3 = match arg3 {
            None => Some(None),
            Some(h3) => match exprs[h3] {
                Expression::Literal(l) => Some(Some(l)),
                _ => None,
            },
        };
        if let (Some(l1), Some(l2), Some(l3)) = (l1, l2, l3)
            && let Some(out_lit) = fold_literal_math(fun, l0, l1, l2, l3)
            && safe_to_become_literal(out_lit)
        {
            return Some(Rewrite::Literal(out_lit, RewriteKind::MathFold));
        }
    }

    // 2. Uniform `Splat(Literal)` constant folding for uniform-shape 1/2/3-arg math ops.
    if !matches!(fun, MathFunction::ExtractBits | MathFunction::InsertBits)
        && arg3.is_none()
        && let Some((size, l0)) = extract_uniform_splat_literal(exprs, arg)
    {
        let l1 = match arg1 {
            None => Some(None),
            Some(h1) => extract_uniform_splat_literal(exprs, h1)
                .filter(|(s, _)| *s == size)
                .map(|(_, l)| Some(l)),
        };
        let l2 = match arg2 {
            None => Some(None),
            Some(h2) => extract_uniform_splat_literal(exprs, h2)
                .filter(|(s, _)| *s == size)
                .map(|(_, l)| Some(l)),
        };
        if let (Some(l1), Some(l2)) = (l1, l2)
            && let Some(out_lit) = fold_literal_math(fun, l0, l1, l2, None)
            && safe_to_become_literal(out_lit)
        {
            return Some(Rewrite::SplatLiteral {
                size,
                lit: out_lit,
                kind: RewriteKind::MathFold,
            });
        }
    }

    // 2b. Exact constant folding for `pack2x16float(const vec2<f32>)` and
    //     `unpack2x16float(const u32)` (strictly finite non-NaN non-subnormal f16 lanes;
    //     NEVER folds runtime `pack(unpack(u))` or NaN/±Inf/subnormal edge cases).
    if arg1.is_none() && arg2.is_none() && arg3.is_none() {
        match fun {
            MathFunction::Pack2x16float => {
                if let Some((f0, f1)) = extract_vec2_f32_const(ctx, exprs, arg)
                    && let (Some(h0), Some(h1)) =
                        (f32_to_f16_exact_rne(f0), f32_to_f16_exact_rne(f1))
                {
                    let out = Literal::U32(u32::from(h0) | (u32::from(h1) << 16));
                    if safe_to_become_literal(out) {
                        return Some(Rewrite::Literal(out, RewriteKind::MathFold));
                    }
                }
            }
            MathFunction::Unpack2x16float => {
                let const_u32 = match exprs[arg] {
                    Expression::Literal(Literal::U32(u)) => Some(u),
                    Expression::ZeroValue(ty)
                        if ctx.types[ty].inner == TypeInner::Scalar(Scalar::U32) =>
                    {
                        Some(0u32)
                    }
                    _ => None,
                };
                if let Some(u) = const_u32
                    && let (Some(lo_f), Some(hi_f)) = (
                        f16_to_f32_exact_safe((u & 0xFFFF) as u16),
                        f16_to_f32_exact_safe((u >> 16) as u16),
                    )
                    && safe_to_become_literal(Literal::F32(lo_f))
                    && safe_to_become_literal(Literal::F32(hi_f))
                {
                    if lo_f.to_bits() == hi_f.to_bits() {
                        return Some(Rewrite::SplatLiteral {
                            size: VectorSize::Bi,
                            lit: Literal::F32(lo_f),
                            kind: RewriteKind::MathFold,
                        });
                    }
                    if let Some(vec2_f32_ty) = ctx.types.iter().find_map(|(th, t)| {
                        (t.inner
                            == TypeInner::Vector {
                                size: VectorSize::Bi,
                                scalar: Scalar::F32,
                            })
                        .then_some(th)
                    }) {
                        return Some(Rewrite::ComposeLiterals {
                            ty: vec2_f32_ty,
                            lits: [Literal::F32(lo_f), Literal::F32(hi_f)],
                            kind: RewriteKind::MathFold,
                        });
                    }
                }
            }
            _ => {}
        }
    }

    let res_ty = result_ty?;
    let (res_vec, res_scalar) = value_shape(res_ty)?;

    // 3. Exact algebraic & idempotent identities.
    match (fun, arg1, arg2, arg3) {
        // `abs(u32_x) -> u32_x` (scalar or vector `u32`).
        (MathFunction::Abs, None, None, None)
            if res_scalar == Scalar::U32
                && resolved[arg.index()].as_ref() == Some(res_ty)
                && safe_to_redirect_to(arg) =>
        {
            Some(Rewrite::Redirect(arg, RewriteKind::MathFold))
        }

        // Idempotent unary math identities (100% bit-exact for ALL IEEE-754 floats including
        // `NaN`, `±0.0`, `±Inf`, and for signed `i32` including `i32::MIN`):
        // `abs(abs(x)) -> abs(x)`, `saturate(saturate(x)) -> saturate(x)`,
        // `floor(floor(x)) -> floor(x)`, `ceil(ceil(x)) -> ceil(x)`, `trunc(trunc(x)) -> trunc(x)`.
        (
            MathFunction::Abs
            | MathFunction::Saturate
            | MathFunction::Floor
            | MathFunction::Ceil
            | MathFunction::Trunc,
            None,
            None,
            None,
        ) if matches!(exprs[arg], Expression::Math { fun: inner_fun, .. } if inner_fun == fun)
            && resolved[arg.index()].as_ref() == Some(res_ty)
            && safe_to_redirect_to(arg) =>
        {
            Some(Rewrite::Redirect(arg, RewriteKind::MathFold))
        }

        // Strictly integer (`u32` / `i32`) `min` identities (NEVER float!).
        (MathFunction::Min, Some(rhs), None, None)
            if matches!(res_scalar, Scalar::U32 | Scalar::I32) =>
        {
            // `min(x, x) -> x` (scalar or vector integer).
            if arg == rhs
                && resolved[arg.index()].as_ref() == Some(res_ty)
                && safe_to_redirect_to(arg)
            {
                return Some(Rewrite::Redirect(arg, RewriteKind::MathFold));
            }
            // Idempotent nested integer `min(min(a, b), b) -> min(a, b)` (NEVER float!).
            if let Expression::Math {
                fun: MathFunction::Min,
                arg: ia,
                arg1: Some(ib),
                arg2: None,
                arg3: None,
            } = exprs[arg]
                && (rhs == ia || rhs == ib)
                && resolved[arg.index()].as_ref() == Some(res_ty)
                && safe_to_redirect_to(arg)
            {
                return Some(Rewrite::Redirect(arg, RewriteKind::MathFold));
            }
            if let Expression::Math {
                fun: MathFunction::Min,
                arg: ia,
                arg1: Some(ib),
                arg2: None,
                arg3: None,
            } = exprs[rhs]
                && (arg == ia || arg == ib)
                && resolved[rhs.index()].as_ref() == Some(res_ty)
                && safe_to_redirect_to(rhs)
            {
                return Some(Rewrite::Redirect(rhs, RewriteKind::MathFold));
            }
            // Scalar `u32` bounds identities.
            if res_vec.is_none() && res_scalar == Scalar::U32 {
                // `min(x, 0u) -> 0u` / `min(0u, x) -> 0u` (requires pure `x`!).
                if (matches!(exprs[rhs], Expression::Literal(Literal::U32(0)))
                    && pure[arg.index()])
                    || (matches!(exprs[arg], Expression::Literal(Literal::U32(0)))
                        && pure[rhs.index()])
                {
                    let out = Literal::U32(0);
                    if safe_to_become_literal(out) {
                        return Some(Rewrite::Literal(out, RewriteKind::MathFold));
                    }
                }
                // `min(x, k) -> x` when known-zero bits guarantee unsigned `x <= k` (subsumes `u32::MAX`).
                if let Expression::Literal(Literal::U32(k)) = exprs[rhs]
                    && (!known_zero.get(arg.index()).copied().unwrap_or(0)) <= k
                    && resolved[arg.index()].as_ref() == Some(res_ty)
                    && safe_to_redirect_to(arg)
                {
                    return Some(Rewrite::Redirect(arg, RewriteKind::MathFold));
                }
                if let Expression::Literal(Literal::U32(k)) = exprs[arg]
                    && (!known_zero.get(rhs.index()).copied().unwrap_or(0)) <= k
                    && resolved[rhs.index()].as_ref() == Some(res_ty)
                    && safe_to_redirect_to(rhs)
                {
                    return Some(Rewrite::Redirect(rhs, RewriteKind::MathFold));
                }
            }
            None
        }

        // Strictly integer (`u32` / `i32`) `max` identities (NEVER float!).
        (MathFunction::Max, Some(rhs), None, None)
            if matches!(res_scalar, Scalar::U32 | Scalar::I32) =>
        {
            // `max(x, x) -> x` (scalar or vector integer).
            if arg == rhs
                && resolved[arg.index()].as_ref() == Some(res_ty)
                && safe_to_redirect_to(arg)
            {
                return Some(Rewrite::Redirect(arg, RewriteKind::MathFold));
            }
            // Idempotent nested integer `max(max(a, b), b) -> max(a, b)` (NEVER float!).
            if let Expression::Math {
                fun: MathFunction::Max,
                arg: ia,
                arg1: Some(ib),
                arg2: None,
                arg3: None,
            } = exprs[arg]
                && (rhs == ia || rhs == ib)
                && resolved[arg.index()].as_ref() == Some(res_ty)
                && safe_to_redirect_to(arg)
            {
                return Some(Rewrite::Redirect(arg, RewriteKind::MathFold));
            }
            if let Expression::Math {
                fun: MathFunction::Max,
                arg: ia,
                arg1: Some(ib),
                arg2: None,
                arg3: None,
            } = exprs[rhs]
                && (arg == ia || arg == ib)
                && resolved[rhs.index()].as_ref() == Some(res_ty)
                && safe_to_redirect_to(rhs)
            {
                return Some(Rewrite::Redirect(rhs, RewriteKind::MathFold));
            }
            // Scalar `u32` bounds identities.
            if res_vec.is_none() && res_scalar == Scalar::U32 {
                // `max(x, 0u) -> x` / `max(0u, x) -> x`.
                if matches!(exprs[rhs], Expression::Literal(Literal::U32(0)))
                    && resolved[arg.index()].as_ref() == Some(res_ty)
                    && safe_to_redirect_to(arg)
                {
                    return Some(Rewrite::Redirect(arg, RewriteKind::MathFold));
                }
                if matches!(exprs[arg], Expression::Literal(Literal::U32(0)))
                    && resolved[rhs.index()].as_ref() == Some(res_ty)
                    && safe_to_redirect_to(rhs)
                {
                    return Some(Rewrite::Redirect(rhs, RewriteKind::MathFold));
                }
                // `max(x, k) -> k` when known-zero bits guarantee unsigned `x <= k` (subsumes `u32::MAX`, pure `x`!).
                if let Expression::Literal(Literal::U32(k)) = exprs[rhs]
                    && (!known_zero.get(arg.index()).copied().unwrap_or(0)) <= k
                    && pure[arg.index()]
                {
                    let out = Literal::U32(k);
                    if safe_to_become_literal(out) {
                        return Some(Rewrite::Literal(out, RewriteKind::MathFold));
                    }
                }
                if let Expression::Literal(Literal::U32(k)) = exprs[arg]
                    && (!known_zero.get(rhs.index()).copied().unwrap_or(0)) <= k
                    && pure[rhs.index()]
                {
                    let out = Literal::U32(k);
                    if safe_to_become_literal(out) {
                        return Some(Rewrite::Literal(out, RewriteKind::MathFold));
                    }
                }
            }
            None
        }

        // `clamp(x, c, c) -> c` strictly for pure scalar `u32` / `i32` with equal constant bounds.
        (MathFunction::Clamp, Some(lo), Some(hi), None)
            if res_vec.is_none()
                && matches!(res_scalar, Scalar::U32 | Scalar::I32)
                && pure[arg.index()] =>
        {
            match (&exprs[lo], &exprs[hi]) {
                (&Expression::Literal(Literal::U32(a)), &Expression::Literal(Literal::U32(b)))
                    if a == b && res_scalar == Scalar::U32 =>
                {
                    let out = Literal::U32(a);
                    safe_to_become_literal(out)
                        .then_some(Rewrite::Literal(out, RewriteKind::MathFold))
                }
                (&Expression::Literal(Literal::I32(a)), &Expression::Literal(Literal::I32(b)))
                    if a == b && res_scalar == Scalar::I32 =>
                {
                    let out = Literal::I32(a);
                    safe_to_become_literal(out)
                        .then_some(Rewrite::Literal(out, RewriteKind::MathFold))
                }
                _ => None,
            }
        }

        _ => None,
    }
}
