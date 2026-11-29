//! Binary literal constant folding, safe integer/boolean algebraic identities, and unsigned
//! power-of-two strength reduction.

use naga::{
    Arena, BinaryOperator, Expression, Function, Handle, Literal, Scalar, TypeInner, VectorSize,
};

use super::ModuleContext;
use super::simplify::{Rewrite, RewriteKind};
use super::type_infer::scalar_of_type_inner;

pub(super) fn fold_literal_binary(
    op: BinaryOperator,
    left: &Expression,
    right: &Expression,
) -> Option<Literal> {
    match (left, right) {
        (Expression::Literal(Literal::U32(a)), Expression::Literal(Literal::U32(b))) => {
            let (a, b) = (*a, *b);
            match op {
                BinaryOperator::Add => Some(Literal::U32(a.wrapping_add(b))),
                BinaryOperator::Subtract => Some(Literal::U32(a.wrapping_sub(b))),
                BinaryOperator::Multiply => Some(Literal::U32(a.wrapping_mul(b))),
                BinaryOperator::Divide => (b != 0).then(|| Literal::U32(a / b)),
                BinaryOperator::Modulo => (b != 0).then(|| Literal::U32(a % b)),
                BinaryOperator::And => Some(Literal::U32(a & b)),
                BinaryOperator::InclusiveOr => Some(Literal::U32(a | b)),
                BinaryOperator::ExclusiveOr => Some(Literal::U32(a ^ b)),
                BinaryOperator::ShiftLeft => Some(Literal::U32(a.wrapping_shl(b & 31))),
                BinaryOperator::ShiftRight => Some(Literal::U32(a.wrapping_shr(b & 31))),
                BinaryOperator::Equal => Some(Literal::Bool(a == b)),
                BinaryOperator::NotEqual => Some(Literal::Bool(a != b)),
                BinaryOperator::Less => Some(Literal::Bool(a < b)),
                BinaryOperator::LessEqual => Some(Literal::Bool(a <= b)),
                BinaryOperator::Greater => Some(Literal::Bool(a > b)),
                BinaryOperator::GreaterEqual => Some(Literal::Bool(a >= b)),
                _ => None,
            }
        }
        (Expression::Literal(Literal::I32(a)), Expression::Literal(Literal::I32(b))) => {
            let (a, b) = (*a, *b);
            match op {
                BinaryOperator::Add => Some(Literal::I32(a.wrapping_add(b))),
                BinaryOperator::Subtract => Some(Literal::I32(a.wrapping_sub(b))),
                BinaryOperator::Multiply => Some(Literal::I32(a.wrapping_mul(b))),
                BinaryOperator::Divide => {
                    (b != 0 && !(a == i32::MIN && b == -1)).then(|| Literal::I32(a / b))
                }
                BinaryOperator::Modulo => {
                    (b != 0 && !(a == i32::MIN && b == -1)).then(|| Literal::I32(a % b))
                }
                BinaryOperator::And => Some(Literal::I32(a & b)),
                BinaryOperator::InclusiveOr => Some(Literal::I32(a | b)),
                BinaryOperator::ExclusiveOr => Some(Literal::I32(a ^ b)),
                BinaryOperator::Equal => Some(Literal::Bool(a == b)),
                BinaryOperator::NotEqual => Some(Literal::Bool(a != b)),
                BinaryOperator::Less => Some(Literal::Bool(a < b)),
                BinaryOperator::LessEqual => Some(Literal::Bool(a <= b)),
                BinaryOperator::Greater => Some(Literal::Bool(a > b)),
                BinaryOperator::GreaterEqual => Some(Literal::Bool(a >= b)),
                _ => None,
            }
        }
        (Expression::Literal(Literal::I32(a)), Expression::Literal(Literal::U32(b))) => {
            let (a, b) = (*a, *b);
            match op {
                BinaryOperator::ShiftLeft => Some(Literal::I32(a.wrapping_shl(b & 31))),
                BinaryOperator::ShiftRight => Some(Literal::I32(a.wrapping_shr(b & 31))),
                _ => None,
            }
        }
        (Expression::Literal(Literal::Bool(a)), Expression::Literal(Literal::Bool(b))) => {
            let (a, b) = (*a, *b);
            match op {
                BinaryOperator::LogicalAnd => Some(Literal::Bool(a && b)),
                BinaryOperator::LogicalOr => Some(Literal::Bool(a || b)),
                BinaryOperator::Equal => Some(Literal::Bool(a == b)),
                BinaryOperator::NotEqual => Some(Literal::Bool(a != b)),
                _ => None,
            }
        }
        _ => None,
    }
}

pub(super) enum IntIdentity {
    Redirect(Handle<Expression>),
    Literal(Literal),
    ReplaceExpr(Expression),
    SplatLiteral {
        size: VectorSize,
        lit: Literal,
    },
    BinaryWithU32Const {
        op: BinaryOperator,
        left: Handle<Expression>,
        rhs_u32: u32,
    },
}

fn is_int_zero(exprs: &Arena<Expression>, h: Handle<Expression>) -> bool {
    match exprs[h] {
        Expression::Literal(Literal::U32(0) | Literal::I32(0)) => true,
        Expression::Splat { value, .. } => {
            matches!(
                exprs[value],
                Expression::Literal(Literal::U32(0) | Literal::I32(0))
            )
        }
        _ => false,
    }
}

fn is_int_one(exprs: &Arena<Expression>, h: Handle<Expression>) -> bool {
    match exprs[h] {
        Expression::Literal(Literal::U32(1) | Literal::I32(1)) => true,
        Expression::Splat { value, .. } => {
            matches!(
                exprs[value],
                Expression::Literal(Literal::U32(1) | Literal::I32(1))
            )
        }
        _ => false,
    }
}

fn is_int_all_ones(exprs: &Arena<Expression>, h: Handle<Expression>) -> bool {
    match exprs[h] {
        Expression::Literal(Literal::U32(u32::MAX) | Literal::I32(-1)) => true,
        Expression::Splat { value, .. } => {
            matches!(
                exprs[value],
                Expression::Literal(Literal::U32(u32::MAX) | Literal::I32(-1))
            )
        }
        _ => false,
    }
}

fn is_u32_zero(exprs: &Arena<Expression>, h: Handle<Expression>) -> bool {
    match exprs[h] {
        Expression::Literal(Literal::U32(0)) => true,
        Expression::Splat { value, .. } => {
            matches!(exprs[value], Expression::Literal(Literal::U32(0)))
        }
        _ => false,
    }
}

fn make_int_zero_identity(
    ctx: &ModuleContext<'_>,
    res_ty: &TypeInner,
    used_as_divisor: bool,
) -> Option<IntIdentity> {
    if used_as_divisor {
        return None;
    }
    match *res_ty {
        TypeInner::Scalar(Scalar::U32) => Some(IntIdentity::Literal(Literal::U32(0))),
        TypeInner::Scalar(Scalar::I32) => Some(IntIdentity::Literal(Literal::I32(0))),
        TypeInner::Vector {
            size,
            scalar: scalar @ (Scalar::U32 | Scalar::I32),
        } => {
            if let Some((ty_h, _)) = ctx.types.iter().find(|(_, t)| t.inner == *res_ty) {
                Some(IntIdentity::ReplaceExpr(Expression::ZeroValue(ty_h)))
            } else {
                let lit = if scalar == Scalar::U32 {
                    Literal::U32(0)
                } else {
                    Literal::I32(0)
                };
                Some(IntIdentity::SplatLiteral { size, lit })
            }
        }
        _ => None,
    }
}

/// Extract a uniform `u32` power-of-two constant `k >= 2` from a scalar literal, `Splat`, or
/// 1-to-1 uniform vector `Compose`. Strictly `u32` (`ScalarKind::Uint`, width 4); never `i32`!
fn extract_u32_pow2_const(
    ctx: &ModuleContext<'_>,
    func: &Function,
    h: Handle<Expression>,
    expected_vec_size: Option<VectorSize>,
) -> Option<u32> {
    match &func.expressions[h] {
        Expression::Literal(Literal::U32(k)) if *k >= 2 && k.is_power_of_two() => Some(*k),
        Expression::Splat { size, value } if expected_vec_size == Some(*size) => {
            match func.expressions[*value] {
                Expression::Literal(Literal::U32(k)) if k >= 2 && k.is_power_of_two() => Some(k),
                _ => None,
            }
        }
        Expression::Compose { ty, components } => {
            let vec_size = expected_vec_size?;
            if ctx.types[*ty].inner
                != (TypeInner::Vector {
                    size: vec_size,
                    scalar: Scalar::U32,
                })
                || components.len() != vec_size as usize
            {
                return None;
            }
            let first_k = match func.expressions[components[0]] {
                Expression::Literal(Literal::U32(k)) if k >= 2 && k.is_power_of_two() => k,
                _ => return None,
            };
            if components[1..].iter().all(|&c| {
                matches!(
                    func.expressions[c],
                    Expression::Literal(Literal::U32(k)) if k == first_k
                )
            }) {
                Some(first_k)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Unsigned power-of-two strength reduction strictly for `Scalar::U32` scalar or `vecN<u32>`:
/// * `x / 2^s` -> `x >> s`
/// * `x % 2^s` -> `x & (2^s - 1)`
/// * `x * 2^s` and `2^s * x` -> `x << s`
///
/// Strictly NEVER applied to `ScalarKind::Sint` (signed `/` truncates toward zero while `>>`
/// rounds toward `-inf`; signed `%` keeps dividend sign while `&` yields non-negative).
pub(super) fn try_strength_reduce_unsigned_pow2(
    ctx: &ModuleContext<'_>,
    op: BinaryOperator,
    left: Handle<Expression>,
    right: Handle<Expression>,
    result_ty: Option<&TypeInner>,
    resolved: &[Option<TypeInner>],
    func: &Function,
) -> Option<Rewrite> {
    let res_ty = result_ty?;
    let vec_size = match *res_ty {
        TypeInner::Scalar(Scalar::U32) => None,
        TypeInner::Vector {
            size,
            scalar: Scalar::U32,
        } => Some(size),
        _ => return None,
    };

    let left_matches_ty = resolved[left.index()].as_ref() == Some(res_ty);
    let right_matches_ty = resolved[right.index()].as_ref() == Some(res_ty);

    match op {
        BinaryOperator::Divide => {
            if !left_matches_ty {
                return None;
            }
            let k = extract_u32_pow2_const(ctx, func, right, vec_size)?;
            let shift = k.trailing_zeros();
            (shift < 32).then_some(Rewrite::BinaryWithU32Const {
                op: BinaryOperator::ShiftRight,
                left,
                rhs_u32: shift,
                vec_size,
                kind: RewriteKind::StrengthReduce,
            })
        }
        BinaryOperator::Modulo => {
            if !left_matches_ty {
                return None;
            }
            let k = extract_u32_pow2_const(ctx, func, right, vec_size)?;
            Some(Rewrite::BinaryWithU32Const {
                op: BinaryOperator::And,
                left,
                rhs_u32: k - 1,
                vec_size,
                kind: RewriteKind::StrengthReduce,
            })
        }
        BinaryOperator::Multiply => {
            if left_matches_ty
                && let Some(k) = extract_u32_pow2_const(ctx, func, right, vec_size)
            {
                let shift = k.trailing_zeros();
                return (shift < 32).then_some(Rewrite::BinaryWithU32Const {
                    op: BinaryOperator::ShiftLeft,
                    left,
                    rhs_u32: shift,
                    vec_size,
                    kind: RewriteKind::StrengthReduce,
                });
            }
            if right_matches_ty
                && let Some(k) = extract_u32_pow2_const(ctx, func, left, vec_size)
            {
                let shift = k.trailing_zeros();
                return (shift < 32).then_some(Rewrite::BinaryWithU32Const {
                    op: BinaryOperator::ShiftLeft,
                    left: right,
                    rhs_u32: shift,
                    vec_size,
                    kind: RewriteKind::StrengthReduce,
                });
            }
            None
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn simplify_integer_binary_identity(
    ctx: &ModuleContext<'_>,
    op: BinaryOperator,
    left: Handle<Expression>,
    right: Handle<Expression>,
    result_ty: Option<&TypeInner>,
    resolved: &[Option<TypeInner>],
    pure: &[bool],
    used_as_divisor: bool,
    func: &Function,
) -> Option<IntIdentity> {
    let res_ty = result_ty?;
    let res_scalar = scalar_of_type_inner(res_ty)?;
    // Strictly integer (`u32`/`i32`) only — NEVER simplify floats (`NaN`, `-0.0`, etc.)!
    if !matches!(res_scalar, Scalar::U32 | Scalar::I32) {
        return None;
    }

    let exprs = &func.expressions;
    let left_matches_ty = resolved[left.index()].as_ref() == Some(res_ty);
    let right_matches_ty = resolved[right.index()].as_ref() == Some(res_ty);

    match op {
        BinaryOperator::Add => {
            if is_int_zero(exprs, right) && left_matches_ty {
                return Some(IntIdentity::Redirect(left));
            }
            if is_int_zero(exprs, left) && right_matches_ty {
                return Some(IntIdentity::Redirect(right));
            }
        }
        BinaryOperator::Subtract => {
            if is_int_zero(exprs, right) && left_matches_ty {
                return Some(IntIdentity::Redirect(left));
            }
            // Strictly integer `x - x -> 0` (NEVER float, where `Inf - Inf = NaN` and `NaN - NaN = NaN`!).
            if left == right && left_matches_ty && pure[left.index()] {
                return make_int_zero_identity(ctx, res_ty, used_as_divisor);
            }
        }
        BinaryOperator::Multiply => {
            if is_int_one(exprs, right) && left_matches_ty {
                return Some(IntIdentity::Redirect(left));
            }
            if is_int_one(exprs, left) && right_matches_ty {
                return Some(IntIdentity::Redirect(right));
            }
            if (is_int_zero(exprs, right) && pure[left.index()])
                || (is_int_zero(exprs, left) && pure[right.index()])
            {
                return make_int_zero_identity(ctx, res_ty, used_as_divisor);
            }
        }
        BinaryOperator::Divide => {
            if is_int_one(exprs, right) && left_matches_ty {
                return Some(IntIdentity::Redirect(left));
            }
        }
        BinaryOperator::Modulo => {
            if is_int_one(exprs, right) && left_matches_ty && pure[left.index()] {
                return make_int_zero_identity(ctx, res_ty, used_as_divisor);
            }
        }
        BinaryOperator::InclusiveOr => {
            if is_int_zero(exprs, right) && left_matches_ty {
                return Some(IntIdentity::Redirect(left));
            }
            if is_int_zero(exprs, left) && right_matches_ty {
                return Some(IntIdentity::Redirect(right));
            }
            if left == right && left_matches_ty {
                return Some(IntIdentity::Redirect(left));
            }
            // Absorbing bitwise-OR with all-ones for pure scalar `u32`/`i32`.
            if (is_int_all_ones(exprs, right) && pure[left.index()])
                || (is_int_all_ones(exprs, left) && pure[right.index()])
            {
                match *res_ty {
                    TypeInner::Scalar(Scalar::U32) => {
                        return Some(IntIdentity::Literal(Literal::U32(u32::MAX)));
                    }
                    TypeInner::Scalar(Scalar::I32) => {
                        return Some(IntIdentity::Literal(Literal::I32(-1)));
                    }
                    _ => {}
                }
            }
        }
        BinaryOperator::ExclusiveOr => {
            if is_int_zero(exprs, right) && left_matches_ty {
                return Some(IntIdentity::Redirect(left));
            }
            if is_int_zero(exprs, left) && right_matches_ty {
                return Some(IntIdentity::Redirect(right));
            }
            if left == right && left_matches_ty && pure[left.index()] {
                return make_int_zero_identity(ctx, res_ty, used_as_divisor);
            }
        }
        BinaryOperator::And => {
            if is_int_all_ones(exprs, right) && left_matches_ty {
                return Some(IntIdentity::Redirect(left));
            }
            if is_int_all_ones(exprs, left) && right_matches_ty {
                return Some(IntIdentity::Redirect(right));
            }
            if left == right && left_matches_ty {
                return Some(IntIdentity::Redirect(left));
            }
            if (is_int_zero(exprs, right) && pure[left.index()])
                || (is_int_zero(exprs, left) && pure[right.index()])
            {
                return make_int_zero_identity(ctx, res_ty, used_as_divisor);
            }
        }
        BinaryOperator::ShiftLeft | BinaryOperator::ShiftRight => {
            if is_u32_zero(exprs, right) && left_matches_ty {
                return Some(IntIdentity::Redirect(left));
            }
            // Nested constant shift merging strictly on scalar `u32`/`i32` when `a < 32`, `b < 32`,
            // and `a + b < 32`: `(x << a) << b -> x << (a + b)`, `(x >> a) >> b -> x >> (a + b)`.
            if matches!(*res_ty, TypeInner::Scalar(Scalar::U32 | Scalar::I32))
                && let Expression::Literal(Literal::U32(b)) = exprs[right]
                && b < 32
                && let Expression::Binary {
                    op: inner_op,
                    left: orig,
                    right: inner_right,
                } = exprs[left]
                && inner_op == op
                && let Expression::Literal(Literal::U32(a)) = exprs[inner_right]
                && a < 32
                && let Some(sum) = a.checked_add(b)
                && sum < 32
                && resolved[orig.index()].as_ref() == Some(res_ty)
                && !matches!(exprs[orig], Expression::Constant(_))
            {
                return Some(IntIdentity::BinaryWithU32Const {
                    op,
                    left: orig,
                    rhs_u32: sum,
                });
            }
        }
        _ => {}
    }

    None
}
