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
    BinaryWithLiteral {
        op: BinaryOperator,
        left: Handle<Expression>,
        rhs: Literal,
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

/// Extract `(base_expr, literal_const)` from a scalar `u32`/`i32` binary expression `op` where
/// one side is a bare `Literal::U32` or `Literal::I32` and the other is a non-literal/non-constant
/// operand of matching type.
fn extract_scalar_int_bin_const(
    exprs: &Arena<Expression>,
    resolved: &[Option<TypeInner>],
    h: Handle<Expression>,
    expected_op: BinaryOperator,
    expected_ty: &TypeInner,
    commutative: bool,
) -> Option<(Handle<Expression>, Literal)> {
    let Expression::Binary { op, left, right } = exprs[h] else {
        return None;
    };
    if op != expected_op {
        return None;
    }
    let check_base = |base: Handle<Expression>| {
        resolved[base.index()].as_ref() == Some(expected_ty)
            && !matches!(exprs[base], Expression::Literal(_) | Expression::Constant(_))
    };
    match (expected_ty, &exprs[left], &exprs[right]) {
        (TypeInner::Scalar(Scalar::U32), _, &Expression::Literal(lit @ Literal::U32(_)))
            if check_base(left) =>
        {
            Some((left, lit))
        }
        (TypeInner::Scalar(Scalar::I32), _, &Expression::Literal(lit @ Literal::I32(_)))
            if check_base(left) =>
        {
            Some((left, lit))
        }
        (TypeInner::Scalar(Scalar::U32), &Expression::Literal(lit @ Literal::U32(_)), _)
            if commutative && check_base(right) =>
        {
            Some((right, lit))
        }
        (TypeInner::Scalar(Scalar::I32), &Expression::Literal(lit @ Literal::I32(_)), _)
            if commutative && check_base(right) =>
        {
            Some((right, lit))
        }
        _ => None,
    }
}

/// Simplify `select(reject_const, accept_const, cond) == k` or `!= k` for scalar `u32`/`i32`
/// literals and scalar `bool` `cond` (directly collapses RDNA2 `exec_mask`/`vcc`/`scc` chains).
fn simplify_select_const_eq(
    op: BinaryOperator,
    sel_h: Handle<Expression>,
    const_h: Handle<Expression>,
    resolved: &[Option<TypeInner>],
    pure: &[bool],
    exprs: &Arena<Expression>,
) -> Option<IntIdentity> {
    let Expression::Select {
        condition,
        accept,
        reject,
    } = exprs[sel_h]
    else {
        return None;
    };
    if resolved[condition.index()].as_ref() != Some(&TypeInner::Scalar(Scalar::BOOL)) {
        return None;
    }
    let (acc_eq, rej_eq) = match (&exprs[accept], &exprs[reject], &exprs[const_h]) {
        (
            Expression::Literal(Literal::U32(a)),
            Expression::Literal(Literal::U32(r)),
            Expression::Literal(Literal::U32(k)),
        ) => (a == k, r == k),
        (
            Expression::Literal(Literal::I32(a)),
            Expression::Literal(Literal::I32(r)),
            Expression::Literal(Literal::I32(k)),
        ) => (a == k, r == k),
        _ => return None,
    };
    let (acc_res, rej_res) = match op {
        BinaryOperator::Equal => (acc_eq, rej_eq),
        BinaryOperator::NotEqual => (!acc_eq, !rej_eq),
        _ => return None,
    };
    match (acc_res, rej_res) {
        (true, true) if pure[condition.index()] => Some(IntIdentity::Literal(Literal::Bool(true))),
        (false, false) if pure[condition.index()] => {
            Some(IntIdentity::Literal(Literal::Bool(false)))
        }
        (true, false) => Some(IntIdentity::Redirect(condition)),
        (false, true) => Some(IntIdentity::ReplaceExpr(Expression::Unary {
            op: naga::UnaryOperator::LogicalNot,
            expr: condition,
        })),
        _ => None,
    }
}

/// Simplify `select(reject_const, accept_const, cond) & mask` -> `select(...)` when `mask`
/// preserves every bit of both constant arms (e.g. `select(0u, 1u, cond) & 1u`).
fn select_const_and_is_noop(
    sel_h: Handle<Expression>,
    mask_h: Handle<Expression>,
    exprs: &Arena<Expression>,
) -> bool {
    let Expression::Select { accept, reject, .. } = exprs[sel_h] else {
        return false;
    };
    match (&exprs[accept], &exprs[reject], &exprs[mask_h]) {
        (
            Expression::Literal(Literal::U32(a)),
            Expression::Literal(Literal::U32(r)),
            Expression::Literal(Literal::U32(m)),
        ) => (a & m) == *a && (r & m) == *r,
        (
            Expression::Literal(Literal::I32(a)),
            Expression::Literal(Literal::I32(r)),
            Expression::Literal(Literal::I32(m)),
        ) => (a & m) == *a && (r & m) == *r,
        _ => false,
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
    let exprs = &func.expressions;

    // Scalar `bool` algebraic & comparison identities (NEVER touches float comparisons!).
    if *res_ty == TypeInner::Scalar(Scalar::BOOL) {
        let left_is_bool = resolved[left.index()].as_ref() == Some(res_ty);
        let right_is_bool = resolved[right.index()].as_ref() == Some(res_ty);
        match op {
            BinaryOperator::LogicalAnd if left_is_bool && right_is_bool => {
                if matches!(exprs[right], Expression::Literal(Literal::Bool(true))) {
                    return Some(IntIdentity::Redirect(left));
                }
                if matches!(exprs[left], Expression::Literal(Literal::Bool(true))) {
                    return Some(IntIdentity::Redirect(right));
                }
                if (matches!(exprs[right], Expression::Literal(Literal::Bool(false)))
                    && pure[left.index()])
                    || (matches!(exprs[left], Expression::Literal(Literal::Bool(false)))
                        && pure[right.index()])
                {
                    return Some(IntIdentity::Literal(Literal::Bool(false)));
                }
                if left == right && pure[left.index()] {
                    return Some(IntIdentity::Redirect(left));
                }
            }
            BinaryOperator::LogicalOr if left_is_bool && right_is_bool => {
                if matches!(exprs[right], Expression::Literal(Literal::Bool(false))) {
                    return Some(IntIdentity::Redirect(left));
                }
                if matches!(exprs[left], Expression::Literal(Literal::Bool(false))) {
                    return Some(IntIdentity::Redirect(right));
                }
                if (matches!(exprs[right], Expression::Literal(Literal::Bool(true)))
                    && pure[left.index()])
                    || (matches!(exprs[left], Expression::Literal(Literal::Bool(true)))
                        && pure[right.index()])
                {
                    return Some(IntIdentity::Literal(Literal::Bool(true)));
                }
                if left == right && pure[left.index()] {
                    return Some(IntIdentity::Redirect(left));
                }
            }
            BinaryOperator::Equal => {
                if left_is_bool && right_is_bool {
                    if matches!(exprs[right], Expression::Literal(Literal::Bool(true))) {
                        return Some(IntIdentity::Redirect(left));
                    }
                    if matches!(exprs[left], Expression::Literal(Literal::Bool(true))) {
                        return Some(IntIdentity::Redirect(right));
                    }
                    if matches!(exprs[right], Expression::Literal(Literal::Bool(false))) {
                        return Some(IntIdentity::ReplaceExpr(Expression::Unary {
                            op: naga::UnaryOperator::LogicalNot,
                            expr: left,
                        }));
                    }
                    if matches!(exprs[left], Expression::Literal(Literal::Bool(false))) {
                        return Some(IntIdentity::ReplaceExpr(Expression::Unary {
                            op: naga::UnaryOperator::LogicalNot,
                            expr: right,
                        }));
                    }
                }
                if let Some(res) = simplify_select_const_eq(op, left, right, resolved, pure, exprs)
                    .or_else(|| simplify_select_const_eq(op, right, left, resolved, pure, exprs))
                {
                    return Some(res);
                }
            }
            BinaryOperator::NotEqual => {
                if left_is_bool && right_is_bool {
                    if matches!(exprs[right], Expression::Literal(Literal::Bool(false))) {
                        return Some(IntIdentity::Redirect(left));
                    }
                    if matches!(exprs[left], Expression::Literal(Literal::Bool(false))) {
                        return Some(IntIdentity::Redirect(right));
                    }
                    if matches!(exprs[right], Expression::Literal(Literal::Bool(true))) {
                        return Some(IntIdentity::ReplaceExpr(Expression::Unary {
                            op: naga::UnaryOperator::LogicalNot,
                            expr: left,
                        }));
                    }
                    if matches!(exprs[left], Expression::Literal(Literal::Bool(true))) {
                        return Some(IntIdentity::ReplaceExpr(Expression::Unary {
                            op: naga::UnaryOperator::LogicalNot,
                            expr: right,
                        }));
                    }
                }
                if let Some(res) = simplify_select_const_eq(op, left, right, resolved, pure, exprs)
                    .or_else(|| simplify_select_const_eq(op, right, left, resolved, pure, exprs))
                {
                    return Some(res);
                }
            }
            _ => {}
        }
        return None;
    }

    // Strictly integer (`u32`/`i32`) only — NEVER simplify floats (`NaN`, `-0.0`, etc.)!
    if !matches!(res_scalar, Scalar::U32 | Scalar::I32) {
        return None;
    }

    let left_matches_ty = resolved[left.index()].as_ref() == Some(res_ty);
    let right_matches_ty = resolved[right.index()].as_ref() == Some(res_ty);
    let is_scalar_int = matches!(*res_ty, TypeInner::Scalar(Scalar::U32 | Scalar::I32));

    match op {
        BinaryOperator::Add => {
            if is_int_zero(exprs, right) && left_matches_ty {
                return Some(IntIdentity::Redirect(left));
            }
            if is_int_zero(exprs, left) && right_matches_ty {
                return Some(IntIdentity::Redirect(right));
            }
            // Associative scalar wrapping integer constant merging:
            // `(x + c1) + c2 -> x + (c1 + c2)` and `(x - c1) + c2 -> x + (c2 - c1)`.
            if is_scalar_int {
                let (other, c2) = match (&exprs[left], &exprs[right]) {
                    (_, &Expression::Literal(c @ (Literal::U32(_) | Literal::I32(_)))) => {
                        (left, Some(c))
                    }
                    (&Expression::Literal(c @ (Literal::U32(_) | Literal::I32(_))), _) => {
                        (right, Some(c))
                    }
                    _ => (left, None),
                };
                if let Some(c2) = c2 {
                    if let Some((orig, c1)) = extract_scalar_int_bin_const(
                        exprs,
                        resolved,
                        other,
                        BinaryOperator::Add,
                        res_ty,
                        true,
                    ) {
                        let combined = match (c1, c2) {
                            (Literal::U32(a), Literal::U32(b)) => {
                                Some(Literal::U32(a.wrapping_add(b)))
                            }
                            (Literal::I32(a), Literal::I32(b)) => {
                                Some(Literal::I32(a.wrapping_add(b)))
                            }
                            _ => None,
                        };
                        if let Some(rhs) = combined {
                            return Some(IntIdentity::BinaryWithLiteral {
                                op: BinaryOperator::Add,
                                left: orig,
                                rhs,
                            });
                        }
                    }
                    if let Some((orig, c1)) = extract_scalar_int_bin_const(
                        exprs,
                        resolved,
                        other,
                        BinaryOperator::Subtract,
                        res_ty,
                        false,
                    ) {
                        let combined = match (c2, c1) {
                            (Literal::U32(b), Literal::U32(a)) => {
                                Some(Literal::U32(b.wrapping_sub(a)))
                            }
                            (Literal::I32(b), Literal::I32(a)) => {
                                Some(Literal::I32(b.wrapping_sub(a)))
                            }
                            _ => None,
                        };
                        if let Some(rhs) = combined {
                            return Some(IntIdentity::BinaryWithLiteral {
                                op: BinaryOperator::Add,
                                left: orig,
                                rhs,
                            });
                        }
                    }
                }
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
            // Associative scalar wrapping integer constant merging:
            // `(x - c1) - c2 -> x - (c1 + c2)` and `(x + c1) - c2 -> x + (c1 - c2)`.
            if is_scalar_int
                && let &Expression::Literal(c2 @ (Literal::U32(_) | Literal::I32(_))) =
                    &exprs[right]
            {
                if let Some((orig, c1)) = extract_scalar_int_bin_const(
                    exprs,
                    resolved,
                    left,
                    BinaryOperator::Subtract,
                    res_ty,
                    false,
                ) {
                    let combined = match (c1, c2) {
                        (Literal::U32(a), Literal::U32(b)) => {
                            Some(Literal::U32(a.wrapping_add(b)))
                        }
                        (Literal::I32(a), Literal::I32(b)) => {
                            Some(Literal::I32(a.wrapping_add(b)))
                        }
                        _ => None,
                    };
                    if let Some(rhs) = combined {
                        return Some(IntIdentity::BinaryWithLiteral {
                            op: BinaryOperator::Subtract,
                            left: orig,
                            rhs,
                        });
                    }
                }
                if let Some((orig, c1)) = extract_scalar_int_bin_const(
                    exprs,
                    resolved,
                    left,
                    BinaryOperator::Add,
                    res_ty,
                    true,
                ) {
                    let combined = match (c1, c2) {
                        (Literal::U32(a), Literal::U32(b)) => {
                            Some(Literal::U32(a.wrapping_sub(b)))
                        }
                        (Literal::I32(a), Literal::I32(b)) => {
                            Some(Literal::I32(a.wrapping_sub(b)))
                        }
                        _ => None,
                    };
                    if let Some(rhs) = combined {
                        return Some(IntIdentity::BinaryWithLiteral {
                            op: BinaryOperator::Add,
                            left: orig,
                            rhs,
                        });
                    }
                }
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
            // Associative bitwise-OR constant merging: `(x | c1) | c2 -> x | (c1 | c2)`.
            if is_scalar_int {
                let (other, c2) = match (&exprs[left], &exprs[right]) {
                    (_, &Expression::Literal(c @ (Literal::U32(_) | Literal::I32(_)))) => {
                        (left, Some(c))
                    }
                    (&Expression::Literal(c @ (Literal::U32(_) | Literal::I32(_))), _) => {
                        (right, Some(c))
                    }
                    _ => (left, None),
                };
                if let Some(c2) = c2
                    && let Some((orig, c1)) = extract_scalar_int_bin_const(
                        exprs,
                        resolved,
                        other,
                        BinaryOperator::InclusiveOr,
                        res_ty,
                        true,
                    )
                {
                    let combined = match (c1, c2) {
                        (Literal::U32(a), Literal::U32(b)) => Some(Literal::U32(a | b)),
                        (Literal::I32(a), Literal::I32(b)) => Some(Literal::I32(a | b)),
                        _ => None,
                    };
                    if let Some(rhs) = combined {
                        return Some(IntIdentity::BinaryWithLiteral {
                            op: BinaryOperator::InclusiveOr,
                            left: orig,
                            rhs,
                        });
                    }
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
            // Associative bitwise-XOR constant merging: `(x ^ c1) ^ c2 -> x ^ (c1 ^ c2)`.
            if is_scalar_int {
                let (other, c2) = match (&exprs[left], &exprs[right]) {
                    (_, &Expression::Literal(c @ (Literal::U32(_) | Literal::I32(_)))) => {
                        (left, Some(c))
                    }
                    (&Expression::Literal(c @ (Literal::U32(_) | Literal::I32(_))), _) => {
                        (right, Some(c))
                    }
                    _ => (left, None),
                };
                if let Some(c2) = c2
                    && let Some((orig, c1)) = extract_scalar_int_bin_const(
                        exprs,
                        resolved,
                        other,
                        BinaryOperator::ExclusiveOr,
                        res_ty,
                        true,
                    )
                {
                    let combined = match (c1, c2) {
                        (Literal::U32(a), Literal::U32(b)) => Some(Literal::U32(a ^ b)),
                        (Literal::I32(a), Literal::I32(b)) => Some(Literal::I32(a ^ b)),
                        _ => None,
                    };
                    if let Some(rhs) = combined {
                        return Some(IntIdentity::BinaryWithLiteral {
                            op: BinaryOperator::ExclusiveOr,
                            left: orig,
                            rhs,
                        });
                    }
                }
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
            // Redundant mask on `select(c0, c1, cond) & mask` (e.g. `select(0u, 1u, cond) & 1u`).
            if is_scalar_int {
                if left_matches_ty && select_const_and_is_noop(left, right, exprs) {
                    return Some(IntIdentity::Redirect(left));
                }
                if right_matches_ty && select_const_and_is_noop(right, left, exprs) {
                    return Some(IntIdentity::Redirect(right));
                }
                // Associative bitwise-AND constant merging: `(x & c1) & c2 -> x & (c1 & c2)`.
                let (other, c2) = match (&exprs[left], &exprs[right]) {
                    (_, &Expression::Literal(c @ (Literal::U32(_) | Literal::I32(_)))) => {
                        (left, Some(c))
                    }
                    (&Expression::Literal(c @ (Literal::U32(_) | Literal::I32(_))), _) => {
                        (right, Some(c))
                    }
                    _ => (left, None),
                };
                if let Some(c2) = c2
                    && let Some((orig, c1)) = extract_scalar_int_bin_const(
                        exprs,
                        resolved,
                        other,
                        BinaryOperator::And,
                        res_ty,
                        true,
                    )
                {
                    let combined = match (c1, c2) {
                        (Literal::U32(a), Literal::U32(b)) => Some(Literal::U32(a & b)),
                        (Literal::I32(a), Literal::I32(b)) => Some(Literal::I32(a & b)),
                        _ => None,
                    };
                    if let Some(rhs) = combined {
                        return Some(IntIdentity::BinaryWithLiteral {
                            op: BinaryOperator::And,
                            left: orig,
                            rhs,
                        });
                    }
                }
            }
        }
        BinaryOperator::ShiftLeft | BinaryOperator::ShiftRight => {
            if is_u32_zero(exprs, right) && left_matches_ty {
                return Some(IntIdentity::Redirect(left));
            }
            // Nested constant shift merging strictly on scalar `u32`/`i32` when `a < 32`, `b < 32`,
            // and `a + b < 32`: `(x << a) << b -> x << (a + b)`, `(x >> a) >> b -> x >> (a + b)`.
            if is_scalar_int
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
                return Some(IntIdentity::BinaryWithLiteral {
                    op,
                    left: orig,
                    rhs: Literal::U32(sum),
                });
            }
        }
        _ => {}
    }

    None
}
