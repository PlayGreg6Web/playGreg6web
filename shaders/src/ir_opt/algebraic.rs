//! Binary literal constant folding, safe integer/boolean algebraic identities, and unsigned
//! power-of-two strength reduction.

use naga::{
    Arena, BinaryOperator, Expression, Function, Handle, Literal, Scalar, ScalarKind, TypeInner,
    UnaryOperator, VectorSize,
};

use super::ModuleContext;
use super::simplify::{Rewrite, RewriteKind};
use super::type_infer::scalar_of_type_inner;

/// Extract a scalar `u32`/`i32`/`bool` literal from an `Expression::Literal` or scalar
/// `Expression::ZeroValue`.
pub(super) fn extract_scalar_literal(
    ctx: &ModuleContext<'_>,
    expr: &Expression,
) -> Option<Literal> {
    match *expr {
        Expression::Literal(lit) => Some(lit),
        Expression::ZeroValue(ty) => match ctx.types[ty].inner {
            TypeInner::Scalar(Scalar::U32) => Some(Literal::U32(0)),
            TypeInner::Scalar(Scalar::I32) => Some(Literal::I32(0)),
            TypeInner::Scalar(Scalar::BOOL) => Some(Literal::Bool(false)),
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn fold_literal_pair(
    op: BinaryOperator,
    left: Literal,
    right: Literal,
) -> Option<Literal> {
    match (left, right) {
        (Literal::U32(a), Literal::U32(b)) => match op {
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
        },
        (Literal::I32(a), Literal::I32(b)) => match op {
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
        },
        (Literal::I32(a), Literal::U32(b)) => match op {
            BinaryOperator::ShiftLeft => Some(Literal::I32(a.wrapping_shl(b & 31))),
            BinaryOperator::ShiftRight => Some(Literal::I32(a.wrapping_shr(b & 31))),
            _ => None,
        },
        (Literal::Bool(a), Literal::Bool(b)) => match op {
            BinaryOperator::LogicalAnd => Some(Literal::Bool(a && b)),
            BinaryOperator::LogicalOr => Some(Literal::Bool(a || b)),
            BinaryOperator::Equal => Some(Literal::Bool(a == b)),
            BinaryOperator::NotEqual => Some(Literal::Bool(a != b)),
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn fold_literal_binary(
    ctx: &ModuleContext<'_>,
    op: BinaryOperator,
    left: &Expression,
    right: &Expression,
) -> Option<Literal> {
    let l = extract_scalar_literal(ctx, left)?;
    let r = extract_scalar_literal(ctx, right)?;
    fold_literal_pair(op, l, r)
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

fn is_int_zero(ctx: &ModuleContext<'_>, exprs: &Arena<Expression>, h: Handle<Expression>) -> bool {
    match exprs[h] {
        Expression::Literal(Literal::U32(0) | Literal::I32(0)) => true,
        Expression::ZeroValue(ty) => {
            matches!(
                scalar_of_type_inner(&ctx.types[ty].inner),
                Some(Scalar::U32 | Scalar::I32)
            )
        }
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

fn is_u32_zero(ctx: &ModuleContext<'_>, exprs: &Arena<Expression>, h: Handle<Expression>) -> bool {
    match exprs[h] {
        Expression::Literal(Literal::U32(0)) => true,
        Expression::ZeroValue(ty) => {
            scalar_of_type_inner(&ctx.types[ty].inner) == Some(Scalar::U32)
        }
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
    is_const: &[bool],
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
                // Do not strength-reduce `const * 2^s` into `const << s`: `u32 * 2^s` wraps in
                // WGSL const-eval while `u32 << s` (`s > 0`) overflows when shifting out 1-bits.
                if is_const[left.index()] && shift > 0 {
                    return None;
                }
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
                if is_const[right.index()] && shift > 0 {
                    return None;
                }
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

#[inline]
fn flip_cmp_op(op: BinaryOperator) -> Option<BinaryOperator> {
    match op {
        BinaryOperator::Equal => Some(BinaryOperator::Equal),
        BinaryOperator::NotEqual => Some(BinaryOperator::NotEqual),
        BinaryOperator::Less => Some(BinaryOperator::Greater),
        BinaryOperator::LessEqual => Some(BinaryOperator::GreaterEqual),
        BinaryOperator::Greater => Some(BinaryOperator::Less),
        BinaryOperator::GreaterEqual => Some(BinaryOperator::LessEqual),
        _ => None,
    }
}

#[inline]
fn eval_scalar_int_cmp(op: BinaryOperator, a: Literal, b: Literal) -> Option<bool> {
    match (a, b) {
        (Literal::U32(x), Literal::U32(y)) => match op {
            BinaryOperator::Equal => Some(x == y),
            BinaryOperator::NotEqual => Some(x != y),
            BinaryOperator::Less => Some(x < y),
            BinaryOperator::LessEqual => Some(x <= y),
            BinaryOperator::Greater => Some(x > y),
            BinaryOperator::GreaterEqual => Some(x >= y),
            _ => None,
        },
        (Literal::I32(x), Literal::I32(y)) => match op {
            BinaryOperator::Equal => Some(x == y),
            BinaryOperator::NotEqual => Some(x != y),
            BinaryOperator::Less => Some(x < y),
            BinaryOperator::LessEqual => Some(x <= y),
            BinaryOperator::Greater => Some(x > y),
            BinaryOperator::GreaterEqual => Some(x >= y),
            _ => None,
        },
        _ => None,
    }
}

#[inline]
fn bool_outcome_to_identity(
    acc_res: bool,
    rej_res: bool,
    cond: Handle<Expression>,
    pure: &[bool],
) -> Option<IntIdentity> {
    match (acc_res, rej_res) {
        (true, true) if pure[cond.index()] => Some(IntIdentity::Literal(Literal::Bool(true))),
        (false, false) if pure[cond.index()] => Some(IntIdentity::Literal(Literal::Bool(false))),
        (true, false) => Some(IntIdentity::Redirect(cond)),
        (false, true) => Some(IntIdentity::ReplaceExpr(Expression::Unary {
            op: UnaryOperator::LogicalNot,
            expr: cond,
        })),
        _ => None,
    }
}

/// Simplify `select(reject_const, accept_const, cond) cmp k` (all 6 integer comparison ops)
/// for scalar `u32`/`i32` literals and scalar `bool` `cond` (collapses RDNA2 `exec_mask`/`vcc`/`scc`
/// chains such as `select(0u, 1u, c) != 0u`, `select(0u, 1u, c) > 0u`, `select(0u, 1u, c) < 1u`).
fn simplify_select_const_cmp(
    ctx: &ModuleContext<'_>,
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
    let a = extract_scalar_literal(ctx, &exprs[accept])?;
    let r = extract_scalar_literal(ctx, &exprs[reject])?;
    let k = extract_scalar_literal(ctx, &exprs[const_h])?;
    let acc_res = eval_scalar_int_cmp(op, a, k)?;
    let rej_res = eval_scalar_int_cmp(op, r, k)?;
    bool_outcome_to_identity(acc_res, rej_res, condition, pure)
}

/// Simplify `u32(bool_expr) cmp k` or `i32(bool_expr) cmp k` (all 6 comparison ops).
fn simplify_bool_cast_cmp(
    ctx: &ModuleContext<'_>,
    op: BinaryOperator,
    cast_h: Handle<Expression>,
    const_h: Handle<Expression>,
    resolved: &[Option<TypeInner>],
    pure: &[bool],
    exprs: &Arena<Expression>,
) -> Option<IntIdentity> {
    let Expression::As {
        expr: inner_bool,
        kind: kind @ (ScalarKind::Uint | ScalarKind::Sint),
        convert: Some(4),
    } = exprs[cast_h]
    else {
        return None;
    };
    if resolved[inner_bool.index()].as_ref() != Some(&TypeInner::Scalar(Scalar::BOOL)) {
        return None;
    }
    let k = extract_scalar_literal(ctx, &exprs[const_h])?;
    let (one, zero) = if kind == ScalarKind::Uint {
        (Literal::U32(1), Literal::U32(0))
    } else {
        (Literal::I32(1), Literal::I32(0))
    };
    let acc_res = eval_scalar_int_cmp(op, one, k)?;
    let rej_res = eval_scalar_int_cmp(op, zero, k)?;
    bool_outcome_to_identity(acc_res, rej_res, inner_bool, pure)
}

/// Simplify `bitcast<i32>(a_u32) ==/!= bitcast<i32>(b_u32)` -> `a_u32 ==/!= b_u32` (and vice versa),
/// or `bitcast<i32>(a_u32) ==/!= k_i32` -> `a_u32 ==/!= (k_i32 as u32)`.
/// Strictly `Scalar::U32 <-> Scalar::I32` ONLY — NEVER float (`-0.0 == +0.0`, `NaN != NaN`)!
fn simplify_bitcast_int_equality(
    ctx: &ModuleContext<'_>,
    op: BinaryOperator,
    left: Handle<Expression>,
    right: Handle<Expression>,
    resolved: &[Option<TypeInner>],
    exprs: &Arena<Expression>,
) -> Option<IntIdentity> {
    if !matches!(op, BinaryOperator::Equal | BinaryOperator::NotEqual) {
        return None;
    }
    let unwrap_int_bitcast = |h: Handle<Expression>| -> Option<(Handle<Expression>, Scalar)> {
        let Expression::As {
            expr: orig,
            kind: dst_kind @ (ScalarKind::Uint | ScalarKind::Sint),
            convert: None,
        } = exprs[h]
        else {
            return None;
        };
        let orig_ty = resolved[orig.index()].as_ref()?;
        match *orig_ty {
            TypeInner::Scalar(s @ (Scalar::U32 | Scalar::I32)) if s.kind != dst_kind => {
                Some((orig, s))
            }
            _ => None,
        }
    };

    if let (Some((la, ls)), Some((ra, rs))) =
        (unwrap_int_bitcast(left), unwrap_int_bitcast(right))
        && ls == rs
    {
        return Some(IntIdentity::ReplaceExpr(Expression::Binary {
            op,
            left: la,
            right: ra,
        }));
    }

    for (bc_h, lit_h) in [(left, right), (right, left)] {
        if let Some((orig, orig_s)) = unwrap_int_bitcast(bc_h)
            && !matches!(exprs[orig], Expression::Literal(_) | Expression::Constant(_))
            && let Some(lit) = extract_scalar_literal(ctx, &exprs[lit_h])
        {
            let converted = match (orig_s, lit) {
                (Scalar::U32, Literal::I32(k)) => Some(Literal::U32(k as u32)),
                (Scalar::I32, Literal::U32(k)) => Some(Literal::I32(k as i32)),
                _ => None,
            };
            if let Some(rhs) = converted {
                return Some(IntIdentity::BinaryWithLiteral {
                    op,
                    left: orig,
                    rhs,
                });
            }
        }
    }
    None
}

/// Simplify scalar wrapping integer equality/inequality with constant offsets or involutions:
/// `(x + c1) == c2 -> x == (c2 - c1)`, `(x - c1) == c2 -> x == (c2 + c1)`,
/// `(c1 - x) == c2 -> x == (c1 - c2)`, `(x ^ c1) == c2 -> x == (c1 ^ c2)`,
/// `(-x) == c2 -> x == -c2` (`i32`), `(~x) == c2 -> x == ~c2`.
fn simplify_int_eq_const_offset(
    ctx: &ModuleContext<'_>,
    op: BinaryOperator,
    other: Handle<Expression>,
    const_h: Handle<Expression>,
    resolved: &[Option<TypeInner>],
    exprs: &Arena<Expression>,
) -> Option<IntIdentity> {
    if !matches!(op, BinaryOperator::Equal | BinaryOperator::NotEqual) {
        return None;
    }
    let c2 = extract_scalar_literal(ctx, &exprs[const_h])?;
    let expected_ty = match c2 {
        Literal::U32(_) => TypeInner::Scalar(Scalar::U32),
        Literal::I32(_) => TypeInner::Scalar(Scalar::I32),
        _ => return None,
    };
    if resolved[other.index()].as_ref() != Some(&expected_ty) {
        return None;
    }
    let is_runtime_base = |h: Handle<Expression>| {
        resolved[h.index()].as_ref() == Some(&expected_ty)
            && !matches!(
                exprs[h],
                Expression::Literal(_) | Expression::Constant(_) | Expression::ZeroValue(_)
            )
    };

    match exprs[other] {
        Expression::Unary {
            op: UnaryOperator::BitwiseNot,
            expr: x,
        } if is_runtime_base(x) => {
            let rhs = match c2 {
                Literal::U32(v) => Literal::U32(!v),
                Literal::I32(v) => Literal::I32(!v),
                _ => return None,
            };
            Some(IntIdentity::BinaryWithLiteral { op, left: x, rhs })
        }
        Expression::Unary {
            op: UnaryOperator::Negate,
            expr: x,
        } if is_runtime_base(x) => {
            let Literal::I32(v) = c2 else {
                return None;
            };
            Some(IntIdentity::BinaryWithLiteral {
                op,
                left: x,
                rhs: Literal::I32(v.wrapping_neg()),
            })
        }
        Expression::Binary {
            op: inner_op,
            left: il,
            right: ir,
        } => match inner_op {
            BinaryOperator::Add => {
                let (x, c1) = if let Some(c1) = extract_scalar_literal(ctx, &exprs[ir])
                    && is_runtime_base(il)
                {
                    (il, c1)
                } else if let Some(c1) = extract_scalar_literal(ctx, &exprs[il])
                    && is_runtime_base(ir)
                {
                    (ir, c1)
                } else {
                    return None;
                };
                let rhs = match (c2, c1) {
                    (Literal::U32(b), Literal::U32(a)) => Literal::U32(b.wrapping_sub(a)),
                    (Literal::I32(b), Literal::I32(a)) => Literal::I32(b.wrapping_sub(a)),
                    _ => return None,
                };
                Some(IntIdentity::BinaryWithLiteral { op, left: x, rhs })
            }
            BinaryOperator::Subtract => {
                if let Some(c1) = extract_scalar_literal(ctx, &exprs[ir])
                    && is_runtime_base(il)
                {
                    let rhs = match (c2, c1) {
                        (Literal::U32(b), Literal::U32(a)) => Literal::U32(b.wrapping_add(a)),
                        (Literal::I32(b), Literal::I32(a)) => Literal::I32(b.wrapping_add(a)),
                        _ => return None,
                    };
                    return Some(IntIdentity::BinaryWithLiteral { op, left: il, rhs });
                }
                if let Some(c1) = extract_scalar_literal(ctx, &exprs[il])
                    && is_runtime_base(ir)
                {
                    let rhs = match (c1, c2) {
                        (Literal::U32(a), Literal::U32(b)) => Literal::U32(a.wrapping_sub(b)),
                        (Literal::I32(a), Literal::I32(b)) => Literal::I32(a.wrapping_sub(b)),
                        _ => return None,
                    };
                    return Some(IntIdentity::BinaryWithLiteral { op, left: ir, rhs });
                }
                None
            }
            BinaryOperator::ExclusiveOr => {
                let (x, c1) = if let Some(c1) = extract_scalar_literal(ctx, &exprs[ir])
                    && is_runtime_base(il)
                    && !matches!(exprs[il], Expression::Select { .. })
                {
                    (il, c1)
                } else if let Some(c1) = extract_scalar_literal(ctx, &exprs[il])
                    && is_runtime_base(ir)
                    && !matches!(exprs[ir], Expression::Select { .. })
                {
                    (ir, c1)
                } else {
                    return None;
                };
                let rhs = match (c1, c2) {
                    (Literal::U32(a), Literal::U32(b)) => Literal::U32(a ^ b),
                    (Literal::I32(a), Literal::I32(b)) => Literal::I32(a ^ b),
                    _ => return None,
                };
                Some(IntIdentity::BinaryWithLiteral { op, left: x, rhs })
            }
            _ => None,
        },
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

/// Check whether `cast_h` is `u32(bool_expr)` or `i32(bool_expr)` whose value is guaranteed `0` or `1`.
fn is_bool_to_int_cast(
    exprs: &Arena<Expression>,
    resolved: &[Option<TypeInner>],
    h: Handle<Expression>,
    expected_kind: ScalarKind,
) -> bool {
    matches!(
        exprs[h],
        Expression::As {
            expr,
            kind,
            convert: Some(4),
        } if kind == expected_kind
            && resolved[expr.index()].as_ref() == Some(&TypeInner::Scalar(Scalar::BOOL))
    )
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
    known_zero: &[u32],
    used_as_divisor: bool,
    func: &Function,
) -> Option<IntIdentity> {
    let res_ty = result_ty?;
    let res_scalar = scalar_of_type_inner(res_ty)?;
    let exprs = &func.expressions;
    let kz = |h: Handle<Expression>| known_zero.get(h.index()).copied().unwrap_or(0);

    // Scalar `bool` algebraic & comparison identities (NEVER touches float comparisons!).
    if *res_ty == TypeInner::Scalar(Scalar::BOOL) {
        let left_ty = resolved[left.index()].as_ref();
        let right_ty = resolved[right.index()].as_ref();
        let left_is_bool = left_ty == Some(res_ty);
        let right_is_bool = right_ty == Some(res_ty);
        let is_logical_not_of = |a: Handle<Expression>, b: Handle<Expression>| {
            matches!(
                exprs[a],
                Expression::Unary {
                    op: UnaryOperator::LogicalNot,
                    expr,
                } if expr == b
            )
        };

        match op {
            BinaryOperator::LogicalAnd if left_is_bool && right_is_bool => {
                if matches!(exprs[right], Expression::Literal(Literal::Bool(true))) {
                    return Some(IntIdentity::Redirect(left));
                }
                if matches!(exprs[left], Expression::Literal(Literal::Bool(true))) {
                    return Some(IntIdentity::Redirect(right));
                }
                if (matches!(
                    extract_scalar_literal(ctx, &exprs[right]),
                    Some(Literal::Bool(false))
                ) && pure[left.index()])
                    || (matches!(
                        extract_scalar_literal(ctx, &exprs[left]),
                        Some(Literal::Bool(false))
                    ) && pure[right.index()])
                {
                    return Some(IntIdentity::Literal(Literal::Bool(false)));
                }
                if left == right && pure[left.index()] {
                    return Some(IntIdentity::Redirect(left));
                }
                if (is_logical_not_of(left, right) && pure[right.index()])
                    || (is_logical_not_of(right, left) && pure[left.index()])
                {
                    return Some(IntIdentity::Literal(Literal::Bool(false)));
                }
            }
            BinaryOperator::LogicalOr if left_is_bool && right_is_bool => {
                if matches!(
                    extract_scalar_literal(ctx, &exprs[right]),
                    Some(Literal::Bool(false))
                ) {
                    return Some(IntIdentity::Redirect(left));
                }
                if matches!(
                    extract_scalar_literal(ctx, &exprs[left]),
                    Some(Literal::Bool(false))
                ) {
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
                if (is_logical_not_of(left, right) && pure[right.index()])
                    || (is_logical_not_of(right, left) && pure[left.index()])
                {
                    return Some(IntIdentity::Literal(Literal::Bool(true)));
                }
            }
            BinaryOperator::Equal
            | BinaryOperator::NotEqual
            | BinaryOperator::Less
            | BinaryOperator::LessEqual
            | BinaryOperator::Greater
            | BinaryOperator::GreaterEqual => {
                // Boolean equality/inequality with bool literals.
                if left_is_bool && right_is_bool {
                    if op == BinaryOperator::Equal {
                        if matches!(exprs[right], Expression::Literal(Literal::Bool(true))) {
                            return Some(IntIdentity::Redirect(left));
                        }
                        if matches!(exprs[left], Expression::Literal(Literal::Bool(true))) {
                            return Some(IntIdentity::Redirect(right));
                        }
                        if matches!(
                            extract_scalar_literal(ctx, &exprs[right]),
                            Some(Literal::Bool(false))
                        ) {
                            return Some(IntIdentity::ReplaceExpr(Expression::Unary {
                                op: UnaryOperator::LogicalNot,
                                expr: left,
                            }));
                        }
                        if matches!(
                            extract_scalar_literal(ctx, &exprs[left]),
                            Some(Literal::Bool(false))
                        ) {
                            return Some(IntIdentity::ReplaceExpr(Expression::Unary {
                                op: UnaryOperator::LogicalNot,
                                expr: right,
                            }));
                        }
                    } else if op == BinaryOperator::NotEqual {
                        if matches!(
                            extract_scalar_literal(ctx, &exprs[right]),
                            Some(Literal::Bool(false))
                        ) {
                            return Some(IntIdentity::Redirect(left));
                        }
                        if matches!(
                            extract_scalar_literal(ctx, &exprs[left]),
                            Some(Literal::Bool(false))
                        ) {
                            return Some(IntIdentity::Redirect(right));
                        }
                        if matches!(exprs[right], Expression::Literal(Literal::Bool(true))) {
                            return Some(IntIdentity::ReplaceExpr(Expression::Unary {
                                op: UnaryOperator::LogicalNot,
                                expr: left,
                            }));
                        }
                        if matches!(exprs[left], Expression::Literal(Literal::Bool(true))) {
                            return Some(IntIdentity::ReplaceExpr(Expression::Unary {
                                op: UnaryOperator::LogicalNot,
                                expr: right,
                            }));
                        }
                    }
                }

                // Self-comparison strictly on scalar `u32`/`i32`/`bool` (NEVER float: `NaN != NaN`!).
                let cmp_scalar = match (left_ty, right_ty) {
                    (
                        Some(TypeInner::Scalar(ls @ (Scalar::U32 | Scalar::I32 | Scalar::BOOL))),
                        Some(TypeInner::Scalar(rs)),
                    ) if ls == rs => Some(*ls),
                    _ => None,
                };
                if let Some(s) = cmp_scalar {
                    if left == right && pure[left.index()] {
                        let out = match op {
                            BinaryOperator::Equal => Some(true),
                            BinaryOperator::NotEqual => Some(false),
                            BinaryOperator::Less | BinaryOperator::Greater
                                if s != Scalar::BOOL =>
                            {
                                Some(false)
                            }
                            BinaryOperator::LessEqual | BinaryOperator::GreaterEqual
                                if s != Scalar::BOOL =>
                            {
                                Some(true)
                            }
                            _ => None,
                        };
                        if let Some(b) = out {
                            return Some(IntIdentity::Literal(Literal::Bool(b)));
                        }
                    }

                    // Unsigned `u32` and signed `i32` boundary comparisons.
                    let l_lit = extract_scalar_literal(ctx, &exprs[left]);
                    let r_lit = extract_scalar_literal(ctx, &exprs[right]);
                    // Known-zero-bits impossible equality: if constant `k` has a 1-bit where
                    // `x` is provably 0, `x == k` is `false` and `x != k` is `true`!
                    if s == Scalar::U32 && matches!(op, BinaryOperator::Equal | BinaryOperator::NotEqual) {
                        let impossible = match (l_lit, r_lit) {
                            (None, Some(Literal::U32(k))) if pure[left.index()] => {
                                (k & kz(left)) != 0
                            }
                            (Some(Literal::U32(k)), None) if pure[right.index()] => {
                                (k & kz(right)) != 0
                            }
                            _ => false,
                        };
                        if impossible {
                            return Some(IntIdentity::Literal(Literal::Bool(
                                op == BinaryOperator::NotEqual,
                            )));
                        }
                    }
                    match (s, op, l_lit, r_lit) {
                        // `x < 0u -> false`, `0u > x -> false`
                        (Scalar::U32, BinaryOperator::Less, None, Some(Literal::U32(0)))
                            if pure[left.index()] =>
                        {
                            return Some(IntIdentity::Literal(Literal::Bool(false)));
                        }
                        (Scalar::U32, BinaryOperator::Greater, Some(Literal::U32(0)), None)
                            if pure[right.index()] =>
                        {
                            return Some(IntIdentity::Literal(Literal::Bool(false)));
                        }
                        // `x >= 0u -> true`, `0u <= x -> true`
                        (Scalar::U32, BinaryOperator::GreaterEqual, None, Some(Literal::U32(0)))
                            if pure[left.index()] =>
                        {
                            return Some(IntIdentity::Literal(Literal::Bool(true)));
                        }
                        (Scalar::U32, BinaryOperator::LessEqual, Some(Literal::U32(0)), None)
                            if pure[right.index()] =>
                        {
                            return Some(IntIdentity::Literal(Literal::Bool(true)));
                        }
                        // `x > u32::MAX -> false`, `u32::MAX < x -> false`
                        (Scalar::U32, BinaryOperator::Greater, None, Some(Literal::U32(u32::MAX)))
                            if pure[left.index()] =>
                        {
                            return Some(IntIdentity::Literal(Literal::Bool(false)));
                        }
                        (Scalar::U32, BinaryOperator::Less, Some(Literal::U32(u32::MAX)), None)
                            if pure[right.index()] =>
                        {
                            return Some(IntIdentity::Literal(Literal::Bool(false)));
                        }
                        // `x <= u32::MAX -> true`, `u32::MAX >= x -> true`
                        (
                            Scalar::U32,
                            BinaryOperator::LessEqual,
                            None,
                            Some(Literal::U32(u32::MAX)),
                        ) if pure[left.index()] => {
                            return Some(IntIdentity::Literal(Literal::Bool(true)));
                        }
                        (
                            Scalar::U32,
                            BinaryOperator::GreaterEqual,
                            Some(Literal::U32(u32::MAX)),
                            None,
                        ) if pure[right.index()] => {
                            return Some(IntIdentity::Literal(Literal::Bool(true)));
                        }
                        // Canonicalize `x <= 0u -> x == 0u`, `x > 0u -> x != 0u` (and commuted).
                        (Scalar::U32, BinaryOperator::LessEqual, None, Some(Literal::U32(0))) => {
                            return Some(IntIdentity::ReplaceExpr(Expression::Binary {
                                op: BinaryOperator::Equal,
                                left,
                                right,
                            }));
                        }
                        (Scalar::U32, BinaryOperator::GreaterEqual, Some(Literal::U32(0)), None) => {
                            return Some(IntIdentity::ReplaceExpr(Expression::Binary {
                                op: BinaryOperator::Equal,
                                left: right,
                                right: left,
                            }));
                        }
                        (Scalar::U32, BinaryOperator::Greater, None, Some(Literal::U32(0))) => {
                            return Some(IntIdentity::ReplaceExpr(Expression::Binary {
                                op: BinaryOperator::NotEqual,
                                left,
                                right,
                            }));
                        }
                        (Scalar::U32, BinaryOperator::Less, Some(Literal::U32(0)), None) => {
                            return Some(IntIdentity::ReplaceExpr(Expression::Binary {
                                op: BinaryOperator::NotEqual,
                                left: right,
                                right: left,
                            }));
                        }
                        // Signed `i32` min/max tautologies & contradictions.
                        (Scalar::I32, BinaryOperator::Less, None, Some(Literal::I32(i32::MIN)))
                            if pure[left.index()] =>
                        {
                            return Some(IntIdentity::Literal(Literal::Bool(false)));
                        }
                        (Scalar::I32, BinaryOperator::Greater, Some(Literal::I32(i32::MIN)), None)
                            if pure[right.index()] =>
                        {
                            return Some(IntIdentity::Literal(Literal::Bool(false)));
                        }
                        (
                            Scalar::I32,
                            BinaryOperator::GreaterEqual,
                            None,
                            Some(Literal::I32(i32::MIN)),
                        ) if pure[left.index()] => {
                            return Some(IntIdentity::Literal(Literal::Bool(true)));
                        }
                        (
                            Scalar::I32,
                            BinaryOperator::LessEqual,
                            Some(Literal::I32(i32::MIN)),
                            None,
                        ) if pure[right.index()] => {
                            return Some(IntIdentity::Literal(Literal::Bool(true)));
                        }
                        (Scalar::I32, BinaryOperator::Greater, None, Some(Literal::I32(i32::MAX)))
                            if pure[left.index()] =>
                        {
                            return Some(IntIdentity::Literal(Literal::Bool(false)));
                        }
                        (Scalar::I32, BinaryOperator::Less, Some(Literal::I32(i32::MAX)), None)
                            if pure[right.index()] =>
                        {
                            return Some(IntIdentity::Literal(Literal::Bool(false)));
                        }
                        (
                            Scalar::I32,
                            BinaryOperator::LessEqual,
                            None,
                            Some(Literal::I32(i32::MAX)),
                        ) if pure[left.index()] => {
                            return Some(IntIdentity::Literal(Literal::Bool(true)));
                        }
                        (
                            Scalar::I32,
                            BinaryOperator::GreaterEqual,
                            Some(Literal::I32(i32::MAX)),
                            None,
                        ) if pure[right.index()] => {
                            return Some(IntIdentity::Literal(Literal::Bool(true)));
                        }
                        _ => {}
                    }
                }

                // `select(r_const, a_const, c) cmp k` and `u32(b)/i32(b) cmp k` (all 6 ops).
                let flipped = flip_cmp_op(op).unwrap_or(op);
                if let Some(res) =
                    simplify_select_const_cmp(ctx, op, left, right, resolved, pure, exprs)
                        .or_else(|| {
                            simplify_select_const_cmp(
                                ctx, flipped, right, left, resolved, pure, exprs,
                            )
                        })
                        .or_else(|| {
                            simplify_bool_cast_cmp(ctx, op, left, right, resolved, pure, exprs)
                        })
                        .or_else(|| {
                            simplify_bool_cast_cmp(ctx, flipped, right, left, resolved, pure, exprs)
                        })
                {
                    return Some(res);
                }

                // `bitcast<i32>(a) ==/!= bitcast<i32>(b)` and `bitcast<i32>(a) ==/!= k_i32`.
                if let Some(res) =
                    simplify_bitcast_int_equality(ctx, op, left, right, resolved, exprs)
                {
                    return Some(res);
                }

                // `(x + c1) == c2`, `(x - c1) == c2`, `(x ^ c1) == c2`, `(~x) == c2`, `(-x) == c2`.
                if let Some(res) =
                    simplify_int_eq_const_offset(ctx, op, left, right, resolved, exprs).or_else(
                        || simplify_int_eq_const_offset(ctx, op, right, left, resolved, exprs),
                    )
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
    let is_bitwise_not_of = |a: Handle<Expression>, b: Handle<Expression>| {
        matches!(
            exprs[a],
            Expression::Unary {
                op: UnaryOperator::BitwiseNot,
                expr,
            } if expr == b
        )
    };

    match op {
        BinaryOperator::Add => {
            if is_int_zero(ctx, exprs, right) && left_matches_ty {
                return Some(IntIdentity::Redirect(left));
            }
            if is_int_zero(ctx, exprs, left) && right_matches_ty {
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
            if is_int_zero(ctx, exprs, right) && left_matches_ty {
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
            if (is_int_zero(ctx, exprs, right) && pure[left.index()])
                || (is_int_zero(ctx, exprs, left) && pure[right.index()])
            {
                return make_int_zero_identity(ctx, res_ty, used_as_divisor);
            }
            // Associative wrapping integer multiply constant merging:
            // `(x * c1) * c2 -> x * (c1 * c2)`, plus `(x << k) * c -> x * (c << k)` (u32).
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
                        BinaryOperator::Multiply,
                        res_ty,
                        true,
                    ) {
                        let combined = match (c1, c2) {
                            (Literal::U32(a), Literal::U32(b)) => {
                                Some(Literal::U32(a.wrapping_mul(b)))
                            }
                            (Literal::I32(a), Literal::I32(b)) => {
                                Some(Literal::I32(a.wrapping_mul(b)))
                            }
                            _ => None,
                        };
                        if let Some(rhs) = combined {
                            return Some(IntIdentity::BinaryWithLiteral {
                                op: BinaryOperator::Multiply,
                                left: orig,
                                rhs,
                            });
                        }
                    }
                    if let Literal::U32(c) = c2
                        && *res_ty == TypeInner::Scalar(Scalar::U32)
                        && let Expression::Binary {
                            op: BinaryOperator::ShiftLeft,
                            left: orig,
                            right: sh_h,
                        } = exprs[other]
                        && let Expression::Literal(Literal::U32(k)) = exprs[sh_h]
                        && k > 0
                        && k < 32
                        && resolved[orig.index()].as_ref() == Some(res_ty)
                        && !matches!(exprs[orig], Expression::Literal(_) | Expression::Constant(_))
                    {
                        if c.is_power_of_two()
                            && let Some(sum) = k.checked_add(c.trailing_zeros())
                            && sum < 32
                        {
                            return Some(IntIdentity::BinaryWithLiteral {
                                op: BinaryOperator::ShiftLeft,
                                left: orig,
                                rhs: Literal::U32(sum),
                            });
                        }
                        let shifted_c = c.wrapping_shl(k);
                        if shifted_c == 0 && pure[orig.index()] {
                            return make_int_zero_identity(ctx, res_ty, used_as_divisor);
                        }
                        return Some(IntIdentity::BinaryWithLiteral {
                            op: BinaryOperator::Multiply,
                            left: orig,
                            rhs: Literal::U32(shifted_c),
                        });
                    }
                }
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
            if is_int_zero(ctx, exprs, right) && left_matches_ty {
                return Some(IntIdentity::Redirect(left));
            }
            if is_int_zero(ctx, exprs, left) && right_matches_ty {
                return Some(IntIdentity::Redirect(right));
            }
            if left == right && left_matches_ty {
                return Some(IntIdentity::Redirect(left));
            }
            // Complementary bitwise-OR `x | ~x -> ~0` (pure scalar `u32`/`i32`).
            if is_scalar_int
                && ((is_bitwise_not_of(right, left) && pure[left.index()])
                    || (is_bitwise_not_of(left, right) && pure[right.index()]))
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
            // Associative bitwise-OR constant merging & `(x & c1) | c2` absorption.
            if is_scalar_int {
                // `x | select(0u, ~0u, c) -> select(x, ~0u, c)` and commuted (`u32`).
                if *res_ty == TypeInner::Scalar(Scalar::U32) {
                    for (other, sel_h) in [(left, right), (right, left)] {
                        if resolved[other.index()].as_ref() == Some(res_ty)
                            && let Expression::Select {
                                condition,
                                accept,
                                reject,
                            } = exprs[sel_h]
                            && resolved[condition.index()].as_ref()
                                == Some(&TypeInner::Scalar(Scalar::BOOL))
                        {
                            match (&exprs[accept], &exprs[reject]) {
                                (
                                    Expression::Literal(Literal::U32(u32::MAX)),
                                    Expression::Literal(Literal::U32(0)),
                                ) => {
                                    return Some(IntIdentity::ReplaceExpr(Expression::Select {
                                        condition,
                                        accept,
                                        reject: other,
                                    }));
                                }
                                (
                                    Expression::Literal(Literal::U32(0)),
                                    Expression::Literal(Literal::U32(u32::MAX)),
                                ) => {
                                    return Some(IntIdentity::ReplaceExpr(Expression::Select {
                                        condition,
                                        accept: other,
                                        reject,
                                    }));
                                }
                                _ => {}
                            }
                        }
                    }
                }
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
                        BinaryOperator::InclusiveOr,
                        res_ty,
                        true,
                    ) {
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
                    if let Some((orig, c1)) = extract_scalar_int_bin_const(
                        exprs,
                        resolved,
                        other,
                        BinaryOperator::And,
                        res_ty,
                        true,
                    ) {
                        match (c1, c2) {
                            (Literal::U32(a), Literal::U32(b)) => {
                                if (a & !b) == 0 && pure[orig.index()] {
                                    return Some(IntIdentity::Literal(Literal::U32(b)));
                                }
                                if (a | b) == u32::MAX {
                                    return Some(IntIdentity::BinaryWithLiteral {
                                        op: BinaryOperator::InclusiveOr,
                                        left: orig,
                                        rhs: Literal::U32(b),
                                    });
                                }
                            }
                            (Literal::I32(a), Literal::I32(b)) => {
                                if (a & !b) == 0 && pure[orig.index()] {
                                    return Some(IntIdentity::Literal(Literal::I32(b)));
                                }
                                if (a | b) == -1 {
                                    return Some(IntIdentity::BinaryWithLiteral {
                                        op: BinaryOperator::InclusiveOr,
                                        left: orig,
                                        rhs: Literal::I32(b),
                                    });
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        BinaryOperator::ExclusiveOr => {
            if is_int_zero(ctx, exprs, right) && left_matches_ty {
                return Some(IntIdentity::Redirect(left));
            }
            if is_int_zero(ctx, exprs, left) && right_matches_ty {
                return Some(IntIdentity::Redirect(right));
            }
            if left == right && left_matches_ty && pure[left.index()] {
                return make_int_zero_identity(ctx, res_ty, used_as_divisor);
            }
            // `~x ^ ~0 -> x` and `~0 ^ ~x -> x` (cancels both bitwise-not and all-ones XOR).
            if is_int_all_ones(exprs, right)
                && let Expression::Unary {
                    op: UnaryOperator::BitwiseNot,
                    expr: orig,
                } = exprs[left]
                && resolved[orig.index()].as_ref() == Some(res_ty)
            {
                return Some(IntIdentity::Redirect(orig));
            }
            if is_int_all_ones(exprs, left)
                && let Expression::Unary {
                    op: UnaryOperator::BitwiseNot,
                    expr: orig,
                } = exprs[right]
                && resolved[orig.index()].as_ref() == Some(res_ty)
            {
                return Some(IntIdentity::Redirect(orig));
            }
            // Complementary `x ^ ~x -> ~0` (pure scalar `u32`/`i32`).
            if is_scalar_int
                && ((is_bitwise_not_of(right, left) && pure[left.index()])
                    || (is_bitwise_not_of(left, right) && pure[right.index()]))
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
            if (is_int_zero(ctx, exprs, right) && pure[left.index()])
                || (is_int_zero(ctx, exprs, left) && pure[right.index()])
            {
                return make_int_zero_identity(ctx, res_ty, used_as_divisor);
            }
            // Complementary bitwise-AND `x & ~x -> 0` (pure operand).
            if (is_bitwise_not_of(right, left) && pure[left.index()])
                || (is_bitwise_not_of(left, right) && pure[right.index()])
            {
                return make_int_zero_identity(ctx, res_ty, used_as_divisor);
            }
            if is_scalar_int {
                // Known-zero-bits bitwise-AND simplifications (strictly `u32`!).
                if *res_ty == TypeInner::Scalar(Scalar::U32) {
                    let l_kz = kz(left);
                    let r_kz = kz(right);
                    // Disjoint possible 1-bits: `x & y -> 0u` (pure `x, y`).
                    if (!l_kz & !r_kz) == 0 && pure[left.index()] && pure[right.index()] {
                        return make_int_zero_identity(ctx, res_ty, used_as_divisor);
                    }
                    // Redundant constant mask: `x & m -> x` when every bit cleared by `m` is already 0 in `x`.
                    if let Expression::Literal(Literal::U32(m)) = exprs[right]
                        && (!m & !l_kz) == 0
                        && left_matches_ty
                    {
                        return Some(IntIdentity::Redirect(left));
                    }
                    if let Expression::Literal(Literal::U32(m)) = exprs[left]
                        && (!m & !r_kz) == 0
                        && right_matches_ty
                    {
                        return Some(IntIdentity::Redirect(right));
                    }
                    // Redundant inner mask: `(x & m) & y -> x & y` when `y` already guarantees 0 on `!m`
                    // (e.g. `((x & 1u) & exec_mask) -> (x & exec_mask)`!).
                    if let Some((orig, Literal::U32(m))) = extract_scalar_int_bin_const(
                        exprs,
                        resolved,
                        left,
                        BinaryOperator::And,
                        res_ty,
                        true,
                    ) && (!m & !r_kz) == 0
                        && right_matches_ty
                    {
                        return Some(IntIdentity::ReplaceExpr(Expression::Binary {
                            op: BinaryOperator::And,
                            left: orig,
                            right,
                        }));
                    }
                    if let Some((orig, Literal::U32(m))) = extract_scalar_int_bin_const(
                        exprs,
                        resolved,
                        right,
                        BinaryOperator::And,
                        res_ty,
                        true,
                    ) && (!m & !l_kz) == 0
                        && left_matches_ty
                    {
                        return Some(IntIdentity::ReplaceExpr(Expression::Binary {
                            op: BinaryOperator::And,
                            left,
                            right: orig,
                        }));
                    }
                    // `x & select(0u, 1u, c) -> select(0u, x, c)` when `x` is 0/1 (`exec_mask`),
                    // and `x & select(0u, ~0u, c) -> select(0u, x, c)` for any `u32` `x`!
                    for (other, sel_h) in [(left, right), (right, left)] {
                        if resolved[other.index()].as_ref() == Some(res_ty)
                            && let Expression::Select {
                                condition,
                                accept,
                                reject,
                            } = exprs[sel_h]
                            && resolved[condition.index()].as_ref()
                                == Some(&TypeInner::Scalar(Scalar::BOOL))
                        {
                            let is_bool_u32 = (!kz(other) & !1u32) == 0;
                            match (&exprs[accept], &exprs[reject]) {
                                (
                                    Expression::Literal(Literal::U32(1)),
                                    Expression::Literal(Literal::U32(0)),
                                ) if is_bool_u32 => {
                                    return Some(IntIdentity::ReplaceExpr(Expression::Select {
                                        condition,
                                        accept: other,
                                        reject,
                                    }));
                                }
                                (
                                    Expression::Literal(Literal::U32(0)),
                                    Expression::Literal(Literal::U32(1)),
                                ) if is_bool_u32 => {
                                    return Some(IntIdentity::ReplaceExpr(Expression::Select {
                                        condition,
                                        accept,
                                        reject: other,
                                    }));
                                }
                                (
                                    Expression::Literal(Literal::U32(u32::MAX)),
                                    Expression::Literal(Literal::U32(0)),
                                ) => {
                                    return Some(IntIdentity::ReplaceExpr(Expression::Select {
                                        condition,
                                        accept: other,
                                        reject,
                                    }));
                                }
                                (
                                    Expression::Literal(Literal::U32(0)),
                                    Expression::Literal(Literal::U32(u32::MAX)),
                                ) => {
                                    return Some(IntIdentity::ReplaceExpr(Expression::Select {
                                        condition,
                                        accept,
                                        reject: other,
                                    }));
                                }
                                _ => {}
                            }
                        }
                        // Bit-exact `andn2` with `select` mask:
                        // `x & ~(select(0u, x, c)) -> select(x, 0u, c)`
                        // `x & ~(select(x, 0u, c)) -> select(0u, x, c)`
                        // and for 0/1 `x` (`exec_mask`): `x & ~(select(0u, 1u, c)) -> select(x, 0u, c)`!
                        if resolved[other.index()].as_ref() == Some(res_ty)
                            && let Expression::Unary {
                                op: UnaryOperator::BitwiseNot,
                                expr: not_inner,
                            } = exprs[sel_h]
                            && let Expression::Select {
                                condition,
                                accept,
                                reject,
                            } = exprs[not_inner]
                            && resolved[condition.index()].as_ref()
                                == Some(&TypeInner::Scalar(Scalar::BOOL))
                        {
                            let is_bool_u32 = (!kz(other) & !1u32) == 0;
                            let cancels_other = |arm: Handle<Expression>| {
                                arm == other
                                    || matches!(exprs[arm], Expression::Literal(Literal::U32(u32::MAX)))
                                    || (is_bool_u32
                                        && matches!(exprs[arm], Expression::Literal(Literal::U32(1))))
                            };
                            if matches!(exprs[reject], Expression::Literal(Literal::U32(0)))
                                && cancels_other(accept)
                            {
                                return Some(IntIdentity::ReplaceExpr(Expression::Select {
                                    condition,
                                    accept: reject,
                                    reject: other,
                                }));
                            }
                            if matches!(exprs[accept], Expression::Literal(Literal::U32(0)))
                                && cancels_other(reject)
                            {
                                return Some(IntIdentity::ReplaceExpr(Expression::Select {
                                    condition,
                                    accept: other,
                                    reject: accept,
                                }));
                            }
                        }
                    }
                }

                // Redundant mask on `select(c0, c1, cond) & mask` (e.g. `select(0u, 1u, cond) & 1u`).
                if left_matches_ty && select_const_and_is_noop(left, right, exprs) {
                    return Some(IntIdentity::Redirect(left));
                }
                if right_matches_ty && select_const_and_is_noop(right, left, exprs) {
                    return Some(IntIdentity::Redirect(right));
                }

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
                    let mask_bits = match c2 {
                        Literal::U32(m) => m,
                        Literal::I32(m) => m as u32,
                        _ => unreachable!(),
                    };

                    // `u32(bool) & mask` / `i32(bool) & mask`: low bit decides everything!
                    if is_bool_to_int_cast(exprs, resolved, other, res_scalar.kind) {
                        if (mask_bits & 1) == 1 && resolved[other.index()].as_ref() == Some(res_ty)
                        {
                            return Some(IntIdentity::Redirect(other));
                        }
                        if (mask_bits & 1) == 0 && pure[other.index()] {
                            return make_int_zero_identity(ctx, res_ty, used_as_divisor);
                        }
                    }

                    // Redundant or zeroing mask on shifted values:
                    // `(x >> k) & mask` (strictly `u32` logical shift!) and `(x << k) & mask` (`u32`/`i32`).
                    if let Expression::Binary {
                        op: sh_op @ (BinaryOperator::ShiftRight | BinaryOperator::ShiftLeft),
                        left: sh_base,
                        right: sh_amt,
                    } = exprs[other]
                        && let Expression::Literal(Literal::U32(k)) = exprs[sh_amt]
                        && k > 0
                        && k < 32
                        && resolved[other.index()].as_ref() == Some(res_ty)
                    {
                        if sh_op == BinaryOperator::ShiftRight
                            && *res_ty == TypeInner::Scalar(Scalar::U32)
                        {
                            let valid = u32::MAX >> k;
                            if (mask_bits & valid) == valid {
                                return Some(IntIdentity::Redirect(other));
                            }
                            if (mask_bits & valid) == 0 && pure[sh_base.index()] {
                                return make_int_zero_identity(ctx, res_ty, used_as_divisor);
                            }
                        } else if sh_op == BinaryOperator::ShiftLeft {
                            let valid = u32::MAX << k;
                            if (mask_bits & valid) == valid {
                                return Some(IntIdentity::Redirect(other));
                            }
                            if (mask_bits & valid) == 0 && pure[sh_base.index()] {
                                return make_int_zero_identity(ctx, res_ty, used_as_divisor);
                            }
                        }
                    }

                    // Associative bitwise-AND constant merging: `(x & c1) & c2 -> x & (c1 & c2)`.
                    if let Some((orig, c1)) = extract_scalar_int_bin_const(
                        exprs,
                        resolved,
                        other,
                        BinaryOperator::And,
                        res_ty,
                        true,
                    ) {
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

                    // Bitwise absorption `(x | c1) & c2`:
                    // if `(c1 & c2) == 0` -> `x & c2`; if `(c1 & c2) == c2` -> `c2` (pure `x`).
                    if let Some((orig, c1)) = extract_scalar_int_bin_const(
                        exprs,
                        resolved,
                        other,
                        BinaryOperator::InclusiveOr,
                        res_ty,
                        true,
                    ) {
                        match (c1, c2) {
                            (Literal::U32(a), Literal::U32(b)) => {
                                if (a & b) == b && pure[orig.index()] {
                                    return Some(IntIdentity::Literal(Literal::U32(b)));
                                }
                                if (a & b) == 0 {
                                    return Some(IntIdentity::BinaryWithLiteral {
                                        op: BinaryOperator::And,
                                        left: orig,
                                        rhs: Literal::U32(b),
                                    });
                                }
                            }
                            (Literal::I32(a), Literal::I32(b)) => {
                                if (a & b) == b && pure[orig.index()] {
                                    return Some(IntIdentity::Literal(Literal::I32(b)));
                                }
                                if (a & b) == 0 {
                                    return Some(IntIdentity::BinaryWithLiteral {
                                        op: BinaryOperator::And,
                                        left: orig,
                                        rhs: Literal::I32(b),
                                    });
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        BinaryOperator::ShiftLeft | BinaryOperator::ShiftRight => {
            if is_u32_zero(ctx, exprs, right) && left_matches_ty {
                return Some(IntIdentity::Redirect(left));
            }
            // Known-zero-bits zeroing shift: `(u32_x >> b) -> 0u` or `(u32_x << b) -> 0u`
            // when all possibly-nonzero bits are shifted out (pure `x`, `0 < b < 32`), skipping
            // same-direction nested shifts `(x << a) << b` / `(x >> a) >> b` so overflowing shift
            // pairs stay untouched for explicit shift-overflow negative tests (`s79`).
            if *res_ty == TypeInner::Scalar(Scalar::U32)
                && !matches!(exprs[left], Expression::Binary { op: inner_op, .. } if inner_op == op)
                && let Expression::Literal(Literal::U32(b)) = exprs[right]
                && b > 0
                && b < 32
                && pure[left.index()]
            {
                let poss = !kz(left);
                let shifted_zero = if op == BinaryOperator::ShiftRight {
                    (poss >> b) == 0
                } else {
                    poss.wrapping_shl(b) == 0
                };
                if shifted_zero {
                    return make_int_zero_identity(ctx, res_ty, used_as_divisor);
                }
            }
            if is_scalar_int
                && let Expression::Literal(Literal::U32(b)) = exprs[right]
                && b > 0
                && b < 32
                && let Expression::Binary {
                    op: inner_op,
                    left: orig,
                    right: inner_right,
                } = exprs[left]
                && resolved[orig.index()].as_ref() == Some(res_ty)
                && !matches!(exprs[orig], Expression::Constant(_))
            {
                // 1. Nested same-direction constant shift merging:
                //    `(x << a) << b -> x << (a + b)`, `(x >> a) >> b -> x >> (a + b)` when `a + b < 32`.
                if inner_op == op
                    && let Expression::Literal(Literal::U32(a)) = exprs[inner_right]
                    && a < 32
                    && let Some(sum) = a.checked_add(b)
                    && sum < 32
                {
                    return Some(IntIdentity::BinaryWithLiteral {
                        op,
                        left: orig,
                        rhs: Literal::U32(sum),
                    });
                }
                // 2. Opposite-direction equal-width shift pairs -> single mask:
                //    `((x << k) >> k) -> x & (u32::MAX >> k)` (strictly `u32` — NEVER `i32` sign-ext!).
                //    `((x >> k) << k) -> x & (u32::MAX << k)` (exact for both `u32` and `i32`!).
                if let Expression::Literal(Literal::U32(a)) = exprs[inner_right]
                    && a == b
                {
                    if op == BinaryOperator::ShiftRight
                        && inner_op == BinaryOperator::ShiftLeft
                        && *res_ty == TypeInner::Scalar(Scalar::U32)
                    {
                        return Some(IntIdentity::BinaryWithLiteral {
                            op: BinaryOperator::And,
                            left: orig,
                            rhs: Literal::U32(u32::MAX >> b),
                        });
                    }
                    if op == BinaryOperator::ShiftLeft && inner_op == BinaryOperator::ShiftRight {
                        let mask = match *res_ty {
                            TypeInner::Scalar(Scalar::U32) => Literal::U32(u32::MAX << b),
                            TypeInner::Scalar(Scalar::I32) => Literal::I32((u32::MAX << b) as i32),
                            _ => unreachable!(),
                        };
                        return Some(IntIdentity::BinaryWithLiteral {
                            op: BinaryOperator::And,
                            left: orig,
                            rhs: mask,
                        });
                    }
                }
                // 3. Zeroing shift of a masked value:
                //    `(x & m) >> b -> 0u` when `(m >> b) == 0` (strictly `u32`!)
                //    `(x & m) << b -> 0` when `(m << b) == 0` (`u32`/`i32`).
                if inner_op == BinaryOperator::And
                    && let Some((mask_base, m_lit)) = extract_scalar_int_bin_const(
                        exprs,
                        resolved,
                        left,
                        BinaryOperator::And,
                        res_ty,
                        true,
                    )
                    && pure[mask_base.index()]
                {
                    let zeroed = match (op, m_lit) {
                        (BinaryOperator::ShiftRight, Literal::U32(m)) => (m >> b) == 0,
                        (BinaryOperator::ShiftLeft, Literal::U32(m)) => m.wrapping_shl(b) == 0,
                        (BinaryOperator::ShiftLeft, Literal::I32(m)) => {
                            (m as u32).wrapping_shl(b) == 0
                        }
                        _ => false,
                    };
                    if zeroed {
                        return make_int_zero_identity(ctx, res_ty, used_as_divisor);
                    }
                }
            }
        }
        _ => {}
    }

    None
}
