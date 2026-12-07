#![forbid(unsafe_code)]

//! Bit-exact expression canonicalization pass (Track S6):
//!
//! 1. **A — Exact IEEE-754 `Literal::F32` comparisons -> `Literal::Bool`:**
//!    Folds `Binary { Equal | NotEqual | Less | LessEqual | Greater | GreaterEqual }` on constant
//!    scalar `f32` operands using standard IEEE-754 semantics (`NaN == NaN` is `false`,
//!    `NaN != NaN` is `true`, `-0.0 == +0.0` is `true`, `NaN < x` is `false`), directly eliminating
//!    `(0.5 == 0.0) | (v == 0.0)` guards from `v_mul_legacy_f32` / `v_fmac_legacy_f32`.
//! 2. **B — Boolean & shared-arm nested `Select` chains (pure operands only):**
//!    - `select(false, b, a) -> a && b`, `select(b, true, a) -> a || b`,
//!      `select(true, b, a) -> !a || b`, `select(b, false, a) -> !a && b` (pure scalar `bool` `b`).
//!    - Shared-arm `select(r, select(r, w, c2), c1) -> select(r, w, c1 && c2)` and
//!      `select(select(r, w, c2), w, c1) -> select(r, w, c1 || c2)` (pure scalar `bool` `c2` and
//!      structurally matching shared arm).
//! 3. **C — `v_bfi_b32` masked-select recombination:**
//!    - `select(0, a, c) op select(b, 0, c) -> select(b, a, c)` (for `op` in `|`, `^`, `+`, all
//!      commuted orders, scalar/vector `u32` and `i32` — never `f32`).
//!    - `(m & a) op (~m & a) -> a` (for `op` in `|`, `^`, `+`, pure scalar `u32` and `i32`).
//! 4. **D — Integer `min`/`max`/`clamp` cascades (strictly scalar `u32`/`i32`, never float):**
//!    - `min(min(x, C1), C2) -> min(x, min(C1, C2))`, `max(max(x, C1), C2) -> max(x, max(C1, C2))`,
//!    - `min(max(x, lo), hi)` / `max(min(x, hi), lo)` -> `clamp(x, lo, hi)` when `lo <= hi`,
//!    - `clamp(clamp(x, lo1, hi1), lo2, hi2) -> clamp(x, max(lo1, lo2), min(hi1, hi2))` when
//!      `lo1 <= hi1`, `lo2 <= hi2`, and `max(lo1, lo2) <= min(hi1, hi2)`,
//!    - `min(clamp(x, lo, hi1), hi2)` and `max(clamp(x, lo1, hi), lo2)` bound tightening.
//! 5. **E — Numeric `u32`/`i32` cast-in-equality elimination & boolean absorption:**
//!    - `i32(x_u32) ==/!= k_i32 -> x_u32 ==/!= (k_i32 as u32)`,
//!      `u32(x_i32) ==/!= k_u32 -> x_i32 ==/!= (k_u32 as i32)`, and paired
//!      `i32(a_u32) ==/!= i32(b_u32) -> a_u32 ==/!= b_u32` (never ordering ops, never float).
//!    - Boolean absorption on pure scalar `bool`: `(a && b) && a -> a && b`, `(a && b) || a -> a`,
//!      `(a || b) && a -> a`, `(a || b) || a -> a || b` (supporting both `&&`/`||` and bool `&`/`|`,
//!      plus scalar `bool` literal/idempotence/complement identities).

use naga::{
    Arena, ArraySize, BinaryOperator, Block, Expression, Function, Handle, Literal, MathFunction,
    Range, Scalar, ScalarKind, Span, Statement, SwitchCase, TypeInner, UnaryOperator,
};

use super::ir_helpers::{
    expr_is_transitively_pure, exprs_same_or_bit_equal_literal, is_emittable_expr,
    is_safe_wgsl_f32_literal, remap_block_exprs, remap_expr_children, resolve_remap,
    visit_expr_children,
};
use super::type_infer::{infer_all_expr_types, infer_single_expr_type};
use super::{IrOptStats, ModuleContext};

const MAX_STRUCT_EQ_DEPTH: usize = 4;

// Per-handle const-eval guard bitflags (single `Vec<u16>` instead of 12 separate `Vec<bool>`s).
const G_FLOAT_BITCAST: u16 = 1 << 0;
const G_INSIDE_FLOAT_BC: u16 = 1 << 1;
const G_FLOAT_BINARY: u16 = 1 << 2;
const G_DIVISOR: u16 = 1 << 3;
const G_DIV_DIVIDEND: u16 = 1 << 4;
const G_SHIFT_AMOUNT: u16 = 1 << 5;
const G_FIXED_INDEX: u16 = 1 << 6;
const G_DYN_INDEX: u16 = 1 << 7;
const G_UINT_CONVERT: u16 = 1 << 8;
const G_SINT_CONVERT: u16 = 1 << 9;
const G_UNSAFE_MATH: u16 = 1 << 10;
const G_INT_DOMAIN_MATH: u16 = 1 << 11;

#[derive(Clone, Copy)]
enum StatBucket {
    ConstFold,
    Identity,
    MathFold,
}

enum CanonRewrite {
    Redirect(Handle<Expression>, StatBucket),
    Literal(Literal, StatBucket),
    ReplaceExpr(Expression, StatBucket),
    ReplaceWithHelper {
        helper: Expression,
        payload: OuterPayload,
        bucket: StatBucket,
    },
}

enum OuterPayload {
    BinaryRight { op: BinaryOperator, right: Handle<Expression> },
    BinaryLeft { op: BinaryOperator, left: Handle<Expression> },
    SelectArms { accept: Handle<Expression>, reject: Handle<Expression> },
}

impl OuterPayload {
    fn build(self, helper_h: Handle<Expression>) -> Expression {
        match self {
            Self::BinaryRight { op, right } => Expression::Binary { op, left: helper_h, right },
            Self::BinaryLeft { op, left } => Expression::Binary { op, left, right: helper_h },
            Self::SelectArms { accept, reject } => Expression::Select { condition: helper_h, accept, reject },
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum IntConst {
    U32(u32),
    I32(i32),
}

impl IntConst {
    #[inline]
    fn le(self, other: Self) -> bool {
        match (self, other) {
            (Self::U32(a), Self::U32(b)) => a <= b,
            (Self::I32(a), Self::I32(b)) => a <= b,
            _ => false,
        }
    }
    #[inline]
    fn ge(self, other: Self) -> bool { other.le(self) }
    #[inline]
    fn min(self, other: Self) -> Self { if self.le(other) { self } else { other } }
    #[inline]
    fn max(self, other: Self) -> Self { if self.ge(other) { self } else { other } }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BoolOpKind {
    And,
    Or,
}

#[inline]
fn bool_op_kind(op: BinaryOperator) -> Option<BoolOpKind> {
    match op {
        BinaryOperator::LogicalAnd | BinaryOperator::And => Some(BoolOpKind::And),
        BinaryOperator::LogicalOr | BinaryOperator::InclusiveOr => Some(BoolOpKind::Or),
        _ => None,
    }
}

fn expr_is_wgsl_const(expr: &Expression, is_const: &[bool]) -> bool {
    match expr {
        Expression::Literal(_) | Expression::Constant(_) | Expression::ZeroValue(_) => true,
        Expression::Compose { .. }
        | Expression::Splat { .. }
        | Expression::Swizzle { .. }
        | Expression::AccessIndex { .. }
        | Expression::Select { .. }
        | Expression::As { .. }
        | Expression::Binary { .. }
        | Expression::Unary { .. }
        | Expression::Math { .. }
        | Expression::Relational { .. } => {
            let mut all_const = true;
            visit_expr_children(expr, |c| {
                if !is_const[c.index()] {
                    all_const = false;
                }
            });
            all_const
        }
        _ => false,
    }
}

fn compute_const_eval_guards(
    ctx: &ModuleContext<'_>,
    func: &Function,
    pre_const: &[bool],
    pre_resolved: &[Option<TypeInner>],
) -> Vec<u16> {
    let n = func.expressions.len();
    let mut flags = vec![0u16; n];
    for (_, expr) in func.expressions.iter() {
        match expr {
            Expression::Access { base, index } => {
                let is_dyn = match pre_resolved[base.index()].as_ref() {
                    Some(TypeInner::Array { size: ArraySize::Dynamic, .. }) => true,
                    Some(TypeInner::Pointer { base: elem_ty, .. }) => matches!(
                        ctx.types[*elem_ty].inner,
                        TypeInner::Array { size: ArraySize::Dynamic, .. }
                    ),
                    _ => false,
                };
                flags[index.index()] |= if is_dyn { G_DYN_INDEX } else { G_FIXED_INDEX };
            }
            Expression::As { expr: inner, kind, convert } => match (kind, convert) {
                (ScalarKind::Float, None) => {
                    flags[inner.index()] |= G_FLOAT_BITCAST;
                    if pre_const[inner.index()] {
                        visit_expr_children(&func.expressions[*inner], |c| {
                            flags[c.index()] |= G_INSIDE_FLOAT_BC;
                        });
                    }
                }
                (ScalarKind::Uint, Some(4)) => flags[inner.index()] |= G_UINT_CONVERT,
                (ScalarKind::Sint, Some(4)) => flags[inner.index()] |= G_SINT_CONVERT,
                _ => {}
            },
            Expression::Binary {
                op: op @ (BinaryOperator::Add | BinaryOperator::Subtract | BinaryOperator::Multiply | BinaryOperator::Divide | BinaryOperator::Modulo),
                left,
                right,
            } => {
                flags[left.index()] |= G_FLOAT_BINARY;
                flags[right.index()] |= G_FLOAT_BINARY;
                if matches!(op, BinaryOperator::Divide | BinaryOperator::Modulo) {
                    flags[left.index()] |= G_DIV_DIVIDEND;
                    flags[right.index()] |= G_DIVISOR;
                }
            }
            Expression::Binary { op: BinaryOperator::ShiftLeft | BinaryOperator::ShiftRight, right, .. } => {
                flags[right.index()] |= G_SHIFT_AMOUNT;
            }
            Expression::Math { fun, arg1, arg2, arg3, .. } => {
                if matches!(fun, MathFunction::ExtractBits | MathFunction::InsertBits) {
                    if let Some(a1) = arg1 && matches!(fun, MathFunction::ExtractBits) {
                        flags[a1.index()] |= G_INT_DOMAIN_MATH;
                    }
                    if let Some(a2) = arg2 { flags[a2.index()] |= G_INT_DOMAIN_MATH; }
                    if let Some(a3) = arg3 { flags[a3.index()] |= G_INT_DOMAIN_MATH; }
                }
                if !matches!(
                    fun,
                    MathFunction::Abs | MathFunction::Floor | MathFunction::Ceil | MathFunction::Trunc
                        | MathFunction::Saturate | MathFunction::Min | MathFunction::Max
                        | MathFunction::Clamp | MathFunction::Fma | MathFunction::CountOneBits
                        | MathFunction::CountLeadingZeros | MathFunction::CountTrailingZeros
                        | MathFunction::FirstLeadingBit | MathFunction::FirstTrailingBit
                        | MathFunction::ReverseBits
                ) {
                    visit_expr_children(expr, |c| flags[c.index()] |= G_UNSAFE_MATH);
                }
            }
            _ => {}
        }
    }

    let pre_handles: Vec<Handle<Expression>> = func.expressions.iter().map(|(h, _)| h).collect();
    for h in pre_handles.into_iter().rev() {
        let f = flags[h.index()];
        let prop_vec = f & (G_FLOAT_BINARY | G_SHIFT_AMOUNT | G_INSIDE_FLOAT_BC | G_UNSAFE_MATH);
        let prop_expr = f & (G_INSIDE_FLOAT_BC | G_UNSAFE_MATH);
        if prop_vec == 0 {
            continue;
        }
        match &func.expressions[h] {
            Expression::Splat { .. } | Expression::Compose { .. } | Expression::Swizzle { .. } => {
                visit_expr_children(&func.expressions[h], |c| flags[c.index()] |= prop_vec);
            }
            Expression::AccessIndex { .. }
            | Expression::Select { .. }
            | Expression::As { .. }
            | Expression::Binary { .. }
            | Expression::Unary { .. }
            | Expression::Math { .. }
            | Expression::Relational { .. }
                if prop_expr != 0 =>
            {
                visit_expr_children(&func.expressions[h], |c| flags[c.index()] |= prop_expr);
            }
            _ => {}
        }
    }
    flags
}

fn safe_to_become_literal(guard_flags: u16, lit: Literal) -> bool {
    if (guard_flags & G_INSIDE_FLOAT_BC) != 0 {
        return false;
    }
    if (guard_flags & G_FLOAT_BITCAST) != 0 {
        let bits = match lit {
            Literal::U32(u) => Some(u),
            Literal::I32(i) => Some(i as u32),
            _ => None,
        };
        if let Some(b) = bits && !is_safe_wgsl_f32_literal(f32::from_bits(b)) {
            return false;
        }
    }
    if (guard_flags & G_FLOAT_BINARY) != 0 && matches!(lit, Literal::F32(_)) {
        return false;
    }
    if (guard_flags & G_DIVISOR) != 0
        && (matches!(lit, Literal::U32(0) | Literal::I32(0 | -1))
            || matches!(lit, Literal::F32(f) if f == 0.0))
    {
        return false;
    }
    if (guard_flags & G_DIV_DIVIDEND) != 0 && matches!(lit, Literal::I32(i32::MIN)) {
        return false;
    }
    if (guard_flags & G_SHIFT_AMOUNT) != 0 && matches!(lit, Literal::U32(k) if k >= 32) {
        return false;
    }
    if (guard_flags & G_FIXED_INDEX) != 0 && matches!(lit, Literal::U32(_) | Literal::I32(_)) {
        return false;
    }
    if (guard_flags & G_DYN_INDEX) != 0 && matches!(lit, Literal::I32(i) if i < 0) {
        return false;
    }
    if (guard_flags & G_UINT_CONVERT) != 0
        && let Literal::F32(f) = lit
        && !(f.is_finite() && (0.0_f32..=4294967040.0_f32).contains(&f))
    {
        return false;
    }
    if (guard_flags & G_SINT_CONVERT) != 0
        && let Literal::F32(f) = lit
        && !(f.is_finite() && (-2147483648.0_f32..=2147483520.0_f32).contains(&f))
    {
        return false;
    }
    if (guard_flags & G_UNSAFE_MATH) != 0
        && matches!(lit, Literal::F32(_) | Literal::U32(_) | Literal::I32(_))
    {
        return false;
    }
    if (guard_flags & G_INT_DOMAIN_MATH) != 0 && matches!(lit, Literal::U32(_)) {
        return false;
    }
    true
}

fn safe_to_redirect_to(
    guard_flags: u16,
    target: Handle<Expression>,
    exprs: &Arena<Expression>,
    is_const: &[bool],
) -> bool {
    match exprs[target] {
        Expression::Literal(lit) => safe_to_become_literal(guard_flags, lit),
        Expression::Splat { value, .. } => match exprs[value] {
            Expression::Literal(lit) => safe_to_become_literal(guard_flags, lit),
            _ => guard_flags == 0 || !is_const[target.index()],
        },
        _ => guard_flags == 0 || !is_const[target.index()],
    }
}

/// Canonicalize expressions in `func`, returning the total number of rewrites applied.
///
/// Guarantees that `func.expressions` remains in strictly topological order and that every
/// `Statement::Emit` range contains only emittable expressions immediately upon return.
pub(super) fn canonicalize_expressions(
    ctx: &ModuleContext<'_>,
    func: &mut Function,
    stats: &mut IrOptStats,
) -> usize {
    let n = func.expressions.len();
    if n == 0 {
        return 0;
    }

    let mut pre_const = vec![false; n];
    for (h, expr) in func.expressions.iter() {
        pre_const[h.index()] = expr_is_wgsl_const(expr, &pre_const);
    }
    let pre_resolved = infer_all_expr_types(ctx, func);
    let guards = compute_const_eval_guards(ctx, func, &pre_const, &pre_resolved);

    let handles: Vec<Handle<Expression>> = func.expressions.iter().map(|(h, _)| h).collect();
    let mut remap: Vec<Handle<Expression>> = handles.clone();
    let mut resolved: Vec<Option<TypeInner>> = vec![None; n];
    let mut pure: Vec<bool> = vec![false; n];
    let mut is_const: Vec<bool> = vec![false; n];
    let mut inserted_before: Vec<Vec<Handle<Expression>>> = vec![Vec::new(); n];
    let mut any_remapped = false;
    let mut any_inserted = false;
    let mut any_became_non_emittable = false;
    let mut rewrites = 0usize;

    for &h in &handles {
        let idx = h.index();
        remap_expr_children(&mut func.expressions[h], |c| remap[c.index()]);

        let cur_ty = infer_single_expr_type(ctx, func, &resolved, &func.expressions[h]);
        resolved[idx] = cur_ty.clone();
        pure[idx] = expr_is_transitively_pure(&func.expressions[h], &pure);
        is_const[idx] = expr_is_wgsl_const(&func.expressions[h], &is_const);

        let Some(rew) = try_canonicalize_expr(
            ctx,
            guards[idx],
            &func.expressions[h],
            cur_ty.as_ref(),
            &func.expressions,
            &resolved,
            &pure,
            &is_const,
        ) else {
            continue;
        };

        let record_stat = |bucket: StatBucket, stats: &mut IrOptStats| match bucket {
            StatBucket::ConstFold => stats.constants_folded += 1,
            StatBucket::Identity => stats.identities_simplified += 1,
            StatBucket::MathFold => stats.math_ops_folded += 1,
        };

        match rew {
            CanonRewrite::Redirect(target, bucket) => {
                remap[idx] = target;
                resolved[idx] = resolved[target.index()].clone();
                pure[idx] = pure[target.index()];
                is_const[idx] = is_const[target.index()];
                any_remapped = true;
                rewrites += 1;
                record_stat(bucket, stats);
            }
            CanonRewrite::Literal(lit, bucket) => {
                if is_emittable_expr(&func.expressions[h]) {
                    any_became_non_emittable = true;
                }
                func.expressions[h] = Expression::Literal(lit);
                resolved[idx] = infer_single_expr_type(ctx, func, &resolved, &func.expressions[h]);
                pure[idx] = true;
                is_const[idx] = true;
                func.named_expressions.shift_remove(&h);
                rewrites += 1;
                record_stat(bucket, stats);
            }
            CanonRewrite::ReplaceExpr(new_expr, bucket) => {
                if is_emittable_expr(&func.expressions[h]) && !is_emittable_expr(&new_expr) {
                    any_became_non_emittable = true;
                }
                func.expressions[h] = new_expr;
                resolved[idx] = infer_single_expr_type(ctx, func, &resolved, &func.expressions[h]);
                pure[idx] = expr_is_transitively_pure(&func.expressions[h], &pure);
                is_const[idx] = expr_is_wgsl_const(&func.expressions[h], &is_const);
                func.named_expressions.shift_remove(&h);
                rewrites += 1;
                record_stat(bucket, stats);
            }
            CanonRewrite::ReplaceWithHelper { helper, payload, bucket } => {
                let span = func.expressions.get_span(h);
                let helper_h = func.expressions.append(helper, span);
                remap.push(helper_h);
                resolved.push(infer_single_expr_type(ctx, func, &resolved, &func.expressions[helper_h]));
                pure.push(expr_is_transitively_pure(&func.expressions[helper_h], &pure));
                is_const.push(expr_is_wgsl_const(&func.expressions[helper_h], &is_const));
                inserted_before[idx].push(helper_h);
                any_inserted = true;

                let outer = payload.build(helper_h);
                if is_emittable_expr(&func.expressions[h]) && !is_emittable_expr(&outer) {
                    any_became_non_emittable = true;
                }
                func.expressions[h] = outer;
                resolved[idx] = infer_single_expr_type(ctx, func, &resolved, &func.expressions[h]);
                pure[idx] = expr_is_transitively_pure(&func.expressions[h], &pure);
                is_const[idx] = expr_is_wgsl_const(&func.expressions[h], &is_const);
                func.named_expressions.shift_remove(&h);
                rewrites += 1;
                record_stat(bucket, stats);
            }
        }
    }

    if any_inserted {
        rebuild_arena_and_splice_emits(
            func,
            &handles,
            &remap,
            &inserted_before,
            &mut stats.dead_emits_trimmed,
        );
    } else if any_remapped || any_became_non_emittable {
        if any_remapped {
            remap_block_exprs(&mut func.body, false, &|h| resolve_remap(&remap, h));
            for (_, local) in func.local_variables.iter_mut() {
                if let Some(ref mut init_h) = local.init {
                    *init_h = resolve_remap(&remap, *init_h);
                }
            }
        }
        if any_became_non_emittable {
            let exprs = &func.expressions;
            rewrite_block_emits(
                &mut func.body,
                None,
                &mut |range, out, trimmed| {
                    for h in range {
                        if is_emittable_expr(&exprs[h]) {
                            out.push(h);
                        } else {
                            *trimmed += 1;
                        }
                    }
                },
                &mut stats.dead_emits_trimmed,
            );
            func.named_expressions.retain(|&h, _| is_emittable_expr(&exprs[h]));
        }
    }

    rewrites
}

#[allow(clippy::too_many_arguments)]
fn try_canonicalize_expr(
    ctx: &ModuleContext<'_>,
    guard_flags: u16,
    expr: &Expression,
    cur_ty: Option<&TypeInner>,
    exprs: &Arena<Expression>,
    resolved: &[Option<TypeInner>],
    pure: &[bool],
    is_const: &[bool],
) -> Option<CanonRewrite> {
    match *expr {
        Expression::Binary { op, left, right } => {
            try_fold_f32_literal_cmp(ctx, guard_flags, op, left, right, exprs)
                .or_else(|| try_canonicalize_int_cast_equality(ctx, op, left, right, exprs, resolved))
                .or_else(|| {
                    try_canonicalize_bool_binary(
                        ctx, guard_flags, op, left, right, cur_ty, exprs, resolved, pure, is_const,
                    )
                })
                .or_else(|| {
                    try_canonicalize_bfi_and_mask_cancel(
                        ctx, guard_flags, op, left, right, cur_ty, exprs, resolved, pure, is_const,
                    )
                })
        }
        Expression::Select { condition, accept, reject } => try_canonicalize_select(
            ctx, guard_flags, condition, accept, reject, cur_ty, exprs, resolved, pure, is_const,
        ),
        Expression::Math { fun, arg, arg1, arg2, arg3 } => try_canonicalize_int_min_max_clamp(
            ctx, guard_flags, fun, arg, arg1, arg2, arg3, cur_ty, exprs, resolved, is_const,
        ),
        _ => None,
    }
}

// ============================================================================
// Extraction & Structural Equality Helpers
// ============================================================================

#[inline]
fn extract_scalar_f32_const(ctx: &ModuleContext<'_>, exprs: &Arena<Expression>, h: Handle<Expression>) -> Option<f32> {
    match exprs[h] {
        Expression::Literal(Literal::F32(f)) => Some(f),
        Expression::ZeroValue(ty) if ctx.types[ty].inner == TypeInner::Scalar(Scalar::F32) => Some(0.0_f32),
        Expression::Unary { op: UnaryOperator::Negate, expr: inner } => match exprs[inner] {
            Expression::Literal(Literal::F32(f)) => Some(-f),
            Expression::ZeroValue(ty) if ctx.types[ty].inner == TypeInner::Scalar(Scalar::F32) => Some(-0.0_f32),
            _ => None,
        },
        _ => None,
    }
}

#[inline]
fn extract_scalar_bool_const(ctx: &ModuleContext<'_>, exprs: &Arena<Expression>, h: Handle<Expression>) -> Option<bool> {
    match exprs[h] {
        Expression::Literal(Literal::Bool(b)) => Some(b),
        Expression::ZeroValue(ty) if ctx.types[ty].inner == TypeInner::Scalar(Scalar::BOOL) => Some(false),
        _ => None,
    }
}

#[inline]
fn extract_scalar_int_const(
    ctx: &ModuleContext<'_>,
    exprs: &Arena<Expression>,
    h: Handle<Expression>,
    expected_scalar: Scalar,
) -> Option<IntConst> {
    match (expected_scalar, &exprs[h]) {
        (Scalar::U32, Expression::Literal(Literal::U32(u))) => Some(IntConst::U32(*u)),
        (Scalar::U32, Expression::ZeroValue(ty)) if ctx.types[*ty].inner == TypeInner::Scalar(Scalar::U32) => {
            Some(IntConst::U32(0))
        }
        (Scalar::I32, Expression::Literal(Literal::I32(i))) => Some(IntConst::I32(*i)),
        (Scalar::I32, Expression::ZeroValue(ty)) if ctx.types[*ty].inner == TypeInner::Scalar(Scalar::I32) => {
            Some(IntConst::I32(0))
        }
        (Scalar::I32, Expression::Unary { op: UnaryOperator::Negate, expr: inner }) => match exprs[*inner] {
            Expression::Literal(Literal::I32(i)) => i.checked_neg().map(IntConst::I32),
            Expression::ZeroValue(ty) if ctx.types[ty].inner == TypeInner::Scalar(Scalar::I32) => Some(IntConst::I32(0)),
            _ => None,
        },
        _ => None,
    }
}

fn is_int_zero_of_type(
    ctx: &ModuleContext<'_>,
    exprs: &Arena<Expression>,
    h: Handle<Expression>,
    expected_ty: &TypeInner,
) -> bool {
    match (expected_ty, &exprs[h]) {
        (TypeInner::Scalar(Scalar::U32), Expression::Literal(Literal::U32(0)))
        | (TypeInner::Scalar(Scalar::I32), Expression::Literal(Literal::I32(0))) => true,
        (_, Expression::ZeroValue(ty)) if &ctx.types[*ty].inner == expected_ty => true,
        (TypeInner::Vector { size, scalar: scalar @ (Scalar::U32 | Scalar::I32) }, Expression::Splat { size: s, value })
            if s == size =>
        {
            is_int_zero_of_type(ctx, exprs, *value, &TypeInner::Scalar(*scalar))
        }
        _ => false,
    }
}

/// Bounded structural equality over handles. Distinct non-literal handles match ONLY when both
/// are transitively pure (`pure[a] && pure[b]`), never conflating distinct `Load` handles.
fn exprs_structurally_equal(
    exprs: &Arena<Expression>,
    pure: &[bool],
    a: Handle<Expression>,
    b: Handle<Expression>,
    depth: usize,
) -> bool {
    if exprs_same_or_bit_equal_literal(exprs, a, b) {
        return true;
    }
    if depth >= MAX_STRUCT_EQ_DEPTH || !pure[a.index()] || !pure[b.index()] {
        return false;
    }
    let next = depth + 1;
    let eq = |x, y| exprs_structurally_equal(exprs, pure, x, y, next);
    match (&exprs[a], &exprs[b]) {
        (Expression::Constant(ca), Expression::Constant(cb)) => ca == cb,
        (Expression::Override(oa), Expression::Override(ob)) => oa == ob,
        (Expression::ZeroValue(ta), Expression::ZeroValue(tb)) => ta == tb,
        (Expression::FunctionArgument(ia), Expression::FunctionArgument(ib)) => ia == ib,
        (Expression::Splat { size: sa, value: va }, Expression::Splat { size: sb, value: vb }) => {
            sa == sb && eq(*va, *vb)
        }
        (Expression::AccessIndex { base: ba, index: ia }, Expression::AccessIndex { base: bb, index: ib }) => {
            ia == ib && eq(*ba, *bb)
        }
        (Expression::Access { base: ba, index: ia }, Expression::Access { base: bb, index: ib }) => {
            eq(*ba, *bb) && eq(*ia, *ib)
        }
        (Expression::Swizzle { size: sa, vector: va, pattern: pa }, Expression::Swizzle { size: sb, vector: vb, pattern: pb }) => {
            sa == sb && pa[..*sa as usize] == pb[..*sb as usize] && eq(*va, *vb)
        }
        (Expression::Compose { ty: ta, components: ca }, Expression::Compose { ty: tb, components: cb }) => {
            ta == tb && ca.len() == cb.len() && ca.iter().zip(cb.iter()).all(|(&xa, &xb)| eq(xa, xb))
        }
        (Expression::Unary { op: oa, expr: ea }, Expression::Unary { op: ob, expr: eb }) => {
            oa == ob && eq(*ea, *eb)
        }
        (Expression::As { expr: ea, kind: ka, convert: ca }, Expression::As { expr: eb, kind: kb, convert: cb }) => {
            ka == kb && ca == cb && eq(*ea, *eb)
        }
        (Expression::Binary { op: oa, left: la, right: ra }, Expression::Binary { op: ob, left: lb, right: rb }) => {
            oa == ob && eq(*la, *lb) && eq(*ra, *rb)
        }
        (Expression::Select { condition: ca, accept: aa, reject: ra }, Expression::Select { condition: cb, accept: ab, reject: rb }) => {
            eq(*ca, *cb) && eq(*aa, *ab) && eq(*ra, *rb)
        }
        (Expression::Math { fun: fa, arg: a0, arg1: a1, arg2: a2, arg3: a3 }, Expression::Math { fun: fb, arg: b0, arg1: b1, arg2: b2, arg3: b3 }) => {
            let opt_eq = |x, y| match (x, y) {
                (None, None) => true,
                (Some(hx), Some(hy)) => eq(hx, hy),
                _ => false,
            };
            fa == fb && eq(*a0, *b0) && opt_eq(*a1, *b1) && opt_eq(*a2, *b2) && opt_eq(*a3, *b3)
        }
        _ => false,
    }
}

#[inline]
fn is_logical_not_of(exprs: &Arena<Expression>, pure: &[bool], a: Handle<Expression>, b: Handle<Expression>) -> bool {
    matches!(
        exprs[a],
        Expression::Unary { op: UnaryOperator::LogicalNot, expr } if exprs_structurally_equal(exprs, pure, expr, b, 0)
    )
}

#[inline]
fn is_bitwise_not_pair(
    ctx: &ModuleContext<'_>,
    exprs: &Arena<Expression>,
    pure: &[bool],
    a: Handle<Expression>,
    b: Handle<Expression>,
    expected_scalar: Scalar,
) -> bool {
    if matches!(exprs[a], Expression::Unary { op: UnaryOperator::BitwiseNot, expr } if exprs_structurally_equal(exprs, pure, expr, b, 0))
        || matches!(exprs[b], Expression::Unary { op: UnaryOperator::BitwiseNot, expr } if exprs_structurally_equal(exprs, pure, expr, a, 0))
    {
        return true;
    }
    match (
        extract_scalar_int_const(ctx, exprs, a, expected_scalar),
        extract_scalar_int_const(ctx, exprs, b, expected_scalar),
    ) {
        (Some(IntConst::U32(x)), Some(IntConst::U32(y))) => x == !y,
        (Some(IntConst::I32(x)), Some(IntConst::I32(y))) => x == !y,
        _ => false,
    }
}

// ============================================================================
// A. Exact IEEE-754 `Literal::F32` Comparisons -> `Literal::Bool`
// ============================================================================

fn try_fold_f32_literal_cmp(
    ctx: &ModuleContext<'_>,
    guard_flags: u16,
    op: BinaryOperator,
    left: Handle<Expression>,
    right: Handle<Expression>,
    exprs: &Arena<Expression>,
) -> Option<CanonRewrite> {
    let cmp_fn: fn(f32, f32) -> bool = match op {
        BinaryOperator::Equal => |a, b| a == b,
        BinaryOperator::NotEqual => |a, b| a != b,
        BinaryOperator::Less => |a, b| a < b,
        BinaryOperator::LessEqual => |a, b| a <= b,
        BinaryOperator::Greater => |a, b| a > b,
        BinaryOperator::GreaterEqual => |a, b| a >= b,
        _ => return None,
    };
    let a = extract_scalar_f32_const(ctx, exprs, left)?;
    let b = extract_scalar_f32_const(ctx, exprs, right)?;
    let lit = Literal::Bool(cmp_fn(a, b));
    safe_to_become_literal(guard_flags, lit).then_some(CanonRewrite::Literal(lit, StatBucket::ConstFold))
}

// ============================================================================
// B. Boolean & Shared-Arm Nested `Select` Chains
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn try_canonicalize_select(
    ctx: &ModuleContext<'_>,
    guard_flags: u16,
    condition: Handle<Expression>,
    accept: Handle<Expression>,
    reject: Handle<Expression>,
    cur_ty: Option<&TypeInner>,
    exprs: &Arena<Expression>,
    resolved: &[Option<TypeInner>],
    pure: &[bool],
    is_const: &[bool],
) -> Option<CanonRewrite> {
    if resolved[condition.index()].as_ref() != Some(&TypeInner::Scalar(Scalar::BOOL)) {
        return None;
    }

    if let Some(cond_val) = extract_scalar_bool_const(ctx, exprs, condition) {
        let (chosen, discarded) = if cond_val { (accept, reject) } else { (reject, accept) };
        if pure[discarded.index()] && safe_to_redirect_to(guard_flags, chosen, exprs, is_const) {
            return Some(CanonRewrite::Redirect(chosen, StatBucket::ConstFold));
        }
        return None;
    }

    // B1. Boolean `Select` chains on pure scalar `bool`:
    //   select(false, b, a) -> a && b,  select(b, true, a)  -> a || b,
    //   select(true, b, a)  -> !a || b, select(b, false, a) -> !a && b.
    if cur_ty == Some(&TypeInner::Scalar(Scalar::BOOL))
        && resolved[accept.index()].as_ref() == Some(&TypeInner::Scalar(Scalar::BOOL))
        && resolved[reject.index()].as_ref() == Some(&TypeInner::Scalar(Scalar::BOOL))
    {
        match (
            extract_scalar_bool_const(ctx, exprs, reject),
            extract_scalar_bool_const(ctx, exprs, accept),
        ) {
            (Some(r), Some(a)) => {
                if r == a && pure[condition.index()] {
                    let lit = Literal::Bool(a);
                    if safe_to_become_literal(guard_flags, lit) {
                        return Some(CanonRewrite::Literal(lit, StatBucket::Identity));
                    }
                } else if !r && a && safe_to_redirect_to(guard_flags, condition, exprs, is_const) {
                    return Some(CanonRewrite::Redirect(condition, StatBucket::Identity));
                } else if r && !a {
                    return Some(CanonRewrite::ReplaceExpr(
                        Expression::Unary { op: UnaryOperator::LogicalNot, expr: condition },
                        StatBucket::Identity,
                    ));
                }
            }
            (Some(false), None) if pure[accept.index()] => {
                if exprs_structurally_equal(exprs, pure, condition, accept, 0)
                    && safe_to_redirect_to(guard_flags, condition, exprs, is_const)
                {
                    return Some(CanonRewrite::Redirect(condition, StatBucket::Identity));
                }
                return Some(CanonRewrite::ReplaceExpr(
                    Expression::Binary { op: BinaryOperator::LogicalAnd, left: condition, right: accept },
                    StatBucket::Identity,
                ));
            }
            (None, Some(true)) if pure[reject.index()] => {
                if exprs_structurally_equal(exprs, pure, condition, reject, 0)
                    && safe_to_redirect_to(guard_flags, condition, exprs, is_const)
                {
                    return Some(CanonRewrite::Redirect(condition, StatBucket::Identity));
                }
                return Some(CanonRewrite::ReplaceExpr(
                    Expression::Binary { op: BinaryOperator::LogicalOr, left: condition, right: reject },
                    StatBucket::Identity,
                ));
            }
            (Some(true), None) if pure[accept.index()] => {
                return Some(build_negated_cond_bool_op(
                    BinaryOperator::LogicalOr, condition, accept, exprs, resolved,
                ));
            }
            (None, Some(false)) if pure[reject.index()] => {
                return Some(build_negated_cond_bool_op(
                    BinaryOperator::LogicalAnd, condition, reject, exprs, resolved,
                ));
            }
            _ => {}
        }
    }

    // B2. Shared-arm nested `Select` chains:
    //   select(r, select(r, w, c2), c1) -> select(r, w, c1 && c2)
    //   select(select(r, w, c2), w, c1) -> select(r, w, c1 || c2)
    if let Expression::Select { condition: c2, accept: w, reject: r2 } = exprs[accept]
        && resolved[c2.index()].as_ref() == Some(&TypeInner::Scalar(Scalar::BOOL))
        && pure[c2.index()]
        && exprs_structurally_equal(exprs, pure, reject, r2, 0)
    {
        if exprs_structurally_equal(exprs, pure, condition, c2, 0) {
            return Some(CanonRewrite::ReplaceExpr(
                Expression::Select { condition, accept: w, reject },
                StatBucket::Identity,
            ));
        }
        return Some(CanonRewrite::ReplaceWithHelper {
            helper: Expression::Binary { op: BinaryOperator::LogicalAnd, left: condition, right: c2 },
            payload: OuterPayload::SelectArms { accept: w, reject },
            bucket: StatBucket::Identity,
        });
    }

    if let Expression::Select { condition: c2, accept: w2, reject: r } = exprs[reject]
        && resolved[c2.index()].as_ref() == Some(&TypeInner::Scalar(Scalar::BOOL))
        && pure[c2.index()]
        && exprs_structurally_equal(exprs, pure, accept, w2, 0)
    {
        if exprs_structurally_equal(exprs, pure, condition, c2, 0) {
            return Some(CanonRewrite::ReplaceExpr(
                Expression::Select { condition, accept, reject: r },
                StatBucket::Identity,
            ));
        }
        return Some(CanonRewrite::ReplaceWithHelper {
            helper: Expression::Binary { op: BinaryOperator::LogicalOr, left: condition, right: c2 },
            payload: OuterPayload::SelectArms { accept, reject: r },
            bucket: StatBucket::Identity,
        });
    }

    None
}

fn build_negated_cond_bool_op(
    op: BinaryOperator,
    cond: Handle<Expression>,
    rhs: Handle<Expression>,
    exprs: &Arena<Expression>,
    resolved: &[Option<TypeInner>],
) -> CanonRewrite {
    if let Expression::Unary { op: UnaryOperator::LogicalNot, expr: inner_a } = exprs[cond]
        && resolved[inner_a.index()].as_ref() == Some(&TypeInner::Scalar(Scalar::BOOL))
    {
        return CanonRewrite::ReplaceExpr(
            Expression::Binary { op, left: inner_a, right: rhs },
            StatBucket::Identity,
        );
    }
    CanonRewrite::ReplaceWithHelper {
        helper: Expression::Unary { op: UnaryOperator::LogicalNot, expr: cond },
        payload: OuterPayload::BinaryRight { op, right: rhs },
        bucket: StatBucket::Identity,
    }
}

// ============================================================================
// C. `v_bfi_b32` Masked-Select Recombination & `(m & a) | (~m & a) -> a`
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn try_canonicalize_bfi_and_mask_cancel(
    ctx: &ModuleContext<'_>,
    guard_flags: u16,
    op: BinaryOperator,
    left: Handle<Expression>,
    right: Handle<Expression>,
    cur_ty: Option<&TypeInner>,
    exprs: &Arena<Expression>,
    resolved: &[Option<TypeInner>],
    pure: &[bool],
    is_const: &[bool],
) -> Option<CanonRewrite> {
    if !matches!(op, BinaryOperator::InclusiveOr | BinaryOperator::ExclusiveOr | BinaryOperator::Add) {
        return None;
    }
    let res_ty = cur_ty?;
    let (scalar, is_scalar) = match *res_ty {
        TypeInner::Scalar(s @ (Scalar::U32 | Scalar::I32)) => (s, true),
        TypeInner::Vector { scalar: s @ (Scalar::U32 | Scalar::I32), .. } => (s, false),
        _ => return None,
    };
    if resolved[left.index()].as_ref() != Some(res_ty) || resolved[right.index()].as_ref() != Some(res_ty) {
        return None;
    }

    // C1. `select(0, a, c) op select(b, 0, c) -> select(b, a, c)` (all commuted & `!c` orders).
    if let (
        Expression::Select { condition: c1, accept: a1, reject: r1 },
        Expression::Select { condition: c2, accept: a2, reject: r2 },
    ) = (exprs[left].clone(), exprs[right].clone())
    {
        let same_cond = c1 == c2
            || (pure[c1.index()] && pure[c2.index()] && exprs_structurally_equal(exprs, pure, c1, c2, 0));
        let recombined = if same_cond {
            if is_int_zero_of_type(ctx, exprs, r1, res_ty) && is_int_zero_of_type(ctx, exprs, a2, res_ty) {
                Some((c1, a1, r2))
            } else if is_int_zero_of_type(ctx, exprs, a1, res_ty) && is_int_zero_of_type(ctx, exprs, r2, res_ty) {
                Some((c1, a2, r1))
            } else {
                None
            }
        } else if pure[c1.index()] && pure[c2.index()] {
            if is_logical_not_of(exprs, pure, c2, c1) {
                if is_int_zero_of_type(ctx, exprs, r1, res_ty) && is_int_zero_of_type(ctx, exprs, r2, res_ty) {
                    Some((c1, a1, a2))
                } else if is_int_zero_of_type(ctx, exprs, a1, res_ty) && is_int_zero_of_type(ctx, exprs, a2, res_ty) {
                    Some((c1, r2, r1))
                } else {
                    None
                }
            } else if is_logical_not_of(exprs, pure, c1, c2) {
                if is_int_zero_of_type(ctx, exprs, r1, res_ty) && is_int_zero_of_type(ctx, exprs, r2, res_ty) {
                    Some((c2, a2, a1))
                } else if is_int_zero_of_type(ctx, exprs, a1, res_ty) && is_int_zero_of_type(ctx, exprs, a2, res_ty) {
                    Some((c2, r1, r2))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        if let Some((cond, acc, rej)) = recombined
            && resolved[acc.index()].as_ref() == Some(res_ty)
            && resolved[rej.index()].as_ref() == Some(res_ty)
        {
            return Some(CanonRewrite::ReplaceExpr(
                Expression::Select { condition: cond, accept: acc, reject: rej },
                StatBucket::Identity,
            ));
        }
    }

    // C2. `(m & a) op (~m & a) -> a` strictly for pure scalar `u32` / `i32`.
    if is_scalar
        && pure[left.index()]
        && pure[right.index()]
        && let (
            Expression::Binary { op: BinaryOperator::And, left: l1, right: l2 },
            Expression::Binary { op: BinaryOperator::And, left: r1, right: r2 },
        ) = (&exprs[left], &exprs[right])
    {
        for (m1, v1, m2, v2) in [(*l1, *l2, *r1, *r2), (*l1, *l2, *r2, *r1), (*l2, *l1, *r1, *r2), (*l2, *l1, *r2, *r1)] {
            if exprs_structurally_equal(exprs, pure, v1, v2, 0)
                && is_bitwise_not_pair(ctx, exprs, pure, m1, m2, scalar)
                && resolved[v1.index()].as_ref() == Some(res_ty)
                && safe_to_redirect_to(guard_flags, v1, exprs, is_const)
            {
                return Some(CanonRewrite::Redirect(v1, StatBucket::Identity));
            }
        }
    }

    None
}

// ============================================================================
// D. Integer `min`/`max`/`clamp` Cascades (Strictly Scalar `u32`/`i32`)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn try_canonicalize_int_min_max_clamp(
    ctx: &ModuleContext<'_>,
    guard_flags: u16,
    fun: MathFunction,
    arg: Handle<Expression>,
    arg1: Option<Handle<Expression>>,
    arg2: Option<Handle<Expression>>,
    arg3: Option<Handle<Expression>>,
    cur_ty: Option<&TypeInner>,
    exprs: &Arena<Expression>,
    resolved: &[Option<TypeInner>],
    is_const: &[bool],
) -> Option<CanonRewrite> {
    let res_ty = cur_ty?;
    let scalar = match *res_ty {
        TypeInner::Scalar(s @ (Scalar::U32 | Scalar::I32)) => s,
        _ => return None,
    };

    match (fun, arg1, arg2, arg3) {
        (MathFunction::Min | MathFunction::Max, Some(rhs), None, None) => {
            let is_min = fun == MathFunction::Min;
            let opp_fun = if is_min { MathFunction::Max } else { MathFunction::Min };
            for (inner_h, c2_h) in [(arg, rhs), (rhs, arg)] {
                let Some(c2) = extract_scalar_int_const(ctx, exprs, c2_h, scalar) else { continue; };
                match exprs[inner_h] {
                    // `min(min(x, C1), C2) -> min(x, min(C1, C2))` & `max` dual.
                    Expression::Math { fun: inf, arg: ia, arg1: Some(ib), arg2: None, arg3: None } if inf == fun => {
                        for (x, c1_h) in [(ia, ib), (ib, ia)] {
                            if let Some(c1) = extract_scalar_int_const(ctx, exprs, c1_h, scalar)
                                && resolved[x.index()].as_ref() == Some(res_ty)
                            {
                                let inner_tighter = if is_min { c1.le(c2) } else { c1.ge(c2) };
                                if inner_tighter
                                    && resolved[inner_h.index()].as_ref() == Some(res_ty)
                                    && safe_to_redirect_to(guard_flags, inner_h, exprs, is_const)
                                {
                                    return Some(CanonRewrite::Redirect(inner_h, StatBucket::MathFold));
                                }
                                let bound_h = if inner_tighter { c1_h } else { c2_h };
                                return Some(CanonRewrite::ReplaceExpr(
                                    Expression::Math { fun, arg: x, arg1: Some(bound_h), arg2: None, arg3: None },
                                    StatBucket::MathFold,
                                ));
                            }
                        }
                    }
                    // `min(max(x, lo), hi)` / `max(min(x, hi), lo)` -> `clamp(x, lo, hi)` when `lo <= hi`.
                    Expression::Math { fun: inf, arg: ia, arg1: Some(ib), arg2: None, arg3: None } if inf == opp_fun => {
                        for (x, c1_h) in [(ia, ib), (ib, ia)] {
                            if let Some(c1) = extract_scalar_int_const(ctx, exprs, c1_h, scalar)
                                && resolved[x.index()].as_ref() == Some(res_ty)
                            {
                                let (lo, hi, lo_h, hi_h) = if is_min { (c1, c2, c1_h, c2_h) } else { (c2, c1, c2_h, c1_h) };
                                if lo.le(hi) {
                                    return Some(CanonRewrite::ReplaceExpr(
                                        Expression::Math {
                                            fun: MathFunction::Clamp,
                                            arg: x,
                                            arg1: Some(lo_h),
                                            arg2: Some(hi_h),
                                            arg3: None,
                                        },
                                        StatBucket::MathFold,
                                    ));
                                }
                            }
                        }
                    }
                    // `min(clamp(x, lo, hi1), hi2)` & `max(clamp(x, lo1, hi), lo2)` bound tightening.
                    Expression::Math { fun: MathFunction::Clamp, arg: x, arg1: Some(lo1_h), arg2: Some(hi1_h), arg3: None } => {
                        if let (Some(lo1), Some(hi1)) = (
                            extract_scalar_int_const(ctx, exprs, lo1_h, scalar),
                            extract_scalar_int_const(ctx, exprs, hi1_h, scalar),
                        ) && lo1.le(hi1)
                            && resolved[x.index()].as_ref() == Some(res_ty)
                        {
                            let (ok, redundant, new_lo_h, new_hi_h) = if is_min {
                                (lo1.le(c2), hi1.le(c2), lo1_h, if hi1.le(c2) { hi1_h } else { c2_h })
                            } else {
                                (c2.le(hi1), lo1.ge(c2), if lo1.ge(c2) { lo1_h } else { c2_h }, hi1_h)
                            };
                            if ok {
                                if redundant
                                    && resolved[inner_h.index()].as_ref() == Some(res_ty)
                                    && safe_to_redirect_to(guard_flags, inner_h, exprs, is_const)
                                {
                                    return Some(CanonRewrite::Redirect(inner_h, StatBucket::MathFold));
                                }
                                return Some(CanonRewrite::ReplaceExpr(
                                    Expression::Math {
                                        fun: MathFunction::Clamp,
                                        arg: x,
                                        arg1: Some(new_lo_h),
                                        arg2: Some(new_hi_h),
                                        arg3: None,
                                    },
                                    StatBucket::MathFold,
                                ));
                            }
                        }
                    }
                    _ => {}
                }
            }
            None
        }

        // `clamp(clamp(x, lo1, hi1), lo2, hi2) -> clamp(x, max(lo1, lo2), min(hi1, hi2))`
        (MathFunction::Clamp, Some(lo2_h), Some(hi2_h), None) => {
            let Expression::Math {
                fun: MathFunction::Clamp,
                arg: x,
                arg1: Some(lo1_h),
                arg2: Some(hi1_h),
                arg3: None,
            } = exprs[arg]
            else {
                return None;
            };
            let lo1 = extract_scalar_int_const(ctx, exprs, lo1_h, scalar)?;
            let hi1 = extract_scalar_int_const(ctx, exprs, hi1_h, scalar)?;
            let lo2 = extract_scalar_int_const(ctx, exprs, lo2_h, scalar)?;
            let hi2 = extract_scalar_int_const(ctx, exprs, hi2_h, scalar)?;
            if !lo1.le(hi1) || !lo2.le(hi2) || !lo1.max(lo2).le(hi1.min(hi2)) {
                return None;
            }
            if resolved[x.index()].as_ref() != Some(res_ty) {
                return None;
            }
            if lo1.ge(lo2)
                && hi1.le(hi2)
                && resolved[arg.index()].as_ref() == Some(res_ty)
                && safe_to_redirect_to(guard_flags, arg, exprs, is_const)
            {
                return Some(CanonRewrite::Redirect(arg, StatBucket::MathFold));
            }
            Some(CanonRewrite::ReplaceExpr(
                Expression::Math {
                    fun: MathFunction::Clamp,
                    arg: x,
                    arg1: Some(if lo1.ge(lo2) { lo1_h } else { lo2_h }),
                    arg2: Some(if hi1.le(hi2) { hi1_h } else { hi2_h }),
                    arg3: None,
                },
                StatBucket::MathFold,
            ))
        }

        _ => None,
    }
}

// ============================================================================
// E. Numeric `u32`/`i32` Cast-in-Equality Elimination & Boolean Absorption
// ============================================================================

fn try_canonicalize_int_cast_equality(
    ctx: &ModuleContext<'_>,
    op: BinaryOperator,
    left: Handle<Expression>,
    right: Handle<Expression>,
    exprs: &Arena<Expression>,
    resolved: &[Option<TypeInner>],
) -> Option<CanonRewrite> {
    if !matches!(op, BinaryOperator::Equal | BinaryOperator::NotEqual) {
        return None;
    }

    let unwrap_cast = |h: Handle<Expression>| -> Option<(Handle<Expression>, Scalar)> {
        let Expression::As { expr: orig, kind: dst_kind @ (ScalarKind::Uint | ScalarKind::Sint), convert: Some(4) } = exprs[h] else {
            return None;
        };
        match resolved[orig.index()].as_ref()? {
            TypeInner::Scalar(s @ (Scalar::U32 | Scalar::I32)) if s.kind != dst_kind => Some((orig, *s)),
            _ => None,
        }
    };

    if let (Some((la, ls)), Some((ra, rs))) = (unwrap_cast(left), unwrap_cast(right)) && ls == rs {
        return Some(CanonRewrite::ReplaceExpr(
            Expression::Binary { op, left: la, right: ra },
            StatBucket::Identity,
        ));
    }

    for (cast_h, lit_h) in [(left, right), (right, left)] {
        let Some((orig, orig_s)) = unwrap_cast(cast_h) else { continue; };
        if matches!(exprs[orig], Expression::Literal(_) | Expression::Constant(_)) {
            continue;
        }
        let dst_scalar = if orig_s == Scalar::U32 { Scalar::I32 } else { Scalar::U32 };
        let Some(k) = extract_scalar_int_const(ctx, exprs, lit_h, dst_scalar) else { continue; };
        let converted = match (orig_s, k) {
            (Scalar::U32, IntConst::I32(v)) => Literal::U32(v as u32),
            (Scalar::I32, IntConst::U32(v)) => Literal::I32(v as i32),
            _ => continue,
        };
        return Some(CanonRewrite::ReplaceWithHelper {
            helper: Expression::Literal(converted),
            payload: OuterPayload::BinaryLeft { op, left: orig },
            bucket: StatBucket::Identity,
        });
    }

    None
}

#[allow(clippy::too_many_arguments)]
fn try_canonicalize_bool_binary(
    ctx: &ModuleContext<'_>,
    guard_flags: u16,
    op: BinaryOperator,
    left: Handle<Expression>,
    right: Handle<Expression>,
    cur_ty: Option<&TypeInner>,
    exprs: &Arena<Expression>,
    resolved: &[Option<TypeInner>],
    pure: &[bool],
    is_const: &[bool],
) -> Option<CanonRewrite> {
    let outer_kind = bool_op_kind(op)?;
    if cur_ty != Some(&TypeInner::Scalar(Scalar::BOOL))
        || resolved[left.index()].as_ref() != Some(&TypeInner::Scalar(Scalar::BOOL))
        || resolved[right.index()].as_ref() != Some(&TypeInner::Scalar(Scalar::BOOL))
    {
        return None;
    }

    let l_lit = extract_scalar_bool_const(ctx, exprs, left);
    let r_lit = extract_scalar_bool_const(ctx, exprs, right);
    if let (Some(a), Some(b)) = (l_lit, r_lit) {
        let lit = Literal::Bool(match outer_kind {
            BoolOpKind::And => a && b,
            BoolOpKind::Or => a || b,
        });
        return safe_to_become_literal(guard_flags, lit)
            .then_some(CanonRewrite::Literal(lit, StatBucket::ConstFold));
    }

    let neutral = outer_kind == BoolOpKind::And;
    if r_lit == Some(neutral) && safe_to_redirect_to(guard_flags, left, exprs, is_const) {
        return Some(CanonRewrite::Redirect(left, StatBucket::Identity));
    }
    if l_lit == Some(neutral) && safe_to_redirect_to(guard_flags, right, exprs, is_const) {
        return Some(CanonRewrite::Redirect(right, StatBucket::Identity));
    }
    if (r_lit == Some(!neutral) && pure[left.index()]) || (l_lit == Some(!neutral) && pure[right.index()]) {
        let lit = Literal::Bool(!neutral);
        if safe_to_become_literal(guard_flags, lit) {
            return Some(CanonRewrite::Literal(lit, StatBucket::Identity));
        }
    }

    if !pure[left.index()] || !pure[right.index()] {
        return None;
    }

    if exprs_structurally_equal(exprs, pure, left, right, 0)
        && safe_to_redirect_to(guard_flags, left, exprs, is_const)
    {
        return Some(CanonRewrite::Redirect(left, StatBucket::Identity));
    }
    if is_logical_not_of(exprs, pure, left, right) || is_logical_not_of(exprs, pure, right, left) {
        let lit = Literal::Bool(outer_kind == BoolOpKind::Or);
        if safe_to_become_literal(guard_flags, lit) {
            return Some(CanonRewrite::Literal(lit, StatBucket::Identity));
        }
    }

    // Boolean absorption: `(a && b) && a -> a && b`, `(a && b) || a -> a`,
    // `(a || b) && a -> a`, `(a || b) || a -> a || b` (all commutations).
    for (inner_h, single_h) in [(left, right), (right, left)] {
        let Expression::Binary { op: inner_op, left: ia, right: ib } = exprs[inner_h] else { continue; };
        let Some(inner_kind) = bool_op_kind(inner_op) else { continue; };
        if resolved[ia.index()].as_ref() != Some(&TypeInner::Scalar(Scalar::BOOL))
            || resolved[ib.index()].as_ref() != Some(&TypeInner::Scalar(Scalar::BOOL))
        {
            continue;
        }
        if exprs_structurally_equal(exprs, pure, single_h, ia, 0)
            || exprs_structurally_equal(exprs, pure, single_h, ib, 0)
        {
            let target = if outer_kind == inner_kind { inner_h } else { single_h };
            if safe_to_redirect_to(guard_flags, target, exprs, is_const) {
                return Some(CanonRewrite::Redirect(target, StatBucket::Identity));
            }
        }
    }

    None
}

// ============================================================================
// Topological Arena Rebuild & Unified `Statement::Emit` Rewriting
// ============================================================================

fn rebuild_arena_and_splice_emits(
    func: &mut Function,
    handles: &[Handle<Expression>],
    remap: &[Handle<Expression>],
    inserted_before: &[Vec<Handle<Expression>>],
    dead_emits_trimmed: &mut usize,
) {
    let n = handles.len();
    let total_len = func.expressions.len();
    let mut new_exprs: Arena<Expression> = Arena::new();
    let mut old_to_new: Vec<Option<Handle<Expression>>> = vec![None; total_len];
    let mut emitted_helpers_before: Vec<Vec<Handle<Expression>>> = vec![Vec::new(); n];

    for old_idx in 0..n {
        let old_h = handles[old_idx];
        for &hh in &inserted_before[old_idx] {
            let mut cloned = func.expressions[hh].clone();
            remap_expr_children(&mut cloned, |c| {
                old_to_new[resolve_remap(remap, c).index()]
                    .expect("helper operand must already be mapped in topological order")
            });
            let new_hh = new_exprs.append(cloned, func.expressions.get_span(hh));
            old_to_new[hh.index()] = Some(new_hh);
            if is_emittable_expr(&new_exprs[new_hh]) {
                emitted_helpers_before[old_idx].push(new_hh);
            }
        }

        let mut cloned = func.expressions[old_h].clone();
        remap_expr_children(&mut cloned, |c| {
            old_to_new[resolve_remap(remap, c).index()]
                .expect("expression operand must already be mapped in topological order")
        });
        let new_h = new_exprs.append(cloned, func.expressions.get_span(old_h));
        old_to_new[old_idx] = Some(new_h);
    }

    let final_map = |h: Handle<Expression>| -> Handle<Expression> {
        old_to_new[resolve_remap(remap, h).index()].expect("live handle must exist in rebuilt arena")
    };

    rewrite_block_emits(
        &mut func.body,
        Some(&final_map),
        &mut |range, out, trimmed| {
            for old_h in range {
                if let Some(helpers) = emitted_helpers_before.get(old_h.index()) {
                    out.extend(helpers.iter().copied());
                }
                if let Some(new_h) = old_to_new[old_h.index()] {
                    if is_emittable_expr(&new_exprs[new_h]) {
                        out.push(new_h);
                    } else {
                        *trimmed += 1;
                    }
                }
            }
        },
        dead_emits_trimmed,
    );

    for (_, local) in func.local_variables.iter_mut() {
        if let Some(ref mut init_h) = local.init {
            *init_h = final_map(*init_h);
        }
    }

    let old_named = std::mem::take(&mut func.named_expressions);
    for (old_h, name) in old_named {
        if let Some(new_h) = old_to_new[old_h.index()] && is_emittable_expr(&new_exprs[new_h]) {
            func.named_expressions.insert(new_h, name);
        }
    }

    func.expressions = new_exprs;
}

fn rewrite_block_emits(
    block: &mut Block,
    final_map: Option<&dyn Fn(Handle<Expression>) -> Handle<Expression>>,
    rewrite_emit: &mut impl FnMut(Range<Expression>, &mut Vec<Handle<Expression>>, &mut usize),
    dead_emits_trimmed: &mut usize,
) {
    let old_block = std::mem::replace(block, Block::new());
    let mut new_block = Block::with_capacity(old_block.len());
    let mut surviving = Vec::new();

    for (stmt, span) in old_block.span_into_iter() {
        match stmt {
            Statement::Emit(range) => {
                surviving.clear();
                rewrite_emit(range, &mut surviving, dead_emits_trimmed);
                push_contiguous_emit_runs(&mut new_block, &surviving, span);
            }
            Statement::Block(mut inner) => {
                rewrite_block_emits(&mut inner, final_map, rewrite_emit, dead_emits_trimmed);
                new_block.push(Statement::Block(inner), span);
            }
            Statement::If { condition, mut accept, mut reject } => {
                rewrite_block_emits(&mut accept, final_map, rewrite_emit, dead_emits_trimmed);
                rewrite_block_emits(&mut reject, final_map, rewrite_emit, dead_emits_trimmed);
                new_block.push(
                    Statement::If {
                        condition: final_map.map_or(condition, |m| m(condition)),
                        accept,
                        reject,
                    },
                    span,
                );
            }
            Statement::Switch { selector, cases } => {
                let new_cases: Vec<SwitchCase> = cases
                    .into_iter()
                    .map(|mut c| {
                        rewrite_block_emits(&mut c.body, final_map, rewrite_emit, dead_emits_trimmed);
                        c
                    })
                    .collect();
                new_block.push(
                    Statement::Switch {
                        selector: final_map.map_or(selector, |m| m(selector)),
                        cases: new_cases,
                    },
                    span,
                );
            }
            Statement::Loop { mut body, mut continuing, break_if } => {
                rewrite_block_emits(&mut body, final_map, rewrite_emit, dead_emits_trimmed);
                rewrite_block_emits(&mut continuing, final_map, rewrite_emit, dead_emits_trimmed);
                new_block.push(
                    Statement::Loop {
                        body,
                        continuing,
                        break_if: break_if.map(|b| final_map.map_or(b, |m| m(b))),
                    },
                    span,
                );
            }
            other => {
                if let Some(map_fn) = final_map {
                    let mut tmp = Block::with_capacity(1);
                    tmp.push(other, span);
                    remap_block_exprs(&mut tmp, true, &|h| map_fn(h));
                    if let Some((remapped, remapped_span)) = tmp.span_into_iter().next() {
                        new_block.push(remapped, remapped_span);
                    }
                } else {
                    new_block.push(other, span);
                }
            }
        }
    }

    *block = new_block;
}

fn push_contiguous_emit_runs(new_block: &mut Block, surviving: &[Handle<Expression>], span: Span) {
    let mut i = 0;
    while i < surviving.len() {
        let first = surviving[i];
        let mut last = first;
        i += 1;
        while i < surviving.len() && surviving[i].index() == last.index() + 1 {
            last = surviving[i];
            i += 1;
        }
        new_block.push(Statement::Emit(Range::new_from_bounds(first, last)), span);
    }
}
