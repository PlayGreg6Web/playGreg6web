//! Post-fixpoint bit-exact bounds & wraparound guard optimization pass (`#2419`).
//!
//! 1. **Stage 1 — Overflow-free unsigned wraparound comparison folding (`KnownZeroBits`):**
//!    When `sum = base + k` (`u32`) is provably overflow-free (`(!known_zero[base]).checked_add(k)`
//!    is `Some`, e.g. `base_dword = eff_byte_addr >> 2u` with `known_zero >= 0xC000_0000`), folds
//!    comparisons between `sum` and `base` (and `base + k1` vs `base + k2`) to exact `Literal::Bool`
//!    constants and propagates constant-bool simplifications through `Select`, `LogicalAnd`/`And`,
//!    `LogicalOr`/`InclusiveOr`, `LogicalNot`, and `Statement::If`.
//! 2. **Stage 2 — Exact wraparound-guard collapse (unbounded `base`):**
//!    Applies the 100% bit-exact `u32` identity (for all `base`, `len`, and `k >= 1`):
//!    `((base + k) < len) && ((base + k) >= base) <==> base < (max(len, k) - k)`
//!    on boolean conjunctions (`&&` / bool `&`), `Select` boolean conjunctions (`select(false, b, a)`
//!    and `select(b, false, !a)`), WGSL short-circuit `If` conjunctions, and nested
//!    `select(r, select(r, w, c1), c2)` expressions (zero `max`/`sub` nodes for literal `len`).
//! 3. **Stage 3 — Safe adjacent identical-condition `If` & `Switch` merging:**
//!    Merges consecutive `Statement::If` (identical SSA `condition`) and `Statement::Switch`
//!    (identical SSA `selector`, matching case values, all `fall_through == false`) blocks when
//!    free of control transfers (`Break`/`Continue`/`Return`/`Kill`), barriers,
//!    `WorkGroupUniformLoad`, `Subgroup*`, `Derivative`, and `ImageSample`, safely hoisting pure
//!    intervening expressions / independent local stores and sinking independent non-escaped local
//!    loads / stores, followed by strict emit-order arena reconstruction.

use std::collections::{HashSet, VecDeque};

use naga::{
    Arena, BinaryOperator, Block, Expression, Function, Handle, Literal, LocalVariable,
    MathFunction, Range, RayQueryFunction, Scalar, Span, Statement, SwitchValue, TypeInner,
    UnaryOperator,
};

use super::algebraic::extract_scalar_literal;
use super::compact::compact_live_expressions_and_emits;
use super::dead_branch::fold_dead_branches_and_trim_unreachable;
use super::dead_locals::prune_dead_locals;
use super::dead_stores::eliminate_dead_stores;
use super::dispatch_cfg::block_has_barrier_or_uniform_op;
use super::hoist::convert_diamond_ifs_to_select;
use super::ir_helpers::{
    StmtRef, compute_escaped_locals, compute_local_ptr_origins, expr_is_transitively_pure,
    exprs_same_or_bit_equal_literal, is_emittable_expr, is_pure_expr_node, is_safe_wgsl_f32_literal,
    remap_block_exprs, remap_expr_children, resolve_remap, visit_block_stmt_exprs,
    visit_expr_children,
};
use super::known_bits::compute_known_zero_bits_with_types;
use super::local_forward::forward_local_loads;
use super::simplify::simplify_expressions;
use super::type_infer::{infer_all_expr_types, infer_single_expr_type};
use super::{IrOptStats, ModuleContext};

const MAX_MERGE_SCAN_WINDOW: usize = 32;

/// Run all 3 bit-exact bounds-guard optimization stages on `func`.
pub(super) fn optimize_function_bounds_guards(
    ctx: &ModuleContext<'_>,
    func: &mut Function,
    stats: &mut IrOptStats,
) {
    if func.body.is_empty() || func.expressions.is_empty() {
        return;
    }
    if stage1_fold_overflow_free_wraparound(ctx, func, stats) {
        cleanup_after_bounds_rewrite(ctx, func, stats);
    }
    let s2_expr = stage2_collapse_wraparound_guards(ctx, func, stats);
    let s2_if = collapse_bool_short_circuit_ifs(ctx, func, stats);
    if s2_expr || s2_if {
        cleanup_after_bounds_rewrite(ctx, func, stats);
    }
    if stage3_merge_adjacent_identical_branches(ctx, func, stats) {
        compact_live_expressions_and_emits(func, stats);
    }
}

/// Propagate folded constant bools & collapsed short-circuit conjunctions through local vars,
/// diamond `If -> Select`, `select(false, true, c) -> c`, dead branches, and dead locals.
fn cleanup_after_bounds_rewrite(
    ctx: &ModuleContext<'_>,
    func: &mut Function,
    stats: &mut IrOptStats,
) {
    compact_live_expressions_and_emits(func, stats);
    fold_dead_branches_and_trim_unreachable(ctx, func, stats);
    let _ = collapse_bool_short_circuit_ifs(ctx, func, stats);
    convert_diamond_ifs_to_select(ctx, func, stats);
    simplify_expressions(ctx, func, stats);
    forward_local_loads(ctx, func, stats);
    fold_dead_branches_and_trim_unreachable(ctx, func, stats);
    compact_live_expressions_and_emits(func, stats);
    eliminate_dead_stores(func, stats);
    prune_dead_locals(func, stats);
    compact_live_expressions_and_emits(func, stats);
}

// ============================================================================
// Shared Expression & Const-Eval Helpers
// ============================================================================

#[inline]
fn is_pre_emitted(expr: &Expression) -> bool {
    matches!(
        expr,
        Expression::Literal(_)
            | Expression::Constant(_)
            | Expression::Override(_)
            | Expression::ZeroValue(_)
            | Expression::FunctionArgument(_)
            | Expression::GlobalVariable(_)
            | Expression::LocalVariable(_)
    )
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
            visit_expr_children(expr, |c| all_const &= is_const[c.index()]);
            all_const
        }
        _ => false,
    }
}

#[inline]
fn extract_u32_lit(ctx: &ModuleContext<'_>, expr: &Expression) -> Option<u32> {
    if let Some(Literal::U32(k)) = extract_scalar_literal(ctx, expr) { Some(k) } else { None }
}

#[inline]
fn extract_bool_lit(ctx: &ModuleContext<'_>, expr: &Expression) -> Option<bool> {
    if let Some(Literal::Bool(b)) = extract_scalar_literal(ctx, expr) { Some(b) } else { None }
}

/// Extract `(base, k)` from a scalar `u32` addition `base + k` or `k + base`.
fn extract_u32_add_const(
    ctx: &ModuleContext<'_>,
    exprs: &Arena<Expression>,
    resolved: &[Option<TypeInner>],
    h: Handle<Expression>,
) -> Option<(Handle<Expression>, u32)> {
    let Expression::Binary { op: BinaryOperator::Add, left, right } = exprs[h] else { return None; };
    let u32_ty = Some(&TypeInner::Scalar(Scalar::U32));
    if resolved[left.index()].as_ref() != u32_ty || resolved[right.index()].as_ref() != u32_ty { return None; }
    extract_u32_lit(ctx, &exprs[right])
        .map(|k| (left, k))
        .or_else(|| extract_u32_lit(ctx, &exprs[left]).map(|k| (right, k)))
}

fn grouped_emit_ranges(handles: &[Handle<Expression>]) -> Vec<Range<Expression>> {
    let mut ranges = Vec::new();
    let mut i = 0;
    while i < handles.len() {
        let first = handles[i];
        let mut last = first;
        i += 1;
        while i < handles.len() && handles[i].index() == last.index() + 1 {
            last = handles[i];
            i += 1;
        }
        ranges.push(Range::new_from_bounds(first, last));
    }
    ranges
}

fn append_block(dst: &mut Block, src: Block) {
    for (s, sp) in src.span_into_iter() {
        dst.push(s, sp);
    }
}

fn map_block_emits(block: &mut Block, on_emit: &mut impl FnMut(Range<Expression>, Span, &mut Block)) {
    let old = std::mem::replace(block, Block::new());
    let mut out = Block::with_capacity(old.len());
    for (stmt, span) in old.span_into_iter() {
        match stmt {
            Statement::Emit(range) => on_emit(range, span, &mut out),
            Statement::Block(mut inner) => { map_block_emits(&mut inner, on_emit); out.push(Statement::Block(inner), span); }
            Statement::If { condition, mut accept, mut reject } => {
                map_block_emits(&mut accept, on_emit);
                map_block_emits(&mut reject, on_emit);
                out.push(Statement::If { condition, accept, reject }, span);
            }
            Statement::Switch { selector, mut cases } => {
                for c in &mut cases { map_block_emits(&mut c.body, on_emit); }
                out.push(Statement::Switch { selector, cases }, span);
            }
            Statement::Loop { mut body, mut continuing, break_if } => {
                map_block_emits(&mut body, on_emit);
                map_block_emits(&mut continuing, on_emit);
                out.push(Statement::Loop { body, continuing, break_if }, span);
            }
            other => out.push(other, span),
        }
    }
    *block = out;
}

fn remap_local_inits(func: &mut Function, map: &impl Fn(Handle<Expression>) -> Handle<Expression>) {
    for (_, local) in func.local_variables.iter_mut() {
        if let Some(ref mut init_h) = local.init {
            *init_h = map(*init_h);
        }
    }
}

fn remap_named_expressions(
    func: &mut Function,
    old_to_new: &[Option<Handle<Expression>>],
    new_exprs: &Arena<Expression>,
) {
    let old_named = std::mem::take(&mut func.named_expressions);
    for (old_h, name) in old_named {
        if let Some(new_h) = old_to_new[old_h.index()]
            && is_emittable_expr(&new_exprs[new_h])
        {
            func.named_expressions.insert(new_h, name);
        }
    }
}

fn compute_const_eval_guards(func: &Function, pre_const: &[bool]) -> Vec<bool> {
    use BinaryOperator as BO;
    let n = func.expressions.len();
    let (mut direct, mut prop) = (vec![false; n], vec![false; n]);
    for (_, expr) in func.expressions.iter() {
        match expr {
            Expression::Access { index, .. } => direct[index.index()] = true,
            Expression::As { expr: inner, .. } => {
                direct[inner.index()] = true;
                prop[inner.index()] = true;
            }
            Expression::Binary {
                op: BO::Add | BO::Subtract | BO::Multiply | BO::Divide | BO::Modulo | BO::ShiftLeft | BO::ShiftRight,
                left,
                right,
            } => {
                direct[left.index()] = true;
                direct[right.index()] = true;
            }
            Expression::Math { fun, .. } if !matches!(fun, MathFunction::Min | MathFunction::Max) => {
                visit_expr_children(expr, |c| {
                    direct[c.index()] = true;
                    prop[c.index()] = true;
                });
            }
            _ => {}
        }
    }
    let handles: Vec<Handle<Expression>> = func.expressions.iter().map(|(h, _)| h).collect();
    for h in handles.into_iter().rev() {
        let idx = h.index();
        if !prop[idx] { continue; }
        match &func.expressions[h] {
            Expression::Select { condition, accept, reject }
                if pre_const[accept.index()] && pre_const[reject.index()] =>
            {
                direct[condition.index()] = true;
                prop[condition.index()] = true;
            }
            other if pre_const[idx] && is_pure_expr_node(other) => {
                visit_expr_children(other, |c| {
                    direct[c.index()] = true;
                    prop[c.index()] = true;
                });
            }
            _ => {}
        }
    }
    direct
}

#[inline]
fn safe_to_redirect_expr(
    func: &Function,
    idx: usize,
    target: Handle<Expression>,
    const_guarded: &[bool],
    is_const: &[bool],
) -> bool {
    if !const_guarded[idx] || !is_const[target.index()] {
        return true;
    }
    match func.expressions[target] {
        Expression::Literal(Literal::Bool(_)) => true,
        Expression::Literal(Literal::F32(f)) => is_safe_wgsl_f32_literal(f),
        _ => false,
    }
}

// ============================================================================
// Stage 1: Overflow-Free Unsigned Wraparound Comparison Folding
// ============================================================================

#[inline]
fn eval_u32_cmp(op: BinaryOperator, a: u32, b: u32) -> Option<bool> {
    match op {
        BinaryOperator::Equal => Some(a == b),
        BinaryOperator::NotEqual => Some(a != b),
        BinaryOperator::Less => Some(a < b),
        BinaryOperator::LessEqual => Some(a <= b),
        BinaryOperator::Greater => Some(a > b),
        BinaryOperator::GreaterEqual => Some(a >= b),
        _ => None,
    }
}

fn decompose_overflow_free_u32_add(
    ctx: &ModuleContext<'_>,
    exprs: &Arena<Expression>,
    resolved: &[Option<TypeInner>],
    known_zero: &[u32],
    h: Handle<Expression>,
) -> Option<(Handle<Expression>, u32)> {
    let (base, k) = extract_u32_add_const(ctx, exprs, resolved, h)?;
    (!known_zero[base.index()]).checked_add(k).map(|_| (base, k))
}

fn fold_overflow_free_u32_cmp(
    ctx: &ModuleContext<'_>,
    exprs: &Arena<Expression>,
    resolved: &[Option<TypeInner>],
    known_zero: &[u32],
    op: BinaryOperator,
    left: Handle<Expression>,
    right: Handle<Expression>,
) -> Option<bool> {
    let u32_ty = Some(&TypeInner::Scalar(Scalar::U32));
    if resolved[left.index()].as_ref() != u32_ty || resolved[right.index()].as_ref() != u32_ty {
        return None;
    }
    let l_add = decompose_overflow_free_u32_add(ctx, exprs, resolved, known_zero, left);
    let r_add = decompose_overflow_free_u32_add(ctx, exprs, resolved, known_zero, right);

    if let Some((b, k)) = l_add && b == right {
        return eval_u32_cmp(op, k, 0);
    }
    if let Some((b, k)) = r_add && b == left {
        return eval_u32_cmp(op, 0, k);
    }
    if let (Some((b1, k1)), Some((b2, k2))) = (l_add, r_add) && b1 == b2 {
        return eval_u32_cmp(op, k1, k2);
    }
    None
}

fn stage1_fold_overflow_free_wraparound(
    ctx: &ModuleContext<'_>,
    func: &mut Function,
    stats: &mut IrOptStats,
) -> bool {
    use BinaryOperator as BO;
    let n = func.expressions.len();
    let resolved = infer_all_expr_types(ctx, func);
    let known_bits = compute_known_zero_bits_with_types(ctx, func, &resolved);
    let (mut is_const, mut pure, mut folded_by_s1) = (vec![false; n], vec![false; n], vec![false; n]);
    for (h, expr) in func.expressions.iter() {
        is_const[h.index()] = expr_is_wgsl_const(expr, &is_const);
        pure[h.index()] = expr_is_transitively_pure(expr, &pure);
    }
    let const_guarded = compute_const_eval_guards(func, &is_const);

    let handles: Vec<Handle<Expression>> = func.expressions.iter().map(|(h, _)| h).collect();
    let mut remap: Vec<Handle<Expression>> = handles.clone();
    let (mut any_remapped, mut any_changed) = (false, false);
    let bool_ty = Some(&TypeInner::Scalar(Scalar::BOOL));

    for &h in &handles {
        let idx = h.index();
        remap_expr_children(&mut func.expressions[h], |c| remap[c.index()]);
        is_const[idx] = expr_is_wgsl_const(&func.expressions[h], &is_const);
        pure[idx] = expr_is_transitively_pure(&func.expressions[h], &pure);

        enum Act { BoolLit(bool), Redirect(Handle<Expression>, bool) }
        let redir = |target: Handle<Expression>, is_fold: bool| {
            safe_to_redirect_expr(func, idx, target, &const_guarded, &is_const)
                .then_some(Act::Redirect(target, is_fold))
        };

        let act = match func.expressions[h] {
            Expression::Binary { op, left, right } => {
                if let Some(res) = fold_overflow_free_u32_cmp(
                    ctx, &func.expressions, &resolved, &known_bits.expr_zero, op, left, right,
                ) {
                    (!const_guarded[idx]).then_some(Act::BoolLit(res))
                } else if (folded_by_s1[left.index()] || folded_by_s1[right.index()])
                    && resolved[left.index()].as_ref() == bool_ty
                    && resolved[right.index()].as_ref() == bool_ty
                {
                    let lb = extract_bool_lit(ctx, &func.expressions[left]);
                    let rb = extract_bool_lit(ctx, &func.expressions[right]);
                    match (op, lb, rb) {
                        (BO::LogicalAnd | BO::And, Some(false), _) if pure[right.index()] => (!const_guarded[idx]).then_some(Act::BoolLit(false)),
                        (BO::LogicalAnd | BO::And, _, Some(false)) if pure[left.index()] => (!const_guarded[idx]).then_some(Act::BoolLit(false)),
                        (BO::LogicalAnd | BO::And, Some(true), _) | (BO::LogicalOr | BO::InclusiveOr, Some(false), _)
                        | (BO::Equal, Some(true), None) | (BO::NotEqual, Some(false), None) => redir(right, false),
                        (BO::LogicalAnd | BO::And, _, Some(true)) | (BO::LogicalOr | BO::InclusiveOr, _, Some(false))
                        | (BO::Equal, None, Some(true)) | (BO::NotEqual, None, Some(false)) => redir(left, false),
                        (BO::LogicalOr | BO::InclusiveOr, Some(true), _) if pure[right.index()] => (!const_guarded[idx]).then_some(Act::BoolLit(true)),
                        (BO::LogicalOr | BO::InclusiveOr, _, Some(true)) if pure[left.index()] => (!const_guarded[idx]).then_some(Act::BoolLit(true)),
                        (BO::Equal, Some(a), Some(b)) => (!const_guarded[idx]).then_some(Act::BoolLit(a == b)),
                        (BO::NotEqual, Some(a), Some(b)) => (!const_guarded[idx]).then_some(Act::BoolLit(a != b)),
                        _ => None,
                    }
                } else {
                    None
                }
            }
            Expression::Unary { op: UnaryOperator::LogicalNot, expr: inner } if folded_by_s1[inner.index()] => {
                extract_bool_lit(ctx, &func.expressions[inner]).filter(|_| !const_guarded[idx]).map(|b| Act::BoolLit(!b))
            }
            Expression::Select { condition, accept, reject } if folded_by_s1[condition.index()] => {
                extract_bool_lit(ctx, &func.expressions[condition]).and_then(|b| {
                    let (target, discarded) = if b { (accept, reject) } else { (reject, accept) };
                    pure[discarded.index()].then(|| redir(target, true)).flatten()
                })
            }
            _ => None,
        };

        if let Some(act) = act {
            any_changed = true;
            match act {
                Act::BoolLit(b) => {
                    func.expressions[h] = Expression::Literal(Literal::Bool(b));
                    is_const[idx] = true;
                    pure[idx] = true;
                    folded_by_s1[idx] = true;
                    func.named_expressions.shift_remove(&h);
                    stats.constants_folded += 1;
                }
                Act::Redirect(target, is_fold) => {
                    remap[idx] = target;
                    pure[idx] = pure[target.index()];
                    folded_by_s1[idx] = folded_by_s1[target.index()];
                    any_remapped = true;
                    if is_fold { stats.constants_folded += 1; } else { stats.identities_simplified += 1; }
                }
            }
        }
    }

    if any_remapped {
        let map = |h| resolve_remap(&remap, h);
        remap_block_exprs(&mut func.body, false, &map);
        remap_local_inits(func, &map);
    }
    any_changed
}

// ============================================================================
// Stage 2: Exact Wraparound-Guard Collapse (`base < (max(len, k) - k)`)
// ============================================================================

#[inline]
fn match_u32_lt(exprs: &Arena<Expression>, resolved: &[Option<TypeInner>], h: Handle<Expression>) -> Option<(Handle<Expression>, Handle<Expression>)> {
    let Expression::Binary { op, left, right } = exprs[h] else { return None; };
    let u32_ty = Some(&TypeInner::Scalar(Scalar::U32));
    if resolved[left.index()].as_ref() != u32_ty || resolved[right.index()].as_ref() != u32_ty { return None; }
    match op {
        BinaryOperator::Less => Some((left, right)),
        BinaryOperator::Greater => Some((right, left)),
        _ => None,
    }
}

#[inline]
fn match_u32_nowrap_guard(
    ctx: &ModuleContext<'_>,
    exprs: &Arena<Expression>,
    resolved: &[Option<TypeInner>],
    h: Handle<Expression>,
) -> Option<(Handle<Expression>, Handle<Expression>, u32)> {
    let Expression::Binary { op, left, right } = exprs[h] else { return None; };
    let u32_ty = Some(&TypeInner::Scalar(Scalar::U32));
    if resolved[left.index()].as_ref() != u32_ty || resolved[right.index()].as_ref() != u32_ty { return None; }
    let (sum, base_cand) = match op {
        BinaryOperator::GreaterEqual => (left, right),
        BinaryOperator::LessEqual => (right, left),
        _ => return None,
    };
    let (base, k) = extract_u32_add_const(ctx, exprs, resolved, sum)?;
    (k >= 1 && base == base_cand).then_some((sum, base, k))
}

fn match_wrap_guard_pair(
    ctx: &ModuleContext<'_>,
    exprs: &Arena<Expression>,
    resolved: &[Option<TypeInner>],
    c1: Handle<Expression>,
    c2: Handle<Expression>,
) -> Option<(Handle<Expression>, Handle<Expression>, u32)> {
    for (lt_cand, nw_cand) in [(c1, c2), (c2, c1)] {
        if let Some((sum_lt, len)) = match_u32_lt(exprs, resolved, lt_cand)
            && let Some((sum_nw, base, k)) = match_u32_nowrap_guard(ctx, exprs, resolved, nw_cand)
            && (sum_lt == sum_nw
                || extract_u32_add_const(ctx, exprs, resolved, sum_lt) == Some((base, k)))
        {
            return Some((base, len, k));
        }
    }
    None
}

/// Match `(!neg_c1) && c2` as a wraparound guard pair (handles `select(c2, false, neg_c1)` and
/// inverted short-circuit `if (neg_c1) { lv = false; } else { lv = c2; }`).
fn match_wrap_guard_pair_with_neg1(
    ctx: &ModuleContext<'_>,
    exprs: &Arena<Expression>,
    resolved: &[Option<TypeInner>],
    neg_c1: Handle<Expression>,
    c2: Handle<Expression>,
) -> Option<(Handle<Expression>, Handle<Expression>, u32)> {
    match exprs[neg_c1] {
        Expression::Unary { op: UnaryOperator::LogicalNot, expr: orig } => {
            match_wrap_guard_pair(ctx, exprs, resolved, orig, c2)
        }
        Expression::Binary { op, left, right } => {
            let u32_ty = Some(&TypeInner::Scalar(Scalar::U32));
            if resolved[left.index()].as_ref() != u32_ty
                || resolved[right.index()].as_ref() != u32_ty
            {
                return None;
            }
            // `!(sum >= len)` == `sum < len` paired with `c2 == (sum >= base)`
            if let Some((sum_lt, len)) = match op {
                BinaryOperator::GreaterEqual => Some((left, right)),
                BinaryOperator::LessEqual => Some((right, left)),
                _ => None,
            } && let Some((sum_nw, base, k)) = match_u32_nowrap_guard(ctx, exprs, resolved, c2)
                && (sum_lt == sum_nw
                    || extract_u32_add_const(ctx, exprs, resolved, sum_lt) == Some((base, k)))
            {
                return Some((base, len, k));
            }
            // `!(sum < base)` == `sum >= base` paired with `c2 == (sum < len)`
            if let Some((sum_nw, base_cand)) = match op {
                BinaryOperator::Less => Some((left, right)),
                BinaryOperator::Greater => Some((right, left)),
                _ => None,
            } && let Some((base, k)) = extract_u32_add_const(ctx, exprs, resolved, sum_nw)
                && k >= 1
                && base == base_cand
                && let Some((sum_lt, len)) = match_u32_lt(exprs, resolved, c2)
                && (sum_lt == sum_nw
                    || extract_u32_add_const(ctx, exprs, resolved, sum_lt) == Some((base, k)))
            {
                return Some((base, len, k));
            }
            None
        }
        _ => None,
    }
}

#[inline]
fn same_select_reject(
    ctx: &ModuleContext<'_>,
    exprs: &Arena<Expression>,
    a: Handle<Expression>,
    b: Handle<Expression>,
) -> bool {
    if exprs_same_or_bit_equal_literal(exprs, a, b) {
        return true;
    }
    match (
        extract_scalar_literal(ctx, &exprs[a]),
        extract_scalar_literal(ctx, &exprs[b]),
    ) {
        (Some(Literal::U32(x)), Some(Literal::U32(y))) => x == y,
        (Some(Literal::I32(x)), Some(Literal::I32(y))) => x == y,
        (Some(Literal::Bool(x)), Some(Literal::Bool(y))) => x == y,
        _ => false,
    }
}

struct Stage2Builder<'a> {
    ctx: &'a ModuleContext<'a>,
    func: &'a mut Function,
    remap: Vec<Handle<Expression>>,
    resolved: Vec<Option<TypeInner>>,
    is_const: Vec<bool>,
    inserted_before: Vec<Vec<Handle<Expression>>>,
    any_inserted: bool,
    any_remapped: bool,
    any_changed: bool,
}

impl Stage2Builder<'_> {
    fn push_helper(&mut self, parent_idx: usize, span: Span, expr: Expression) -> Handle<Expression> {
        let hh = self.func.expressions.append(expr, span);
        self.remap.push(hh);
        let ty =
            infer_single_expr_type(self.ctx, self.func, &self.resolved, &self.func.expressions[hh]);
        self.resolved.push(ty);
        let c = expr_is_wgsl_const(&self.func.expressions[hh], &self.is_const);
        self.is_const.push(c);
        self.inserted_before[parent_idx].push(hh);
        self.any_inserted = true;
        hh
    }

    fn emit_saturating_bound(&mut self, parent_idx: usize, span: Span, len: Handle<Expression>, k: u32) -> Handle<Expression> {
        if let Some(len_lit) = extract_u32_lit(self.ctx, &self.func.expressions[len]) {
            return self.push_helper(parent_idx, span, Expression::Literal(Literal::U32(len_lit.saturating_sub(k))));
        }
        let k_lit = self.push_helper(parent_idx, span, Expression::Literal(Literal::U32(k)));
        let clamped = self.push_helper(
            parent_idx,
            span,
            Expression::Math { fun: MathFunction::Max, arg: len, arg1: Some(k_lit), arg2: None, arg3: None },
        );
        self.push_helper(parent_idx, span, Expression::Binary { op: BinaryOperator::Subtract, left: clamped, right: k_lit })
    }
}

fn stage2_collapse_wraparound_guards(
    ctx: &ModuleContext<'_>,
    func: &mut Function,
    stats: &mut IrOptStats,
) -> bool {
    let n = func.expressions.len();
    let resolved = infer_all_expr_types(ctx, func);
    let mut is_const = vec![false; n];
    for (h, expr) in func.expressions.iter() {
        is_const[h.index()] = expr_is_wgsl_const(expr, &is_const);
    }
    let const_guarded = compute_const_eval_guards(func, &is_const);
    let mut emitted = vec![false; n];
    visit_block_stmt_exprs(&func.body, false, |r| {
        if let StmtRef::Emit(range) = r {
            for h in range {
                if let Some(slot) = emitted.get_mut(h.index()) {
                    *slot = true;
                }
            }
        }
    });
    let handles: Vec<Handle<Expression>> = func.expressions.iter().map(|(h, _)| h).collect();

    let mut b = Stage2Builder {
        ctx,
        func,
        remap: handles.clone(),
        resolved,
        is_const,
        inserted_before: vec![Vec::new(); n],
        any_inserted: false,
        any_remapped: false,
        any_changed: false,
    };
    let bool_ty = Some(&TypeInner::Scalar(Scalar::BOOL));

    for &h in &handles {
        let idx = h.index();
        remap_expr_children(&mut b.func.expressions[h], |c| b.remap[c.index()]);
        b.is_const[idx] = expr_is_wgsl_const(&b.func.expressions[h], &b.is_const);
        if !emitted[idx] {
            continue;
        }

        let matched = match b.func.expressions[h] {
            Expression::Binary { op: BinaryOperator::LogicalAnd | BinaryOperator::And, left, right }
                if b.resolved[idx].as_ref() == bool_ty
                    && b.resolved[left.index()].as_ref() == bool_ty
                    && b.resolved[right.index()].as_ref() == bool_ty =>
            {
                match_wrap_guard_pair(b.ctx, &b.func.expressions, &b.resolved, left, right)
                    .map(|(base, len, k)| (base, len, k, None))
            }
            Expression::Select { condition: c_outer, accept: acc, reject: r_outer }
                if b.resolved[c_outer.index()].as_ref() == bool_ty =>
            {
                let is_bool_res = b.resolved[idx].as_ref() == bool_ty;
                if is_bool_res
                    && extract_bool_lit(b.ctx, &b.func.expressions[r_outer]) == Some(false)
                    && b.resolved[acc.index()].as_ref() == bool_ty
                {
                    match_wrap_guard_pair(b.ctx, &b.func.expressions, &b.resolved, c_outer, acc)
                        .map(|(base, len, k)| (base, len, k, None))
                } else if is_bool_res
                    && extract_bool_lit(b.ctx, &b.func.expressions[acc]) == Some(false)
                    && b.resolved[r_outer.index()].as_ref() == bool_ty
                {
                    match_wrap_guard_pair_with_neg1(b.ctx, &b.func.expressions, &b.resolved, c_outer, r_outer)
                        .map(|(base, len, k)| (base, len, k, None))
                } else if let Expression::Select { condition: c_inner, accept: w, reject: r_inner } =
                    b.func.expressions[acc]
                    && b.resolved[c_inner.index()].as_ref() == bool_ty
                    && same_select_reject(b.ctx, &b.func.expressions, r_outer, r_inner)
                {
                    match_wrap_guard_pair(b.ctx, &b.func.expressions, &b.resolved, c_outer, c_inner)
                        .map(|(base, len, k)| (base, len, k, Some((w, r_outer))))
                } else {
                    None
                }
            }
            _ => None,
        };

        let Some((base, len, k, select_arms)) = matched else {
            continue;
        };

        let span = b.func.expressions.get_span(h);
        let always_false =
            extract_u32_lit(b.ctx, &b.func.expressions[len]).is_some_and(|n_lit| n_lit <= k);

        match select_arms {
            None if always_false && !const_guarded[idx] => {
                b.func.expressions[h] = Expression::Literal(Literal::Bool(false));
                b.is_const[idx] = true;
                b.func.named_expressions.shift_remove(&h);
                stats.constants_folded += 1;
                b.any_changed = true;
            }
            Some((_, reject))
                if always_false
                    && safe_to_redirect_expr(b.func, idx, reject, &const_guarded, &b.is_const) =>
            {
                b.remap[idx] = reject;
                b.any_remapped = true;
                stats.constants_folded += 1;
                b.any_changed = true;
            }
            arms => {
                let bound = b.emit_saturating_bound(idx, span, len, k);
                let cmp_expr = Expression::Binary { op: BinaryOperator::Less, left: base, right: bound };
                b.func.expressions[h] = match arms {
                    None => cmp_expr,
                    Some((accept, reject)) => {
                        let new_cond = b.push_helper(idx, span, cmp_expr);
                        Expression::Select { condition: new_cond, accept, reject }
                    }
                };
                b.is_const[idx] = expr_is_wgsl_const(&b.func.expressions[h], &b.is_const);
                b.func.named_expressions.shift_remove(&h);
                stats.identities_simplified += 1;
                b.any_changed = true;
            }
        }
    }

    let Stage2Builder {
        func, remap, inserted_before, any_inserted, any_remapped, any_changed, ..
    } = b;

    if any_inserted {
        let mut new_exprs: Arena<Expression> = Arena::new();
        let mut old_to_new: Vec<Option<Handle<Expression>>> = vec![None; func.expressions.len()];
        let mut helpers_before: Vec<Vec<Handle<Expression>>> = vec![Vec::new(); n];

        for old_idx in 0..n {
            for &hh in &inserted_before[old_idx] {
                let mut cloned = func.expressions[hh].clone();
                remap_expr_children(&mut cloned, |c| old_to_new[resolve_remap(&remap, c).index()].expect("helper operand mapped"));
                let new_hh = new_exprs.append(cloned, func.expressions.get_span(hh));
                old_to_new[hh.index()] = Some(new_hh);
                if is_emittable_expr(&new_exprs[new_hh]) { helpers_before[old_idx].push(new_hh); }
            }
            let old_h = handles[old_idx];
            let mut cloned = func.expressions[old_h].clone();
            remap_expr_children(&mut cloned, |c| old_to_new[resolve_remap(&remap, c).index()].expect("operand mapped"));
            old_to_new[old_idx] = Some(new_exprs.append(cloned, func.expressions.get_span(old_h)));
        }

        let final_map = |h: Handle<Expression>| old_to_new[resolve_remap(&remap, h).index()].expect("live handle must exist");
        map_block_emits(&mut func.body, &mut |range, span, out| {
            let mut surviving = Vec::new();
            for old_h in range {
                if let Some(hs) = helpers_before.get(old_h.index()) { surviving.extend(hs.iter().copied()); }
                if let Some(new_h) = old_to_new[old_h.index()] {
                    if is_emittable_expr(&new_exprs[new_h]) { surviving.push(new_h); } else { stats.dead_emits_trimmed += 1; }
                }
            }
            for r in grouped_emit_ranges(&surviving) { out.push(Statement::Emit(r), span); }
        });
        remap_block_exprs(&mut func.body, true, &final_map);
        remap_local_inits(func, &final_map);
        remap_named_expressions(func, &old_to_new, &new_exprs);
        func.expressions = new_exprs;
    } else if any_remapped {
        let map = |h| resolve_remap(&remap, h);
        remap_block_exprs(&mut func.body, false, &map);
        remap_local_inits(func, &map);
    }
    any_changed
}

/// Append `base < (max(len, k) - k)` (or `base < (n - k)` for literal `len = n > k`) to `exprs`.
/// Returns `None` when `len` is a literal `<= k` (provably always `false`), else `Some((cond, emit_range))`.
fn append_wrap_collapsed_cond(
    ctx: &ModuleContext<'_>,
    exprs: &mut Arena<Expression>,
    span: Span,
    base: Handle<Expression>,
    len: Handle<Expression>,
    k: u32,
) -> Option<(Handle<Expression>, Range<Expression>)> {
    if let Some(n_lit) = extract_u32_lit(ctx, &exprs[len]) {
        let bound_val = n_lit.saturating_sub(k);
        if bound_val == 0 {
            return None;
        }
        let b_lit = exprs.append(Expression::Literal(Literal::U32(bound_val)), span);
        let cond = exprs.append(
            Expression::Binary { op: BinaryOperator::Less, left: base, right: b_lit },
            span,
        );
        return Some((cond, Range::new_from_bounds(cond, cond)));
    }
    let k_lit = exprs.append(Expression::Literal(Literal::U32(k)), span);
    let clamped = exprs.append(
        Expression::Math { fun: MathFunction::Max, arg: len, arg1: Some(k_lit), arg2: None, arg3: None },
        span,
    );
    let bound = exprs.append(
        Expression::Binary { op: BinaryOperator::Subtract, left: clamped, right: k_lit },
        span,
    );
    let cond = exprs.append(
        Expression::Binary { op: BinaryOperator::Less, left: base, right: bound },
        span,
    );
    Some((cond, Range::new_from_bounds(clamped, cond)))
}

/// Collapse Naga WGSL short-circuit `&&` `Statement::If` forms (both 2-sided `else { lv = false; }`
/// and 1-sided `if (c1) { lv = rhs; }` when `lv` is provably `false` on entry):
/// - `rhs == true` -> `lv = c1`
/// - `rhs == false` -> `lv = false`
/// - `{c1, rhs}` is a wraparound guard pair -> `lv = base < (max(len, k) - k)` (or `false`).
fn collapse_bool_short_circuit_ifs(
    ctx: &ModuleContext<'_>,
    func: &mut Function,
    stats: &mut IrOptStats,
) -> bool {
    let resolved = infer_all_expr_types(ctx, func);
    let local_origins = compute_local_ptr_origins(func);
    let escaped_locals = compute_escaped_locals(func, &local_origins);

    // Count total stores per local so we can soundly recognize single-store false-initialized
    // WGSL short-circuit bool locals whose `else { lv = false; }` was pruned by `local_forward`.
    let mut store_counts = vec![0usize; func.local_variables.len()];
    fn count_stores(block: &Block, origins: &[Option<Handle<LocalVariable>>], counts: &mut [usize]) {
        for stmt in block.iter() {
            match stmt {
                Statement::Store { pointer, .. } => {
                    if let Some(lv) = origins[pointer.index()] { counts[lv.index()] += 1; }
                }
                Statement::Block(inner) => count_stores(inner, origins, counts),
                Statement::If { accept, reject, .. } => { count_stores(accept, origins, counts); count_stores(reject, origins, counts); }
                Statement::Switch { cases, .. } => for c in cases { count_stores(&c.body, origins, counts); },
                Statement::Loop { body, continuing, .. } => { count_stores(body, origins, counts); count_stores(continuing, origins, counts); }
                _ => {}
            }
        }
    }
    count_stores(&func.body, &local_origins, &mut store_counts);

    let false_init_single_store: Vec<bool> = func
        .local_variables
        .iter()
        .map(|(lv, local)| {
            !escaped_locals.contains(&lv)
                && store_counts[lv.index()] == 1
                && ctx.types[local.ty].inner == TypeInner::Scalar(Scalar::BOOL)
                && local.init.is_none_or(|h| extract_bool_lit(ctx, &func.expressions[h]) == Some(false))
        })
        .collect();

    fn match_false_store(
        ctx: &ModuleContext<'_>,
        exprs: &Arena<Expression>,
        escaped: &HashSet<Handle<LocalVariable>>,
        block: &Block,
    ) -> Option<(Handle<LocalVariable>, Handle<Expression>, Handle<Expression>)> {
        if block.len() != 1 { return None; }
        let Statement::Store { pointer, value } = block[0] else { return None; };
        let Expression::LocalVariable(lv) = exprs[pointer] else { return None; };
        (!escaped.contains(&lv) && extract_bool_lit(ctx, &exprs[value]) == Some(false))
            .then_some((lv, pointer, value))
    }

    fn match_pure_local_store(
        exprs: &Arena<Expression>,
        escaped: &HashSet<Handle<LocalVariable>>,
        block: &Block,
    ) -> Option<(Handle<LocalVariable>, Handle<Expression>, Handle<Expression>, HashSet<Handle<Expression>>)> {
        let Statement::Store { pointer, value } = *block.last()? else { return None; };
        let Expression::LocalVariable(lv) = exprs[pointer] else { return None; };
        if escaped.contains(&lv) { return None; }
        let mut emitted = HashSet::new();
        for stmt in block.iter().take(block.len() - 1) {
            let Statement::Emit(range) = stmt else { return None; };
            for h in range.clone() {
                if !is_pure_expr_node(&exprs[h]) { return None; }
                emitted.insert(h);
            }
        }
        Some((lv, pointer, value, emitted))
    }

    struct ScCtx<'a> {
        ctx: &'a ModuleContext<'a>,
        resolved: &'a [Option<TypeInner>],
        escaped: &'a HashSet<Handle<LocalVariable>>,
        false_init_single_store: &'a [bool],
    }
    impl ScCtx<'_> {
        fn walk(&self, block: &mut Block, in_loop: bool, exprs: &mut Arena<Expression>, stats: &mut IrOptStats) -> bool {
            let mut changed = false;
            let old = std::mem::replace(block, Block::new());
            let mut out = Block::with_capacity(old.len());
            let mut prev_false_store_lv: Option<Handle<LocalVariable>> = None;

            for (stmt, span) in old.span_into_iter() {
                match stmt {
                    Statement::If { condition, mut accept, mut reject } => {
                        enum ScRewrite {
                            StoreExpr(Handle<Expression>, Handle<Expression>),
                            WrapGuard(Handle<Expression>, Handle<Expression>, Handle<Expression>, u32),
                        }
                        let mut rew = None;
                        if let Some((lv, ptr_a, rhs, em)) = match_pure_local_store(exprs, self.escaped, &accept) {
                            let reject_is_false = match_false_store(self.ctx, exprs, self.escaped, &reject)
                                .is_some_and(|(rlv, _, _)| rlv == lv)
                                || (reject.is_empty()
                                    && (prev_false_store_lv == Some(lv)
                                        || (!in_loop && self.false_init_single_store[lv.index()])));
                            if reject_is_false {
                                if let Some(b) = extract_bool_lit(self.ctx, &exprs[rhs]) {
                                    rew = Some(ScRewrite::StoreExpr(ptr_a, if b { condition } else { rhs }));
                                } else if let Some((base, len, k)) =
                                    match_wrap_guard_pair(self.ctx, exprs, self.resolved, condition, rhs)
                                    && !em.contains(&base)
                                    && !em.contains(&len)
                                {
                                    rew = Some(ScRewrite::WrapGuard(ptr_a, base, len, k));
                                }
                            }
                        }
                        if rew.is_none()
                            && let Some((lv, ptr_f, _)) = match_false_store(self.ctx, exprs, self.escaped, &accept)
                            && let Some((rlv, _, rhs, em)) = match_pure_local_store(exprs, self.escaped, &reject)
                            && rlv == lv
                            && let Some((base, len, k)) =
                                match_wrap_guard_pair_with_neg1(self.ctx, exprs, self.resolved, condition, rhs)
                            && !em.contains(&base)
                            && !em.contains(&len)
                        {
                            rew = Some(ScRewrite::WrapGuard(ptr_f, base, len, k));
                        }

                        prev_false_store_lv = None;
                        match rew {
                            Some(ScRewrite::StoreExpr(ptr, val)) => {
                                changed = true;
                                out.push(Statement::Store { pointer: ptr, value: val }, span);
                                stats.dead_branches_folded += 1;
                            }
                            Some(ScRewrite::WrapGuard(ptr, base, len, k)) => {
                                changed = true;
                                if let Some((cond_h, emit_r)) =
                                    append_wrap_collapsed_cond(self.ctx, exprs, span, base, len, k)
                                {
                                    out.push(Statement::Emit(emit_r), span);
                                    out.push(Statement::Store { pointer: ptr, value: cond_h }, span);
                                    stats.identities_simplified += 1;
                                } else {
                                    let f_lit = exprs.append(Expression::Literal(Literal::Bool(false)), span);
                                    out.push(Statement::Store { pointer: ptr, value: f_lit }, span);
                                    stats.constants_folded += 1;
                                }
                            }
                            None => {
                                changed |= self.walk(&mut accept, in_loop, exprs, stats)
                                    | self.walk(&mut reject, in_loop, exprs, stats);
                                out.push(Statement::If { condition, accept, reject }, span);
                            }
                        }
                    }
                    Statement::Store { pointer, value } => {
                        prev_false_store_lv = match exprs[pointer] {
                            Expression::LocalVariable(lv)
                                if !self.escaped.contains(&lv)
                                    && extract_bool_lit(self.ctx, &exprs[value]) == Some(false) =>
                            {
                                Some(lv)
                            }
                            _ => None,
                        };
                        out.push(Statement::Store { pointer, value }, span);
                    }
                    Statement::Emit(range) => {
                        out.push(Statement::Emit(range), span);
                    }
                    Statement::Block(mut inner) => {
                        prev_false_store_lv = None;
                        changed |= self.walk(&mut inner, in_loop, exprs, stats);
                        out.push(Statement::Block(inner), span);
                    }
                    Statement::Switch { selector, mut cases } => {
                        prev_false_store_lv = None;
                        for c in &mut cases { changed |= self.walk(&mut c.body, in_loop, exprs, stats); }
                        out.push(Statement::Switch { selector, cases }, span);
                    }
                    Statement::Loop { mut body, mut continuing, break_if } => {
                        prev_false_store_lv = None;
                        changed |= self.walk(&mut body, true, exprs, stats)
                            | self.walk(&mut continuing, true, exprs, stats);
                        out.push(Statement::Loop { body, continuing, break_if }, span);
                    }
                    other => {
                        prev_false_store_lv = None;
                        out.push(other, span);
                    }
                }
            }
            *block = out;
            changed
        }
    }

    let sc = ScCtx { ctx, resolved: &resolved, escaped: &escaped_locals, false_init_single_store: &false_init_single_store };
    let mut body = std::mem::take(&mut func.body);
    let changed = sc.walk(&mut body, false, &mut func.expressions, stats);
    func.body = body;
    if changed {
        rebuild_expressions_in_emit_order(func);
    }
    changed
}

// ============================================================================
// Stage 3: Safe Adjacent Identical-Condition `If` & `Switch` Merging
// ============================================================================

fn block_has_control_transfer(block: &Block) -> bool {
    block.iter().any(|stmt| match stmt {
        Statement::Break | Statement::Continue | Statement::Return { .. } | Statement::Kill => true,
        Statement::Block(inner) => block_has_control_transfer(inner),
        Statement::If { accept, reject, .. } => {
            block_has_control_transfer(accept) || block_has_control_transfer(reject)
        }
        Statement::Switch { cases, .. } => cases.iter().any(|c| block_has_control_transfer(&c.body)),
        Statement::Loop { body, continuing, .. } => {
            block_has_control_transfer(body) || block_has_control_transfer(continuing)
        }
        _ => false,
    })
}

fn block_has_barrier_uniform_or_sample(
    block: &Block,
    exprs: &Arena<Expression>,
    func_has_barrier: &[bool],
) -> bool {
    if block_has_barrier_or_uniform_op(block, exprs, func_has_barrier) {
        return true;
    }
    let mut found = false;
    visit_block_stmt_exprs(block, false, |r| {
        if !found
            && let StmtRef::Emit(range) = r
        {
            found = range
                .into_iter()
                .any(|h| matches!(exprs.try_get(h), Ok(Expression::ImageSample { .. })));
        }
    });
    found
}

#[inline]
fn switch_values_equal(a: SwitchValue, b: SwitchValue) -> bool {
    match (a, b) {
        (SwitchValue::I32(x), SwitchValue::I32(y)) => x == y,
        (SwitchValue::U32(x), SwitchValue::U32(y)) => x == y,
        (SwitchValue::Default, SwitchValue::Default) => true,
        _ => false,
    }
}

fn stmt_is_mergeable_first(
    stmt: &Statement,
    exprs: &Arena<Expression>,
    func_has_barrier: &[bool],
) -> bool {
    match stmt {
        Statement::If { accept, reject, .. } => {
            !block_has_control_transfer(accept)
                && !block_has_control_transfer(reject)
                && !block_has_barrier_uniform_or_sample(accept, exprs, func_has_barrier)
                && !block_has_barrier_uniform_or_sample(reject, exprs, func_has_barrier)
        }
        Statement::Switch { cases, .. } => {
            !cases.is_empty()
                && cases.iter().all(|c| {
                    !c.fall_through
                        && !block_has_control_transfer(&c.body)
                        && !block_has_barrier_uniform_or_sample(&c.body, exprs, func_has_barrier)
                })
        }
        _ => false,
    }
}

fn stmt_matches_merge_second(
    first: &Statement,
    second: &Statement,
    exprs: &Arena<Expression>,
    func_has_barrier: &[bool],
) -> bool {
    match (first, second) {
        (
            Statement::If { condition: c1, .. },
            Statement::If { condition: c2, accept: a2, reject: r2 },
        ) => {
            c1 == c2
                && !block_has_barrier_uniform_or_sample(a2, exprs, func_has_barrier)
                && !block_has_barrier_uniform_or_sample(r2, exprs, func_has_barrier)
        }
        (
            Statement::Switch { selector: s1, cases: c1 },
            Statement::Switch { selector: s2, cases: c2 },
        ) => {
            s1 == s2
                && c1.len() == c2.len()
                && c1.iter().zip(c2.iter()).all(|(a, b)| {
                    switch_values_equal(a.value, b.value)
                        && !b.fall_through
                        && !block_has_barrier_uniform_or_sample(&b.body, exprs, func_has_barrier)
                })
        }
        _ => false,
    }
}

#[derive(Default)]
struct StmtSideInfo {
    reads: HashSet<Handle<LocalVariable>>,
    writes: HashSet<Handle<LocalVariable>>,
    emitted: HashSet<Handle<Expression>>,
    used_exprs: HashSet<Handle<Expression>>,
}

fn collect_block_side_info(
    block: &Block,
    exprs: &Arena<Expression>,
    local_origins: &[Option<Handle<LocalVariable>>],
    info: &mut StmtSideInfo,
) {
    visit_block_stmt_exprs(block, false, |r| match r {
        StmtRef::Expr(h) => {
            info.used_exprs.insert(h);
        }
        StmtRef::Emit(range) => {
            for h in range {
                info.emitted.insert(h);
                if let Ok(expr) = exprs.try_get(h) {
                    if let Expression::Load { pointer } = *expr
                        && let Some(lv) = local_origins[pointer.index()]
                    {
                        info.reads.insert(lv);
                    }
                    visit_expr_children(expr, |c| {
                        info.used_exprs.insert(c);
                    });
                }
            }
        }
        StmtRef::Call(_) => {}
    });
    fn walk_writes(block: &Block, origins: &[Option<Handle<LocalVariable>>], info: &mut StmtSideInfo) {
        for stmt in block.iter() {
            match stmt {
                Statement::Store { pointer, .. } => {
                    if let Some(lv) = origins[pointer.index()] { info.writes.insert(lv); }
                }
                Statement::Call { result: Some(r), .. }
                | Statement::Atomic { result: Some(r), .. }
                | Statement::WorkGroupUniformLoad { result: r, .. }
                | Statement::RayQuery { fun: RayQueryFunction::Proceed { result: r }, .. }
                | Statement::SubgroupBallot { result: r, .. }
                | Statement::SubgroupCollectiveOperation { result: r, .. }
                | Statement::SubgroupGather { result: r, .. } => { info.emitted.insert(*r); }
                Statement::Block(inner) => walk_writes(inner, origins, info),
                Statement::If { accept, reject, .. } => { walk_writes(accept, origins, info); walk_writes(reject, origins, info); }
                Statement::Switch { cases, .. } => for c in cases { walk_writes(&c.body, origins, info); },
                Statement::Loop { body, continuing, .. } => { walk_writes(body, origins, info); walk_writes(continuing, origins, info); }
                _ => {}
            }
        }
    }
    walk_writes(block, local_origins, info);
}

fn collect_branch_stmt_side_info(
    stmt: &Statement,
    exprs: &Arena<Expression>,
    local_origins: &[Option<Handle<LocalVariable>>],
) -> StmtSideInfo {
    let mut info = StmtSideInfo::default();
    match stmt {
        Statement::If { condition, accept, reject } => {
            info.used_exprs.insert(*condition);
            collect_block_side_info(accept, exprs, local_origins, &mut info);
            collect_block_side_info(reject, exprs, local_origins, &mut info);
        }
        Statement::Switch { selector, cases } => {
            info.used_exprs.insert(*selector);
            for c in cases {
                collect_block_side_info(&c.body, exprs, local_origins, &mut info);
            }
        }
        _ => {}
    }
    info
}

fn merge_second_into_first(first: &mut Statement, second: Statement) {
    match (first, second) {
        (
            Statement::If { accept: a1, reject: r1, .. },
            Statement::If { accept: a2, reject: r2, .. },
        ) => {
            append_block(a1, a2);
            append_block(r1, r2);
        }
        (Statement::Switch { cases: c1, .. }, Statement::Switch { cases: c2, .. }) => {
            for (k1, k2) in c1.iter_mut().zip(c2.into_iter()) {
                append_block(&mut k1.body, k2.body);
            }
        }
        _ => unreachable!("merge_second_into_first called on mismatched statements"),
    }
}

struct MergeCtx<'a> {
    exprs: &'a Arena<Expression>,
    func_has_barrier: &'a [bool],
    local_origins: &'a [Option<Handle<LocalVariable>>],
    escaped_locals: &'a HashSet<Handle<LocalVariable>>,
}

impl MergeCtx<'_> {
    fn merge_block(&self, block: &mut Block, stats: &mut IrOptStats) -> bool {
        let mut changed = false;
        for stmt in block.iter_mut() {
            match stmt {
                Statement::Block(inner) => changed |= self.merge_block(inner, stats),
                Statement::If { accept, reject, .. } => {
                    changed |= self.merge_block(accept, stats) | self.merge_block(reject, stats);
                }
                Statement::Switch { cases, .. } => for c in cases { changed |= self.merge_block(&mut c.body, stats); },
                Statement::Loop { body, continuing, .. } => {
                    changed |= self.merge_block(body, stats) | self.merge_block(continuing, stats);
                }
                _ => {}
            }
        }
        if block.len() < 2 { return changed; }

        let old = std::mem::replace(block, Block::new());
        let mut pending: VecDeque<(Statement, Span)> = old.span_into_iter().collect();
        let mut out: Vec<(Statement, Span)> = Vec::with_capacity(pending.len());

        while let Some((mut cur_stmt, cur_span)) = pending.pop_front() {
            while stmt_is_mergeable_first(&cur_stmt, self.exprs, self.func_has_barrier) {
                let cur_info = collect_branch_stmt_side_info(&cur_stmt, self.exprs, self.local_origins);
                let (mut hoisted_stmts, mut sunk_stmts) = (Vec::new(), Vec::new());
                let (mut sunk_exprs, mut sunk_reads, mut sunk_writes, mut hoisted_writes) =
                    (HashSet::new(), HashSet::new(), HashSet::new(), HashSet::new());

                let scan_limit = pending.len().min(MAX_MERGE_SCAN_WINDOW + 1);
                let mut matched_idx = None;

                for k in 0..scan_limit {
                    let (cand_stmt, cand_span) = &pending[k];
                    if stmt_matches_merge_second(&cur_stmt, cand_stmt, self.exprs, self.func_has_barrier) {
                        let b_info = collect_branch_stmt_side_info(cand_stmt, self.exprs, self.local_origins);
                        if b_info.writes.is_disjoint(&sunk_reads)
                            && b_info.writes.is_disjoint(&sunk_writes)
                            && b_info.reads.is_disjoint(&sunk_writes)
                            && b_info.used_exprs.is_disjoint(&sunk_exprs)
                        {
                            matched_idx = Some(k);
                        }
                        break;
                    }
                    if k == MAX_MERGE_SCAN_WINDOW { break; }

                    match cand_stmt {
                        Statement::Emit(range) => {
                            let (mut this_hoist, mut this_sink, mut ok) = (Vec::new(), Vec::new(), true);
                            for h in range.clone() {
                                let Ok(expr) = self.exprs.try_get(h) else { ok = false; break; };
                                let (mut dep_cur, mut dep_sunk) = (false, false);
                                visit_expr_children(expr, |c| {
                                    dep_cur |= cur_info.emitted.contains(&c);
                                    dep_sunk |= sunk_exprs.contains(&c);
                                });
                                if dep_cur { ok = false; break; }
                                if is_pure_expr_node(expr) {
                                    if !dep_sunk {
                                        this_hoist.push(h);
                                    } else {
                                        this_sink.push(h);
                                        sunk_exprs.insert(h);
                                    }
                                } else if let Expression::Load { pointer } = *expr
                                    && let Expression::LocalVariable(lv) = self.exprs[pointer]
                                    && !self.escaped_locals.contains(&lv)
                                    && !hoisted_writes.contains(&lv)
                                {
                                    this_sink.push(h);
                                    sunk_exprs.insert(h);
                                    sunk_reads.insert(lv);
                                } else {
                                    ok = false;
                                    break;
                                }
                            }
                            if !ok { break; }
                            hoisted_stmts.extend(grouped_emit_ranges(&this_hoist).into_iter().map(|r| (Statement::Emit(r), *cand_span)));
                            sunk_stmts.extend(grouped_emit_ranges(&this_sink).into_iter().map(|r| (Statement::Emit(r), *cand_span)));
                        }
                        Statement::Store { pointer, value } => {
                            let Expression::LocalVariable(lv) = self.exprs[*pointer] else { break; };
                            if self.escaped_locals.contains(&lv) || cur_info.emitted.contains(value) { break; }
                            let can_hoist = !cur_info.reads.contains(&lv)
                                && !cur_info.writes.contains(&lv)
                                && !sunk_reads.contains(&lv)
                                && !sunk_writes.contains(&lv)
                                && !sunk_exprs.contains(value);
                            if can_hoist {
                                hoisted_stmts.push((cand_stmt.clone(), *cand_span));
                                hoisted_writes.insert(lv);
                            } else if !hoisted_writes.contains(&lv) {
                                sunk_stmts.push((cand_stmt.clone(), *cand_span));
                                sunk_writes.insert(lv);
                            } else {
                                break;
                            }
                        }
                        _ => break,
                    }
                }

                let Some(k) = matched_idx else { break; };
                out.extend(hoisted_stmts);
                for _ in 0..k { let _ = pending.pop_front(); }
                let (second_stmt, _) = pending.pop_front().expect("matched statement must exist");
                merge_second_into_first(&mut cur_stmt, second_stmt);
                for item in sunk_stmts.into_iter().rev() { pending.push_front(item); }
                stats.dead_branches_folded += 1;
                changed = true;
            }
            out.push((cur_stmt, cur_span));
        }

        let mut new_block = Block::with_capacity(out.len());
        for (s, sp) in out { new_block.push(s, sp); }
        *block = new_block;
        changed
    }
}

/// Rebuild `func.expressions` in strict pre-emitted + statement-walk execution order.
fn rebuild_expressions_in_emit_order(func: &mut Function) {
    let n = func.expressions.len();
    if n == 0 {
        return;
    }

    let mut new_exprs: Arena<Expression> = Arena::new();
    let mut old_to_new: Vec<Option<Handle<Expression>>> = vec![None; n];
    for (old_h, expr) in func.expressions.iter() {
        if is_pre_emitted(expr) {
            old_to_new[old_h.index()] =
                Some(new_exprs.append(expr.clone(), func.expressions.get_span(old_h)));
        }
    }

    struct EmitOrderCollector<'a> {
        old_exprs: &'a Arena<Expression>,
        new_exprs: &'a mut Arena<Expression>,
        old_to_new: &'a mut [Option<Handle<Expression>>],
        ranges: Vec<Option<Range<Expression>>>,
    }
    impl EmitOrderCollector<'_> {
        fn collect(&mut self, block: &Block) -> Result<(), ()> {
            for stmt in block.iter() {
                match stmt {
                    Statement::Emit(range) => {
                        let (mut first_new, mut last_new) = (None, None);
                        for old_h in range.clone() {
                            if self.old_to_new[old_h.index()].is_some() { return Err(()); }
                            let mut cloned = self.old_exprs[old_h].clone();
                            let mut missing = false;
                            visit_expr_children(&cloned, |c| {
                                missing |= self.old_to_new.get(c.index()).and_then(|o| *o).is_none();
                            });
                            if missing { return Err(()); }
                            remap_expr_children(&mut cloned, |c| self.old_to_new[c.index()].unwrap());
                            let new_h = self.new_exprs.append(cloned, self.old_exprs.get_span(old_h));
                            self.old_to_new[old_h.index()] = Some(new_h);
                            first_new.get_or_insert(new_h);
                            last_new = Some(new_h);
                        }
                        self.ranges.push(first_new.zip(last_new).map(|(f, l)| Range::new_from_bounds(f, l)));
                    }
                    Statement::Call { result: Some(r), .. }
                    | Statement::Atomic { result: Some(r), .. }
                    | Statement::WorkGroupUniformLoad { result: r, .. }
                    | Statement::RayQuery { fun: RayQueryFunction::Proceed { result: r }, .. }
                    | Statement::SubgroupBallot { result: r, .. }
                    | Statement::SubgroupCollectiveOperation { result: r, .. }
                    | Statement::SubgroupGather { result: r, .. } => {
                        if self.old_to_new[r.index()].is_some() { return Err(()); }
                        self.old_to_new[r.index()] = Some(self.new_exprs.append(self.old_exprs[*r].clone(), self.old_exprs.get_span(*r)));
                    }
                    Statement::Block(inner) => self.collect(inner)?,
                    Statement::If { accept, reject, .. } => { self.collect(accept)?; self.collect(reject)?; }
                    Statement::Switch { cases, .. } => for c in cases { self.collect(&c.body)?; },
                    Statement::Loop { body, continuing, .. } => { self.collect(body)?; self.collect(continuing)?; }
                    _ => {}
                }
            }
            Ok(())
        }
    }

    let mut body = std::mem::take(&mut func.body);
    let mut collector = EmitOrderCollector {
        old_exprs: &func.expressions,
        new_exprs: &mut new_exprs,
        old_to_new: &mut old_to_new,
        ranges: Vec::new(),
    };
    if collector.collect(&body).is_err() { func.body = body; return; }
    let new_emit_ranges = collector.ranges;

    let mut refs_ok = func.local_variables.iter().all(|(_, lv)| {
        lv.init.is_none_or(|h| old_to_new.get(h.index()).and_then(|o| *o).is_some())
    });
    visit_block_stmt_exprs(&body, true, |r| {
        if let StmtRef::Expr(h) = r && old_to_new.get(h.index()).and_then(|o| *o).is_none() { refs_ok = false; }
    });
    if !refs_ok { func.body = body; return; }

    let mut cursor = 0usize;
    map_block_emits(&mut body, &mut |_, span, out| {
        if let Some(new_r) = new_emit_ranges[cursor].clone() { out.push(Statement::Emit(new_r), span); }
        cursor += 1;
    });
    let map = |h: Handle<Expression>| old_to_new[h.index()].unwrap();
    remap_block_exprs(&mut body, true, &map);
    remap_local_inits(func, &map);
    remap_named_expressions(func, &old_to_new, &new_exprs);
    func.expressions = new_exprs;
    func.body = body;
}

fn stage3_merge_adjacent_identical_branches(
    ctx: &ModuleContext<'_>,
    func: &mut Function,
    stats: &mut IrOptStats,
) -> bool {
    if func.body.is_empty() {
        return false;
    }
    let local_origins = compute_local_ptr_origins(func);
    let escaped_locals = compute_escaped_locals(func, &local_origins);
    let mctx = MergeCtx {
        exprs: &func.expressions,
        func_has_barrier: ctx.func_has_barrier_or_uniform_op,
        local_origins: &local_origins,
        escaped_locals: &escaped_locals,
    };
    let mut body = std::mem::take(&mut func.body);
    let changed = mctx.merge_block(&mut body, stats);
    func.body = body;
    if changed {
        rebuild_expressions_in_emit_order(func);
    }
    changed
}
