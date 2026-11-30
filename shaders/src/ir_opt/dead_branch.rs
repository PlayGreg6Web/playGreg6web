//! Pass 2: Path-sensitive & constant-condition dead-branch folding, constant `Switch` folding,
//! single-iteration `Loop` unwrapping, empty pure `If` pruning, and unreachable statement trimming
//! (`#2178`, `#663`).

use std::collections::{HashMap, HashSet};

use naga::{
    Arena, BinaryOperator, Block, Expression, Function, GlobalVariable, Handle, Literal, Scalar,
    Span, Statement, SwitchValue, TypeInner, UnaryOperator,
};

use super::algebraic::extract_scalar_literal;
use super::ir_helpers::{
    compute_escaped_locals, compute_local_ptr_origins, compute_uniform_ptr_origins,
    is_pure_expr_node, visit_expr_children,
};
use super::type_infer::infer_all_expr_types;
use super::{IrOptStats, ModuleContext};

const MAX_BOOL_EVAL_DEPTH: usize = 8;

/// Compute `side_effect_free[h]`: `true` iff `h` and all of its transitive operands are either
/// pure expression nodes or side-effect-free `Load`s from immutable read-only globals or
/// non-escaped `LocalVariable`s.
fn compute_side_effect_free_exprs(ctx: &ModuleContext<'_>, func: &Function) -> Vec<bool> {
    let local_origins = compute_local_ptr_origins(func);
    let escaped_locals = compute_escaped_locals(func, &local_origins);
    let uniform_ptr_origins = compute_uniform_ptr_origins(ctx, func);
    let mut pure = vec![false; func.expressions.len()];
    for (h, expr) in func.expressions.iter() {
        let node_ok = match expr {
            Expression::Load { pointer } => {
                uniform_ptr_origins[pointer.index()]
                    || local_origins[pointer.index()]
                        .is_some_and(|lv| !escaped_locals.contains(&lv))
            }
            other => is_pure_expr_node(other),
        };
        if !node_ok {
            continue;
        }
        let mut all_children_pure = true;
        visit_expr_children(expr, |c| {
            if !pure[c.index()] {
                all_children_pure = false;
            }
        });
        pure[h.index()] = all_children_pure;
    }
    pure
}

fn stmt_contains_return(stmt: &Statement) -> bool {
    match stmt {
        Statement::Return { .. } => true,
        Statement::Block(inner) => inner.iter().any(stmt_contains_return),
        Statement::If { accept, reject, .. } => {
            accept.iter().any(stmt_contains_return) || reject.iter().any(stmt_contains_return)
        }
        Statement::Switch { cases, .. } => cases
            .iter()
            .any(|c| c.body.iter().any(stmt_contains_return)),
        Statement::Loop {
            body, continuing, ..
        } => body.iter().any(stmt_contains_return) || continuing.iter().any(stmt_contains_return),
        _ => false,
    }
}

/// Returns `true` iff executing `block` unconditionally exits the enclosing structured region via
/// `Return`, `Break`, or `Continue` (strictly excluding `Kill`, which is non-terminating in WGSL).
pub(super) fn block_always_terminates(block: &Block) -> bool {
    block.iter().any(stmt_always_terminates)
}

fn stmt_always_terminates(stmt: &Statement) -> bool {
    match stmt {
        Statement::Return { .. } | Statement::Break | Statement::Continue => true,
        Statement::Block(inner) => block_always_terminates(inner),
        Statement::If { accept, reject, .. } => {
            block_always_terminates(accept) && block_always_terminates(reject)
        }
        _ => false,
    }
}

/// Returns `true` iff `block` contains a `Statement::Break` targeting the immediately enclosing
/// `Switch` or `Loop` (recursing into `Block`/`If`, stopping at nested `Loop`/`Switch`).
fn block_has_direct_break(block: &Block) -> bool {
    for stmt in block.iter() {
        match stmt {
            Statement::Break => return true,
            Statement::Block(inner) => {
                if block_has_direct_break(inner) {
                    return true;
                }
            }
            Statement::If { accept, reject, .. } => {
                if block_has_direct_break(accept) || block_has_direct_break(reject) {
                    return true;
                }
            }
            Statement::Loop { .. } | Statement::Switch { .. } => {}
            _ => {}
        }
    }
    false
}

/// Returns `true` iff `block` contains a `Statement::Continue` targeting the immediately enclosing
/// `Loop` (recursing into `Block`/`If`/`Switch`, stopping at nested `Loop`).
fn block_has_direct_continue(block: &Block) -> bool {
    for stmt in block.iter() {
        match stmt {
            Statement::Continue => return true,
            Statement::Block(inner) => {
                if block_has_direct_continue(inner) {
                    return true;
                }
            }
            Statement::If { accept, reject, .. } => {
                if block_has_direct_continue(accept) || block_has_direct_continue(reject) {
                    return true;
                }
            }
            Statement::Switch { cases, .. } => {
                if cases.iter().any(|c| block_has_direct_continue(&c.body)) {
                    return true;
                }
            }
            Statement::Loop { .. } => {}
            _ => {}
        }
    }
    false
}

/// Returns `true` iff `block` unconditionally exits via `Return` (never falls through, never
/// executes a direct `Break` or `Continue`).
fn block_always_returns_without_direct_break(block: &Block) -> bool {
    if block_has_direct_break(block) || block_has_direct_continue(block) {
        return false;
    }
    fn stmt_always_returns(stmt: &Statement) -> bool {
        match stmt {
            Statement::Return { .. } => true,
            Statement::Block(inner) => inner.iter().any(stmt_always_returns),
            Statement::If { accept, reject, .. } => {
                accept.iter().any(stmt_always_returns) && reject.iter().any(stmt_always_returns)
            }
            _ => false,
        }
    }
    block.iter().any(stmt_always_returns)
}

/// Returns `true` iff `block`'s final statement is `Statement::Break` and no earlier statement in
/// `block` contains a direct `Break`.
fn block_has_only_trailing_direct_break(block: &Block) -> bool {
    let len = block.len();
    if len == 0 || !matches!(block.last(), Some(Statement::Break)) {
        return false;
    }
    for stmt in block.iter().take(len - 1) {
        match stmt {
            Statement::Break => return false,
            Statement::Block(inner) => {
                if block_has_direct_break(inner) {
                    return false;
                }
            }
            Statement::If { accept, reject, .. } => {
                if block_has_direct_break(accept) || block_has_direct_break(reject) {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

#[inline]
fn invert_int_cmp(op: BinaryOperator) -> Option<BinaryOperator> {
    match op {
        BinaryOperator::Equal => Some(BinaryOperator::NotEqual),
        BinaryOperator::NotEqual => Some(BinaryOperator::Equal),
        BinaryOperator::Less => Some(BinaryOperator::GreaterEqual),
        BinaryOperator::LessEqual => Some(BinaryOperator::Greater),
        BinaryOperator::Greater => Some(BinaryOperator::LessEqual),
        BinaryOperator::GreaterEqual => Some(BinaryOperator::Less),
        _ => None,
    }
}

#[inline]
fn flip_cmp(op: BinaryOperator) -> Option<BinaryOperator> {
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
fn eval_const_int_cmp(op: BinaryOperator, a: Literal, b: Literal) -> Option<bool> {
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

/// Exact implication `(a known_rel b) => (a query_op b)` for strictly non-float (`u32`/`i32`/`bool`)
/// scalar operands.
#[inline]
fn cmp_implies(known_rel: BinaryOperator, query_op: BinaryOperator) -> Option<bool> {
    match known_rel {
        BinaryOperator::Equal => match query_op {
            BinaryOperator::Equal | BinaryOperator::LessEqual | BinaryOperator::GreaterEqual => {
                Some(true)
            }
            BinaryOperator::NotEqual | BinaryOperator::Less | BinaryOperator::Greater => {
                Some(false)
            }
            _ => None,
        },
        BinaryOperator::NotEqual => match query_op {
            BinaryOperator::NotEqual => Some(true),
            BinaryOperator::Equal => Some(false),
            _ => None,
        },
        BinaryOperator::Less => match query_op {
            BinaryOperator::Less | BinaryOperator::LessEqual | BinaryOperator::NotEqual => {
                Some(true)
            }
            BinaryOperator::Equal | BinaryOperator::Greater | BinaryOperator::GreaterEqual => {
                Some(false)
            }
            _ => None,
        },
        BinaryOperator::LessEqual => match query_op {
            BinaryOperator::LessEqual => Some(true),
            BinaryOperator::Greater => Some(false),
            _ => None,
        },
        BinaryOperator::Greater => match query_op {
            BinaryOperator::Greater | BinaryOperator::GreaterEqual | BinaryOperator::NotEqual => {
                Some(true)
            }
            BinaryOperator::Equal | BinaryOperator::Less | BinaryOperator::LessEqual => Some(false),
            _ => None,
        },
        BinaryOperator::GreaterEqual => match query_op {
            BinaryOperator::GreaterEqual => Some(true),
            BinaryOperator::Less => Some(false),
            _ => None,
        },
        _ => None,
    }
}

struct DeadBranchCtx<'a> {
    ctx: &'a ModuleContext<'a>,
    exprs: &'a Arena<Expression>,
    resolved: &'a [Option<TypeInner>],
    transitively_pure: &'a [bool],
    func_is_void: bool,
    known_bool: HashMap<Handle<Expression>, bool>,
    undo_bool: Vec<Handle<Expression>>,
    /// Normalized known-true integer/bool scalar comparisons `(op, left, right)` in scope.
    known_cmp: Vec<(BinaryOperator, Handle<Expression>, Handle<Expression>)>,
    /// Known scalar integer equalities `expr == literal` in scope (from `If` or `Switch`).
    known_eq_const: Vec<(Handle<Expression>, Literal)>,
}

impl DeadBranchCtx<'_> {
    #[inline]
    fn mark(&self) -> (usize, usize, usize) {
        (
            self.undo_bool.len(),
            self.known_cmp.len(),
            self.known_eq_const.len(),
        )
    }

    fn pop_to_mark(&mut self, (b_mark, c_mark, e_mark): (usize, usize, usize)) {
        while self.undo_bool.len() > b_mark {
            if let Some(h) = self.undo_bool.pop() {
                self.known_bool.remove(&h);
            }
        }
        self.known_cmp.truncate(c_mark);
        self.known_eq_const.truncate(e_mark);
    }

    #[inline]
    fn is_scalar_non_float_cmp(&self, left: Handle<Expression>, right: Handle<Expression>) -> bool {
        matches!(
            (
                self.resolved[left.index()].as_ref(),
                self.resolved[right.index()].as_ref(),
            ),
            (
                Some(TypeInner::Scalar(ls @ (Scalar::U32 | Scalar::I32 | Scalar::BOOL))),
                Some(TypeInner::Scalar(rs)),
            ) if ls == rs
        )
    }

    #[inline]
    fn known_int_const(&self, h: Handle<Expression>) -> Option<Literal> {
        if let Some(lit @ (Literal::U32(_) | Literal::I32(_))) =
            extract_scalar_literal(self.ctx, &self.exprs[h])
        {
            return Some(lit);
        }
        for &(eh, lit) in self.known_eq_const.iter().rev() {
            if eh == h {
                return Some(lit);
            }
        }
        None
    }

    fn record_bool_fact(&mut self, h: Handle<Expression>, val: bool, depth: usize) {
        if depth >= MAX_BOOL_EVAL_DEPTH {
            return;
        }
        if let std::collections::hash_map::Entry::Vacant(entry) = self.known_bool.entry(h) {
            entry.insert(val);
            self.undo_bool.push(h);
        }
        match self.exprs[h] {
            Expression::Unary {
                op: UnaryOperator::LogicalNot,
                expr: inner,
            } => {
                self.record_bool_fact(inner, !val, depth + 1);
            }
            Expression::Binary {
                op: BinaryOperator::LogicalAnd,
                left,
                right,
            } if val => {
                self.record_bool_fact(left, true, depth + 1);
                self.record_bool_fact(right, true, depth + 1);
            }
            Expression::Binary {
                op: BinaryOperator::LogicalOr,
                left,
                right,
            } if !val => {
                self.record_bool_fact(left, false, depth + 1);
                self.record_bool_fact(right, false, depth + 1);
            }
            Expression::Binary {
                op:
                    op @ (BinaryOperator::Equal
                    | BinaryOperator::NotEqual
                    | BinaryOperator::Less
                    | BinaryOperator::LessEqual
                    | BinaryOperator::Greater
                    | BinaryOperator::GreaterEqual),
                left,
                right,
            } if self.is_scalar_non_float_cmp(left, right) => {
                let norm_op = if val {
                    op
                } else if let Some(inv) = invert_int_cmp(op) {
                    inv
                } else {
                    return;
                };
                self.known_cmp.push((norm_op, left, right));
                if norm_op == BinaryOperator::Equal {
                    if let Some(lit @ (Literal::U32(_) | Literal::I32(_))) =
                        extract_scalar_literal(self.ctx, &self.exprs[right])
                    {
                        self.known_eq_const.push((left, lit));
                    } else if let Some(lit @ (Literal::U32(_) | Literal::I32(_))) =
                        extract_scalar_literal(self.ctx, &self.exprs[left])
                    {
                        self.known_eq_const.push((right, lit));
                    }
                }
            }
            _ => {}
        }
    }

    fn eval_known_bool(&self, h: Handle<Expression>, depth: usize) -> Option<bool> {
        if depth >= MAX_BOOL_EVAL_DEPTH {
            return None;
        }
        if let Some(Literal::Bool(b)) = extract_scalar_literal(self.ctx, &self.exprs[h]) {
            return Some(b);
        }
        if let Some(&b) = self.known_bool.get(&h) {
            return Some(b);
        }
        match self.exprs[h] {
            Expression::Unary {
                op: UnaryOperator::LogicalNot,
                expr: inner,
            } => self.eval_known_bool(inner, depth + 1).map(|b| !b),
            Expression::Binary {
                op: BinaryOperator::LogicalAnd,
                left,
                right,
            } => {
                let l = self.eval_known_bool(left, depth + 1);
                let r = self.eval_known_bool(right, depth + 1);
                match (l, r) {
                    (Some(false), _) | (_, Some(false)) => Some(false),
                    (Some(true), Some(true)) => Some(true),
                    _ => None,
                }
            }
            Expression::Binary {
                op: BinaryOperator::LogicalOr,
                left,
                right,
            } => {
                let l = self.eval_known_bool(left, depth + 1);
                let r = self.eval_known_bool(right, depth + 1);
                match (l, r) {
                    (Some(true), _) | (_, Some(true)) => Some(true),
                    (Some(false), Some(false)) => Some(false),
                    _ => None,
                }
            }
            Expression::Binary {
                op:
                    op @ (BinaryOperator::Equal
                    | BinaryOperator::NotEqual
                    | BinaryOperator::Less
                    | BinaryOperator::LessEqual
                    | BinaryOperator::Greater
                    | BinaryOperator::GreaterEqual),
                left,
                right,
            } if self.is_scalar_non_float_cmp(left, right) => {
                if let (Some(lc), Some(rc)) =
                    (self.known_int_const(left), self.known_int_const(right))
                    && let Some(res) = eval_const_int_cmp(op, lc, rc)
                {
                    return Some(res);
                }
                for &(k_op, kl, kr) in self.known_cmp.iter().rev() {
                    if kl == left && kr == right {
                        if let Some(res) = cmp_implies(k_op, op) {
                            return Some(res);
                        }
                    } else if kl == right
                        && kr == left
                        && let Some(flipped) = flip_cmp(op)
                        && let Some(res) = cmp_implies(k_op, flipped)
                    {
                        return Some(res);
                    }
                }
                None
            }
            _ => None,
        }
    }

    fn fold_and_trim_block(&mut self, block: &mut Block, stats: &mut IrOptStats) {
        let old_block = std::mem::replace(block, Block::new());
        let mut folded_stmts: Vec<(Statement, Span)> = Vec::with_capacity(old_block.len());
        let block_mark = self.mark();

        for (stmt, span) in old_block.span_into_iter() {
            match stmt {
                Statement::Block(mut inner) => {
                    let m = self.mark();
                    self.fold_and_trim_block(&mut inner, stats);
                    self.pop_to_mark(m);
                    if !inner.is_empty() {
                        folded_stmts.push((Statement::Block(inner), span));
                    }
                }
                Statement::If {
                    mut condition,
                    mut accept,
                    mut reject,
                } => match self.eval_known_bool(condition, 0) {
                    Some(true) => {
                        stats.dead_branches_folded += 1;
                        let m = self.mark();
                        self.fold_and_trim_block(&mut accept, stats);
                        self.pop_to_mark(m);
                        folded_stmts.extend(accept.span_into_iter());
                    }
                    Some(false) => {
                        stats.dead_branches_folded += 1;
                        let m = self.mark();
                        self.fold_and_trim_block(&mut reject, stats);
                        self.pop_to_mark(m);
                        folded_stmts.extend(reject.span_into_iter());
                    }
                    None => {
                        let m_acc = self.mark();
                        self.record_bool_fact(condition, true, 0);
                        self.fold_and_trim_block(&mut accept, stats);
                        self.pop_to_mark(m_acc);

                        let m_rej = self.mark();
                        self.record_bool_fact(condition, false, 0);
                        self.fold_and_trim_block(&mut reject, stats);
                        self.pop_to_mark(m_rej);

                        if accept.is_empty()
                            && reject.is_empty()
                            && self.transitively_pure[condition.index()]
                        {
                            stats.dead_branches_folded += 1;
                        } else {
                            // Eliminate `Unary::LogicalNot` on `if (!c) { A } else { B }` whenever
                            // `reject` is non-empty (turning `if (!c) {} else { B }` into `if (c) { B }`!).
                            if !reject.is_empty()
                                && let Expression::Unary {
                                    op: UnaryOperator::LogicalNot,
                                    expr: inner,
                                } = self.exprs[condition]
                                && self.resolved[inner.index()].as_ref()
                                    == Some(&TypeInner::Scalar(Scalar::BOOL))
                            {
                                condition = inner;
                                std::mem::swap(&mut accept, &mut reject);
                                stats.identities_simplified += 1;
                            }

                            let acc_term = block_always_terminates(&accept);
                            let rej_term = block_always_terminates(&reject);
                            folded_stmts.push((
                                Statement::If {
                                    condition,
                                    accept,
                                    reject,
                                },
                                span,
                            ));
                            if acc_term && !rej_term {
                                self.record_bool_fact(condition, false, 0);
                            } else if rej_term && !acc_term {
                                self.record_bool_fact(condition, true, 0);
                            }
                        }
                    }
                },
                Statement::Switch {
                    selector,
                    mut cases,
                } => {
                    // Constant-selector `Switch` folding (strictly checking switch-level `Break`s
                    // so a `break` intended for `Switch` can never leak into an enclosing `Loop`,
                    // and preserving bounded multi-binding resource dispatch switches).
                    if let Some(sel_lit) = self.known_int_const(selector)
                        && !switch_dispatches_distinct_globals(&cases, self.exprs)
                        && let Some(start_idx) = find_matching_switch_case(&cases, sel_lit)
                    {
                        let mut end_idx = start_idx;
                        while end_idx + 1 < cases.len() && cases[end_idx].fall_through {
                            end_idx += 1;
                        }
                        let prefix_break_free = cases[start_idx..end_idx]
                            .iter()
                            .all(|c| !block_has_direct_break(&c.body));
                        let last_no_break = !block_has_direct_break(&cases[end_idx].body);
                        let last_only_trailing_break =
                            !last_no_break && block_has_only_trailing_direct_break(&cases[end_idx].body);
                        if prefix_break_free && (last_no_break || last_only_trailing_break) {
                            stats.dead_branches_folded += 1;
                            for (offset, case) in cases[start_idx..=end_idx].iter_mut().enumerate()
                            {
                                let is_last = start_idx + offset == end_idx;
                                let m = self.mark();
                                self.fold_and_trim_block(&mut case.body, stats);
                                self.pop_to_mark(m);
                                let body_stmts: Vec<(Statement, Span)> =
                                    std::mem::take(&mut case.body).span_into_iter().collect();
                                let trim_trailing_break = is_last
                                    && last_only_trailing_break
                                    && matches!(body_stmts.last(), Some((Statement::Break, _)));
                                let keep = if trim_trailing_break {
                                    body_stmts.len() - 1
                                } else {
                                    body_stmts.len()
                                };
                                folded_stmts.extend(body_stmts.into_iter().take(keep));
                            }
                            continue;
                        }
                    }

                    let mut prev_fallthrough = false;
                    for case in &mut cases {
                        let m = self.mark();
                        if !prev_fallthrough {
                            match case.value {
                                SwitchValue::U32(k) => {
                                    self.known_eq_const.push((selector, Literal::U32(k)));
                                }
                                SwitchValue::I32(k) => {
                                    self.known_eq_const.push((selector, Literal::I32(k)));
                                }
                                SwitchValue::Default => {}
                            }
                        }
                        self.fold_and_trim_block(&mut case.body, stats);
                        self.pop_to_mark(m);
                        prev_fallthrough = case.fall_through;
                    }
                    folded_stmts.push((Statement::Switch { selector, cases }, span));
                }
                Statement::Loop {
                    mut body,
                    mut continuing,
                    break_if,
                } => {
                    let m_body = self.mark();
                    self.fold_and_trim_block(&mut body, stats);
                    self.pop_to_mark(m_body);

                    let m_cont = self.mark();
                    self.fold_and_trim_block(&mut continuing, stats);
                    self.pop_to_mark(m_cont);

                    // Unwrap provably single-iteration loops whose `continuing` is unreachable:
                    // no direct `Continue` anywhere in `body`, and either unconditionally returns
                    // (no direct `Break`) or has only a single trailing top-level `Break`.
                    if !block_has_direct_continue(&body) {
                        if block_always_returns_without_direct_break(&body) {
                            stats.dead_branches_folded += 1;
                            folded_stmts.extend(body.span_into_iter());
                            continue;
                        }
                        if block_has_only_trailing_direct_break(&body) {
                            stats.dead_branches_folded += 1;
                            let body_stmts: Vec<(Statement, Span)> =
                                body.span_into_iter().collect();
                            let keep = body_stmts.len().saturating_sub(1);
                            folded_stmts.extend(body_stmts.into_iter().take(keep));
                            continue;
                        }
                    }

                    folded_stmts.push((
                        Statement::Loop {
                            body,
                            continuing,
                            break_if,
                        },
                        span,
                    ));
                }
                other => folded_stmts.push((other, span)),
            }
        }

        self.pop_to_mark(block_mark);

        // Trim unreachable statements following an unconditional terminator (`Return`, `Break`,
        // `Continue`, compound all-paths-terminating `If`/`Block`, or `Kill` when dropping the
        // tail cannot remove a `Return` required by WGSL control-flow analysis on non-void
        // functions).
        let mut new_block = Block::with_capacity(folded_stmts.len());
        let total_len = folded_stmts.len();
        for (idx, (stmt, span)) in folded_stmts.iter().enumerate() {
            let is_hard_term = matches!(
                stmt,
                Statement::Return { .. } | Statement::Break | Statement::Continue
            );
            let is_compound_term = !is_hard_term
                && stmt_always_terminates(stmt)
                && (self.func_is_void
                    || !folded_stmts[idx + 1..]
                        .iter()
                        .any(|(s, _)| stmt_contains_return(s)));
            let is_trim_kill = matches!(stmt, Statement::Kill)
                && (self.func_is_void
                    || !folded_stmts[idx + 1..]
                        .iter()
                        .any(|(s, _)| stmt_contains_return(s)));
            new_block.push(stmt.clone(), *span);
            if (is_hard_term || is_compound_term || is_trim_kill) && idx + 1 < total_len {
                stats.dead_branches_folded += 1;
                break;
            }
        }

        *block = new_block;
    }
}

/// Returns `true` iff `cases` reference at least 2 distinct `@group/@binding` globals across the
/// switch arms (characteristic of `BoundedIndexed` storage-buffer/texture resource dispatchers).
fn switch_dispatches_distinct_globals(
    cases: &[naga::SwitchCase],
    exprs: &Arena<Expression>,
) -> bool {
    fn root_global(
        mut h: Handle<Expression>,
        exprs: &Arena<Expression>,
    ) -> Option<Handle<GlobalVariable>> {
        for _ in 0..16 {
            match exprs[h] {
                Expression::GlobalVariable(g) => return Some(g),
                Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => h = base,
                _ => return None,
            }
        }
        None
    }
    fn collect_block_globals(
        block: &Block,
        exprs: &Arena<Expression>,
        globals: &mut HashSet<Handle<GlobalVariable>>,
    ) {
        for stmt in block.iter() {
            if globals.len() >= 2 {
                return;
            }
            match stmt {
                Statement::Store { pointer, .. } | Statement::Atomic { pointer, .. } => {
                    if let Some(g) = root_global(*pointer, exprs) {
                        globals.insert(g);
                    }
                }
                Statement::ImageStore { image, .. } | Statement::ImageAtomic { image, .. } => {
                    if let Some(g) = root_global(*image, exprs) {
                        globals.insert(g);
                    }
                }
                Statement::Emit(range) => {
                    for h in range.clone() {
                        match exprs[h] {
                            Expression::Load { pointer } => {
                                if let Some(g) = root_global(pointer, exprs) {
                                    globals.insert(g);
                                }
                            }
                            Expression::ImageLoad { image, .. }
                            | Expression::ImageSample { image, .. } => {
                                if let Some(g) = root_global(image, exprs) {
                                    globals.insert(g);
                                }
                            }
                            _ => {}
                        }
                        if globals.len() >= 2 {
                            return;
                        }
                    }
                }
                Statement::Block(inner) => collect_block_globals(inner, exprs, globals),
                Statement::If { accept, reject, .. } => {
                    collect_block_globals(accept, exprs, globals);
                    collect_block_globals(reject, exprs, globals);
                }
                Statement::Switch { cases, .. } => {
                    for c in cases {
                        collect_block_globals(&c.body, exprs, globals);
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    collect_block_globals(body, exprs, globals);
                    collect_block_globals(continuing, exprs, globals);
                }
                _ => {}
            }
        }
    }
    let mut globals = HashSet::new();
    for c in cases {
        collect_block_globals(&c.body, exprs, &mut globals);
        if globals.len() >= 2 {
            return true;
        }
    }
    false
}

fn find_matching_switch_case(cases: &[naga::SwitchCase], sel_lit: Literal) -> Option<usize> {
    let mut default_idx: Option<usize> = None;
    for (idx, case) in cases.iter().enumerate() {
        match (case.value, sel_lit) {
            (SwitchValue::U32(a), Literal::U32(b)) if a == b => return Some(idx),
            (SwitchValue::I32(a), Literal::I32(b)) if a == b => return Some(idx),
            (SwitchValue::Default, _) => default_idx = Some(idx),
            _ => {}
        }
    }
    default_idx
}

pub(super) fn fold_dead_branches_and_trim_unreachable(
    ctx: &ModuleContext<'_>,
    func: &mut Function,
    stats: &mut IrOptStats,
) {
    if func.body.is_empty() {
        return;
    }
    let transitively_pure = compute_side_effect_free_exprs(ctx, func);
    let resolved = infer_all_expr_types(ctx, func);
    let func_is_void = func.result.is_none();
    let mut body = std::mem::replace(&mut func.body, Block::new());
    {
        let mut dbctx = DeadBranchCtx {
            ctx,
            exprs: &func.expressions,
            resolved: &resolved,
            transitively_pure: &transitively_pure,
            func_is_void,
            known_bool: HashMap::new(),
            undo_bool: Vec::new(),
            known_cmp: Vec::new(),
            known_eq_const: Vec::new(),
        };
        dbctx.fold_and_trim_block(&mut body, stats);
    }
    func.body = body;
}
