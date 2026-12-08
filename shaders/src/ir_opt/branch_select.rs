#![forbid(unsafe_code)]

//! Branch-assigned `var` -> `select` (`#2419`).
//!
//! Most `var`s left after `scoped_single_def` are phis of structured control flow: a local that
//! is assigned in one or both arms of an `If` whose arms also do other work, so neither
//! `hoist::convert_diamond_ifs_to_select` nor `if_convert` (store-only / tiny pure arms) applies.
//! This pass lifts just the assignments out of such an `If`:
//!
//! - `if (c) { ...; x = a; ... } else { ...; x = b; ... }` -> `x = select(b, a, c); if (c) { ... }`
//! - `x = b; ...; if (c) { ...; x = a; ... }` -> `x = b; ...; x = select(b, a, c); if (c) { ... }`
//!
//! It only fires when that leaves `x` with a single live definition, so `local_forward`, DSE and
//! `scoped_single_def` turn it into a `let` on the next fixpoint iteration:
//! - both arms store `x` (two stores become one; with no other store, or an earlier one in the
//!   block holding the `If` that becomes dead, `x` is left with a single definition), or
//! - one arm stores `x` and its only other definition is a whole store earlier in the block that
//!   holds the `If`, or its init / implicit zero when the `If` is not inside a loop.
//!
//! Conservative conditions on every lifted store:
//! - a whole-variable store of a non-escaped scalar/vector local, at the top level of the arm,
//!   the only store to `x` anywhere in that arm, with no `return`/`discard`/`break`/`continue`
//!   that could leave the arm before it;
//! - `x` is not read anywhere inside either arm;
//! - the stored value has `x`'s type and is either already computed before the `If` (never a
//!   `Call`/subgroup/atomic statement result), or a chain of at most `MAX_CLONED_EXPRS` cheap,
//!   total, pure expressions emitted in the arm (the `if_convert` whitelist; local loads only of
//!   locals the arm never writes), re-evaluated before the `If`.

use std::collections::HashSet;

use naga::{
    Block, Expression, Function, Handle, LocalVariable, Range, Scalar, Span, Statement, TypeInner,
};

use super::ModuleContext;
use super::if_convert::{
    IfConvertState, compute_wgsl_const_exprs, is_safe_arm_emitted_expr, is_select_local_type,
};
use super::ir_helpers::{
    compute_escaped_locals, compute_local_ptr_origins, exprs_same_or_bit_equal_literal,
    is_emittable_expr, remap_expr_children, visit_expr_children,
};
use super::type_infer::infer_all_expr_types;

/// Maximum number of arm-emitted expressions re-evaluated before the `If` per lifted value.
const MAX_CLONED_EXPRS: usize = 4;

type Origins = Vec<Option<Handle<LocalVariable>>>;

/// Per-local whole-variable store counts and partial-store flags.
struct StoreCounts {
    whole: Vec<u32>,
    partial: Vec<bool>,
}

impl StoreCounts {
    fn of(block: &Block, func: &Function, origins: &[Option<Handle<LocalVariable>>]) -> Self {
        let mut counts = Self {
            whole: vec![0; func.local_variables.len()],
            partial: vec![false; func.local_variables.len()],
        };
        counts.add(block, func, origins);
        counts
    }

    fn add(&mut self, block: &Block, func: &Function, origins: &[Option<Handle<LocalVariable>>]) {
        for stmt in block.iter() {
            match stmt {
                Statement::Store { pointer, .. } => {
                    if let Some(lv) = origins[pointer.index()] {
                        if matches!(func.expressions[*pointer], Expression::LocalVariable(_)) {
                            self.whole[lv.index()] += 1;
                        } else {
                            self.partial[lv.index()] = true;
                        }
                    }
                }
                Statement::Block(b) => self.add(b, func, origins),
                Statement::If { accept, reject, .. } => {
                    self.add(accept, func, origins);
                    self.add(reject, func, origins);
                }
                Statement::Switch { cases, .. } => {
                    for case in cases {
                        self.add(&case.body, func, origins);
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    self.add(body, func, origins);
                    self.add(continuing, func, origins);
                }
                _ => {}
            }
        }
    }
}

struct BranchSelect<'a> {
    st: IfConvertState<'a>,
    origins: Origins,
    counts: StoreCounts,
    converted: usize,
}

/// Lift branch assignments of single-phi locals out of `If`s into `select`s. Returns the number
/// of lifted locals.
pub(super) fn lift_branch_assignments_to_select(
    ctx: &ModuleContext<'_>,
    func: &mut Function,
) -> usize {
    if func.expressions.is_empty() || func.body.is_empty() || func.local_variables.is_empty() {
        return 0;
    }
    let origins = compute_local_ptr_origins(func);
    let counts = StoreCounts::of(&func.body, func, &origins);
    if !counts
        .whole
        .iter()
        .zip(&counts.partial)
        .any(|(&n, &p)| n >= 1 && !p)
    {
        return 0;
    }
    let escaped = compute_escaped_locals(func, &origins);
    let mut resolved = infer_all_expr_types(ctx, func);
    let mut is_const = compute_wgsl_const_exprs(func);
    let mut pass = BranchSelect {
        st: IfConvertState {
            ctx,
            resolved: &mut resolved,
            is_const: &mut is_const,
            escaped_locals: &escaped,
            converted: 0,
        },
        origins,
        counts,
        converted: 0,
    };
    let mut body = std::mem::take(&mut func.body);
    walk_block(&mut body, func, &mut pass, false);
    func.body = body;
    if pass.converted > 0 {
        let _ = super::post_bounds_cleanup::rebuild_expressions_in_emit_order(func);
    }
    pass.converted
}

/// Locals read, locals written, and expressions emitted anywhere inside one arm.
#[derive(Default)]
struct ArmScan {
    read: HashSet<Handle<LocalVariable>>,
    written: Vec<Handle<LocalVariable>>,
    emitted: HashSet<Handle<Expression>>,
}

impl ArmScan {
    fn of(block: &Block, func: &Function, origins: &[Option<Handle<LocalVariable>>]) -> Self {
        let mut scan = Self::default();
        scan.add(block, func, origins);
        scan
    }

    fn add(&mut self, block: &Block, func: &Function, origins: &[Option<Handle<LocalVariable>>]) {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        self.emitted.insert(h);
                        if let Expression::Load { pointer } = func.expressions[h]
                            && let Some(lv) = origins[pointer.index()]
                        {
                            self.read.insert(lv);
                        }
                    }
                }
                Statement::Store { pointer, .. } => {
                    if let Some(lv) = origins[pointer.index()]
                        && !self.written.contains(&lv)
                    {
                        self.written.push(lv);
                    }
                }
                Statement::Block(b) => self.add(b, func, origins),
                Statement::If { accept, reject, .. } => {
                    self.add(accept, func, origins);
                    self.add(reject, func, origins);
                }
                Statement::Switch { cases, .. } => {
                    for case in cases {
                        self.add(&case.body, func, origins);
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    self.add(body, func, origins);
                    self.add(continuing, func, origins);
                }
                _ => {}
            }
        }
    }
}

/// `true` if executing `stmts` may leave the enclosing arm early: `return`/`discard` anywhere,
/// or a `break`/`continue` not caught by a loop (or, for `break`, a `switch`) inside `stmts`.
fn may_leave(stmts: &[Statement], in_loop: bool, in_switch: bool) -> bool {
    stmts.iter().any(|stmt| match stmt {
        Statement::Return { .. } | Statement::Kill => true,
        Statement::Break => !in_loop && !in_switch,
        Statement::Continue => !in_loop,
        Statement::Block(b) => may_leave(b, in_loop, in_switch),
        Statement::If { accept, reject, .. } => {
            may_leave(accept, in_loop, in_switch) || may_leave(reject, in_loop, in_switch)
        }
        Statement::Switch { cases, .. } => cases.iter().any(|c| may_leave(&c.body, in_loop, true)),
        Statement::Loop {
            body, continuing, ..
        } => may_leave(body, true, false) || may_leave(continuing, true, false),
        _ => false,
    })
}

fn is_whole_store_to(stmt: &Statement, lv: Handle<LocalVariable>, func: &Function) -> bool {
    matches!(stmt, Statement::Store { pointer, .. }
        if matches!(func.expressions[*pointer], Expression::LocalVariable(l) if l == lv))
}

/// `None` if `lv` cannot be lifted from `arm`; `Some(None)` if the arm does not write `lv`;
/// `Some(Some((index, value)))` for its single top-level store, reached without leaving the arm.
fn arm_store(
    arm: &Block,
    scan: &ArmScan,
    lv: Handle<LocalVariable>,
    func: &Function,
    origins: &[Option<Handle<LocalVariable>>],
) -> Option<Option<(usize, Handle<Expression>)>> {
    if !scan.written.contains(&lv) {
        return Some(None);
    }
    let counts = StoreCounts::of(arm, func, origins);
    if counts.whole[lv.index()] != 1 || counts.partial[lv.index()] {
        return None;
    }
    let i = arm
        .iter()
        .position(|stmt| is_whole_store_to(stmt, lv, func))?;
    let Statement::Store { value, .. } = arm[i] else {
        return None;
    };
    (!may_leave(&arm[..i], false, false)).then_some(Some((i, value)))
}

/// `true` iff `value` can be made available before the `If`: it is computed outside the arm, or
/// it heads a chain of at most `budget` arm-emitted cheap pure expressions.
fn can_hoist(
    value: Handle<Expression>,
    func: &Function,
    st: &IfConvertState<'_>,
    scan: &ArmScan,
    budget: &mut usize,
) -> bool {
    if !scan.emitted.contains(&value) {
        // Statement results (`Call`, subgroup, atomic, ...) are never in an `Emit` range, so the
        // scan cannot tell whether the arm produced them; never lift them.
        return !is_statement_result(&func.expressions[value]);
    }
    if *budget == 0 || !is_safe_arm_emitted_expr(func, value, &scan.written, st) {
        return false;
    }
    *budget -= 1;
    let mut ok = true;
    visit_expr_children(&func.expressions[value], |c| {
        ok = ok && can_hoist(c, func, st, scan, budget);
    });
    ok
}

fn is_statement_result(expr: &Expression) -> bool {
    !is_emittable_expr(expr)
        && !matches!(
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

/// Re-evaluate `value` before the `If` (see [`can_hoist`]), appending clones in post-order.
fn hoist_value(
    value: Handle<Expression>,
    func: &mut Function,
    pass: &mut BranchSelect<'_>,
    scan: &ArmScan,
    clones: &mut Vec<Handle<Expression>>,
) -> Handle<Expression> {
    if !scan.emitted.contains(&value) {
        return value;
    }
    let mut children = Vec::new();
    visit_expr_children(&func.expressions[value], |c| children.push(c));
    let map: Vec<(Handle<Expression>, Handle<Expression>)> = children
        .into_iter()
        .map(|c| (c, hoist_value(c, func, pass, scan, clones)))
        .collect();
    let mut expr = func.expressions[value].clone();
    remap_expr_children(&mut expr, |c| {
        map.iter().find(|(o, _)| *o == c).map_or(c, |(_, n)| *n)
    });
    let span = func.expressions.get_span(value);
    let ty = pass.st.resolved[value.index()].clone();
    let is_const = pass.st.is_const[value.index()];
    let origin = pass.origins[value.index()];
    let h = append_expr(func, pass, expr, span, ty, is_const, origin);
    clones.push(h);
    h
}

fn append_expr(
    func: &mut Function,
    pass: &mut BranchSelect<'_>,
    expr: Expression,
    span: Span,
    ty: Option<TypeInner>,
    is_const: bool,
    origin: Option<Handle<LocalVariable>>,
) -> Handle<Expression> {
    let h = func.expressions.append(expr, span);
    pass.st.resolved.push(ty);
    pass.st.is_const.push(is_const);
    pass.origins.push(origin);
    h
}

/// `lv`'s value on entry to the `If`, for an arm that leaves it unchanged.
#[derive(Clone, Copy)]
enum Entry {
    /// Both arms store `lv`; its entry value is dead.
    Unused,
    Value(Handle<Expression>),
    Zero,
}

/// `lv`'s entry value for a one-armed lift, only when the lift leaves it with one live definition:
/// the earlier store in `prior` (the `If`'s block so far), or its init / implicit zero when it
/// has no other store and the `If` is not in a loop.
fn entry_def(
    lv: Handle<LocalVariable>,
    arm_stores: u32,
    prior: &Block,
    in_loop: bool,
    func: &Function,
    counts: &StoreCounts,
) -> Option<Entry> {
    let other = counts.whole[lv.index()].checked_sub(arm_stores)?;
    let prior_store = || {
        prior.iter().rev().find_map(|stmt| match stmt {
            Statement::Store { value, .. } if is_whole_store_to(stmt, lv, func) => Some(*value),
            _ => None,
        })
    };
    match (arm_stores, other) {
        // Merges two stores into one, so nested `else if` diamonds collapse bottom-up.
        (2, _) => Some(Entry::Unused),
        (1, 1) => prior_store().map(Entry::Value),
        (1, 0) if !in_loop => Some(
            func.local_variables[lv]
                .init
                .map_or(Entry::Zero, Entry::Value),
        ),
        _ => None,
    }
}

/// Lift the branch stores of every eligible local out of one `If`: pushes the `select` + `Store`
/// statements into `out` (before the `If`) and removes the lifted stores from the arms.
#[allow(clippy::too_many_arguments)]
fn lift_if(
    condition: Handle<Expression>,
    accept: &mut Block,
    reject: &mut Block,
    span: Span,
    in_loop: bool,
    func: &mut Function,
    pass: &mut BranchSelect<'_>,
    out: &mut Block,
) {
    if pass
        .st
        .is_const
        .get(condition.index())
        .copied()
        .unwrap_or(true)
        || pass
            .st
            .resolved
            .get(condition.index())
            .and_then(|t| t.as_ref())
            != Some(&TypeInner::Scalar(Scalar::BOOL))
    {
        return;
    }
    let accept_scan = ArmScan::of(accept, func, &pass.origins);
    let reject_scan = ArmScan::of(reject, func, &pass.origins);
    let mut targets = accept_scan.written.clone();
    targets.extend(reject_scan.written.iter().copied());
    targets.sort_by_key(|lv| lv.index());
    targets.dedup();

    for lv in targets {
        if pass.st.escaped_locals.contains(&lv)
            || pass.counts.partial[lv.index()]
            || accept_scan.read.contains(&lv)
            || reject_scan.read.contains(&lv)
        {
            continue;
        }
        let lv_ty = pass.st.ctx.types[func.local_variables[lv].ty].inner.clone();
        if !is_select_local_type(&lv_ty) {
            continue;
        }
        let Some(a_store) = arm_store(accept, &accept_scan, lv, func, &pass.origins) else {
            continue;
        };
        let Some(r_store) = arm_store(reject, &reject_scan, lv, func, &pass.origins) else {
            continue;
        };
        let arm_stores = u32::from(a_store.is_some()) + u32::from(r_store.is_some());
        let Some(entry) = entry_def(lv, arm_stores, out, in_loop, func, &pass.counts) else {
            continue;
        };
        let value_ok = |store: Option<(usize, Handle<Expression>)>, scan: &ArmScan| {
            let mut budget = MAX_CLONED_EXPRS;
            store.is_none_or(|(_, v)| {
                pass.st.resolved.get(v.index()).and_then(|t| t.as_ref()) == Some(&lv_ty)
                    && can_hoist(v, func, &pass.st, scan, &mut budget)
            })
        };
        if !value_ok(a_store, &accept_scan) || !value_ok(r_store, &reject_scan) {
            continue;
        }

        let mut clones = Vec::new();
        let mut arm_value = |store: Option<(usize, Handle<Expression>)>,
                             scan: &ArmScan,
                             func: &mut Function,
                             pass: &mut BranchSelect<'_>| {
            match (store, entry) {
                (Some((_, v)), _) => hoist_value(v, func, pass, scan, &mut clones),
                (None, Entry::Value(v)) => v,
                (None, _) => {
                    let zero = Expression::ZeroValue(func.local_variables[lv].ty);
                    append_expr(func, pass, zero, span, Some(lv_ty.clone()), true, None)
                }
            }
        };
        let a_val = arm_value(a_store, &accept_scan, func, pass);
        let r_val = arm_value(r_store, &reject_scan, func, pass);

        let value = if exprs_same_or_bit_equal_literal(&func.expressions, a_val, r_val) {
            a_val
        } else {
            let select = Expression::Select {
                condition,
                accept: a_val,
                reject: r_val,
            };
            let sel = append_expr(func, pass, select, span, Some(lv_ty.clone()), false, None);
            clones.push(sel);
            sel
        };
        for h in clones {
            out.push(Statement::Emit(Range::new_from_bounds(h, h)), span);
        }
        let ptr = append_expr(
            func,
            pass,
            Expression::LocalVariable(lv),
            span,
            None,
            false,
            Some(lv),
        );
        out.push(
            Statement::Store {
                pointer: ptr,
                value,
            },
            span,
        );

        if let Some((i, _)) = a_store {
            remove_stmt(accept, i);
        }
        if let Some((i, _)) = r_store {
            remove_stmt(reject, i);
        }
        pass.counts.whole[lv.index()] = pass.counts.whole[lv.index()] + 1 - arm_stores;
        pass.converted += 1;
    }
}

fn remove_stmt(block: &mut Block, index: usize) {
    let old = std::mem::replace(block, Block::new());
    for (i, (stmt, span)) in old.span_into_iter().enumerate() {
        if i != index {
            block.push(stmt, span);
        }
    }
}

fn walk_block(block: &mut Block, func: &mut Function, pass: &mut BranchSelect<'_>, in_loop: bool) {
    let old = std::mem::replace(block, Block::new());
    let mut out = Block::with_capacity(old.len());
    for (stmt, span) in old.span_into_iter() {
        match stmt {
            Statement::If {
                condition,
                mut accept,
                mut reject,
            } => {
                // Bottom-up, so a store lifted out of a nested `else if` can be lifted again here.
                walk_block(&mut accept, func, pass, in_loop);
                walk_block(&mut reject, func, pass, in_loop);
                lift_if(
                    condition,
                    &mut accept,
                    &mut reject,
                    span,
                    in_loop,
                    func,
                    pass,
                    &mut out,
                );
                out.push(
                    Statement::If {
                        condition,
                        accept,
                        reject,
                    },
                    span,
                );
            }
            Statement::Block(mut inner) => {
                walk_block(&mut inner, func, pass, in_loop);
                out.push(Statement::Block(inner), span);
            }
            Statement::Switch {
                selector,
                mut cases,
            } => {
                for case in &mut cases {
                    walk_block(&mut case.body, func, pass, in_loop);
                }
                out.push(Statement::Switch { selector, cases }, span);
            }
            Statement::Loop {
                mut body,
                mut continuing,
                break_if,
            } => {
                walk_block(&mut body, func, pass, true);
                walk_block(&mut continuing, func, pass, true);
                out.push(
                    Statement::Loop {
                        body,
                        continuing,
                        break_if,
                    },
                    span,
                );
            }
            other => out.push(other, span),
        }
    }
    *block = out;
}
