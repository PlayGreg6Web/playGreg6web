//! Pass 3: Intra-block Store-to-Load local variable forwarding (`#2164`).

use std::collections::{HashMap, HashSet};

use naga::{
    BinaryOperator, Block, Expression, Function, Handle, Literal, LocalVariable, ScalarKind,
    Statement, TypeInner, UnaryOperator,
};

use super::ir_helpers::{
    compute_escaped_locals, compute_local_ptr_origins, compute_uniform_ptr_origins,
    is_emittable_expr, is_safe_wgsl_f32_literal, remap_block_exprs, remap_expr_children,
    resolve_remap, visit_expr_children,
};
use super::type_infer::{infer_all_expr_types, scalar_of_type_inner};
use super::{IrOptStats, ModuleContext};

/// Maximum distinct non-escaped locals tracked precisely per expression before falling back to
/// the conservative `reads_any_local` flag (keeps per-expression dependency propagation O(1)).
const MAX_TRACKED_LOCALS: usize = 16;

/// Transitive memory & uniformity dependency summary for a single SSA expression handle.
#[derive(Debug, Clone, Default)]
struct ExprDeps {
    /// Sorted, deduplicated non-escaped locals loaded transitively (when `!reads_any_local`).
    locals: Vec<Handle<LocalVariable>>,
    /// Conservative overflow flag when > `MAX_TRACKED_LOCALS` distinct locals are read.
    reads_any_local: bool,
    /// Reads mutable non-local memory (storage/workgroup/private/escaped-local `Load`,
    /// `ImageLoad`, `CooperativeLoad`, `WorkGroupUniformLoadResult`, ray query results).
    reads_mutable_mem: bool,
    /// Contains a uniformity- or control-flow-sensitive op (`Derivative`, `ImageSample`,
    /// `Subgroup*`, `CallResult`, `AtomicResult`, etc.).
    has_cf_sensitive_op: bool,
    /// WGSL const-expression (pure tree composed solely of `Literal`/`Constant`/`ZeroValue`).
    is_const_expr: bool,
}

impl ExprDeps {
    fn add_local(&mut self, lv: Handle<LocalVariable>) {
        if self.reads_any_local {
            return;
        }
        if let Err(pos) = self.locals.binary_search(&lv) {
            if self.locals.len() >= MAX_TRACKED_LOCALS {
                self.reads_any_local = true;
                self.locals.clear();
            } else {
                self.locals.insert(pos, lv);
            }
        }
    }

    fn merge_child(&mut self, child: &ExprDeps) {
        self.reads_mutable_mem |= child.reads_mutable_mem;
        self.has_cf_sensitive_op |= child.has_cf_sensitive_op;
        self.is_const_expr &= child.is_const_expr;
        if child.reads_any_local {
            self.reads_any_local = true;
            self.locals.clear();
        } else if !self.reads_any_local {
            for &lv in &child.locals {
                self.add_local(lv);
            }
        }
    }

    #[inline]
    fn reads_local(&self, lv: Handle<LocalVariable>) -> bool {
        self.reads_any_local || self.locals.binary_search(&lv).is_ok()
    }

    #[inline]
    fn reads_any_in(&self, locals: &HashSet<Handle<LocalVariable>>) -> bool {
        if locals.is_empty() {
            return false;
        }
        self.reads_any_local || self.locals.iter().any(|lv| locals.contains(lv))
    }
}

fn compute_single_expr_deps(
    expr: &Expression,
    deps: &[ExprDeps],
    remap: &[Handle<Expression>],
    local_origins: &[Option<Handle<LocalVariable>>],
    escaped_locals: &HashSet<Handle<LocalVariable>>,
    uniform_ptr_origins: &[bool],
) -> ExprDeps {
    match expr {
        Expression::Literal(_) | Expression::Constant(_) | Expression::ZeroValue(_) => ExprDeps {
            is_const_expr: true,
            ..Default::default()
        },
        Expression::Override(_)
        | Expression::FunctionArgument(_)
        | Expression::GlobalVariable(_)
        | Expression::LocalVariable(_) => ExprDeps::default(),
        Expression::Load { pointer } => {
            let ptr = resolve_remap(remap, *pointer);
            let mut out = ExprDeps::default();
            out.merge_child(&deps[ptr.index()]);
            out.is_const_expr = false;
            match local_origins[ptr.index()] {
                Some(lv) if !escaped_locals.contains(&lv) => out.add_local(lv),
                Some(_) => out.reads_mutable_mem = true,
                None => {
                    if !uniform_ptr_origins[ptr.index()] {
                        out.reads_mutable_mem = true;
                    }
                }
            }
            out
        }
        Expression::ImageLoad { .. }
        | Expression::CooperativeLoad { .. }
        | Expression::WorkGroupUniformLoadResult { .. }
        | Expression::RayQueryGetIntersection { .. }
        | Expression::RayQueryVertexPositions { .. }
        | Expression::RayQueryProceedResult => {
            let mut out = ExprDeps::default();
            visit_expr_children(expr, |c| {
                let rc = resolve_remap(remap, c);
                out.merge_child(&deps[rc.index()]);
            });
            out.is_const_expr = false;
            out.reads_mutable_mem = true;
            out.has_cf_sensitive_op = true;
            out
        }
        Expression::Derivative { .. }
        | Expression::ImageSample { .. }
        | Expression::SubgroupBallotResult
        | Expression::SubgroupOperationResult { .. }
        | Expression::CallResult(_)
        | Expression::AtomicResult { .. } => {
            let mut out = ExprDeps::default();
            visit_expr_children(expr, |c| {
                let rc = resolve_remap(remap, c);
                out.merge_child(&deps[rc.index()]);
            });
            out.is_const_expr = false;
            out.has_cf_sensitive_op = true;
            out
        }
        Expression::ImageQuery { .. }
        | Expression::CooperativeMultiplyAdd { .. }
        | Expression::ArrayLength(_) => {
            let mut out = ExprDeps::default();
            visit_expr_children(expr, |c| {
                let rc = resolve_remap(remap, c);
                out.merge_child(&deps[rc.index()]);
            });
            out.is_const_expr = false;
            out
        }
        // Pure value/pointer constructors and arithmetic expressions.
        Expression::Access { .. }
        | Expression::AccessIndex { .. }
        | Expression::Splat { .. }
        | Expression::Swizzle { .. }
        | Expression::Compose { .. }
        | Expression::Unary { .. }
        | Expression::Binary { .. }
        | Expression::Select { .. }
        | Expression::Relational { .. }
        | Expression::Math { .. }
        | Expression::As { .. } => {
            let mut out = ExprDeps {
                is_const_expr: true,
                ..Default::default()
            };
            visit_expr_children(expr, |c| {
                let rc = resolve_remap(remap, c);
                out.merge_child(&deps[rc.index()]);
            });
            out
        }
    }
}

/// Precompute conservative WGSL/Tint const-eval guards for forwarding constant expressions into
/// `Load` sites:
/// * `used_by_float_bitcast[h]`: `h` feeds `bitcast<f32>(...)` (must reject NaN/Inf/subnormal/-0.0).
/// * `unsafe_for_const_target[h]`: `h` feeds an op where substituting a constant expression could
///   trigger WGSL const-eval rejection (`Divide`/`Modulo`/`Shift*`, float arithmetic, `Math`,
///   `Relational`, `Access.index`, numeric `As { convert: Some(_) }`, or signed `Unary::Negate`).
fn compute_const_target_guards(
    func: &Function,
    resolved: &[Option<TypeInner>],
) -> (Vec<bool>, Vec<bool>) {
    let n = func.expressions.len();
    let mut used_by_float_bitcast = vec![false; n];
    let mut unsafe_for_const_target = vec![false; n];

    for (h, expr) in func.expressions.iter() {
        match expr {
            Expression::Access { index, .. } => {
                unsafe_for_const_target[index.index()] = true;
            }
            Expression::As {
                expr: inner,
                kind,
                convert,
            } => {
                if convert.is_some() {
                    unsafe_for_const_target[inner.index()] = true;
                } else if *kind == ScalarKind::Float {
                    used_by_float_bitcast[inner.index()] = true;
                }
            }
            Expression::Binary { op, left, right } => {
                let is_dangerous_op = matches!(
                    op,
                    BinaryOperator::Divide
                        | BinaryOperator::Modulo
                        | BinaryOperator::ShiftLeft
                        | BinaryOperator::ShiftRight
                );
                let scalar_kind = resolved[h.index()]
                    .as_ref()
                    .and_then(scalar_of_type_inner)
                    .map(|s| s.kind);
                let is_float_or_unknown_arith = matches!(
                    op,
                    BinaryOperator::Add | BinaryOperator::Subtract | BinaryOperator::Multiply
                ) && !matches!(
                    scalar_kind,
                    Some(ScalarKind::Uint)
                );
                if is_dangerous_op || is_float_or_unknown_arith {
                    unsafe_for_const_target[left.index()] = true;
                    unsafe_for_const_target[right.index()] = true;
                }
            }
            Expression::Unary {
                op: UnaryOperator::Negate,
                expr: inner,
            } => {
                unsafe_for_const_target[inner.index()] = true;
            }
            Expression::Math { .. } | Expression::Relational { .. } => {
                visit_expr_children(expr, |c| {
                    unsafe_for_const_target[c.index()] = true;
                });
            }
            _ => {}
        }
    }

    // Propagate `unsafe_for_const_target` backward through pure value-producing expressions so a
    // constant forwarded into e.g. `vec2(x, 1.0)` feeding `sqrt(...)`, `v_sh + 16u` feeding `<<`,
    // or `abs(-v_big)` feeding `3.3e38 + ...` never turns a runtime sub-expression into a rejected
    // WGSL const-expression.
    let handles: Vec<Handle<Expression>> = func.expressions.iter().map(|(h, _)| h).collect();
    for h in handles.into_iter().rev() {
        if !unsafe_for_const_target[h.index()] {
            continue;
        }
        match &func.expressions[h] {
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
                visit_expr_children(&func.expressions[h], |c| {
                    unsafe_for_const_target[c.index()] = true;
                });
            }
            _ => {}
        }
    }

    (used_by_float_bitcast, unsafe_for_const_target)
}

#[inline]
fn can_forward_to_load(
    h_load: Handle<Expression>,
    target: Handle<Expression>,
    func: &Function,
    deps: &[ExprDeps],
    used_by_float_bitcast: &[bool],
    unsafe_for_const_target: &[bool],
) -> bool {
    if !deps[target.index()].is_const_expr {
        return true;
    }
    let idx = h_load.index();
    if unsafe_for_const_target[idx] {
        return false;
    }
    if used_by_float_bitcast[idx] {
        match func.expressions[target] {
            Expression::Literal(Literal::U32(u)) => is_safe_wgsl_f32_literal(f32::from_bits(u)),
            Expression::Literal(Literal::I32(i)) => {
                is_safe_wgsl_f32_literal(f32::from_bits(i as u32))
            }
            _ => false,
        }
    } else {
        true
    }
}

/// Summary of writes and side effects inside a nested control-flow block (`Block`/`If`/`Loop`/`Switch`).
#[derive(Debug, Default)]
struct BlockEffects {
    written_locals: HashSet<Handle<LocalVariable>>,
    mutates_mem: bool,
}

fn collect_block_effects(
    block: &Block,
    local_origins: &[Option<Handle<LocalVariable>>],
    escaped_locals: &HashSet<Handle<LocalVariable>>,
    out: &mut BlockEffects,
) {
    for stmt in block.iter() {
        match stmt {
            Statement::Emit(_)
            | Statement::Break
            | Statement::Continue
            | Statement::Return { .. }
            | Statement::Kill
            | Statement::SubgroupBallot { .. }
            | Statement::SubgroupCollectiveOperation { .. }
            | Statement::SubgroupGather { .. } => {}
            Statement::Block(inner) => {
                collect_block_effects(inner, local_origins, escaped_locals, out);
            }
            Statement::If { accept, reject, .. } => {
                collect_block_effects(accept, local_origins, escaped_locals, out);
                collect_block_effects(reject, local_origins, escaped_locals, out);
            }
            Statement::Switch { cases, .. } => {
                for case in cases {
                    collect_block_effects(&case.body, local_origins, escaped_locals, out);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                collect_block_effects(body, local_origins, escaped_locals, out);
                collect_block_effects(continuing, local_origins, escaped_locals, out);
            }
            Statement::Store { pointer, .. } => match local_origins[pointer.index()] {
                Some(lv) if !escaped_locals.contains(&lv) => {
                    out.written_locals.insert(lv);
                }
                _ => {
                    out.mutates_mem = true;
                }
            },
            Statement::ImageStore { .. }
            | Statement::ImageAtomic { .. }
            | Statement::Atomic { .. }
            | Statement::WorkGroupUniformLoad { .. }
            | Statement::Call { .. }
            | Statement::RayQuery { .. }
            | Statement::RayPipelineFunction(_)
            | Statement::CooperativeStore { .. }
            | Statement::ControlBarrier(_)
            | Statement::MemoryBarrier(_) => {
                out.mutates_mem = true;
            }
        }
    }
}

fn invalidate_known_for_effects(
    known_local: &mut HashMap<Handle<LocalVariable>, Handle<Expression>>,
    effects: &BlockEffects,
    remap: &[Handle<Expression>],
    deps: &[ExprDeps],
) {
    known_local.retain(|&lv, &mut val| {
        if effects.written_locals.contains(&lv) {
            return false;
        }
        let d = &deps[resolve_remap(remap, val).index()];
        if d.has_cf_sensitive_op {
            return false;
        }
        if effects.mutates_mem && d.reads_mutable_mem {
            return false;
        }
        if d.reads_any_in(&effects.written_locals) {
            return false;
        }
        true
    });
}

struct ForwardContext<'a> {
    func: &'a Function,
    local_origins: &'a [Option<Handle<LocalVariable>>],
    escaped_locals: &'a HashSet<Handle<LocalVariable>>,
    uniform_ptr_origins: &'a [bool],
    used_by_float_bitcast: &'a [bool],
    unsafe_for_const_target: &'a [bool],
    deps: Vec<ExprDeps>,
    remap: Vec<Handle<Expression>>,
    forwarded_loads: Vec<Handle<Expression>>,
}

fn walk_forward_block(
    block: &Block,
    known_local: &mut HashMap<Handle<LocalVariable>, Handle<Expression>>,
    fctx: &mut ForwardContext<'_>,
    stats: &mut IrOptStats,
) {
    for stmt in block.iter() {
        match stmt {
            Statement::Emit(range) => {
                for h in range.clone() {
                    let expr = &fctx.func.expressions[h];
                    // Dynamically recompute deps using already-forwarded children.
                    let updated_deps = compute_single_expr_deps(
                        expr,
                        &fctx.deps,
                        &fctx.remap,
                        fctx.local_origins,
                        fctx.escaped_locals,
                        fctx.uniform_ptr_origins,
                    );
                    fctx.deps[h.index()] = updated_deps;

                    if let Expression::Load { pointer } = *expr {
                        let ptr = resolve_remap(&fctx.remap, pointer);
                        if let Expression::LocalVariable(lv) = fctx.func.expressions[ptr]
                            && !fctx.escaped_locals.contains(&lv)
                        {
                            if let Some(&candidate) = known_local.get(&lv) {
                                let target = resolve_remap(&fctx.remap, candidate);
                                if target != h
                                    && target.index() < h.index()
                                    && can_forward_to_load(
                                        h,
                                        target,
                                        fctx.func,
                                        &fctx.deps,
                                        fctx.used_by_float_bitcast,
                                        fctx.unsafe_for_const_target,
                                    )
                                {
                                    fctx.remap[h.index()] = target;
                                    fctx.deps[h.index()] = fctx.deps[target.index()].clone();
                                    fctx.forwarded_loads.push(h);
                                    stats.locals_forwarded += 1;
                                }
                            } else {
                                // Record this load for straight-line load-to-load reuse until `lv` is written.
                                known_local.insert(lv, h);
                            }
                        }
                    }
                }
            }
            Statement::Store { pointer, value } => {
                let ptr = resolve_remap(&fctx.remap, *pointer);
                let val = resolve_remap(&fctx.remap, *value);
                match fctx.local_origins[ptr.index()] {
                    Some(lv) if !fctx.escaped_locals.contains(&lv) => {
                        // Invalidate `lv` and any tracked entry whose expression reads `lv`.
                        known_local.retain(|&k, &mut v| {
                            k != lv
                                && !fctx.deps[resolve_remap(&fctx.remap, v).index()].reads_local(lv)
                        });
                        // Only record whole-local stores whose value does not self-read `lv`.
                        if matches!(fctx.func.expressions[ptr], Expression::LocalVariable(_))
                            && !fctx.deps[val.index()].reads_local(lv)
                        {
                            known_local.insert(lv, val);
                        }
                    }
                    _ => {
                        // Non-local or escaped-local store: invalidate all mutable-memory-dependent entries.
                        known_local.retain(|_, &mut v| {
                            !fctx.deps[resolve_remap(&fctx.remap, v).index()].reads_mutable_mem
                        });
                    }
                }
            }
            Statement::Call { .. }
            | Statement::Atomic { .. }
            | Statement::ImageStore { .. }
            | Statement::ImageAtomic { .. }
            | Statement::RayQuery { .. }
            | Statement::RayPipelineFunction(_)
            | Statement::CooperativeStore { .. } => {
                known_local.retain(|_, &mut v| {
                    !fctx.deps[resolve_remap(&fctx.remap, v).index()].reads_mutable_mem
                });
            }
            Statement::ControlBarrier(_)
            | Statement::MemoryBarrier(_)
            | Statement::WorkGroupUniformLoad { .. } => {
                known_local.retain(|_, &mut v| {
                    let d = &fctx.deps[resolve_remap(&fctx.remap, v).index()];
                    !d.reads_mutable_mem && !d.has_cf_sensitive_op
                });
            }
            Statement::Kill => {
                known_local.retain(|_, &mut v| {
                    !fctx.deps[resolve_remap(&fctx.remap, v).index()].has_cf_sensitive_op
                });
            }
            Statement::Break | Statement::Continue | Statement::Return { .. } => {
                known_local.clear();
            }
            Statement::Block(inner) => {
                let mut inner_known = HashMap::new();
                walk_forward_block(inner, &mut inner_known, fctx, stats);
                let mut effects = BlockEffects::default();
                collect_block_effects(inner, fctx.local_origins, fctx.escaped_locals, &mut effects);
                invalidate_known_for_effects(known_local, &effects, &fctx.remap, &fctx.deps);
            }
            Statement::If { accept, reject, .. } => {
                let mut accept_known = HashMap::new();
                walk_forward_block(accept, &mut accept_known, fctx, stats);
                let mut reject_known = HashMap::new();
                walk_forward_block(reject, &mut reject_known, fctx, stats);
                let mut effects = BlockEffects::default();
                collect_block_effects(
                    accept,
                    fctx.local_origins,
                    fctx.escaped_locals,
                    &mut effects,
                );
                collect_block_effects(
                    reject,
                    fctx.local_origins,
                    fctx.escaped_locals,
                    &mut effects,
                );
                invalidate_known_for_effects(known_local, &effects, &fctx.remap, &fctx.deps);
            }
            Statement::Switch { cases, .. } => {
                let mut effects = BlockEffects::default();
                for case in cases {
                    let mut case_known = HashMap::new();
                    walk_forward_block(&case.body, &mut case_known, fctx, stats);
                    collect_block_effects(
                        &case.body,
                        fctx.local_origins,
                        fctx.escaped_locals,
                        &mut effects,
                    );
                }
                invalidate_known_for_effects(known_local, &effects, &fctx.remap, &fctx.deps);
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                let mut body_known = HashMap::new();
                walk_forward_block(body, &mut body_known, fctx, stats);
                let mut cont_known = HashMap::new();
                walk_forward_block(continuing, &mut cont_known, fctx, stats);
                let mut effects = BlockEffects::default();
                collect_block_effects(body, fctx.local_origins, fctx.escaped_locals, &mut effects);
                collect_block_effects(
                    continuing,
                    fctx.local_origins,
                    fctx.escaped_locals,
                    &mut effects,
                );
                invalidate_known_for_effects(known_local, &effects, &fctx.remap, &fctx.deps);
            }
            Statement::SubgroupBallot { .. }
            | Statement::SubgroupCollectiveOperation { .. }
            | Statement::SubgroupGather { .. } => {}
        }
    }
}

pub(super) fn forward_local_loads(ctx: &ModuleContext<'_>, func: &mut Function, stats: &mut IrOptStats) {
    let n = func.expressions.len();
    if n == 0 || func.local_variables.is_empty() {
        return;
    }

    let local_origins = compute_local_ptr_origins(func);
    let escaped_locals = compute_escaped_locals(func, &local_origins);
    let uniform_ptr_origins = compute_uniform_ptr_origins(ctx, func);
    let resolved = infer_all_expr_types(ctx, func);
    let (used_by_float_bitcast, unsafe_for_const_target) =
        compute_const_target_guards(func, &resolved);

    let handles: Vec<Handle<Expression>> = func.expressions.iter().map(|(h, _)| h).collect();
    let remap_init = handles.clone();
    let mut deps: Vec<ExprDeps> = vec![ExprDeps::default(); n];
    for (h, expr) in func.expressions.iter() {
        deps[h.index()] = compute_single_expr_deps(
            expr,
            &deps,
            &remap_init,
            &local_origins,
            &escaped_locals,
            &uniform_ptr_origins,
        );
    }

    // Seed known values from non-escaped `LocalVariable.init` (strictly pre-emitted handles so
    // forwarding never references an unemitted expression).
    let mut known_local: HashMap<Handle<LocalVariable>, Handle<Expression>> = HashMap::new();
    for (lv, local) in func.local_variables.iter() {
        if !escaped_locals.contains(&lv)
            && let Some(init_h) = local.init
            && !is_emittable_expr(&func.expressions[init_h])
        {
            known_local.insert(lv, init_h);
        }
    }

    let (remap, forwarded_loads) = {
        let mut fctx = ForwardContext {
            func,
            local_origins: &local_origins,
            escaped_locals: &escaped_locals,
            uniform_ptr_origins: &uniform_ptr_origins,
            used_by_float_bitcast: &used_by_float_bitcast,
            unsafe_for_const_target: &unsafe_for_const_target,
            deps,
            remap: remap_init,
            forwarded_loads: Vec::new(),
        };
        walk_forward_block(&func.body, &mut known_local, &mut fctx, stats);
        (fctx.remap, fctx.forwarded_loads)
    };

    if forwarded_loads.is_empty() {
        return;
    }

    // Flatten remap chains to their final root handles.
    let flat_remap: Vec<Handle<Expression>> = handles
        .iter()
        .map(|&h| resolve_remap(&remap, h))
        .collect();

    for (_, expr) in func.expressions.iter_mut() {
        remap_expr_children(expr, |c| flat_remap[c.index()]);
    }
    remap_block_exprs(&mut func.body, false, &|h| flat_remap[h.index()]);
    for (_, local) in func.local_variables.iter_mut() {
        if let Some(ref mut init_h) = local.init {
            *init_h = flat_remap[init_h.index()];
        }
    }

    // Neutralize forwarded `Load` handles so `prune_dead_locals` and
    // `compact_live_expressions_and_emits` no longer see them as live loads.
    for h in forwarded_loads {
        func.expressions[h] = Expression::Literal(Literal::Bool(false));
        func.named_expressions.shift_remove(&h);
    }
}
