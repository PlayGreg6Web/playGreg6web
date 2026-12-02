//! Pure-float scalar `u32 -> f32` local variable retyping (`#663`, `#2419`).
//!
//! Complements `retype_locals::retype_f32_locals_to_u32` for RDNA2 SGPRs (`s_N: u32`) that carry
//! float shader constants / material parameters loaded from CBVs (`s_N = cbv[K]`) or float values
//! (`s_N = bitcast<u32>(f)`) and are read exclusively via `bitcast<f32>(s_N)`.
//!
//! Strict bit-exactness & Tint const-eval invariants:
//! * Only retypes non-escaped, whole-local-accessed scalar `u32` locals that have **ZERO** direct
//!   `u32` or `bitcast<i32>` uses anywhere (100% of loads are consumed via `bitcast<f32>(load)`).
//! * Disqualifies any local with a non-safe literal or constant-expression store/initializer so
//!   no unsafe `f32` literal (`NaN`, `±Inf`, `-0.0`, subnormal, `|f| >= 3.4e38`) or Tint-rejected
//!   const-eval `bitcast<f32>(const)` is ever created.
//! * Requires strict net bitcast reduction (`saved_bitcasts > added_bitcasts`), guaranteeing
//!   monotone convergence and zero oscillation with `retype_f32_locals_to_u32`.

use std::collections::HashSet;

use naga::{
    Arena, AtomicFunction, Block, Expression, Function, GatherMode, Handle, Literal, LocalVariable,
    Range, RayPipelineFunction, RayQueryFunction, Scalar, ScalarKind, Span, Statement, SwitchCase,
    Type, TypeInner,
};

use super::ir_helpers::{
    compute_escaped_locals, compute_local_ptr_origins, is_emittable_expr, is_safe_wgsl_f32_literal,
    remap_block_exprs, remap_expr_children, visit_expr_children,
};
use super::type_infer::infer_all_expr_types;
use super::{IrOptStats, ModuleContext};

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

fn mark_non_whole_local_stores(
    block: &Block,
    func: &Function,
    local_origins: &[Option<Handle<LocalVariable>>],
    disqualified: &mut [bool],
) {
    for stmt in block.iter() {
        match stmt {
            Statement::Store { pointer, .. } => {
                if let Some(lv) = local_origins[pointer.index()]
                    && !matches!(func.expressions[*pointer], Expression::LocalVariable(_))
                {
                    disqualified[lv.index()] = true;
                }
            }
            Statement::Block(inner) => {
                mark_non_whole_local_stores(inner, func, local_origins, disqualified);
            }
            Statement::If { accept, reject, .. } => {
                mark_non_whole_local_stores(accept, func, local_origins, disqualified);
                mark_non_whole_local_stores(reject, func, local_origins, disqualified);
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    mark_non_whole_local_stores(&c.body, func, local_origins, disqualified);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                mark_non_whole_local_stores(body, func, local_origins, disqualified);
                mark_non_whole_local_stores(continuing, func, local_origins, disqualified);
            }
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn inspect_stmt_uses(
    block: &Block,
    func: &Function,
    eligible: &[bool],
    resolved: &[Option<TypeInner>],
    is_const: &[bool],
    load_of_eligible: &[Option<Handle<LocalVariable>>],
    disqualified: &mut [bool],
    store_saved: &mut [usize],
    store_added: &mut [usize],
) {
    let mark_direct_use = |h: Handle<Expression>, disq: &mut [bool]| {
        if let Some(lv) = load_of_eligible[h.index()] {
            disq[lv.index()] = true;
        }
    };

    for stmt in block.iter() {
        match stmt {
            Statement::Emit(_)
            | Statement::Break
            | Statement::Continue
            | Statement::Kill
            | Statement::ControlBarrier(_)
            | Statement::MemoryBarrier(_) => {}
            Statement::Block(inner) => inspect_stmt_uses(
                inner,
                func,
                eligible,
                resolved,
                is_const,
                load_of_eligible,
                disqualified,
                store_saved,
                store_added,
            ),
            Statement::If {
                condition,
                accept,
                reject,
            } => {
                mark_direct_use(*condition, disqualified);
                inspect_stmt_uses(
                    accept,
                    func,
                    eligible,
                    resolved,
                    is_const,
                    load_of_eligible,
                    disqualified,
                    store_saved,
                    store_added,
                );
                inspect_stmt_uses(
                    reject,
                    func,
                    eligible,
                    resolved,
                    is_const,
                    load_of_eligible,
                    disqualified,
                    store_saved,
                    store_added,
                );
            }
            Statement::Switch { selector, cases } => {
                mark_direct_use(*selector, disqualified);
                for c in cases {
                    inspect_stmt_uses(
                        &c.body,
                        func,
                        eligible,
                        resolved,
                        is_const,
                        load_of_eligible,
                        disqualified,
                        store_saved,
                        store_added,
                    );
                }
            }
            Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                inspect_stmt_uses(
                    body,
                    func,
                    eligible,
                    resolved,
                    is_const,
                    load_of_eligible,
                    disqualified,
                    store_saved,
                    store_added,
                );
                inspect_stmt_uses(
                    continuing,
                    func,
                    eligible,
                    resolved,
                    is_const,
                    load_of_eligible,
                    disqualified,
                    store_saved,
                    store_added,
                );
                if let Some(cond) = break_if {
                    mark_direct_use(*cond, disqualified);
                }
            }
            Statement::Return { value } => {
                if let Some(v) = value {
                    mark_direct_use(*v, disqualified);
                }
            }
            Statement::Store { pointer, value } => {
                if let Expression::LocalVariable(lv) = func.expressions[*pointer]
                    && eligible[lv.index()]
                {
                    match func.expressions[*value] {
                        Expression::As {
                            expr: x,
                            kind: ScalarKind::Uint,
                            convert: None,
                        } if resolved[x.index()].as_ref()
                            == Some(&TypeInner::Scalar(Scalar::F32)) =>
                        {
                            store_saved[lv.index()] += 1;
                        }
                        Expression::ZeroValue(_) => {
                            // Neutral: stores `0.0f`.
                        }
                        Expression::Literal(Literal::U32(bits)) => {
                            if !is_safe_wgsl_f32_literal(f32::from_bits(bits)) {
                                disqualified[lv.index()] = true;
                            }
                        }
                        _ => {
                            // Must be runtime (never const-eval `bitcast<f32>(const)`).
                            mark_direct_use(*value, disqualified);
                            if is_const[value.index()] {
                                disqualified[lv.index()] = true;
                            } else {
                                store_added[lv.index()] += 1;
                            }
                        }
                    }
                } else {
                    mark_direct_use(*pointer, disqualified);
                    mark_direct_use(*value, disqualified);
                }
            }
            Statement::ImageStore {
                image,
                coordinate,
                array_index,
                value,
            } => {
                mark_direct_use(*image, disqualified);
                mark_direct_use(*coordinate, disqualified);
                if let Some(a) = array_index {
                    mark_direct_use(*a, disqualified);
                }
                mark_direct_use(*value, disqualified);
            }
            Statement::ImageAtomic {
                image,
                coordinate,
                array_index,
                value,
                ..
            } => {
                mark_direct_use(*image, disqualified);
                mark_direct_use(*coordinate, disqualified);
                if let Some(a) = array_index {
                    mark_direct_use(*a, disqualified);
                }
                mark_direct_use(*value, disqualified);
            }
            Statement::Atomic {
                pointer,
                fun,
                value,
                ..
            } => {
                mark_direct_use(*pointer, disqualified);
                if let AtomicFunction::Exchange {
                    compare: Some(cmp),
                } = fun
                {
                    mark_direct_use(*cmp, disqualified);
                }
                mark_direct_use(*value, disqualified);
            }
            Statement::WorkGroupUniformLoad { pointer, .. } => {
                mark_direct_use(*pointer, disqualified);
            }
            Statement::Call { arguments, .. } => {
                for a in arguments {
                    mark_direct_use(*a, disqualified);
                }
            }
            Statement::RayQuery { query, fun } => {
                mark_direct_use(*query, disqualified);
                match fun {
                    RayQueryFunction::Initialize {
                        acceleration_structure,
                        descriptor,
                    } => {
                        mark_direct_use(*acceleration_structure, disqualified);
                        mark_direct_use(*descriptor, disqualified);
                    }
                    RayQueryFunction::GenerateIntersection { hit_t } => {
                        mark_direct_use(*hit_t, disqualified);
                    }
                    RayQueryFunction::Proceed { .. }
                    | RayQueryFunction::ConfirmIntersection
                    | RayQueryFunction::Terminate => {}
                }
            }
            Statement::SubgroupBallot { predicate, .. } => {
                if let Some(p) = predicate {
                    mark_direct_use(*p, disqualified);
                }
            }
            Statement::SubgroupCollectiveOperation { argument, .. } => {
                mark_direct_use(*argument, disqualified);
            }
            Statement::SubgroupGather { mode, argument, .. } => {
                mark_direct_use(*argument, disqualified);
                match mode {
                    GatherMode::Broadcast(idx)
                    | GatherMode::Shuffle(idx)
                    | GatherMode::ShuffleDown(idx)
                    | GatherMode::ShuffleUp(idx)
                    | GatherMode::ShuffleXor(idx)
                    | GatherMode::QuadBroadcast(idx) => {
                        mark_direct_use(*idx, disqualified);
                    }
                    GatherMode::BroadcastFirst | GatherMode::QuadSwap(_) => {}
                }
            }
            Statement::CooperativeStore { target, data } => {
                mark_direct_use(*target, disqualified);
                mark_direct_use(data.pointer, disqualified);
                mark_direct_use(data.stride, disqualified);
            }
            Statement::RayPipelineFunction(RayPipelineFunction::TraceRay {
                acceleration_structure,
                descriptor,
                payload,
            }) => {
                mark_direct_use(*acceleration_structure, disqualified);
                mark_direct_use(*descriptor, disqualified);
                mark_direct_use(*payload, disqualified);
            }
        }
    }
}

/// Retype non-escaped scalar `u32` locals that are read **exclusively** via `bitcast<f32>(load)`
/// (zero integer uses) to `f32` whenever doing so strictly reduces bitcasts (`saved > added`).
pub(super) fn retype_u32_locals_to_f32(
    ctx: &ModuleContext<'_>,
    func: &mut Function,
    f32_ty: Handle<Type>,
    stats: &mut IrOptStats,
) {
    let n = func.expressions.len();
    let num_locals = func.local_variables.len();
    if n == 0 || num_locals == 0 || func.body.is_empty() {
        return;
    }

    let local_origins = compute_local_ptr_origins(func);
    let escaped_locals: HashSet<Handle<LocalVariable>> =
        compute_escaped_locals(func, &local_origins);
    let resolved = infer_all_expr_types(ctx, func);
    let mut is_const = vec![false; n];
    for (h, expr) in func.expressions.iter() {
        is_const[h.index()] = expr_is_wgsl_const(expr, &is_const);
    }

    let mut disqualified = vec![false; num_locals];
    for (_, expr) in func.expressions.iter() {
        if let Expression::Load { pointer } = *expr
            && let Some(lv) = local_origins[pointer.index()]
            && !matches!(func.expressions[pointer], Expression::LocalVariable(_))
        {
            disqualified[lv.index()] = true;
        }
    }
    mark_non_whole_local_stores(&func.body, func, &local_origins, &mut disqualified);

    let mut eligible = vec![false; num_locals];
    let mut any_eligible = false;
    for (lv, local) in func.local_variables.iter() {
        let idx = lv.index();
        if escaped_locals.contains(&lv) || disqualified[idx] {
            continue;
        }
        if ctx.types[local.ty].inner != TypeInner::Scalar(Scalar::U32) {
            continue;
        }
        let init_ok = match local.init {
            None => true,
            Some(init_h) => match func.expressions[init_h] {
                Expression::ZeroValue(_) => true,
                Expression::Literal(Literal::U32(bits)) => {
                    is_safe_wgsl_f32_literal(f32::from_bits(bits))
                }
                _ => false,
            },
        };
        if init_ok {
            eligible[idx] = true;
            any_eligible = true;
        }
    }
    if !any_eligible {
        return;
    }

    let mut load_of_eligible: Vec<Option<Handle<LocalVariable>>> = vec![None; n];
    for (h, expr) in func.expressions.iter() {
        if let Expression::Load { pointer } = *expr
            && let Expression::LocalVariable(lv) = func.expressions[pointer]
            && eligible[lv.index()]
        {
            load_of_eligible[h.index()] = Some(lv);
        }
    }

    let mut f32_bc_uses = vec![0usize; n];
    for (_, expr) in func.expressions.iter() {
        match *expr {
            Expression::As {
                expr: child,
                kind: ScalarKind::Float,
                convert: None,
            } if load_of_eligible[child.index()].is_some() => {
                f32_bc_uses[child.index()] += 1;
            }
            _ => {
                visit_expr_children(expr, |c| {
                    if let Some(lv) = load_of_eligible[c.index()] {
                        disqualified[lv.index()] = true;
                    }
                });
            }
        }
    }

    let mut store_saved = vec![0usize; num_locals];
    let mut store_added = vec![0usize; num_locals];
    inspect_stmt_uses(
        &func.body,
        func,
        &eligible,
        &resolved,
        &is_const,
        &load_of_eligible,
        &mut disqualified,
        &mut store_saved,
        &mut store_added,
    );

    let mut total_saved = store_saved;
    let total_added = store_added;
    for idx in 0..n {
        if let Some(lv) = load_of_eligible[idx] {
            total_saved[lv.index()] += f32_bc_uses[idx];
        }
    }

    let mut retyped = vec![false; num_locals];
    let mut any_retyped = false;
    for idx in 0..num_locals {
        if eligible[idx] && !disqualified[idx] && total_saved[idx] > total_added[idx] {
            retyped[idx] = true;
            any_retyped = true;
        }
    }
    if !any_retyped {
        return;
    }

    // Rebuild `func.expressions` in ascending topological order.
    let mut new_exprs: Arena<Expression> = Arena::new();
    let mut old_to_new: Vec<Handle<Expression>> = Vec::with_capacity(n);
    let mut old_to_new_f32_load: Vec<Option<Handle<Expression>>> = vec![None; n];
    let mut dropped_emits = vec![false; n];
    let mut bitcasts_saved = 0usize;

    for (old_h, expr) in func.expressions.iter() {
        let idx = old_h.index();
        let span = func.expressions.get_span(old_h);

        if let Some(lv) = load_of_eligible[idx]
            && retyped[lv.index()]
        {
            let Expression::Load { pointer } = *expr else {
                unreachable!();
            };
            let new_ptr = old_to_new[pointer.index()];
            let new_load = new_exprs.append(Expression::Load { pointer: new_ptr }, span);
            old_to_new_f32_load[idx] = Some(new_load);
            old_to_new.push(new_load);
            continue;
        }

        if let Expression::As {
            expr: child,
            kind: ScalarKind::Float,
            convert: None,
        } = *expr
            && let Some(load_f32) = old_to_new_f32_load[child.index()]
        {
            old_to_new.push(load_f32);
            dropped_emits[idx] = true;
            bitcasts_saved += 1;
            continue;
        }

        let mut cloned = expr.clone();
        remap_expr_children(&mut cloned, |c| old_to_new[c.index()]);
        let new_h = new_exprs.append(cloned, span);
        old_to_new.push(new_h);
    }

    // Update `local_variables` types and initializers.
    for (lv, local) in func.local_variables.iter_mut() {
        if retyped[lv.index()] {
            local.ty = f32_ty;
            if let Some(old_init) = local.init {
                let f = match func.expressions[old_init] {
                    Expression::Literal(Literal::U32(bits)) => f32::from_bits(bits),
                    Expression::ZeroValue(_) => 0.0_f32,
                    _ => unreachable!(),
                };
                let lit_h =
                    new_exprs.append(Expression::Literal(Literal::F32(f)), Span::UNDEFINED);
                local.init = Some(lit_h);
            }
        } else if let Some(ref mut init_h) = local.init {
            *init_h = old_to_new[init_h.index()];
        }
    }

    struct RewriteCtx<'a> {
        old_exprs: &'a Arena<Expression>,
        resolved: &'a [Option<TypeInner>],
        retyped: &'a [bool],
        old_to_new: &'a [Handle<Expression>],
        dropped_emits: &'a [bool],
        bitcasts_saved: usize,
    }

    fn rewrite_block(
        block: &mut Block,
        new_exprs: &mut Arena<Expression>,
        rctx: &mut RewriteCtx<'_>,
    ) {
        let old_block = std::mem::replace(block, Block::new());
        let mut new_block = Block::with_capacity(old_block.len());

        for (stmt, span) in old_block.span_into_iter() {
            match stmt {
                Statement::Emit(range) => {
                    let mut surviving: Vec<Handle<Expression>> = Vec::new();
                    for old_h in range {
                        let idx = old_h.index();
                        if rctx.dropped_emits[idx] {
                            continue;
                        }
                        let new_h = rctx.old_to_new[idx];
                        if is_emittable_expr(&new_exprs[new_h]) {
                            surviving.push(new_h);
                        }
                    }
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
                Statement::Store { pointer, value } => {
                    if let Expression::LocalVariable(lv) = rctx.old_exprs[pointer]
                        && rctx.retyped[lv.index()]
                    {
                        let new_ptr = rctx.old_to_new[pointer.index()];
                        let new_val = match rctx.old_exprs[value] {
                            Expression::ZeroValue(_) => {
                                new_exprs.append(Expression::Literal(Literal::F32(0.0)), span)
                            }
                            Expression::Literal(Literal::U32(bits)) => new_exprs.append(
                                Expression::Literal(Literal::F32(f32::from_bits(bits))),
                                span,
                            ),
                            Expression::As {
                                expr: x,
                                kind: ScalarKind::Uint,
                                convert: None,
                            } if rctx.resolved[x.index()].as_ref()
                                == Some(&TypeInner::Scalar(Scalar::F32)) =>
                            {
                                rctx.bitcasts_saved += 1;
                                rctx.old_to_new[x.index()]
                            }
                            _ => {
                                let mapped_u = rctx.old_to_new[value.index()];
                                let bc_f = new_exprs.append(
                                    Expression::As {
                                        expr: mapped_u,
                                        kind: ScalarKind::Float,
                                        convert: None,
                                    },
                                    span,
                                );
                                new_block.push(
                                    Statement::Emit(Range::new_from_bounds(bc_f, bc_f)),
                                    span,
                                );
                                bc_f
                            }
                        };
                        new_block.push(
                            Statement::Store {
                                pointer: new_ptr,
                                value: new_val,
                            },
                            span,
                        );
                    } else {
                        new_block.push(
                            Statement::Store {
                                pointer: rctx.old_to_new[pointer.index()],
                                value: rctx.old_to_new[value.index()],
                            },
                            span,
                        );
                    }
                }
                Statement::Block(mut inner) => {
                    rewrite_block(&mut inner, new_exprs, rctx);
                    new_block.push(Statement::Block(inner), span);
                }
                Statement::If {
                    condition,
                    mut accept,
                    mut reject,
                } => {
                    rewrite_block(&mut accept, new_exprs, rctx);
                    rewrite_block(&mut reject, new_exprs, rctx);
                    new_block.push(
                        Statement::If {
                            condition: rctx.old_to_new[condition.index()],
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
                            rewrite_block(&mut c.body, new_exprs, rctx);
                            c
                        })
                        .collect();
                    new_block.push(
                        Statement::Switch {
                            selector: rctx.old_to_new[selector.index()],
                            cases: new_cases,
                        },
                        span,
                    );
                }
                Statement::Loop {
                    mut body,
                    mut continuing,
                    break_if,
                } => {
                    rewrite_block(&mut body, new_exprs, rctx);
                    rewrite_block(&mut continuing, new_exprs, rctx);
                    new_block.push(
                        Statement::Loop {
                            body,
                            continuing,
                            break_if: break_if.map(|h| rctx.old_to_new[h.index()]),
                        },
                        span,
                    );
                }
                other => {
                    let mut tmp = Block::with_capacity(1);
                    tmp.push(other, span);
                    remap_block_exprs(&mut tmp, true, &|h| rctx.old_to_new[h.index()]);
                    if let Some((remapped, remapped_span)) = tmp.span_into_iter().next() {
                        new_block.push(remapped, remapped_span);
                    }
                }
            }
        }

        *block = new_block;
    }

    let mut body = std::mem::take(&mut func.body);
    let mut rctx = RewriteCtx {
        old_exprs: &func.expressions,
        resolved: &resolved,
        retyped: &retyped,
        old_to_new: &old_to_new,
        dropped_emits: &dropped_emits,
        bitcasts_saved,
    };
    rewrite_block(&mut body, &mut new_exprs, &mut rctx);
    let total_saved_bc = rctx.bitcasts_saved;
    func.body = body;

    let old_named = std::mem::take(&mut func.named_expressions);
    for (old_h, name) in old_named {
        let idx = old_h.index();
        if dropped_emits[idx] {
            continue;
        }
        let target = old_to_new[idx];
        if is_emittable_expr(&new_exprs[target]) {
            func.named_expressions.insert(target, name);
        }
    }

    func.expressions = new_exprs;
    stats.bitcasts_cancelled += total_saved_bc;
}
