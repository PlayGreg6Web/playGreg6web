//! Bitcast-free scalar `f32 -> u32` local variable retyping (`#663`, `#2419`).
//!
//! RDNA2 VGPRs (`v_0_`, `v_1_`, ...) are untyped 32-bit registers lowered as `var v_N_: f32`.
//! In compute shaders, many VGPRs hold integer/bitfield values (`u32`/`i32`) across most or all
//! of their lifetime, emitting paired `v_N_ = bitcast<f32>(x)` stores and `bitcast<u32>(v_N_)`
//! loads on every basic block / switch case.
//!
//! [`retype_f32_locals_to_u32`] identifies non-escaped scalar `f32` locals where retyping the
//! local variable storage type to `u32` yields a strict net reduction in bitcasts
//! (`saved_bitcasts > added_bitcasts`). Preserving raw 32-bit patterns in `u32` storage is 100%
//! bit-exact for all IEEE-754 values (including `NaN` payloads, `-0.0`, subnormals, and `±Inf`)
//! and never introduces Tint const-eval `bitcast<f32>(const)` hazards because every re-emitted
//! `bitcast<f32>` consumes a runtime `Expression::Load`.

use std::collections::HashSet;

use naga::{
    Arena, AtomicFunction, Block, Expression, Function, GatherMode, Handle, Literal, LocalVariable,
    Range, RayPipelineFunction, RayQueryFunction, Scalar, ScalarKind, Span, Statement, SwitchCase,
    Type, TypeInner,
};

use super::ir_helpers::{
    compute_escaped_locals, compute_local_ptr_origins, is_emittable_expr, remap_block_exprs,
    remap_expr_children, visit_expr_children,
};
use super::type_infer::infer_all_expr_types;
use super::{IrOptStats, ModuleContext};

fn mark_non_whole_local_accesses(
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
                mark_non_whole_local_accesses(inner, func, local_origins, disqualified);
            }
            Statement::If { accept, reject, .. } => {
                mark_non_whole_local_accesses(accept, func, local_origins, disqualified);
                mark_non_whole_local_accesses(reject, func, local_origins, disqualified);
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    mark_non_whole_local_accesses(&c.body, func, local_origins, disqualified);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                mark_non_whole_local_accesses(body, func, local_origins, disqualified);
                mark_non_whole_local_accesses(continuing, func, local_origins, disqualified);
            }
            _ => {}
        }
    }
}

fn count_stmt_expr_uses(
    block: &Block,
    func: &Function,
    eligible: &[bool],
    resolved: &[Option<TypeInner>],
    direct_f32_uses: &mut [usize],
    store_saved: &mut [usize],
    store_added: &mut [usize],
) {
    for stmt in block.iter() {
        match stmt {
            Statement::Emit(_)
            | Statement::Break
            | Statement::Continue
            | Statement::Kill
            | Statement::ControlBarrier(_)
            | Statement::MemoryBarrier(_) => {}
            Statement::Block(inner) => count_stmt_expr_uses(
                inner,
                func,
                eligible,
                resolved,
                direct_f32_uses,
                store_saved,
                store_added,
            ),
            Statement::If {
                condition,
                accept,
                reject,
            } => {
                direct_f32_uses[condition.index()] += 1;
                count_stmt_expr_uses(
                    accept,
                    func,
                    eligible,
                    resolved,
                    direct_f32_uses,
                    store_saved,
                    store_added,
                );
                count_stmt_expr_uses(
                    reject,
                    func,
                    eligible,
                    resolved,
                    direct_f32_uses,
                    store_saved,
                    store_added,
                );
            }
            Statement::Switch { selector, cases } => {
                direct_f32_uses[selector.index()] += 1;
                for c in cases {
                    count_stmt_expr_uses(
                        &c.body,
                        func,
                        eligible,
                        resolved,
                        direct_f32_uses,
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
                count_stmt_expr_uses(
                    body,
                    func,
                    eligible,
                    resolved,
                    direct_f32_uses,
                    store_saved,
                    store_added,
                );
                count_stmt_expr_uses(
                    continuing,
                    func,
                    eligible,
                    resolved,
                    direct_f32_uses,
                    store_saved,
                    store_added,
                );
                if let Some(cond) = break_if {
                    direct_f32_uses[cond.index()] += 1;
                }
            }
            Statement::Return { value } => {
                if let Some(v) = value {
                    direct_f32_uses[v.index()] += 1;
                }
            }
            Statement::Store { pointer, value } => {
                if let Expression::LocalVariable(lv) = func.expressions[*pointer]
                    && eligible[lv.index()]
                {
                    match func.expressions[*value] {
                        Expression::As {
                            expr: x,
                            kind: ScalarKind::Float,
                            convert: None,
                        } if resolved[x.index()].as_ref()
                            == Some(&TypeInner::Scalar(Scalar::U32)) =>
                        {
                            store_saved[lv.index()] += 1;
                        }
                        Expression::As {
                            expr: x,
                            kind: ScalarKind::Float,
                            convert: None,
                        } if resolved[x.index()].as_ref()
                            == Some(&TypeInner::Scalar(Scalar::I32)) =>
                        {
                            // Neutral: `bitcast<f32>(i32)` -> `bitcast<u32>(i32)`.
                        }
                        Expression::Literal(Literal::F32(_)) | Expression::ZeroValue(_) => {
                            // Neutral: stores raw `Literal::U32(bits)`.
                        }
                        _ => {
                            store_added[lv.index()] += 1;
                            direct_f32_uses[value.index()] += 1;
                        }
                    }
                } else {
                    direct_f32_uses[pointer.index()] += 1;
                    direct_f32_uses[value.index()] += 1;
                }
            }
            Statement::ImageStore {
                image,
                coordinate,
                array_index,
                value,
            } => {
                direct_f32_uses[image.index()] += 1;
                direct_f32_uses[coordinate.index()] += 1;
                if let Some(a) = array_index {
                    direct_f32_uses[a.index()] += 1;
                }
                direct_f32_uses[value.index()] += 1;
            }
            Statement::ImageAtomic {
                image,
                coordinate,
                array_index,
                value,
                ..
            } => {
                direct_f32_uses[image.index()] += 1;
                direct_f32_uses[coordinate.index()] += 1;
                if let Some(a) = array_index {
                    direct_f32_uses[a.index()] += 1;
                }
                direct_f32_uses[value.index()] += 1;
            }
            Statement::Atomic {
                pointer,
                fun,
                value,
                ..
            } => {
                direct_f32_uses[pointer.index()] += 1;
                if let AtomicFunction::Exchange {
                    compare: Some(cmp),
                } = fun
                {
                    direct_f32_uses[cmp.index()] += 1;
                }
                direct_f32_uses[value.index()] += 1;
            }
            Statement::WorkGroupUniformLoad { pointer, .. } => {
                direct_f32_uses[pointer.index()] += 1;
            }
            Statement::Call { arguments, .. } => {
                for a in arguments {
                    direct_f32_uses[a.index()] += 1;
                }
            }
            Statement::RayQuery { query, fun } => {
                direct_f32_uses[query.index()] += 1;
                match fun {
                    RayQueryFunction::Initialize {
                        acceleration_structure,
                        descriptor,
                    } => {
                        direct_f32_uses[acceleration_structure.index()] += 1;
                        direct_f32_uses[descriptor.index()] += 1;
                    }
                    RayQueryFunction::GenerateIntersection { hit_t } => {
                        direct_f32_uses[hit_t.index()] += 1;
                    }
                    RayQueryFunction::Proceed { .. }
                    | RayQueryFunction::ConfirmIntersection
                    | RayQueryFunction::Terminate => {}
                }
            }
            Statement::SubgroupBallot { predicate, .. } => {
                if let Some(p) = predicate {
                    direct_f32_uses[p.index()] += 1;
                }
            }
            Statement::SubgroupCollectiveOperation { argument, .. } => {
                direct_f32_uses[argument.index()] += 1;
            }
            Statement::SubgroupGather { mode, argument, .. } => {
                direct_f32_uses[argument.index()] += 1;
                match mode {
                    GatherMode::Broadcast(idx)
                    | GatherMode::Shuffle(idx)
                    | GatherMode::ShuffleDown(idx)
                    | GatherMode::ShuffleUp(idx)
                    | GatherMode::ShuffleXor(idx)
                    | GatherMode::QuadBroadcast(idx) => {
                        direct_f32_uses[idx.index()] += 1;
                    }
                    GatherMode::BroadcastFirst | GatherMode::QuadSwap(_) => {}
                }
            }
            Statement::CooperativeStore { target, data } => {
                direct_f32_uses[target.index()] += 1;
                direct_f32_uses[data.pointer.index()] += 1;
                direct_f32_uses[data.stride.index()] += 1;
            }
            Statement::RayPipelineFunction(RayPipelineFunction::TraceRay {
                acceleration_structure,
                descriptor,
                payload,
            }) => {
                direct_f32_uses[acceleration_structure.index()] += 1;
                direct_f32_uses[descriptor.index()] += 1;
                direct_f32_uses[payload.index()] += 1;
            }
        }
    }
}

/// Retype non-escaped scalar `f32` local variables to `u32` whenever doing so strictly reduces
/// total bitcasts (`saved > added`).
pub(super) fn retype_f32_locals_to_u32(
    ctx: &ModuleContext<'_>,
    func: &mut Function,
    u32_ty: Handle<Type>,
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

    let mut disqualified = vec![false; num_locals];
    for (_, expr) in func.expressions.iter() {
        if let Expression::Load { pointer } = *expr
            && let Some(lv) = local_origins[pointer.index()]
            && !matches!(func.expressions[pointer], Expression::LocalVariable(_))
        {
            disqualified[lv.index()] = true;
        }
    }
    mark_non_whole_local_accesses(&func.body, func, &local_origins, &mut disqualified);

    let mut eligible = vec![false; num_locals];
    let mut any_eligible = false;
    for (lv, local) in func.local_variables.iter() {
        let idx = lv.index();
        if escaped_locals.contains(&lv) || disqualified[idx] {
            continue;
        }
        if ctx.types[local.ty].inner != TypeInner::Scalar(Scalar::F32) {
            continue;
        }
        let init_ok = match local.init {
            None => true,
            Some(init_h) => matches!(
                func.expressions[init_h],
                Expression::Literal(Literal::F32(_)) | Expression::ZeroValue(_)
            ),
        };
        if init_ok {
            eligible[idx] = true;
            any_eligible = true;
        }
    }
    if !any_eligible {
        return;
    }

    // Identify `Expression::Load` handles reading eligible `f32` locals.
    let mut load_of_eligible: Vec<Option<Handle<LocalVariable>>> = vec![None; n];
    for (h, expr) in func.expressions.iter() {
        if let Expression::Load { pointer } = *expr
            && let Expression::LocalVariable(lv) = func.expressions[pointer]
            && eligible[lv.index()]
        {
            load_of_eligible[h.index()] = Some(lv);
        }
    }

    // Count bitcast vs direct-f32 uses for every expression and store.
    let mut u32_bc_uses = vec![0usize; n];
    let mut direct_f32_uses = vec![0usize; n];
    let mut store_saved = vec![0usize; num_locals];
    let mut store_added = vec![0usize; num_locals];

    for (_, expr) in func.expressions.iter() {
        match *expr {
            Expression::As {
                expr: child,
                kind: ScalarKind::Uint,
                convert: None,
            } if load_of_eligible[child.index()].is_some() => {
                u32_bc_uses[child.index()] += 1;
            }
            Expression::As {
                expr: child,
                kind: ScalarKind::Sint,
                convert: None,
            } if load_of_eligible[child.index()].is_some() => {
                // `bitcast<i32>(load_u32)` stays a single bitcast (neutral).
            }
            _ => {
                visit_expr_children(expr, |c| {
                    direct_f32_uses[c.index()] += 1;
                });
            }
        }
    }

    count_stmt_expr_uses(
        &func.body,
        func,
        &eligible,
        &resolved,
        &mut direct_f32_uses,
        &mut store_saved,
        &mut store_added,
    );

    let mut total_saved = store_saved;
    let mut total_added = store_added;
    for idx in 0..n {
        if let Some(lv) = load_of_eligible[idx] {
            total_saved[lv.index()] += u32_bc_uses[idx];
            if direct_f32_uses[idx] > 0 {
                total_added[lv.index()] += 1;
            }
        }
    }

    let mut retyped = vec![false; num_locals];
    let mut any_retyped = false;
    for idx in 0..num_locals {
        if eligible[idx] && total_saved[idx] > total_added[idx] {
            retyped[idx] = true;
            any_retyped = true;
        }
    }
    if !any_retyped {
        return;
    }

    // Rebuild `func.expressions` in ascending topological order.
    let mut new_exprs: Arena<Expression> = Arena::new();
    let mut old_to_new_val: Vec<Handle<Expression>> = Vec::with_capacity(n);
    let mut old_to_new_u32: Vec<Option<Handle<Expression>>> = vec![None; n];
    let mut emitted_after: Vec<Option<Handle<Expression>>> = vec![None; n];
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
            let new_ptr = old_to_new_val[pointer.index()];
            let new_load_u32 = new_exprs.append(Expression::Load { pointer: new_ptr }, span);
            old_to_new_u32[idx] = Some(new_load_u32);
            if direct_f32_uses[idx] > 0 {
                let bc_f = new_exprs.append(
                    Expression::As {
                        expr: new_load_u32,
                        kind: ScalarKind::Float,
                        convert: None,
                    },
                    span,
                );
                emitted_after[idx] = Some(bc_f);
                old_to_new_val.push(bc_f);
            } else {
                old_to_new_val.push(new_load_u32);
            }
            continue;
        }

        if let Expression::As {
            expr: child,
            kind,
            convert: None,
        } = *expr
            && let Some(load_u32) = old_to_new_u32[child.index()]
        {
            match kind {
                ScalarKind::Uint => {
                    // `bitcast<u32>(retyped_load_u32)` cancels completely!
                    old_to_new_val.push(load_u32);
                    dropped_emits[idx] = true;
                    bitcasts_saved += 1;
                    continue;
                }
                ScalarKind::Sint => {
                    let bc_i = new_exprs.append(
                        Expression::As {
                            expr: load_u32,
                            kind: ScalarKind::Sint,
                            convert: None,
                        },
                        span,
                    );
                    old_to_new_val.push(bc_i);
                    continue;
                }
                _ => {}
            }
        }

        let mut cloned = expr.clone();
        remap_expr_children(&mut cloned, |c| old_to_new_val[c.index()]);
        let new_h = new_exprs.append(cloned, span);
        old_to_new_val.push(new_h);
    }

    // Update `local_variables` types and initializers.
    for (lv, local) in func.local_variables.iter_mut() {
        if retyped[lv.index()] {
            local.ty = u32_ty;
            if let Some(old_init) = local.init {
                let bits = match func.expressions[old_init] {
                    Expression::Literal(Literal::F32(f)) => f.to_bits(),
                    Expression::ZeroValue(_) => 0u32,
                    _ => unreachable!(),
                };
                let lit_h =
                    new_exprs.append(Expression::Literal(Literal::U32(bits)), Span::UNDEFINED);
                local.init = Some(lit_h);
            }
        } else if let Some(ref mut init_h) = local.init {
            *init_h = old_to_new_val[init_h.index()];
        }
    }

    struct RewriteCtx<'a> {
        old_exprs: &'a Arena<Expression>,
        resolved: &'a [Option<TypeInner>],
        retyped: &'a [bool],
        old_to_new_val: &'a [Handle<Expression>],
        old_to_new_u32: &'a [Option<Handle<Expression>>],
        emitted_after: &'a [Option<Handle<Expression>>],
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
                        if let Some(load_u32) = rctx.old_to_new_u32[idx] {
                            surviving.push(load_u32);
                            if let Some(bc_f) = rctx.emitted_after[idx] {
                                surviving.push(bc_f);
                            }
                        } else {
                            let new_h = rctx.old_to_new_val[idx];
                            if is_emittable_expr(&new_exprs[new_h]) {
                                surviving.push(new_h);
                            }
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
                        let new_ptr = rctx.old_to_new_val[pointer.index()];
                        let new_val = match rctx.old_exprs[value] {
                            Expression::Literal(Literal::F32(f)) => {
                                new_exprs.append(Expression::Literal(Literal::U32(f.to_bits())), span)
                            }
                            Expression::ZeroValue(_) => {
                                new_exprs.append(Expression::Literal(Literal::U32(0)), span)
                            }
                            Expression::As {
                                expr: x,
                                kind: ScalarKind::Float,
                                convert: None,
                            } if rctx.resolved[x.index()].as_ref()
                                == Some(&TypeInner::Scalar(Scalar::U32)) =>
                            {
                                rctx.bitcasts_saved += 1;
                                rctx.old_to_new_val[x.index()]
                            }
                            Expression::As {
                                expr: x,
                                kind: ScalarKind::Float,
                                convert: None,
                            } if rctx.resolved[x.index()].as_ref()
                                == Some(&TypeInner::Scalar(Scalar::I32)) =>
                            {
                                let bc_u = new_exprs.append(
                                    Expression::As {
                                        expr: rctx.old_to_new_val[x.index()],
                                        kind: ScalarKind::Uint,
                                        convert: None,
                                    },
                                    span,
                                );
                                new_block.push(
                                    Statement::Emit(Range::new_from_bounds(bc_u, bc_u)),
                                    span,
                                );
                                bc_u
                            }
                            _ => {
                                if let Some(src_load_u32) = rctx.old_to_new_u32[value.index()] {
                                    src_load_u32
                                } else {
                                    let mapped_f = rctx.old_to_new_val[value.index()];
                                    let bc_u = new_exprs.append(
                                        Expression::As {
                                            expr: mapped_f,
                                            kind: ScalarKind::Uint,
                                            convert: None,
                                        },
                                        span,
                                    );
                                    new_block.push(
                                        Statement::Emit(Range::new_from_bounds(bc_u, bc_u)),
                                        span,
                                    );
                                    bc_u
                                }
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
                                pointer: rctx.old_to_new_val[pointer.index()],
                                value: rctx.old_to_new_val[value.index()],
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
                            condition: rctx.old_to_new_val[condition.index()],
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
                            selector: rctx.old_to_new_val[selector.index()],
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
                            break_if: break_if.map(|h| rctx.old_to_new_val[h.index()]),
                        },
                        span,
                    );
                }
                other => {
                    let mut tmp = Block::with_capacity(1);
                    tmp.push(other, span);
                    remap_block_exprs(&mut tmp, true, &|h| rctx.old_to_new_val[h.index()]);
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
        old_to_new_val: &old_to_new_val,
        old_to_new_u32: &old_to_new_u32,
        emitted_after: &emitted_after,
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
        let target = old_to_new_u32[idx].unwrap_or(old_to_new_val[idx]);
        if is_emittable_expr(&new_exprs[target]) {
            func.named_expressions.insert(target, name);
        }
    }

    func.expressions = new_exprs;
    stats.bitcasts_cancelled += total_saved_bc;
}
