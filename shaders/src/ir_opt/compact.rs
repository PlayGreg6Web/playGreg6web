//! Pass 6: Expression liveness, `Statement::Emit` trimming, and order-preserving expression
//! arena compaction.

use std::collections::HashSet;

use naga::{
    Arena, AtomicFunction, Block, Expression, Function, GatherMode, Handle, LocalVariable, Range,
    RayPipelineFunction, RayQueryFunction, Statement, SwitchCase,
};

use super::IrOptStats;
use super::ir_helpers::{
    compute_escaped_locals, compute_local_ptr_origins, is_emittable_expr, is_pure_expr_node,
    remap_block_exprs, remap_expr_children, visit_expr_children,
};

fn mark_live_expr(
    h: Handle<Expression>,
    live: &mut [bool],
    worklist: &mut Vec<Handle<Expression>>,
) {
    if !live[h.index()] {
        live[h.index()] = true;
        worklist.push(h);
    }
}

fn collect_live_expressions(func: &Function) -> Vec<bool> {
    let n = func.expressions.len();
    let mut live = vec![false; n];
    let mut worklist: Vec<Handle<Expression>> = Vec::new();
    let local_origins = compute_local_ptr_origins(func);
    let escaped_locals = compute_escaped_locals(func, &local_origins);

    fn collect_block_roots(
        block: &Block,
        func: &Function,
        local_origins: &[Option<Handle<LocalVariable>>],
        escaped_locals: &HashSet<Handle<LocalVariable>>,
        live: &mut [bool],
        worklist: &mut Vec<Handle<Expression>>,
    ) {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(range) => {
                    // Keep every non-pure expression emitted in `range` (`ImageSample`,
                    // `ImageLoad`, `ImageQuery`, `Derivative`, mutable/global `Load`, etc.).
                    // Pure expressions AND `Load`s of non-escaped `LocalVariable`s are
                    // side-effect-free and kept ONLY if transitively referenced by a live root.
                    for h in range.clone() {
                        if let Ok(expr) = func.expressions.try_get(h)
                            && !is_pure_expr_node(expr)
                        {
                            let is_droppable_local_load = matches!(
                                expr,
                                Expression::Load { pointer }
                                    if local_origins[pointer.index()]
                                        .is_some_and(|lv| !escaped_locals.contains(&lv))
                            );
                            if !is_droppable_local_load {
                                mark_live_expr(h, live, worklist);
                            }
                        }
                    }
                }
                Statement::Block(inner) => collect_block_roots(
                    inner,
                    func,
                    local_origins,
                    escaped_locals,
                    live,
                    worklist,
                ),
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    mark_live_expr(*condition, live, worklist);
                    collect_block_roots(accept, func, local_origins, escaped_locals, live, worklist);
                    collect_block_roots(reject, func, local_origins, escaped_locals, live, worklist);
                }
                Statement::Switch { selector, cases } => {
                    mark_live_expr(*selector, live, worklist);
                    for case in cases {
                        collect_block_roots(
                            &case.body,
                            func,
                            local_origins,
                            escaped_locals,
                            live,
                            worklist,
                        );
                    }
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    collect_block_roots(body, func, local_origins, escaped_locals, live, worklist);
                    collect_block_roots(
                        continuing,
                        func,
                        local_origins,
                        escaped_locals,
                        live,
                        worklist,
                    );
                    if let Some(cond) = break_if {
                        mark_live_expr(*cond, live, worklist);
                    }
                }
                Statement::Return { value } => {
                    if let Some(v) = value {
                        mark_live_expr(*v, live, worklist);
                    }
                }
                Statement::Store { pointer, value } => {
                    mark_live_expr(*pointer, live, worklist);
                    mark_live_expr(*value, live, worklist);
                }
                Statement::ImageStore {
                    image,
                    coordinate,
                    array_index,
                    value,
                } => {
                    mark_live_expr(*image, live, worklist);
                    mark_live_expr(*coordinate, live, worklist);
                    if let Some(a) = array_index {
                        mark_live_expr(*a, live, worklist);
                    }
                    mark_live_expr(*value, live, worklist);
                }
                Statement::ImageAtomic {
                    image,
                    coordinate,
                    array_index,
                    value,
                    ..
                } => {
                    mark_live_expr(*image, live, worklist);
                    mark_live_expr(*coordinate, live, worklist);
                    if let Some(a) = array_index {
                        mark_live_expr(*a, live, worklist);
                    }
                    mark_live_expr(*value, live, worklist);
                }
                Statement::Atomic {
                    pointer,
                    fun,
                    value,
                    result,
                } => {
                    mark_live_expr(*pointer, live, worklist);
                    if let AtomicFunction::Exchange {
                        compare: Some(cmp),
                    } = fun
                    {
                        mark_live_expr(*cmp, live, worklist);
                    }
                    mark_live_expr(*value, live, worklist);
                    if let Some(r) = result {
                        mark_live_expr(*r, live, worklist);
                    }
                }
                Statement::WorkGroupUniformLoad { pointer, result } => {
                    mark_live_expr(*pointer, live, worklist);
                    mark_live_expr(*result, live, worklist);
                }
                Statement::Call {
                    arguments, result, ..
                } => {
                    for arg in arguments {
                        mark_live_expr(*arg, live, worklist);
                    }
                    if let Some(r) = result {
                        mark_live_expr(*r, live, worklist);
                    }
                }
                Statement::RayQuery { query, fun } => {
                    mark_live_expr(*query, live, worklist);
                    match fun {
                        RayQueryFunction::Initialize {
                            acceleration_structure,
                            descriptor,
                        } => {
                            mark_live_expr(*acceleration_structure, live, worklist);
                            mark_live_expr(*descriptor, live, worklist);
                        }
                        RayQueryFunction::Proceed { result } => {
                            mark_live_expr(*result, live, worklist);
                        }
                        RayQueryFunction::GenerateIntersection { hit_t } => {
                            mark_live_expr(*hit_t, live, worklist);
                        }
                        RayQueryFunction::ConfirmIntersection | RayQueryFunction::Terminate => {}
                    }
                }
                Statement::SubgroupBallot { result, predicate } => {
                    mark_live_expr(*result, live, worklist);
                    if let Some(p) = predicate {
                        mark_live_expr(*p, live, worklist);
                    }
                }
                Statement::SubgroupCollectiveOperation {
                    argument, result, ..
                } => {
                    mark_live_expr(*argument, live, worklist);
                    mark_live_expr(*result, live, worklist);
                }
                Statement::SubgroupGather {
                    mode,
                    argument,
                    result,
                } => {
                    mark_live_expr(*argument, live, worklist);
                    mark_live_expr(*result, live, worklist);
                    match mode {
                        GatherMode::Broadcast(idx)
                        | GatherMode::Shuffle(idx)
                        | GatherMode::ShuffleDown(idx)
                        | GatherMode::ShuffleUp(idx)
                        | GatherMode::ShuffleXor(idx)
                        | GatherMode::QuadBroadcast(idx) => mark_live_expr(*idx, live, worklist),
                        GatherMode::BroadcastFirst | GatherMode::QuadSwap(_) => {}
                    }
                }
                Statement::CooperativeStore { target, data } => {
                    mark_live_expr(*target, live, worklist);
                    mark_live_expr(data.pointer, live, worklist);
                    mark_live_expr(data.stride, live, worklist);
                }
                Statement::RayPipelineFunction(RayPipelineFunction::TraceRay {
                    acceleration_structure,
                    descriptor,
                    payload,
                }) => {
                    mark_live_expr(*acceleration_structure, live, worklist);
                    mark_live_expr(*descriptor, live, worklist);
                    mark_live_expr(*payload, live, worklist);
                }
                Statement::Break
                | Statement::Continue
                | Statement::Kill
                | Statement::ControlBarrier(_)
                | Statement::MemoryBarrier(_) => {}
            }
        }
    }

    collect_block_roots(
        &func.body,
        func,
        &local_origins,
        &escaped_locals,
        &mut live,
        &mut worklist,
    );
    for (_, local) in func.local_variables.iter() {
        if let Some(init_h) = local.init {
            mark_live_expr(init_h, &mut live, &mut worklist);
        }
    }

    // Transitively mark all operands of live expressions.
    while let Some(h) = worklist.pop() {
        if let Ok(expr) = func.expressions.try_get(h) {
            visit_expr_children(expr, |c| mark_live_expr(c, &mut live, &mut worklist));
        }
    }

    live
}

fn rewrite_block_emits_and_handles(
    block: &mut Block,
    old_to_new: &[Option<Handle<Expression>>],
    new_exprs: &Arena<Expression>,
    dead_emits_trimmed: &mut usize,
) {
    let old_block = std::mem::replace(block, Block::new());
    let mut new_block = Block::with_capacity(old_block.len());
    let map = |h: Handle<Expression>| {
        old_to_new[h.index()].expect("live statement expression must have a compacted handle")
    };

    for (stmt, span) in old_block.span_into_iter() {
        match stmt {
            Statement::Emit(range) => {
                let mut surviving: Vec<Handle<Expression>> = Vec::new();
                let mut total_in_range = 0usize;
                for old_h in range {
                    total_in_range += 1;
                    if let Some(new_h) = old_to_new[old_h.index()]
                        && is_emittable_expr(&new_exprs[new_h])
                    {
                        surviving.push(new_h);
                    }
                }
                let trimmed = total_in_range.saturating_sub(surviving.len());
                *dead_emits_trimmed += trimmed;

                // Group surviving emittable handles into maximal contiguous ranges in `new_exprs`.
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
            Statement::Block(mut inner) => {
                rewrite_block_emits_and_handles(
                    &mut inner,
                    old_to_new,
                    new_exprs,
                    dead_emits_trimmed,
                );
                new_block.push(Statement::Block(inner), span);
            }
            Statement::If {
                condition,
                mut accept,
                mut reject,
            } => {
                rewrite_block_emits_and_handles(
                    &mut accept,
                    old_to_new,
                    new_exprs,
                    dead_emits_trimmed,
                );
                rewrite_block_emits_and_handles(
                    &mut reject,
                    old_to_new,
                    new_exprs,
                    dead_emits_trimmed,
                );
                new_block.push(
                    Statement::If {
                        condition: map(condition),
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
                        rewrite_block_emits_and_handles(
                            &mut c.body,
                            old_to_new,
                            new_exprs,
                            dead_emits_trimmed,
                        );
                        c
                    })
                    .collect();
                new_block.push(
                    Statement::Switch {
                        selector: map(selector),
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
                rewrite_block_emits_and_handles(
                    &mut body,
                    old_to_new,
                    new_exprs,
                    dead_emits_trimmed,
                );
                rewrite_block_emits_and_handles(
                    &mut continuing,
                    old_to_new,
                    new_exprs,
                    dead_emits_trimmed,
                );
                new_block.push(
                    Statement::Loop {
                        body,
                        continuing,
                        break_if: break_if.map(map),
                    },
                    span,
                );
            }
            mut other => {
                // Single-statement remap via helper block (zero duplication across Statement arms).
                let mut tmp = Block::with_capacity(1);
                tmp.push(other, span);
                remap_block_exprs(&mut tmp, true, &map);
                if let Some((remapped, remapped_span)) = tmp.span_into_iter().next() {
                    other = remapped;
                    new_block.push(other, remapped_span);
                }
            }
        }
    }

    *block = new_block;
}

pub(super) fn compact_live_expressions_and_emits(func: &mut Function, stats: &mut IrOptStats) {
    let n = func.expressions.len();
    if n == 0 {
        return;
    }

    let live = collect_live_expressions(func);

    // Check whether compaction or emit trimming is needed:
    //  * any dead expression exists, OR
    //  * any `Statement::Emit` contains a non-emittable handle (e.g. an expression folded in-place
    //    to `Literal`) or an empty range.
    let has_dead_expr = live.iter().any(|&is_live| !is_live);
    let has_dirty_emit = block_has_dirty_emit(&func.body, &func.expressions);
    if !has_dead_expr && !has_dirty_emit {
        return;
    }

    // Rebuild `func.expressions` in ascending handle order so topological order is strictly kept.
    let mut new_exprs: Arena<Expression> = Arena::new();
    let mut old_to_new: Vec<Option<Handle<Expression>>> = vec![None; n];

    for (old_h, expr) in func.expressions.iter() {
        if !live[old_h.index()] {
            continue;
        }
        let mut cloned = expr.clone();
        remap_expr_children(&mut cloned, |c| {
            old_to_new[c.index()].expect("operand of live expression must already be compacted")
        });
        let span = func.expressions.get_span(old_h);
        let new_h = new_exprs.append(cloned, span);
        old_to_new[old_h.index()] = Some(new_h);
    }

    // Rewrite `Statement::Emit` ranges and remap all statement expression handles (including results).
    rewrite_block_emits_and_handles(
        &mut func.body,
        &old_to_new,
        &new_exprs,
        &mut stats.dead_emits_trimmed,
    );

    // Remap surviving `LocalVariable.init` expression handles.
    for (_, local) in func.local_variables.iter_mut() {
        if let Some(ref mut init_h) = local.init {
            *init_h = old_to_new[init_h.index()]
                .expect("live local variable initializer expression must have a compacted handle");
        }
    }

    // Remap `func.named_expressions` (dropping dead or newly non-emittable expressions).
    let old_named = std::mem::take(&mut func.named_expressions);
    for (old_h, name) in old_named {
        if let Some(new_h) = old_to_new[old_h.index()]
            && is_emittable_expr(&new_exprs[new_h])
        {
            func.named_expressions.insert(new_h, name);
        }
    }

    func.expressions = new_exprs;
}

fn block_has_dirty_emit(block: &Block, exprs: &Arena<Expression>) -> bool {
    for stmt in block.iter() {
        match stmt {
            Statement::Emit(range) => {
                if range.first_and_last().is_none() {
                    return true;
                }
                for h in range.clone() {
                    if let Ok(e) = exprs.try_get(h)
                        && !is_emittable_expr(e)
                    {
                        return true;
                    }
                }
            }
            Statement::Block(inner) => {
                if block_has_dirty_emit(inner, exprs) {
                    return true;
                }
            }
            Statement::If { accept, reject, .. } => {
                if block_has_dirty_emit(accept, exprs) || block_has_dirty_emit(reject, exprs) {
                    return true;
                }
            }
            Statement::Switch { cases, .. } => {
                if cases.iter().any(|c| block_has_dirty_emit(&c.body, exprs)) {
                    return true;
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                if block_has_dirty_emit(body, exprs) || block_has_dirty_emit(continuing, exprs) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}
