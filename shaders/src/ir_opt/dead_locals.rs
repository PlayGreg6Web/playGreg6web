//! Pass 5: Dead local-variable pruning.

use std::collections::{HashMap, HashSet};

use naga::{
    Arena, AtomicFunction, Block, Expression, Function, GatherMode, Handle, Literal, LocalVariable,
    RayPipelineFunction, RayQueryFunction, Span, Statement,
};

use super::IrOptStats;
use super::ir_helpers::{
    compute_escaped_locals, compute_local_ptr_origins, is_pure_expr_node, visit_expr_children,
};

/// Compute `drop_safe[h]`: `true` iff `h` is composed exclusively of pure expression nodes and
/// `Load`s of non-escaped `LocalVariable`s (100% side-effect-free, non-trapping, non-aliased
/// function-scope reads), so a `Store` to an otherwise dead local can be safely dropped.
fn compute_drop_safe_exprs(
    func: &Function,
    local_origins: &[Option<Handle<LocalVariable>>],
    escaped_locals: &HashSet<Handle<LocalVariable>>,
) -> Vec<bool> {
    let mut safe = vec![false; func.expressions.len()];
    for (h, expr) in func.expressions.iter() {
        let node_safe = match expr {
            Expression::Load { pointer } => {
                local_origins[pointer.index()].is_some_and(|lv| !escaped_locals.contains(&lv))
            }
            other => is_pure_expr_node(other),
        };
        if !node_safe {
            continue;
        }
        let mut all_children_safe = true;
        visit_expr_children(expr, |c| {
            if !safe[c.index()] {
                all_children_safe = false;
            }
        });
        safe[h.index()] = all_children_safe;
    }
    safe
}

/// Mark every `LocalVariable` that MUST be kept alive:
/// * Any local whose pointer (or derived sub-pointer) is loaded, passed as a `Call` argument,
///   used in `Atomic`, `WorkGroupUniformLoad`, `RayQuery`, `RayPipelineFunction`,
///   `CooperativeStore`, or used in ANY expression position other than `Access.base` /
///   `AccessIndex.base` / `Store.pointer`.
/// * Any local written by a `Statement::Store` whose value (or pointer index chain) is NOT
///   transitively pure.
fn collect_live_locals(
    func: &Function,
    local_origins: &[Option<Handle<LocalVariable>>],
    escaped_locals: &HashSet<Handle<LocalVariable>>,
    transitively_pure: &[bool],
) -> HashSet<Handle<LocalVariable>> {
    let mut live_locals: HashSet<Handle<LocalVariable>> = HashSet::new();
    let mut visited_exprs = vec![false; func.expressions.len()];

    // Walk an expression used in a non-store-target position: any local pointer reached here
    // escapes or is read -> mark its origin local live!
    fn mark_expr_value_use(
        root: Handle<Expression>,
        func: &Function,
        local_origins: &[Option<Handle<LocalVariable>>],
        visited: &mut [bool],
        live_locals: &mut HashSet<Handle<LocalVariable>>,
    ) {
        let mut stack = vec![root];
        while let Some(h) = stack.pop() {
            if let Some(lv) = local_origins[h.index()] {
                live_locals.insert(lv);
            }
            if std::mem::replace(&mut visited[h.index()], true) {
                continue;
            }
            if let Ok(expr) = func.expressions.try_get(h) {
                visit_expr_children(expr, |c| stack.push(c));
            }
        }
    }

    // Walk a `Statement::Store { pointer, value }` target pointer chain (`Access`/`AccessIndex`
    // rooted at `LocalVariable(lv)`): mark any index expressions as value uses and check whether
    // all indices are transitively pure.
    fn check_store_pointer_chain(
        mut ptr: Handle<Expression>,
        func: &Function,
        local_origins: &[Option<Handle<LocalVariable>>],
        transitively_pure: &[bool],
        visited: &mut [bool],
        live_locals: &mut HashSet<Handle<LocalVariable>>,
    ) -> bool {
        let mut all_indices_pure = true;
        loop {
            match func.expressions[ptr] {
                Expression::LocalVariable(_) => return all_indices_pure,
                Expression::Access { base, index } => {
                    if !transitively_pure[index.index()] {
                        all_indices_pure = false;
                    }
                    mark_expr_value_use(index, func, local_origins, visited, live_locals);
                    ptr = base;
                }
                Expression::AccessIndex { base, .. } => {
                    ptr = base;
                }
                _ => {
                    mark_expr_value_use(ptr, func, local_origins, visited, live_locals);
                    return false;
                }
            }
        }
    }

    fn walk_block(
        block: &Block,
        func: &Function,
        local_origins: &[Option<Handle<LocalVariable>>],
        escaped_locals: &HashSet<Handle<LocalVariable>>,
        transitively_pure: &[bool],
        visited: &mut [bool],
        live_locals: &mut HashSet<Handle<LocalVariable>>,
    ) {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(range) => {
                    // Emitted non-pure expressions stay emitted unless they are unreferenced
                    // `Load`s of non-escaped locals (which `compact_live_expressions_and_emits`
                    // trims when dead). Any live consumer still reaches such `Load`s via
                    // `mark_expr_value_use`.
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
                                mark_expr_value_use(h, func, local_origins, visited, live_locals);
                            }
                        }
                    }
                }
                Statement::Block(inner) => {
                    walk_block(
                        inner,
                        func,
                        local_origins,
                        escaped_locals,
                        transitively_pure,
                        visited,
                        live_locals,
                    );
                }
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    mark_expr_value_use(*condition, func, local_origins, visited, live_locals);
                    walk_block(
                        accept,
                        func,
                        local_origins,
                        escaped_locals,
                        transitively_pure,
                        visited,
                        live_locals,
                    );
                    walk_block(
                        reject,
                        func,
                        local_origins,
                        escaped_locals,
                        transitively_pure,
                        visited,
                        live_locals,
                    );
                }
                Statement::Switch { selector, cases } => {
                    mark_expr_value_use(*selector, func, local_origins, visited, live_locals);
                    for case in cases {
                        walk_block(
                            &case.body,
                            func,
                            local_origins,
                            escaped_locals,
                            transitively_pure,
                            visited,
                            live_locals,
                        );
                    }
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    walk_block(
                        body,
                        func,
                        local_origins,
                        escaped_locals,
                        transitively_pure,
                        visited,
                        live_locals,
                    );
                    walk_block(
                        continuing,
                        func,
                        local_origins,
                        escaped_locals,
                        transitively_pure,
                        visited,
                        live_locals,
                    );
                    if let Some(cond) = break_if {
                        mark_expr_value_use(*cond, func, local_origins, visited, live_locals);
                    }
                }
                Statement::Return { value } => {
                    if let Some(v) = value {
                        mark_expr_value_use(*v, func, local_origins, visited, live_locals);
                    }
                }
                Statement::Store { pointer, value } => {
                    if let Some(lv) = local_origins[pointer.index()] {
                        let ptr_indices_pure = check_store_pointer_chain(
                            *pointer,
                            func,
                            local_origins,
                            transitively_pure,
                            visited,
                            live_locals,
                        );
                        mark_expr_value_use(*value, func, local_origins, visited, live_locals);
                        if !ptr_indices_pure || !transitively_pure[value.index()] {
                            live_locals.insert(lv);
                        }
                    } else {
                        mark_expr_value_use(*pointer, func, local_origins, visited, live_locals);
                        mark_expr_value_use(*value, func, local_origins, visited, live_locals);
                    }
                }
                Statement::ImageStore {
                    image,
                    coordinate,
                    array_index,
                    value,
                } => {
                    mark_expr_value_use(*image, func, local_origins, visited, live_locals);
                    mark_expr_value_use(*coordinate, func, local_origins, visited, live_locals);
                    if let Some(a) = array_index {
                        mark_expr_value_use(*a, func, local_origins, visited, live_locals);
                    }
                    mark_expr_value_use(*value, func, local_origins, visited, live_locals);
                }
                Statement::ImageAtomic {
                    image,
                    coordinate,
                    array_index,
                    value,
                    ..
                } => {
                    mark_expr_value_use(*image, func, local_origins, visited, live_locals);
                    mark_expr_value_use(*coordinate, func, local_origins, visited, live_locals);
                    if let Some(a) = array_index {
                        mark_expr_value_use(*a, func, local_origins, visited, live_locals);
                    }
                    mark_expr_value_use(*value, func, local_origins, visited, live_locals);
                }
                Statement::Atomic {
                    pointer,
                    fun,
                    value,
                    ..
                } => {
                    mark_expr_value_use(*pointer, func, local_origins, visited, live_locals);
                    if let AtomicFunction::Exchange {
                        compare: Some(cmp),
                    } = fun
                    {
                        mark_expr_value_use(*cmp, func, local_origins, visited, live_locals);
                    }
                    mark_expr_value_use(*value, func, local_origins, visited, live_locals);
                }
                Statement::WorkGroupUniformLoad { pointer, .. } => {
                    mark_expr_value_use(*pointer, func, local_origins, visited, live_locals);
                }
                Statement::Call { arguments, .. } => {
                    for arg in arguments {
                        mark_expr_value_use(*arg, func, local_origins, visited, live_locals);
                    }
                }
                Statement::RayQuery { query, fun } => {
                    mark_expr_value_use(*query, func, local_origins, visited, live_locals);
                    match fun {
                        RayQueryFunction::Initialize {
                            acceleration_structure,
                            descriptor,
                        } => {
                            mark_expr_value_use(
                                *acceleration_structure,
                                func,
                                local_origins,
                                visited,
                                live_locals,
                            );
                            mark_expr_value_use(
                                *descriptor,
                                func,
                                local_origins,
                                visited,
                                live_locals,
                            );
                        }
                        RayQueryFunction::GenerateIntersection { hit_t } => {
                            mark_expr_value_use(*hit_t, func, local_origins, visited, live_locals);
                        }
                        RayQueryFunction::Proceed { .. }
                        | RayQueryFunction::ConfirmIntersection
                        | RayQueryFunction::Terminate => {}
                    }
                }
                Statement::SubgroupBallot { predicate, .. } => {
                    if let Some(p) = predicate {
                        mark_expr_value_use(*p, func, local_origins, visited, live_locals);
                    }
                }
                Statement::SubgroupCollectiveOperation { argument, .. } => {
                    mark_expr_value_use(*argument, func, local_origins, visited, live_locals);
                }
                Statement::SubgroupGather { mode, argument, .. } => {
                    mark_expr_value_use(*argument, func, local_origins, visited, live_locals);
                    match mode {
                        GatherMode::Broadcast(idx)
                        | GatherMode::Shuffle(idx)
                        | GatherMode::ShuffleDown(idx)
                        | GatherMode::ShuffleUp(idx)
                        | GatherMode::ShuffleXor(idx)
                        | GatherMode::QuadBroadcast(idx) => {
                            mark_expr_value_use(*idx, func, local_origins, visited, live_locals);
                        }
                        GatherMode::BroadcastFirst | GatherMode::QuadSwap(_) => {}
                    }
                }
                Statement::CooperativeStore { target, data } => {
                    mark_expr_value_use(*target, func, local_origins, visited, live_locals);
                    mark_expr_value_use(data.pointer, func, local_origins, visited, live_locals);
                    mark_expr_value_use(data.stride, func, local_origins, visited, live_locals);
                }
                Statement::RayPipelineFunction(RayPipelineFunction::TraceRay {
                    acceleration_structure,
                    descriptor,
                    payload,
                }) => {
                    mark_expr_value_use(
                        *acceleration_structure,
                        func,
                        local_origins,
                        visited,
                        live_locals,
                    );
                    mark_expr_value_use(*descriptor, func, local_origins, visited, live_locals);
                    mark_expr_value_use(*payload, func, local_origins, visited, live_locals);
                }
                Statement::Break
                | Statement::Continue
                | Statement::Kill
                | Statement::ControlBarrier(_)
                | Statement::MemoryBarrier(_) => {}
            }
        }
    }

    walk_block(
        &func.body,
        func,
        local_origins,
        escaped_locals,
        transitively_pure,
        &mut visited_exprs,
        &mut live_locals,
    );
    for (lv, local) in func.local_variables.iter() {
        if let Some(init_h) = local.init {
            if !transitively_pure[init_h.index()] {
                live_locals.insert(lv);
            }
            mark_expr_value_use(init_h, func, local_origins, &mut visited_exprs, &mut live_locals);
        }
    }
    live_locals
}

fn strip_dead_local_stores(
    block: &mut Block,
    local_origins: &[Option<Handle<LocalVariable>>],
    dead_locals: &HashSet<Handle<LocalVariable>>,
) {
    let old_block = std::mem::replace(block, Block::new());
    let mut new_block = Block::with_capacity(old_block.len());
    for (stmt, span) in old_block.span_into_iter() {
        match stmt {
            Statement::Store { pointer, .. }
                if local_origins[pointer.index()]
                    .is_some_and(|lv| dead_locals.contains(&lv)) =>
            {
                // Drop store to dead local variable.
            }
            Statement::Block(mut inner) => {
                strip_dead_local_stores(&mut inner, local_origins, dead_locals);
                new_block.push(Statement::Block(inner), span);
            }
            Statement::If {
                condition,
                mut accept,
                mut reject,
            } => {
                strip_dead_local_stores(&mut accept, local_origins, dead_locals);
                strip_dead_local_stores(&mut reject, local_origins, dead_locals);
                new_block.push(
                    Statement::If {
                        condition,
                        accept,
                        reject,
                    },
                    span,
                );
            }
            Statement::Switch {
                selector,
                mut cases,
            } => {
                for case in &mut cases {
                    strip_dead_local_stores(&mut case.body, local_origins, dead_locals);
                }
                new_block.push(Statement::Switch { selector, cases }, span);
            }
            Statement::Loop {
                mut body,
                mut continuing,
                break_if,
            } => {
                strip_dead_local_stores(&mut body, local_origins, dead_locals);
                strip_dead_local_stores(&mut continuing, local_origins, dead_locals);
                new_block.push(
                    Statement::Loop {
                        body,
                        continuing,
                        break_if,
                    },
                    span,
                );
            }
            other => new_block.push(other, span),
        }
    }
    *block = new_block;
}

pub(super) fn prune_dead_locals(func: &mut Function, stats: &mut IrOptStats) {
    if func.local_variables.is_empty() {
        return;
    }

    let local_origins = compute_local_ptr_origins(func);
    let escaped_locals = compute_escaped_locals(func, &local_origins);
    let drop_safe = compute_drop_safe_exprs(func, &local_origins, &escaped_locals);
    let live_locals = collect_live_locals(func, &local_origins, &escaped_locals, &drop_safe);

    if live_locals.len() == func.local_variables.len() {
        return;
    }

    let mut dead_locals: HashSet<Handle<LocalVariable>> = HashSet::new();
    for (lv, _) in func.local_variables.iter() {
        if !live_locals.contains(&lv) {
            dead_locals.insert(lv);
        }
    }
    if dead_locals.is_empty() {
        return;
    }

    // Remove all `Store` statements targeting dead locals first.
    strip_dead_local_stores(&mut func.body, &local_origins, &dead_locals);

    // Rebuild `func.local_variables` with only live locals, remap surviving
    // `Expression::LocalVariable` handles, and neutralize dead `LocalVariable` / dead local `Load`
    // handles so zero dangling local handles survive into `compact_live_expressions_and_emits`.
    let mut new_locals: Arena<LocalVariable> = Arena::new();
    let mut local_remap: HashMap<Handle<LocalVariable>, Handle<LocalVariable>> = HashMap::new();
    for (old_lv, var) in func.local_variables.iter() {
        if live_locals.contains(&old_lv) {
            let new_lv = new_locals.append(var.clone(), Span::UNDEFINED);
            local_remap.insert(old_lv, new_lv);
        }
    }

    let mut dead_exprs: Vec<Handle<Expression>> = Vec::new();
    for (h, expr) in func.expressions.iter_mut() {
        match *expr {
            Expression::LocalVariable(ref mut lv) => {
                if let Some(&mapped) = local_remap.get(lv) {
                    *lv = mapped;
                } else {
                    *expr = Expression::Literal(Literal::Bool(false));
                    dead_exprs.push(h);
                }
            }
            Expression::Load { pointer }
                if local_origins[pointer.index()]
                    .is_some_and(|lv| dead_locals.contains(&lv)) =>
            {
                *expr = Expression::Literal(Literal::Bool(false));
                dead_exprs.push(h);
            }
            _ => {}
        }
    }
    for h in dead_exprs {
        func.named_expressions.shift_remove(&h);
    }

    stats.dead_locals_removed += dead_locals.len();
    func.local_variables = new_locals;
}
