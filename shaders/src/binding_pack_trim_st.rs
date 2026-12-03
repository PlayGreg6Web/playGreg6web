//! Speculative bounded storage-texture trimming for switch-only overflow UAVs.

use std::collections::BTreeSet;

use naga::{
    Arena, Block, Expression, Function, GlobalVariable, Handle, ImageClass, Module, Statement,
    TypeInner,
};

use super::{
    GlobalAction, RUNTIME_OWNED_GROUP, StageBindingCounts, StageBindingLimits,
    collect_referenced_globals_bits, mark_expr_globals, rebuild_globals_with_remap,
    sync_bindings_with_module,
};
use crate::rdna2_to_wgsl::WgslBindingInfo;

fn mark_non_switch_image_store_globals<'a>(
    root_block: &'a Block,
    func: &'a Function,
    visited_exprs: &mut [bool],
    non_switch_globals: &mut [bool],
    expr_stack: &mut Vec<Handle<Expression>>,
    block_stack: &mut Vec<(&'a Block, bool)>,
) {
    block_stack.clear();
    let mut current = (root_block, false);
    loop {
        let (block, inside_switch_case) = current;
        for stmt in block.iter() {
            match stmt {
                Statement::ImageStore {
                    image,
                    coordinate,
                    array_index,
                    value,
                } if inside_switch_case
                    && matches!(
                        func.expressions.try_get(*image).ok(),
                        Some(Expression::GlobalVariable(_))
                    ) =>
                {
                    mark_expr_globals(
                        *coordinate,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                    if let Some(a) = array_index {
                        mark_expr_globals(*a, func, visited_exprs, non_switch_globals, expr_stack);
                    }
                    mark_expr_globals(*value, func, visited_exprs, non_switch_globals, expr_stack);
                }
                Statement::Switch { selector, cases } => {
                    mark_expr_globals(
                        *selector,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                    for case in cases.iter().rev() {
                        if !case.body.is_empty() {
                            block_stack.push((&case.body, true));
                        }
                    }
                }
                Statement::Block(inner) => {
                    if !inner.is_empty() {
                        block_stack.push((inner, inside_switch_case));
                    }
                }
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    mark_expr_globals(
                        *condition,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                    if !reject.is_empty() {
                        block_stack.push((reject, inside_switch_case));
                    }
                    if !accept.is_empty() {
                        block_stack.push((accept, inside_switch_case));
                    }
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    if let Some(cond) = break_if {
                        mark_expr_globals(
                            *cond,
                            func,
                            visited_exprs,
                            non_switch_globals,
                            expr_stack,
                        );
                    }
                    if !continuing.is_empty() {
                        block_stack.push((continuing, inside_switch_case));
                    }
                    if !body.is_empty() {
                        block_stack.push((body, inside_switch_case));
                    }
                }
                Statement::Emit(range) => {
                    for h in range.clone() {
                        mark_expr_globals(h, func, visited_exprs, non_switch_globals, expr_stack);
                    }
                }
                Statement::Return { value } => {
                    if let Some(v) = value {
                        mark_expr_globals(*v, func, visited_exprs, non_switch_globals, expr_stack);
                    }
                }
                Statement::Store { pointer, value } => {
                    mark_expr_globals(
                        *pointer,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                    mark_expr_globals(*value, func, visited_exprs, non_switch_globals, expr_stack);
                }
                Statement::ImageStore {
                    image,
                    coordinate,
                    array_index,
                    value,
                } => {
                    mark_expr_globals(*image, func, visited_exprs, non_switch_globals, expr_stack);
                    mark_expr_globals(
                        *coordinate,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                    if let Some(a) = array_index {
                        mark_expr_globals(*a, func, visited_exprs, non_switch_globals, expr_stack);
                    }
                    mark_expr_globals(*value, func, visited_exprs, non_switch_globals, expr_stack);
                }
                Statement::ImageAtomic {
                    image,
                    coordinate,
                    array_index,
                    value,
                    ..
                } => {
                    mark_expr_globals(*image, func, visited_exprs, non_switch_globals, expr_stack);
                    mark_expr_globals(
                        *coordinate,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                    if let Some(a) = array_index {
                        mark_expr_globals(*a, func, visited_exprs, non_switch_globals, expr_stack);
                    }
                    mark_expr_globals(*value, func, visited_exprs, non_switch_globals, expr_stack);
                }
                Statement::Atomic {
                    pointer,
                    fun,
                    value,
                    ..
                } => {
                    mark_expr_globals(
                        *pointer,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                    mark_expr_globals(*value, func, visited_exprs, non_switch_globals, expr_stack);
                    if let naga::AtomicFunction::Exchange {
                        compare: Some(cmp),
                    } = fun
                    {
                        mark_expr_globals(
                            *cmp,
                            func,
                            visited_exprs,
                            non_switch_globals,
                            expr_stack,
                        );
                    }
                }
                Statement::WorkGroupUniformLoad { pointer, .. } => {
                    mark_expr_globals(
                        *pointer,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                }
                Statement::Call { arguments, .. } => {
                    for arg in arguments {
                        mark_expr_globals(
                            *arg,
                            func,
                            visited_exprs,
                            non_switch_globals,
                            expr_stack,
                        );
                    }
                }
                Statement::RayQuery { query, fun } => {
                    mark_expr_globals(*query, func, visited_exprs, non_switch_globals, expr_stack);
                    match fun {
                        naga::RayQueryFunction::Initialize {
                            acceleration_structure,
                            descriptor,
                        } => {
                            mark_expr_globals(
                                *acceleration_structure,
                                func,
                                visited_exprs,
                                non_switch_globals,
                                expr_stack,
                            );
                            mark_expr_globals(
                                *descriptor,
                                func,
                                visited_exprs,
                                non_switch_globals,
                                expr_stack,
                            );
                        }
                        naga::RayQueryFunction::GenerateIntersection { hit_t } => {
                            mark_expr_globals(
                                *hit_t,
                                func,
                                visited_exprs,
                                non_switch_globals,
                                expr_stack,
                            );
                        }
                        naga::RayQueryFunction::Proceed { .. }
                        | naga::RayQueryFunction::ConfirmIntersection
                        | naga::RayQueryFunction::Terminate => {}
                    }
                }
                Statement::SubgroupBallot { predicate, .. } => {
                    if let Some(p) = predicate {
                        mark_expr_globals(*p, func, visited_exprs, non_switch_globals, expr_stack);
                    }
                }
                Statement::SubgroupCollectiveOperation { argument, .. } => {
                    mark_expr_globals(
                        *argument,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                }
                Statement::SubgroupGather { mode, argument, .. } => {
                    mark_expr_globals(
                        *argument,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                    match mode {
                        naga::GatherMode::Broadcast(idx)
                        | naga::GatherMode::Shuffle(idx)
                        | naga::GatherMode::ShuffleDown(idx)
                        | naga::GatherMode::ShuffleUp(idx)
                        | naga::GatherMode::ShuffleXor(idx)
                        | naga::GatherMode::QuadBroadcast(idx) => {
                            mark_expr_globals(
                                *idx,
                                func,
                                visited_exprs,
                                non_switch_globals,
                                expr_stack,
                            );
                        }
                        naga::GatherMode::BroadcastFirst | naga::GatherMode::QuadSwap(_) => {}
                    }
                }
                Statement::CooperativeStore { target, data } => {
                    mark_expr_globals(
                        *target,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                    mark_expr_globals(
                        data.pointer,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                    mark_expr_globals(
                        data.stride,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                }
                Statement::RayPipelineFunction(naga::RayPipelineFunction::TraceRay {
                    acceleration_structure,
                    descriptor,
                    payload,
                }) => {
                    mark_expr_globals(
                        *acceleration_structure,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                    mark_expr_globals(
                        *descriptor,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                    mark_expr_globals(
                        *payload,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                }
                Statement::Break
                | Statement::Continue
                | Statement::Kill
                | Statement::ControlBarrier(_)
                | Statement::MemoryBarrier(_) => {}
            }
        }
        let Some(next) = block_stack.pop() else {
            break;
        };
        current = next;
    }
}

#[inline]
fn is_trimmed_image_store(
    stmt: &Statement,
    exprs: &Arena<Expression>,
    trim_handles: &[bool],
) -> bool {
    matches!(
        stmt,
        Statement::ImageStore { image, .. }
            if matches!(
                exprs.try_get(*image).ok(),
                Some(Expression::GlobalVariable(g)) if trim_handles.get(g.index()).copied().unwrap_or(false)
            )
    )
}

fn prune_switch_image_stores_in_block(
    block: &mut Block,
    exprs: &Arena<Expression>,
    inside_switch_case: bool,
    trim_handles: &[bool],
) -> bool {
    let has_direct_removal = inside_switch_case
        && block
            .iter()
            .any(|s| is_trimmed_image_store(s, exprs, trim_handles));

    if !has_direct_removal {
        let mut removed_any = false;
        for stmt in block.iter_mut() {
            match stmt {
                Statement::Switch { cases, .. } => {
                    let has_default = cases
                        .iter()
                        .any(|c| matches!(c.value, naga::SwitchValue::Default));
                    cases.retain_mut(|case| {
                        let removed_here = prune_switch_image_stores_in_block(
                            &mut case.body,
                            exprs,
                            true,
                            trim_handles,
                        );
                        if has_default
                            && removed_here
                            && !case.fall_through
                            && !matches!(case.value, naga::SwitchValue::Default)
                            && case.body.is_empty()
                        {
                            removed_any = true;
                            return false;
                        }
                        removed_any |= removed_here;
                        true
                    });
                }
                Statement::Block(inner) => {
                    removed_any |= prune_switch_image_stores_in_block(
                        inner,
                        exprs,
                        inside_switch_case,
                        trim_handles,
                    );
                }
                Statement::If { accept, reject, .. } => {
                    removed_any |= prune_switch_image_stores_in_block(
                        accept,
                        exprs,
                        inside_switch_case,
                        trim_handles,
                    );
                    removed_any |= prune_switch_image_stores_in_block(
                        reject,
                        exprs,
                        inside_switch_case,
                        trim_handles,
                    );
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    removed_any |= prune_switch_image_stores_in_block(
                        body,
                        exprs,
                        inside_switch_case,
                        trim_handles,
                    );
                    removed_any |= prune_switch_image_stores_in_block(
                        continuing,
                        exprs,
                        inside_switch_case,
                        trim_handles,
                    );
                }
                _ => {}
            }
        }
        return removed_any;
    }

    let old = std::mem::replace(block, Block::new());
    let mut removed_any = false;
    for (mut stmt, span) in old.span_into_iter() {
        if is_trimmed_image_store(&stmt, exprs, trim_handles) {
            removed_any = true;
            continue;
        }
        match &mut stmt {
            Statement::Switch { cases, .. } => {
                let has_default = cases
                    .iter()
                    .any(|c| matches!(c.value, naga::SwitchValue::Default));
                cases.retain_mut(|case| {
                    let removed_here = prune_switch_image_stores_in_block(
                        &mut case.body,
                        exprs,
                        true,
                        trim_handles,
                    );
                    if has_default
                        && removed_here
                        && !case.fall_through
                        && !matches!(case.value, naga::SwitchValue::Default)
                        && case.body.is_empty()
                    {
                        removed_any = true;
                        return false;
                    }
                    removed_any |= removed_here;
                    true
                });
            }
            Statement::Block(inner) => {
                removed_any |= prune_switch_image_stores_in_block(
                    inner,
                    exprs,
                    inside_switch_case,
                    trim_handles,
                );
            }
            Statement::If { accept, reject, .. } => {
                removed_any |= prune_switch_image_stores_in_block(
                    accept,
                    exprs,
                    inside_switch_case,
                    trim_handles,
                );
                removed_any |= prune_switch_image_stores_in_block(
                    reject,
                    exprs,
                    inside_switch_case,
                    trim_handles,
                );
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                removed_any |= prune_switch_image_stores_in_block(
                    body,
                    exprs,
                    inside_switch_case,
                    trim_handles,
                );
                removed_any |= prune_switch_image_stores_in_block(
                    continuing,
                    exprs,
                    inside_switch_case,
                    trim_handles,
                );
            }
            _ => {}
        }
        block.push(stmt, span);
    }
    removed_any
}

/// Trim excess speculative `BoundedIndexed` storage-texture dispatch arms after `ir_opt` and
/// dead-binding pruning ONLY when live `storage_textures` still exceed `limits.max_storage_textures`
/// (`#2382`, Refs `#663`).
///
/// Never touches any shader within `limits.max_storage_textures` (8), never drops a direct or
/// 2-way storage texture, and only trims highest-index `bounded_only_slots` whose sole references
/// in the module are `Statement::ImageStore` inside `Statement::Switch` cases.
pub fn trim_speculative_bounded_storage_textures(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    bounded_only_slots: &BTreeSet<(u32, u32)>,
    limits: StageBindingLimits,
) -> usize {
    if bounded_only_slots.is_empty() {
        return 0;
    }
    let counts = StageBindingCounts::from_wgsl_bindings(bindings, false, false);
    if counts.storage_textures <= limits.max_storage_textures {
        return 0;
    }
    let excess = counts.storage_textures - limits.max_storage_textures;
    let num_globals = module.global_variables.len();

    let mut non_switch_globals = vec![false; num_globals];
    let mut visited_exprs: Vec<bool> = Vec::new();
    let mut expr_stack: Vec<Handle<Expression>> = Vec::new();
    let mut block_stack: Vec<(&Block, bool)> = Vec::new();

    for ep in &module.entry_points {
        visited_exprs.clear();
        visited_exprs.resize(ep.function.expressions.len(), false);
        mark_non_switch_image_store_globals(
            &ep.function.body,
            &ep.function,
            &mut visited_exprs,
            &mut non_switch_globals,
            &mut expr_stack,
            &mut block_stack,
        );
    }
    for (_, func) in module.functions.iter() {
        visited_exprs.clear();
        visited_exprs.resize(func.expressions.len(), false);
        mark_non_switch_image_store_globals(
            &func.body,
            func,
            &mut visited_exprs,
            &mut non_switch_globals,
            &mut expr_stack,
            &mut block_stack,
        );
    }

    let mut candidates: Vec<((u32, u32), Handle<GlobalVariable>)> = module
        .global_variables
        .iter()
        .filter_map(|(h, var)| {
            let rb = var.binding?;
            if rb.group == RUNTIME_OWNED_GROUP {
                return None;
            }
            if !matches!(
                module.types[var.ty].inner,
                TypeInner::Image {
                    class: ImageClass::Storage { .. },
                    ..
                }
            ) {
                return None;
            }
            let slot = (rb.group, rb.binding);
            if bounded_only_slots.contains(&slot) && !non_switch_globals[h.index()] {
                Some((slot, h))
            } else {
                None
            }
        })
        .collect();
    if candidates.is_empty() {
        return 0;
    }

    // Trim highest binding indices first (highest `BoundedIndexed` array indices) for determinism.
    candidates.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let mut trim_handles = vec![false; num_globals];
    for &(_, h) in candidates.iter().take(excess) {
        trim_handles[h.index()] = true;
    }

    for ep in &mut module.entry_points {
        prune_switch_image_stores_in_block(
            &mut ep.function.body,
            &ep.function.expressions,
            false,
            &trim_handles,
        );
    }
    for (_, func) in module.functions.iter_mut() {
        prune_switch_image_stores_in_block(&mut func.body, &func.expressions, false, &trim_handles);
    }

    let referenced = collect_referenced_globals_bits(module);
    let mut actions: Vec<GlobalAction> = Vec::new();
    let mut trimmed = 0usize;
    for &(_, h) in candidates.iter().take(excess) {
        if !referenced[h.index()] {
            if actions.is_empty() {
                actions.resize(num_globals, GlobalAction::Keep);
            }
            actions[h.index()] = GlobalAction::Prune;
            trimmed += 1;
        }
    }
    if trimmed > 0 {
        rebuild_globals_with_remap(module, &actions);
        sync_bindings_with_module(module, bindings);
    }
    trimmed
}
