//! Naga IR global-variable reachability, handle remapping, and dead-binding pruning.

use std::collections::{BTreeSet, HashSet};

use naga::{
    AddressSpace, Arena, Block, Expression, Function, GlobalVariable, Handle,
    Module, Range, Span, Statement, Type, TypeInner,
};

use super::RUNTIME_OWNED_GROUP;
use crate::rdna2_to_wgsl::WgslBindingInfo;

// ---------------------------------------------------------------------------
// Naga IR reachability, dead-binding pruning & duplicate-binding folding
// ---------------------------------------------------------------------------

#[inline]
pub(super) const fn pack_slot(group: u32, binding: u32) -> u64 {
    ((group as u64) << 32) | (binding as u64)
}

/// Fast `(group, binding) -> index` lookup over a `WgslBindingInfo` slice with last-wins semantics.
/// Zero allocations when `bindings` is already in strictly ascending `(group, binding)` order.
pub(super) enum SlotIndex<'a> {
    SortedRef(&'a [WgslBindingInfo]),
    Indexed(Vec<(u64, usize)>),
}

impl<'a> SlotIndex<'a> {
    pub(super) fn new(bindings: &'a [WgslBindingInfo]) -> Self {
        let mut strictly_sorted = true;
        let mut prev = 0u64;
        for (i, b) in bindings.iter().enumerate() {
            let key = pack_slot(b.group, b.binding);
            if i > 0 && key <= prev {
                strictly_sorted = false;
                break;
            }
            prev = key;
        }
        if strictly_sorted {
            return Self::SortedRef(bindings);
        }
        let mut pairs: Vec<(u64, usize)> = bindings
            .iter()
            .enumerate()
            .map(|(i, b)| (pack_slot(b.group, b.binding), i))
            .collect();
        // Stable sort preserves last-wins order for duplicate `(group, binding)` slots.
        pairs.sort_by_key(|&(k, _)| k);
        Self::Indexed(pairs)
    }

    #[inline]
    pub(super) fn get(&self, group: u32, binding: u32) -> Option<usize> {
        let key = pack_slot(group, binding);
        match self {
            Self::SortedRef(bindings) => bindings
                .binary_search_by_key(&key, |b| pack_slot(b.group, b.binding))
                .ok(),
            Self::Indexed(pairs) => {
                let pos = pairs.partition_point(|&(k, _)| k <= key);
                if pos > 0 && pairs[pos - 1].0 == key {
                    Some(pairs[pos - 1].1)
                } else {
                    None
                }
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum GlobalAction {
    Keep,
    Prune,
    Redirect(Handle<GlobalVariable>),
}

#[inline]
pub(super) fn mark_expr_globals(
    expr_handle: Handle<Expression>,
    func: &Function,
    visited_exprs: &mut [bool],
    referenced_globals: &mut [bool],
    stack: &mut Vec<Handle<Expression>>,
) {
    let root_idx = expr_handle.index();
    if root_idx >= visited_exprs.len() || visited_exprs[root_idx] {
        return;
    }
    stack.clear();
    stack.push(expr_handle);
    while let Some(h) = stack.pop() {
        let idx = h.index();
        if idx >= visited_exprs.len() || visited_exprs[idx] {
            continue;
        }
        visited_exprs[idx] = true;
        let Ok(expr) = func.expressions.try_get(h) else {
            continue;
        };
        match expr {
            Expression::GlobalVariable(g) => {
                let gi = g.index();
                if gi < referenced_globals.len() {
                    referenced_globals[gi] = true;
                }
            }
            Expression::Access { base, index } => {
                stack.push(*base);
                stack.push(*index);
            }
            Expression::AccessIndex { base, .. }
            | Expression::Splat { value: base, .. }
            | Expression::Swizzle { vector: base, .. }
            | Expression::Load { pointer: base }
            | Expression::Unary { expr: base, .. }
            | Expression::As { expr: base, .. }
            | Expression::Derivative { expr: base, .. }
            | Expression::ArrayLength(base)
            | Expression::RayQueryGetIntersection { query: base, .. }
            | Expression::RayQueryVertexPositions { query: base, .. } => {
                stack.push(*base);
            }
            Expression::Compose { components, .. } => {
                stack.extend(components.iter().copied());
            }
            Expression::ImageSample {
                image,
                sampler,
                coordinate,
                array_index,
                offset,
                level,
                depth_ref,
                ..
            } => {
                stack.push(*image);
                stack.push(*sampler);
                stack.push(*coordinate);
                if let Some(a) = array_index {
                    stack.push(*a);
                }
                if let Some(o) = offset {
                    stack.push(*o);
                }
                match level {
                    naga::SampleLevel::Exact(e) | naga::SampleLevel::Bias(e) => stack.push(*e),
                    naga::SampleLevel::Gradient { x, y } => {
                        stack.push(*x);
                        stack.push(*y);
                    }
                    naga::SampleLevel::Auto | naga::SampleLevel::Zero => {}
                }
                if let Some(d) = depth_ref {
                    stack.push(*d);
                }
            }
            Expression::ImageLoad {
                image,
                coordinate,
                array_index,
                sample,
                level,
            } => {
                stack.push(*image);
                stack.push(*coordinate);
                if let Some(a) = array_index {
                    stack.push(*a);
                }
                if let Some(s) = sample {
                    stack.push(*s);
                }
                if let Some(l) = level {
                    stack.push(*l);
                }
            }
            Expression::ImageQuery { image, query } => {
                stack.push(*image);
                if let naga::ImageQuery::Size { level: Some(l) } = query {
                    stack.push(*l);
                }
            }
            Expression::Binary { left, right, .. } => {
                stack.push(*left);
                stack.push(*right);
            }
            Expression::Select {
                condition,
                accept,
                reject,
            } => {
                stack.push(*condition);
                stack.push(*accept);
                stack.push(*reject);
            }
            Expression::Relational { argument, .. } => {
                stack.push(*argument);
            }
            Expression::Math {
                arg,
                arg1,
                arg2,
                arg3,
                ..
            } => {
                stack.push(*arg);
                if let Some(a1) = arg1 {
                    stack.push(*a1);
                }
                if let Some(a2) = arg2 {
                    stack.push(*a2);
                }
                if let Some(a3) = arg3 {
                    stack.push(*a3);
                }
            }
            Expression::CooperativeLoad { data, .. } => {
                stack.push(data.pointer);
                stack.push(data.stride);
            }
            Expression::CooperativeMultiplyAdd { a, b, c } => {
                stack.push(*a);
                stack.push(*b);
                stack.push(*c);
            }
            Expression::Literal(_)
            | Expression::Constant(_)
            | Expression::Override(_)
            | Expression::ZeroValue(_)
            | Expression::FunctionArgument(_)
            | Expression::LocalVariable(_)
            | Expression::CallResult(_)
            | Expression::AtomicResult { .. }
            | Expression::WorkGroupUniformLoadResult { .. }
            | Expression::SubgroupBallotResult
            | Expression::SubgroupOperationResult { .. }
            | Expression::RayQueryProceedResult => {}
        }
    }
}

pub(super) fn mark_block_globals<'a>(
    root_block: &'a Block,
    func: &'a Function,
    visited_exprs: &mut [bool],
    referenced_globals: &mut [bool],
    called_functions: &mut Vec<Handle<Function>>,
    expr_stack: &mut Vec<Handle<Expression>>,
    block_stack: &mut Vec<&'a Block>,
) {
    block_stack.clear();
    let mut current = root_block;
    loop {
        for stmt in current.iter() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        mark_expr_globals(h, func, visited_exprs, referenced_globals, expr_stack);
                    }
                }
                Statement::Block(inner) => {
                    if !inner.is_empty() {
                        block_stack.push(inner);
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
                        referenced_globals,
                        expr_stack,
                    );
                    if !reject.is_empty() {
                        block_stack.push(reject);
                    }
                    if !accept.is_empty() {
                        block_stack.push(accept);
                    }
                }
                Statement::Switch { selector, cases } => {
                    mark_expr_globals(
                        *selector,
                        func,
                        visited_exprs,
                        referenced_globals,
                        expr_stack,
                    );
                    for case in cases.iter().rev() {
                        if !case.body.is_empty() {
                            block_stack.push(&case.body);
                        }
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
                            referenced_globals,
                            expr_stack,
                        );
                    }
                    if !continuing.is_empty() {
                        block_stack.push(continuing);
                    }
                    if !body.is_empty() {
                        block_stack.push(body);
                    }
                }
                Statement::Return { value } => {
                    if let Some(v) = value {
                        mark_expr_globals(*v, func, visited_exprs, referenced_globals, expr_stack);
                    }
                }
                Statement::Store { pointer, value } => {
                    mark_expr_globals(
                        *pointer,
                        func,
                        visited_exprs,
                        referenced_globals,
                        expr_stack,
                    );
                    mark_expr_globals(*value, func, visited_exprs, referenced_globals, expr_stack);
                }
                Statement::ImageStore {
                    image,
                    coordinate,
                    array_index,
                    value,
                } => {
                    mark_expr_globals(*image, func, visited_exprs, referenced_globals, expr_stack);
                    mark_expr_globals(
                        *coordinate,
                        func,
                        visited_exprs,
                        referenced_globals,
                        expr_stack,
                    );
                    if let Some(a) = array_index {
                        mark_expr_globals(*a, func, visited_exprs, referenced_globals, expr_stack);
                    }
                    mark_expr_globals(*value, func, visited_exprs, referenced_globals, expr_stack);
                }
                Statement::ImageAtomic {
                    image,
                    coordinate,
                    array_index,
                    value,
                    ..
                } => {
                    mark_expr_globals(*image, func, visited_exprs, referenced_globals, expr_stack);
                    mark_expr_globals(
                        *coordinate,
                        func,
                        visited_exprs,
                        referenced_globals,
                        expr_stack,
                    );
                    if let Some(a) = array_index {
                        mark_expr_globals(*a, func, visited_exprs, referenced_globals, expr_stack);
                    }
                    mark_expr_globals(*value, func, visited_exprs, referenced_globals, expr_stack);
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
                        referenced_globals,
                        expr_stack,
                    );
                    mark_expr_globals(*value, func, visited_exprs, referenced_globals, expr_stack);
                    if let naga::AtomicFunction::Exchange {
                        compare: Some(cmp),
                    } = fun
                    {
                        mark_expr_globals(
                            *cmp,
                            func,
                            visited_exprs,
                            referenced_globals,
                            expr_stack,
                        );
                    }
                }
                Statement::WorkGroupUniformLoad { pointer, .. } => {
                    mark_expr_globals(
                        *pointer,
                        func,
                        visited_exprs,
                        referenced_globals,
                        expr_stack,
                    );
                }
                Statement::Call {
                    function,
                    arguments,
                    ..
                } => {
                    called_functions.push(*function);
                    for arg in arguments {
                        mark_expr_globals(
                            *arg,
                            func,
                            visited_exprs,
                            referenced_globals,
                            expr_stack,
                        );
                    }
                }
                Statement::RayQuery { query, fun } => {
                    mark_expr_globals(*query, func, visited_exprs, referenced_globals, expr_stack);
                    match fun {
                        naga::RayQueryFunction::Initialize {
                            acceleration_structure,
                            descriptor,
                        } => {
                            mark_expr_globals(
                                *acceleration_structure,
                                func,
                                visited_exprs,
                                referenced_globals,
                                expr_stack,
                            );
                            mark_expr_globals(
                                *descriptor,
                                func,
                                visited_exprs,
                                referenced_globals,
                                expr_stack,
                            );
                        }
                        naga::RayQueryFunction::GenerateIntersection { hit_t } => {
                            mark_expr_globals(
                                *hit_t,
                                func,
                                visited_exprs,
                                referenced_globals,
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
                        mark_expr_globals(*p, func, visited_exprs, referenced_globals, expr_stack);
                    }
                }
                Statement::SubgroupCollectiveOperation { argument, .. } => {
                    mark_expr_globals(
                        *argument,
                        func,
                        visited_exprs,
                        referenced_globals,
                        expr_stack,
                    );
                }
                Statement::SubgroupGather { mode, argument, .. } => {
                    mark_expr_globals(
                        *argument,
                        func,
                        visited_exprs,
                        referenced_globals,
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
                                referenced_globals,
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
                        referenced_globals,
                        expr_stack,
                    );
                    mark_expr_globals(
                        data.pointer,
                        func,
                        visited_exprs,
                        referenced_globals,
                        expr_stack,
                    );
                    mark_expr_globals(
                        data.stride,
                        func,
                        visited_exprs,
                        referenced_globals,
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
                        referenced_globals,
                        expr_stack,
                    );
                    mark_expr_globals(
                        *descriptor,
                        func,
                        visited_exprs,
                        referenced_globals,
                        expr_stack,
                    );
                    mark_expr_globals(
                        *payload,
                        func,
                        visited_exprs,
                        referenced_globals,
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

pub(super) fn collect_referenced_globals_bits(module: &Module) -> Vec<bool> {
    let mut referenced = vec![false; module.global_variables.len()];
    if referenced.is_empty() {
        return referenced;
    }
    let mut visited_funcs = vec![false; module.functions.len()];
    let mut worklist: Vec<Handle<Function>> = Vec::new();
    let mut visited_exprs: Vec<bool> = Vec::new();
    let mut expr_stack: Vec<Handle<Expression>> = Vec::new();
    let mut block_stack: Vec<&Block> = Vec::new();

    for ep in &module.entry_points {
        visited_exprs.clear();
        visited_exprs.resize(ep.function.expressions.len(), false);
        mark_block_globals(
            &ep.function.body,
            &ep.function,
            &mut visited_exprs,
            &mut referenced,
            &mut worklist,
            &mut expr_stack,
            &mut block_stack,
        );
    }

    while let Some(fh) = worklist.pop() {
        let fi = fh.index();
        if fi >= visited_funcs.len() || visited_funcs[fi] {
            continue;
        }
        visited_funcs[fi] = true;
        if let Ok(func) = module.functions.try_get(fh) {
            visited_exprs.clear();
            visited_exprs.resize(func.expressions.len(), false);
            mark_block_globals(
                &func.body,
                func,
                &mut visited_exprs,
                &mut referenced,
                &mut worklist,
                &mut expr_stack,
                &mut block_stack,
            );
        }
    }

    referenced
}

/// Collect the exact set of [`GlobalVariable`] handles transitively referenced by all entry points
/// and their reachable callee functions in `module`.
pub fn collect_referenced_globals(module: &Module) -> HashSet<Handle<GlobalVariable>> {
    let bits = collect_referenced_globals_bits(module);
    let count = bits.iter().filter(|&&b| b).count();
    let mut referenced = HashSet::with_capacity(count);
    for (h, _) in module.global_variables.iter() {
        if bits[h.index()] {
            referenced.insert(h);
        }
    }
    referenced
}

/// Rebuild `module.global_variables`, retaining only globals marked [`GlobalAction::Keep`] (or
/// redirecting aliases to another surviving handle) and remapping every
/// `Expression::GlobalVariable` across all entry points and functions.
pub(super) fn rebuild_globals_with_remap(module: &mut Module, actions: &[GlobalAction]) {
    let mut new_globals: Arena<GlobalVariable> = Arena::new();
    let mut full_map: Vec<Option<Handle<GlobalVariable>>> = vec![None; actions.len()];

    // Pass 1: append every kept (non-redirected, non-removed) global variable.
    for (old_handle, var) in module.global_variables.iter() {
        if matches!(actions[old_handle.index()], GlobalAction::Keep) {
            let new_h = new_globals.append(var.clone(), Span::UNDEFINED);
            full_map[old_handle.index()] = Some(new_h);
        }
    }

    // Pass 2: resolve redirected aliases into `full_map`.
    for (idx, &action) in actions.iter().enumerate() {
        if let GlobalAction::Redirect(target) = action {
            full_map[idx] = full_map[target.index()];
        }
    }

    let remap_expr_arena = |exprs: &mut Arena<Expression>| {
        for (_, expr) in exprs.iter_mut() {
            if let Expression::GlobalVariable(ref mut h) = *expr {
                let idx = h.index();
                if let Some(&Some(mapped)) = full_map.get(idx) {
                    *h = mapped;
                } else if matches!(actions.get(idx), Some(GlobalAction::Prune)) {
                    // Replace unreferenced expressions pointing at a pruned global with a benign
                    // pre-emitted literal so `naga::valid::Validator` never sees a dangling handle.
                    *expr = Expression::Literal(naga::Literal::U32(0));
                }
            }
        }
    };

    for ep in &mut module.entry_points {
        remap_expr_arena(&mut ep.function.expressions);
    }
    for (_, func) in module.functions.iter_mut() {
        remap_expr_arena(&mut func.expressions);
    }
    remap_expr_arena(&mut module.global_expressions);

    module.global_variables = new_globals;
}

/// Synchronize `bindings` to contain only `(group, binding)` pairs still declared in `module`.
pub(super) fn sync_bindings_with_module(module: &Module, bindings: &mut Vec<WgslBindingInfo>) {
    let mut live_slots: Vec<u64> = Vec::with_capacity(module.global_variables.len());
    for (_, var) in module.global_variables.iter() {
        if let Some(rb) = var.binding {
            live_slots.push(pack_slot(rb.group, rb.binding));
        }
    }
    if live_slots.len() <= 16 {
        bindings.retain(|b| live_slots.contains(&pack_slot(b.group, b.binding)));
    } else {
        live_slots.sort_unstable();
        bindings.retain(|b| live_slots.binary_search(&pack_slot(b.group, b.binding)).is_ok());
    }
}

/// Prune unreferenced `@group/@binding` resource declarations from `module` and `bindings`.
///
/// Never removes:
/// * Non-binding globals (e.g. `var<workgroup> lds`).
/// * Runtime-owned group-3 bindings (`@group(3)` such as `ms_out` or `rt_arena`).
/// * Slots explicitly listed in `preserve_slots`.
///
/// Returns the number of pruned resource bindings.
pub fn prune_unused_module_bindings(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    preserve_slots: &BTreeSet<(u32, u32)>,
) -> usize {
    if module.global_variables.is_empty() {
        return 0;
    }
    let referenced = collect_referenced_globals_bits(module);
    let mut actions: Vec<GlobalAction> = Vec::new();
    let mut pruned = 0usize;

    for (h, var) in module.global_variables.iter() {
        let Some(rb) = var.binding else {
            continue;
        };
        if rb.group == RUNTIME_OWNED_GROUP || preserve_slots.contains(&(rb.group, rb.binding)) {
            continue;
        }
        if !referenced[h.index()] {
            if actions.is_empty() {
                actions.resize(module.global_variables.len(), GlobalAction::Keep);
            }
            actions[h.index()] = GlobalAction::Prune;
            pruned += 1;
        }
    }

    if pruned > 0 {
        rebuild_globals_with_remap(module, &actions);
        sync_bindings_with_module(module, bindings);
    }
    pruned
}

pub(super) const fn is_pre_emitted_expr(expr: &Expression) -> bool {
    matches!(
        expr,
        Expression::Literal(_)
            | Expression::Constant(_)
            | Expression::Override(_)
            | Expression::ZeroValue(_)
            | Expression::FunctionArgument(_)
            | Expression::LocalVariable(_)
            | Expression::GlobalVariable(_)
            | Expression::CallResult(_)
            | Expression::AtomicResult { .. }
            | Expression::WorkGroupUniformLoadResult { .. }
            | Expression::SubgroupBallotResult
            | Expression::SubgroupOperationResult { .. }
            | Expression::RayQueryProceedResult
    )
}

#[inline]

pub(super) fn remap_expr_handles(
    expr: &mut Expression,
    map: &mut impl FnMut(Handle<Expression>) -> Handle<Expression>,
) {
    match expr {
        Expression::Compose { components, .. } => {
            for c in components {
                *c = map(*c);
            }
        }
        Expression::Access { base, index } => {
            *base = map(*base);
            *index = map(*index);
        }
        Expression::AccessIndex { base, .. }
        | Expression::Splat { value: base, .. }
        | Expression::Swizzle { vector: base, .. }
        | Expression::Load { pointer: base }
        | Expression::Unary { expr: base, .. }
        | Expression::As { expr: base, .. }
        | Expression::Derivative { expr: base, .. }
        | Expression::ArrayLength(base)
        | Expression::Relational { argument: base, .. }
        | Expression::RayQueryGetIntersection { query: base, .. }
        | Expression::RayQueryVertexPositions { query: base, .. } => {
            *base = map(*base);
        }
        Expression::ImageSample {
            image,
            sampler,
            coordinate,
            array_index,
            offset,
            level,
            depth_ref,
            ..
        } => {
            *image = map(*image);
            *sampler = map(*sampler);
            *coordinate = map(*coordinate);
            if let Some(a) = array_index {
                *a = map(*a);
            }
            if let Some(o) = offset {
                *o = map(*o);
            }
            match level {
                naga::SampleLevel::Exact(e) | naga::SampleLevel::Bias(e) => *e = map(*e),
                naga::SampleLevel::Gradient { x, y } => {
                    *x = map(*x);
                    *y = map(*y);
                }
                naga::SampleLevel::Auto | naga::SampleLevel::Zero => {}
            }
            if let Some(d) = depth_ref {
                *d = map(*d);
            }
        }
        Expression::ImageLoad {
            image,
            coordinate,
            array_index,
            sample,
            level,
        } => {
            *image = map(*image);
            *coordinate = map(*coordinate);
            if let Some(a) = array_index {
                *a = map(*a);
            }
            if let Some(s) = sample {
                *s = map(*s);
            }
            if let Some(l) = level {
                *l = map(*l);
            }
        }
        Expression::ImageQuery { image, query } => {
            *image = map(*image);
            if let naga::ImageQuery::Size { level: Some(l) } = query {
                *l = map(*l);
            }
        }
        Expression::Binary { left, right, .. } => {
            *left = map(*left);
            *right = map(*right);
        }
        Expression::Select {
            condition,
            accept,
            reject,
        } => {
            *condition = map(*condition);
            *accept = map(*accept);
            *reject = map(*reject);
        }
        Expression::Math {
            arg,
            arg1,
            arg2,
            arg3,
            ..
        } => {
            *arg = map(*arg);
            if let Some(a1) = arg1 {
                *a1 = map(*a1);
            }
            if let Some(a2) = arg2 {
                *a2 = map(*a2);
            }
            if let Some(a3) = arg3 {
                *a3 = map(*a3);
            }
        }
        Expression::CooperativeLoad { data, .. } => {
            data.pointer = map(data.pointer);
            data.stride = map(data.stride);
        }
        Expression::CooperativeMultiplyAdd { a, b, c } => {
            *a = map(*a);
            *b = map(*b);
            *c = map(*c);
        }
        Expression::Literal(_)
        | Expression::Constant(_)
        | Expression::Override(_)
        | Expression::ZeroValue(_)
        | Expression::FunctionArgument(_)
        | Expression::LocalVariable(_)
        | Expression::GlobalVariable(_)
        | Expression::CallResult(_)
        | Expression::AtomicResult { .. }
        | Expression::WorkGroupUniformLoadResult { .. }
        | Expression::SubgroupBallotResult
        | Expression::SubgroupOperationResult { .. }
        | Expression::RayQueryProceedResult => {}
    }
}

pub(super) fn remap_block_with_emit(
    block: &mut Block,
    map: &impl Fn(Handle<Expression>) -> Handle<Expression>,
    emit_fn: &impl Fn(Range<Expression>, &mut Block, Span),
) {
    let old = std::mem::replace(block, Block::new());
    for (mut stmt, span) in old.span_into_iter() {
        match &mut stmt {
            Statement::Emit(range) => {
                emit_fn(range.clone(), block, span);
                continue;
            }
            Statement::Block(inner) => remap_block_with_emit(inner, map, emit_fn),
            Statement::If {
                condition,
                accept,
                reject,
            } => {
                *condition = map(*condition);
                remap_block_with_emit(accept, map, emit_fn);
                remap_block_with_emit(reject, map, emit_fn);
            }
            Statement::Switch { selector, cases } => {
                *selector = map(*selector);
                for case in cases {
                    remap_block_with_emit(&mut case.body, map, emit_fn);
                }
            }
            Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                if let Some(c) = break_if {
                    *c = map(*c);
                }
                remap_block_with_emit(body, map, emit_fn);
                remap_block_with_emit(continuing, map, emit_fn);
            }
            Statement::Return { value } => {
                if let Some(v) = value {
                    *v = map(*v);
                }
            }
            Statement::Store { pointer, value } => {
                *pointer = map(*pointer);
                *value = map(*value);
            }
            Statement::ImageStore {
                image,
                coordinate,
                array_index,
                value,
            } => {
                *image = map(*image);
                *coordinate = map(*coordinate);
                if let Some(a) = array_index {
                    *a = map(*a);
                }
                *value = map(*value);
            }
            Statement::ImageAtomic {
                image,
                coordinate,
                array_index,
                fun,
                value,
            } => {
                *image = map(*image);
                *coordinate = map(*coordinate);
                if let Some(a) = array_index {
                    *a = map(*a);
                }
                if let naga::AtomicFunction::Exchange { compare: Some(c) } = fun {
                    *c = map(*c);
                }
                *value = map(*value);
            }
            Statement::Atomic {
                pointer,
                fun,
                value,
                result,
            } => {
                *pointer = map(*pointer);
                if let naga::AtomicFunction::Exchange { compare: Some(c) } = fun {
                    *c = map(*c);
                }
                *value = map(*value);
                if let Some(r) = result {
                    *r = map(*r);
                }
            }
            Statement::WorkGroupUniformLoad { pointer, result } => {
                *pointer = map(*pointer);
                *result = map(*result);
            }
            Statement::Call {
                arguments, result, ..
            } => {
                for arg in arguments {
                    *arg = map(*arg);
                }
                if let Some(r) = result {
                    *r = map(*r);
                }
            }
            Statement::RayQuery { query, fun } => {
                *query = map(*query);
                match fun {
                    naga::RayQueryFunction::Initialize {
                        acceleration_structure,
                        descriptor,
                    } => {
                        *acceleration_structure = map(*acceleration_structure);
                        *descriptor = map(*descriptor);
                    }
                    naga::RayQueryFunction::GenerateIntersection { hit_t } => {
                        *hit_t = map(*hit_t);
                    }
                    naga::RayQueryFunction::Proceed { result } => {
                        *result = map(*result);
                    }
                    naga::RayQueryFunction::ConfirmIntersection
                    | naga::RayQueryFunction::Terminate => {}
                }
            }
            Statement::SubgroupBallot { result, predicate } => {
                *result = map(*result);
                if let Some(p) = predicate {
                    *p = map(*p);
                }
            }
            Statement::SubgroupCollectiveOperation {
                argument, result, ..
            } => {
                *argument = map(*argument);
                *result = map(*result);
            }
            Statement::SubgroupGather {
                mode,
                argument,
                result,
            } => {
                *argument = map(*argument);
                *result = map(*result);
                match mode {
                    naga::GatherMode::Broadcast(idx)
                    | naga::GatherMode::Shuffle(idx)
                    | naga::GatherMode::ShuffleDown(idx)
                    | naga::GatherMode::ShuffleUp(idx)
                    | naga::GatherMode::ShuffleXor(idx)
                    | naga::GatherMode::QuadBroadcast(idx) => {
                        *idx = map(*idx);
                    }
                    naga::GatherMode::BroadcastFirst | naga::GatherMode::QuadSwap(_) => {}
                }
            }
            Statement::CooperativeStore { target, data } => {
                *target = map(*target);
                data.pointer = map(data.pointer);
                data.stride = map(data.stride);
            }
            Statement::RayPipelineFunction(naga::RayPipelineFunction::TraceRay {
                acceleration_structure,
                descriptor,
                payload,
            }) => {
                *acceleration_structure = map(*acceleration_structure);
                *descriptor = map(*descriptor);
                *payload = map(*payload);
            }
            Statement::Break
            | Statement::Continue
            | Statement::Kill
            | Statement::ControlBarrier(_)
            | Statement::MemoryBarrier(_) => {}
        }
        block.push(stmt, span);
    }
}

pub(super) fn trace_root_global_in_func(
    func: &Function,
    mut expr: Handle<Expression>,
) -> Option<Handle<GlobalVariable>> {
    for _ in 0..64 {
        let Ok(e) = func.expressions.try_get(expr) else {
            return None;
        };
        match *e {
            Expression::GlobalVariable(g) => return Some(g),
            Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => {
                expr = base;
            }
            _ => return None,
        }
    }
    None
}

/// Returns `true` iff any `LocalVariable` in `module` has a pointer type in `check_space`.
/// (Function pointer arguments are checked per-global via [`collect_call_arg_globals`] so a helper
/// taking `ptr<uniform, ...>` for one binding never blocks promoting unrelated bindings.)
pub(super) fn module_has_local_pointer_in_space(
    module: &Module,
    check_space: impl Fn(AddressSpace) -> bool,
) -> bool {
    let type_uses_space = |ty: Handle<Type>| -> bool {
        if ty.index() >= module.types.len() {
            return false;
        }
        match module.types[ty].inner {
            TypeInner::Pointer { space, .. } | TypeInner::ValuePointer { space, .. } => {
                check_space(space)
            }
            _ => false,
        }
    };
    for (_, func) in module.functions.iter() {
        if func
            .local_variables
            .iter()
            .any(|(_, lv)| type_uses_space(lv.ty))
        {
            return true;
        }
    }
    for ep in &module.entry_points {
        if ep
            .function
            .local_variables
            .iter()
            .any(|(_, lv)| type_uses_space(lv.ty))
        {
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------

pub(super) fn collect_call_arg_globals(module: &Module) -> Vec<bool> {
    let mut used = vec![false; module.global_variables.len()];
    fn scan_block(block: &Block, func: &Function, used: &mut [bool]) {
        for stmt in block.iter() {
            match stmt {
                Statement::Call { arguments, .. } => {
                    for &arg in arguments {
                        if let Some(g) = trace_root_global_in_func(func, arg)
                            && g.index() < used.len()
                        {
                            used[g.index()] = true;
                        }
                    }
                }
                Statement::Block(inner) => scan_block(inner, func, used),
                Statement::If { accept, reject, .. } => {
                    scan_block(accept, func, used);
                    scan_block(reject, func, used);
                }
                Statement::Switch { cases, .. } => {
                    for case in cases {
                        scan_block(&case.body, func, used);
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    scan_block(body, func, used);
                    scan_block(continuing, func, used);
                }
                _ => {}
            }
        }
    }
    for ep in &module.entry_points {
        scan_block(&ep.function.body, &ep.function, &mut used);
    }
    for (_, func) in module.functions.iter() {
        scan_block(&func.body, func, &mut used);
    }
    used
}

pub(super) fn collect_array_length_globals(module: &Module) -> Vec<bool> {
    let mut used = vec![false; module.global_variables.len()];
    let mut scan_fn = |func: &Function| {
        for (_, expr) in func.expressions.iter() {
            if let Expression::ArrayLength(base) = *expr
                && let Some(g) = trace_root_global_in_func(func, base)
                && g.index() < used.len()
            {
                used[g.index()] = true;
            }
        }
    };
    for ep in &module.entry_points {
        scan_fn(&ep.function);
    }
    for (_, func) in module.functions.iter() {
        scan_fn(func);
    }
    used
}

pub(super) fn collect_written_image_globals(module: &Module) -> Vec<bool> {
    let mut written = vec![false; module.global_variables.len()];
    fn scan_block(block: &Block, func: &Function, written: &mut [bool]) {
        for stmt in block.iter() {
            match stmt {
                Statement::ImageStore { image, .. } | Statement::ImageAtomic { image, .. } => {
                    if let Some(g) = trace_root_global_in_func(func, *image)
                        && g.index() < written.len()
                    {
                        written[g.index()] = true;
                    }
                }
                Statement::Block(inner) => scan_block(inner, func, written),
                Statement::If { accept, reject, .. } => {
                    scan_block(accept, func, written);
                    scan_block(reject, func, written);
                }
                Statement::Switch { cases, .. } => {
                    for case in cases {
                        scan_block(&case.body, func, written);
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    scan_block(body, func, written);
                    scan_block(continuing, func, written);
                }
                _ => {}
            }
        }
    }
    for ep in &module.entry_points {
        scan_block(&ep.function.body, &ep.function, &mut written);
    }
    for (_, func) in module.functions.iter() {
        scan_block(&func.body, func, &mut written);
    }
    written
}


/// Prune every unreferenced `@group/@binding` global variable from a standalone [`naga::Module`]
/// (when `module.entry_points` is non-empty).
pub fn prune_unreferenced_naga_globals(module: &mut Module) -> usize {
    if module.entry_points.is_empty() || module.global_variables.is_empty() {
        return 0;
    }
    let referenced = collect_referenced_globals_bits(module);
    let mut actions: Vec<GlobalAction> = Vec::new();
    let mut pruned = 0usize;
    for (h, var) in module.global_variables.iter() {
        if var.binding.is_none() {
            continue;
        }
        if !referenced[h.index()] {
            if actions.is_empty() {
                actions.resize(module.global_variables.len(), GlobalAction::Keep);
            }
            actions[h.index()] = GlobalAction::Prune;
            pruned += 1;
        }
    }
    if pruned > 0 {
        rebuild_globals_with_remap(module, &actions);
    }
    pruned
}
