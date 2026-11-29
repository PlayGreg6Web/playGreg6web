//! WGSL / Tint float literal safety, expression classification, traversal/remapping,
//! and pointer-origin / escape analysis helpers shared across optimization passes.

use std::collections::HashSet;

use naga::{
    AddressSpace, AtomicFunction, Block, Expression, Function, GatherMode, GlobalVariable, Handle,
    ImageQuery, LocalVariable, RayPipelineFunction, RayQueryFunction, SampleLevel, Statement,
    StorageAccess,
};

use super::ModuleContext;

/// Matches `rdna2_to_wgsl::is_safe_wgsl_f32_literal`: returns `true` iff `f` can be emitted
/// directly as a WGSL `Literal::F32` without risking Naga decimal rounding past `f32::MAX`,
/// losing `-0.0`, or emitting subnormals / `NaN` / `Inf`.
#[inline]
pub(super) fn is_safe_wgsl_f32_literal(f: f32) -> bool {
    f.to_bits() == 0 || (f.is_finite() && f.is_normal() && f.abs() < 3.4e38_f32)
}

/// Returns `true` if `expr` requires a `Statement::Emit` in Naga IR when live.
///
/// Pre-emitted constants/handles (`Literal`, `Constant`, `Override`, `ZeroValue`,
/// `FunctionArgument`, `GlobalVariable`, `LocalVariable`) and statement-result expressions
/// (`CallResult`, `AtomicResult`, `WorkGroupUniformLoadResult`, `SubgroupBallotResult`,
/// `SubgroupOperationResult`, `RayQueryProceedResult`) must NEVER appear in `Statement::Emit`.
#[inline]
pub(super) fn is_emittable_expr(expr: &Expression) -> bool {
    !matches!(
        expr,
        Expression::Literal(_)
            | Expression::Constant(_)
            | Expression::Override(_)
            | Expression::ZeroValue(_)
            | Expression::FunctionArgument(_)
            | Expression::GlobalVariable(_)
            | Expression::LocalVariable(_)
            | Expression::CallResult(_)
            | Expression::AtomicResult { .. }
            | Expression::WorkGroupUniformLoadResult { .. }
            | Expression::SubgroupBallotResult
            | Expression::SubgroupOperationResult { .. }
            | Expression::RayQueryProceedResult
    )
}

/// Returns `true` if a single expression node is strictly pure (no memory loads, no texture
/// sampling/loads, no derivatives, no function/atomic/subgroup/ray-query/cooperative results).
#[inline]
pub(super) fn is_pure_expr_node(expr: &Expression) -> bool {
    matches!(
        expr,
        Expression::Literal(_)
            | Expression::Constant(_)
            | Expression::Override(_)
            | Expression::ZeroValue(_)
            | Expression::FunctionArgument(_)
            | Expression::GlobalVariable(_)
            | Expression::LocalVariable(_)
            | Expression::Access { .. }
            | Expression::AccessIndex { .. }
            | Expression::Splat { .. }
            | Expression::Swizzle { .. }
            | Expression::Compose { .. }
            | Expression::Unary { .. }
            | Expression::Binary { .. }
            | Expression::Select { .. }
            | Expression::Relational { .. }
            | Expression::Math { .. }
            | Expression::As { .. }
            | Expression::ArrayLength(_)
    )
}

/// Visit every direct child `Handle<Expression>` referenced by `expr`.
pub(super) fn visit_expr_children(expr: &Expression, mut f: impl FnMut(Handle<Expression>)) {
    match expr {
        Expression::Access { base, index } => {
            f(*base);
            f(*index);
        }
        Expression::AccessIndex { base, .. }
        | Expression::Splat { value: base, .. }
        | Expression::Swizzle { vector: base, .. }
        | Expression::Load { pointer: base }
        | Expression::Unary { expr: base, .. }
        | Expression::As { expr: base, .. }
        | Expression::Derivative { expr: base, .. }
        | Expression::Relational { argument: base, .. }
        | Expression::ArrayLength(base)
        | Expression::RayQueryGetIntersection { query: base, .. }
        | Expression::RayQueryVertexPositions { query: base, .. } => {
            f(*base);
        }
        Expression::Compose { components, .. } => {
            for &c in components {
                f(c);
            }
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
            f(*image);
            f(*sampler);
            f(*coordinate);
            if let Some(a) = *array_index {
                f(a);
            }
            if let Some(o) = *offset {
                f(o);
            }
            match *level {
                SampleLevel::Exact(e) | SampleLevel::Bias(e) => f(e),
                SampleLevel::Gradient { x, y } => {
                    f(x);
                    f(y);
                }
                SampleLevel::Auto | SampleLevel::Zero => {}
            }
            if let Some(d) = *depth_ref {
                f(d);
            }
        }
        Expression::ImageLoad {
            image,
            coordinate,
            array_index,
            sample,
            level,
        } => {
            f(*image);
            f(*coordinate);
            if let Some(a) = *array_index {
                f(a);
            }
            if let Some(s) = *sample {
                f(s);
            }
            if let Some(l) = *level {
                f(l);
            }
        }
        Expression::ImageQuery { image, query } => {
            f(*image);
            if let ImageQuery::Size { level: Some(l) } = *query {
                f(l);
            }
        }
        Expression::Binary { left, right, .. } => {
            f(*left);
            f(*right);
        }
        Expression::Select {
            condition,
            accept,
            reject,
        } => {
            f(*condition);
            f(*accept);
            f(*reject);
        }
        Expression::Math {
            arg,
            arg1,
            arg2,
            arg3,
            ..
        } => {
            f(*arg);
            if let Some(a1) = *arg1 {
                f(a1);
            }
            if let Some(a2) = *arg2 {
                f(a2);
            }
            if let Some(a3) = *arg3 {
                f(a3);
            }
        }
        Expression::CooperativeLoad { data, .. } => {
            f(data.pointer);
            f(data.stride);
        }
        Expression::CooperativeMultiplyAdd { a, b, c } => {
            f(*a);
            f(*b);
            f(*c);
        }
        Expression::Literal(_)
        | Expression::Constant(_)
        | Expression::Override(_)
        | Expression::ZeroValue(_)
        | Expression::FunctionArgument(_)
        | Expression::GlobalVariable(_)
        | Expression::LocalVariable(_)
        | Expression::CallResult(_)
        | Expression::AtomicResult { .. }
        | Expression::WorkGroupUniformLoadResult { .. }
        | Expression::SubgroupBallotResult
        | Expression::SubgroupOperationResult { .. }
        | Expression::RayQueryProceedResult => {}
    }
}

/// Rewrite every direct child `Handle<Expression>` inside `expr` using `map`.
pub(super) fn remap_expr_children(expr: &mut Expression, mut map: impl FnMut(Handle<Expression>) -> Handle<Expression>) {
    match expr {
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
        | Expression::Relational { argument: base, .. }
        | Expression::ArrayLength(base)
        | Expression::RayQueryGetIntersection { query: base, .. }
        | Expression::RayQueryVertexPositions { query: base, .. } => {
            *base = map(*base);
        }
        Expression::Compose { components, .. } => {
            for c in components.iter_mut() {
                *c = map(*c);
            }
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
                SampleLevel::Exact(e) | SampleLevel::Bias(e) => *e = map(*e),
                SampleLevel::Gradient { x, y } => {
                    *x = map(*x);
                    *y = map(*y);
                }
                SampleLevel::Auto | SampleLevel::Zero => {}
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
            if let ImageQuery::Size { level: Some(l) } = query {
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
        | Expression::GlobalVariable(_)
        | Expression::LocalVariable(_)
        | Expression::CallResult(_)
        | Expression::AtomicResult { .. }
        | Expression::WorkGroupUniformLoadResult { .. }
        | Expression::SubgroupBallotResult
        | Expression::SubgroupOperationResult { .. }
        | Expression::RayQueryProceedResult => {}
    }
}

/// Remap every input expression handle in `block` (and optionally statement `result` handles when
/// `remap_results` is `true`, used during arena compaction). Does not modify `Statement::Emit`.
pub(super) fn remap_block_exprs(
    block: &mut Block,
    remap_results: bool,
    map: &impl Fn(Handle<Expression>) -> Handle<Expression>,
) {
    for stmt in block.iter_mut() {
        match stmt {
            Statement::Emit(_)
            | Statement::Break
            | Statement::Continue
            | Statement::Kill
            | Statement::ControlBarrier(_)
            | Statement::MemoryBarrier(_) => {}
            Statement::Block(inner) => remap_block_exprs(inner, remap_results, map),
            Statement::If {
                condition,
                accept,
                reject,
            } => {
                *condition = map(*condition);
                remap_block_exprs(accept, remap_results, map);
                remap_block_exprs(reject, remap_results, map);
            }
            Statement::Switch { selector, cases } => {
                *selector = map(*selector);
                for case in cases.iter_mut() {
                    remap_block_exprs(&mut case.body, remap_results, map);
                }
            }
            Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                remap_block_exprs(body, remap_results, map);
                remap_block_exprs(continuing, remap_results, map);
                if let Some(cond) = break_if {
                    *cond = map(*cond);
                }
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
                fun: _,
                value,
            } => {
                *image = map(*image);
                *coordinate = map(*coordinate);
                if let Some(a) = array_index {
                    *a = map(*a);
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
                if let AtomicFunction::Exchange {
                    compare: Some(cmp),
                } = fun
                {
                    *cmp = map(*cmp);
                }
                *value = map(*value);
                if remap_results
                    && let Some(r) = result
                {
                    *r = map(*r);
                }
            }
            Statement::WorkGroupUniformLoad { pointer, result } => {
                *pointer = map(*pointer);
                if remap_results {
                    *result = map(*result);
                }
            }
            Statement::Call {
                function: _,
                arguments,
                result,
            } => {
                for arg in arguments.iter_mut() {
                    *arg = map(*arg);
                }
                if remap_results
                    && let Some(r) = result
                {
                    *r = map(*r);
                }
            }
            Statement::RayQuery { query, fun } => {
                *query = map(*query);
                match fun {
                    RayQueryFunction::Initialize {
                        acceleration_structure,
                        descriptor,
                    } => {
                        *acceleration_structure = map(*acceleration_structure);
                        *descriptor = map(*descriptor);
                    }
                    RayQueryFunction::Proceed { result } => {
                        if remap_results {
                            *result = map(*result);
                        }
                    }
                    RayQueryFunction::GenerateIntersection { hit_t } => {
                        *hit_t = map(*hit_t);
                    }
                    RayQueryFunction::ConfirmIntersection | RayQueryFunction::Terminate => {}
                }
            }
            Statement::SubgroupBallot { result, predicate } => {
                if let Some(p) = predicate {
                    *p = map(*p);
                }
                if remap_results {
                    *result = map(*result);
                }
            }
            Statement::SubgroupCollectiveOperation {
                op: _,
                collective_op: _,
                argument,
                result,
            } => {
                *argument = map(*argument);
                if remap_results {
                    *result = map(*result);
                }
            }
            Statement::SubgroupGather {
                mode,
                argument,
                result,
            } => {
                *argument = map(*argument);
                match mode {
                    GatherMode::Broadcast(idx)
                    | GatherMode::Shuffle(idx)
                    | GatherMode::ShuffleDown(idx)
                    | GatherMode::ShuffleUp(idx)
                    | GatherMode::ShuffleXor(idx)
                    | GatherMode::QuadBroadcast(idx) => {
                        *idx = map(*idx);
                    }
                    GatherMode::BroadcastFirst | GatherMode::QuadSwap(_) => {}
                }
                if remap_results {
                    *result = map(*result);
                }
            }
            Statement::CooperativeStore { target, data } => {
                *target = map(*target);
                data.pointer = map(data.pointer);
                data.stride = map(data.stride);
            }
            Statement::RayPipelineFunction(RayPipelineFunction::TraceRay {
                acceleration_structure,
                descriptor,
                payload,
            }) => {
                *acceleration_structure = map(*acceleration_structure);
                *descriptor = map(*descriptor);
                *payload = map(*payload);
            }
        }
    }
}

#[inline]
pub(super) fn expr_is_transitively_pure(expr: &Expression, pure: &[bool]) -> bool {
    if !is_pure_expr_node(expr) {
        return false;
    }
    let mut all_pure = true;
    visit_expr_children(expr, |c| {
        if !pure[c.index()] {
            all_pure = false;
        }
    });
    all_pure
}

/// Follow a remapping table to its canonical root handle (bounded to prevent cycles).
#[inline]
pub(super) fn resolve_remap(remap: &[Handle<Expression>], mut h: Handle<Expression>) -> Handle<Expression> {
    for _ in 0..remap.len() {
        let next = remap[h.index()];
        if next == h {
            return h;
        }
        h = next;
    }
    h
}

/// Returns `true` iff `var` is strictly immutable for the entire shader invocation
/// (`AddressSpace::Uniform` or read-only `AddressSpace::Storage { access: StorageAccess::LOAD }`).
#[inline]
pub(super) fn is_immutable_readonly_global(var: &GlobalVariable) -> bool {
    match var.space {
        AddressSpace::Uniform => true,
        AddressSpace::Storage { access } => access == StorageAccess::LOAD,
        _ => false,
    }
}

/// Compute whether each expression handle is a pointer rooted in an immutable read-only global
/// (`AddressSpace::Uniform` or `AddressSpace::Storage { access: StorageAccess::LOAD }`).
pub(super) fn compute_uniform_ptr_origins(ctx: &ModuleContext<'_>, func: &Function) -> Vec<bool> {
    let mut is_readonly = vec![false; func.expressions.len()];
    for (h, expr) in func.expressions.iter() {
        is_readonly[h.index()] = match expr {
            Expression::GlobalVariable(g) => {
                is_immutable_readonly_global(&ctx.global_variables[*g])
            }
            Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => {
                is_readonly[base.index()]
            }
            _ => false,
        };
    }
    is_readonly
}

/// Compute, for every expression handle `h`, whether it is a pointer derived strictly from a
/// [`LocalVariable`] (directly via `Expression::LocalVariable` or via `Access`/`AccessIndex`).
pub(super) fn compute_local_ptr_origins(func: &Function) -> Vec<Option<Handle<LocalVariable>>> {
    let mut origins: Vec<Option<Handle<LocalVariable>>> = vec![None; func.expressions.len()];
    for (h, expr) in func.expressions.iter() {
        origins[h.index()] = match expr {
            Expression::LocalVariable(lv) => Some(*lv),
            Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => {
                origins[base.index()]
            }
            _ => None,
        };
    }
    origins
}

/// Identify all `LocalVariable`s whose address escapes into ANY non-`Load`/`Store`/`Access`
/// position (e.g., `Call` arguments, `Atomic`, `WorkGroupUniformLoad`, `RayQuery`,
/// `RayPipelineFunction`, `CooperativeStore`, `CooperativeLoad`, `ArrayLength`, etc.).
///
/// Escaped locals may be mutated indirectly and are NEVER tracked or forwarded.
pub(super) fn compute_escaped_locals(
    func: &Function,
    local_origins: &[Option<Handle<LocalVariable>>],
) -> HashSet<Handle<LocalVariable>> {
    let mut escaped: HashSet<Handle<LocalVariable>> = HashSet::new();

    let mut mark_if_local = |h: Handle<Expression>| {
        if let Some(lv) = local_origins[h.index()] {
            escaped.insert(lv);
        }
    };

    // 1. Expression operands: only `Access.base`, `AccessIndex.base`, and `Load.pointer` are
    //    non-escaping local pointer positions.
    for (_, expr) in func.expressions.iter() {
        match expr {
            Expression::LocalVariable(_) | Expression::Load { .. } => {}
            Expression::Access { base: _, index } => {
                mark_if_local(*index);
            }
            Expression::AccessIndex { base: _, .. } => {}
            other => {
                visit_expr_children(other, |c| mark_if_local(c));
            }
        }
    }

    // 2. Statement operands: only `Store.pointer` is a non-escaping local pointer position.
    fn mark_escaped(
        h: Handle<Expression>,
        local_origins: &[Option<Handle<LocalVariable>>],
        escaped: &mut HashSet<Handle<LocalVariable>>,
    ) {
        if let Some(lv) = local_origins[h.index()] {
            escaped.insert(lv);
        }
    }

    fn walk_stmt_escapes(
        block: &Block,
        local_origins: &[Option<Handle<LocalVariable>>],
        escaped: &mut HashSet<Handle<LocalVariable>>,
    ) {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(_)
                | Statement::Break
                | Statement::Continue
                | Statement::Kill
                | Statement::ControlBarrier(_)
                | Statement::MemoryBarrier(_) => {}
                Statement::Block(inner) => walk_stmt_escapes(inner, local_origins, escaped),
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    mark_escaped(*condition, local_origins, escaped);
                    walk_stmt_escapes(accept, local_origins, escaped);
                    walk_stmt_escapes(reject, local_origins, escaped);
                }
                Statement::Switch { selector, cases } => {
                    mark_escaped(*selector, local_origins, escaped);
                    for case in cases {
                        walk_stmt_escapes(&case.body, local_origins, escaped);
                    }
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    walk_stmt_escapes(body, local_origins, escaped);
                    walk_stmt_escapes(continuing, local_origins, escaped);
                    if let Some(cond) = break_if {
                        mark_escaped(*cond, local_origins, escaped);
                    }
                }
                Statement::Return { value } => {
                    if let Some(v) = value {
                        mark_escaped(*v, local_origins, escaped);
                    }
                }
                Statement::Store { pointer: _, value } => {
                    mark_escaped(*value, local_origins, escaped);
                }
                Statement::ImageStore {
                    image,
                    coordinate,
                    array_index,
                    value,
                } => {
                    mark_escaped(*image, local_origins, escaped);
                    mark_escaped(*coordinate, local_origins, escaped);
                    if let Some(a) = array_index {
                        mark_escaped(*a, local_origins, escaped);
                    }
                    mark_escaped(*value, local_origins, escaped);
                }
                Statement::ImageAtomic {
                    image,
                    coordinate,
                    array_index,
                    value,
                    ..
                } => {
                    mark_escaped(*image, local_origins, escaped);
                    mark_escaped(*coordinate, local_origins, escaped);
                    if let Some(a) = array_index {
                        mark_escaped(*a, local_origins, escaped);
                    }
                    mark_escaped(*value, local_origins, escaped);
                }
                Statement::Atomic {
                    pointer,
                    fun,
                    value,
                    ..
                } => {
                    mark_escaped(*pointer, local_origins, escaped);
                    if let AtomicFunction::Exchange {
                        compare: Some(cmp),
                    } = fun
                    {
                        mark_escaped(*cmp, local_origins, escaped);
                    }
                    mark_escaped(*value, local_origins, escaped);
                }
                Statement::WorkGroupUniformLoad { pointer, .. } => {
                    mark_escaped(*pointer, local_origins, escaped);
                }
                Statement::Call { arguments, .. } => {
                    for arg in arguments {
                        mark_escaped(*arg, local_origins, escaped);
                    }
                }
                Statement::RayQuery { query, fun } => {
                    mark_escaped(*query, local_origins, escaped);
                    match fun {
                        RayQueryFunction::Initialize {
                            acceleration_structure,
                            descriptor,
                        } => {
                            mark_escaped(*acceleration_structure, local_origins, escaped);
                            mark_escaped(*descriptor, local_origins, escaped);
                        }
                        RayQueryFunction::GenerateIntersection { hit_t } => {
                            mark_escaped(*hit_t, local_origins, escaped);
                        }
                        RayQueryFunction::Proceed { .. }
                        | RayQueryFunction::ConfirmIntersection
                        | RayQueryFunction::Terminate => {}
                    }
                }
                Statement::SubgroupBallot { predicate, .. } => {
                    if let Some(p) = predicate {
                        mark_escaped(*p, local_origins, escaped);
                    }
                }
                Statement::SubgroupCollectiveOperation { argument, .. } => {
                    mark_escaped(*argument, local_origins, escaped);
                }
                Statement::SubgroupGather { mode, argument, .. } => {
                    mark_escaped(*argument, local_origins, escaped);
                    match mode {
                        GatherMode::Broadcast(idx)
                        | GatherMode::Shuffle(idx)
                        | GatherMode::ShuffleDown(idx)
                        | GatherMode::ShuffleUp(idx)
                        | GatherMode::ShuffleXor(idx)
                        | GatherMode::QuadBroadcast(idx) => {
                            mark_escaped(*idx, local_origins, escaped);
                        }
                        GatherMode::BroadcastFirst | GatherMode::QuadSwap(_) => {}
                    }
                }
                Statement::CooperativeStore { target, data } => {
                    mark_escaped(*target, local_origins, escaped);
                    mark_escaped(data.pointer, local_origins, escaped);
                    mark_escaped(data.stride, local_origins, escaped);
                }
                Statement::RayPipelineFunction(RayPipelineFunction::TraceRay {
                    acceleration_structure,
                    descriptor,
                    payload,
                }) => {
                    mark_escaped(*acceleration_structure, local_origins, escaped);
                    mark_escaped(*descriptor, local_origins, escaped);
                    mark_escaped(*payload, local_origins, escaped);
                }
            }
        }
    }

    walk_stmt_escapes(&func.body, local_origins, &mut escaped);

    for (_, local) in func.local_variables.iter() {
        if let Some(init_h) = local.init
            && let Some(lv) = local_origins[init_h.index()]
        {
            escaped.insert(lv);
        }
    }

    escaped
}
