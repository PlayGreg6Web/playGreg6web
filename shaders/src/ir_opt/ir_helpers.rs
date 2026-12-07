//! WGSL / Tint float literal safety, expression classification, traversal/remapping,
//! and pointer-origin / escape analysis helpers shared across optimization passes.

use std::collections::HashSet;

use naga::{
    AddressSpace, Arena, AtomicFunction, Block, Expression, Function, GatherMode, GlobalVariable,
    Handle, ImageQuery, Literal, LocalVariable, RayPipelineFunction, RayQueryFunction, SampleLevel,
    Statement, StorageAccess,
};

use super::ModuleContext;

/// Returns `true` iff handles `a` and `b` are identical OR both refer to bit-for-bit identical
/// scalar [`Literal`]s (`f32::to_bits` / `f64::to_bits` / `f16::to_bits` preserves `-0.0` vs
/// `+0.0` and distinct `NaN` bit patterns).
#[inline]
pub(super) fn exprs_same_or_bit_equal_literal(
    exprs: &Arena<Expression>,
    a: Handle<Expression>,
    b: Handle<Expression>,
) -> bool {
    if a == b {
        return true;
    }
    match (&exprs[a], &exprs[b]) {
        (Expression::Literal(la), Expression::Literal(lb)) => match (la, lb) {
            (Literal::Bool(x), Literal::Bool(y)) => x == y,
            (Literal::U32(x), Literal::U32(y)) => x == y,
            (Literal::I32(x), Literal::I32(y)) => x == y,
            (Literal::U64(x), Literal::U64(y)) => x == y,
            (Literal::I64(x), Literal::I64(y)) => x == y,
            (Literal::F32(x), Literal::F32(y)) => x.to_bits() == y.to_bits(),
            (Literal::F64(x), Literal::F64(y)) => x.to_bits() == y.to_bits(),
            (Literal::F16(x), Literal::F16(y)) => x.to_bits() == y.to_bits(),
            _ => false,
        },
        _ => false,
    }
}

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
#[inline]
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
#[inline]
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
    let mut stack: Vec<&mut Block> = Vec::new();
    let mut current = block;
    loop {
        for stmt in current.iter_mut() {
            match stmt {
                Statement::Emit(_)
                | Statement::Break
                | Statement::Continue
                | Statement::Kill
                | Statement::ControlBarrier(_)
                | Statement::MemoryBarrier(_) => {}
                Statement::Block(inner) => {
                    if !inner.is_empty() {
                        stack.push(inner);
                    }
                }
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    *condition = map(*condition);
                    if !reject.is_empty() {
                        stack.push(reject);
                    }
                    if !accept.is_empty() {
                        stack.push(accept);
                    }
                }
                Statement::Switch { selector, cases } => {
                    *selector = map(*selector);
                    for case in cases.iter_mut().rev() {
                        if !case.body.is_empty() {
                            stack.push(&mut case.body);
                        }
                    }
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    if let Some(cond) = break_if {
                        *cond = map(*cond);
                    }
                    if !continuing.is_empty() {
                        stack.push(continuing);
                    }
                    if !body.is_empty() {
                        stack.push(body);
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
        let Some(next) = stack.pop() else {
            break;
        };
        current = next;
    }
}

/// Event emitted by [`visit_block_stmt_exprs`] while walking a statement tree.
pub(super) enum StmtRef {
    Expr(Handle<Expression>),
    Emit(naga::Range<Expression>),
    Call(Handle<Function>),
}

/// Iteratively visit every statement expression operand, `Emit` range, and `Call` target in
/// `block` (including statement `result` handles when `visit_results` is `true`).
pub(super) fn visit_block_stmt_exprs(
    block: &Block,
    visit_results: bool,
    mut visit: impl FnMut(StmtRef),
) {
    let mut stack: Vec<&Block> = vec![block];
    while let Some(cur) = stack.pop() {
        for stmt in cur.iter() {
            match stmt {
                Statement::Emit(range) => visit(StmtRef::Emit(range.clone())),
                Statement::Break
                | Statement::Continue
                | Statement::Kill
                | Statement::ControlBarrier(_)
                | Statement::MemoryBarrier(_) => {}
                Statement::Block(inner) => {
                    if !inner.is_empty() {
                        stack.push(inner);
                    }
                }
                Statement::If { condition, accept, reject } => {
                    visit(StmtRef::Expr(*condition));
                    if !reject.is_empty() {
                        stack.push(reject);
                    }
                    if !accept.is_empty() {
                        stack.push(accept);
                    }
                }
                Statement::Switch { selector, cases } => {
                    visit(StmtRef::Expr(*selector));
                    for case in cases.iter().rev() {
                        if !case.body.is_empty() {
                            stack.push(&case.body);
                        }
                    }
                }
                Statement::Loop { body, continuing, break_if } => {
                    if let Some(cond) = break_if {
                        visit(StmtRef::Expr(*cond));
                    }
                    if !continuing.is_empty() {
                        stack.push(continuing);
                    }
                    if !body.is_empty() {
                        stack.push(body);
                    }
                }
                Statement::Return { value } => {
                    if let Some(v) = value {
                        visit(StmtRef::Expr(*v));
                    }
                }
                Statement::Store { pointer, value } => {
                    visit(StmtRef::Expr(*pointer));
                    visit(StmtRef::Expr(*value));
                }
                Statement::ImageStore { image, coordinate, array_index, value }
                | Statement::ImageAtomic { image, coordinate, array_index, value, .. } => {
                    visit(StmtRef::Expr(*image));
                    visit(StmtRef::Expr(*coordinate));
                    if let Some(a) = array_index {
                        visit(StmtRef::Expr(*a));
                    }
                    visit(StmtRef::Expr(*value));
                }
                Statement::Atomic { pointer, fun, value, result } => {
                    visit(StmtRef::Expr(*pointer));
                    if let AtomicFunction::Exchange { compare: Some(cmp) } = fun {
                        visit(StmtRef::Expr(*cmp));
                    }
                    visit(StmtRef::Expr(*value));
                    if visit_results && let Some(r) = result {
                        visit(StmtRef::Expr(*r));
                    }
                }
                Statement::WorkGroupUniformLoad { pointer, result } => {
                    visit(StmtRef::Expr(*pointer));
                    if visit_results {
                        visit(StmtRef::Expr(*result));
                    }
                }
                Statement::Call { function, arguments, result } => {
                    visit(StmtRef::Call(*function));
                    for &arg in arguments {
                        visit(StmtRef::Expr(arg));
                    }
                    if visit_results && let Some(r) = result {
                        visit(StmtRef::Expr(*r));
                    }
                }
                Statement::RayQuery { query, fun } => {
                    visit(StmtRef::Expr(*query));
                    match fun {
                        RayQueryFunction::Initialize { acceleration_structure, descriptor } => {
                            visit(StmtRef::Expr(*acceleration_structure));
                            visit(StmtRef::Expr(*descriptor));
                        }
                        RayQueryFunction::Proceed { result } => {
                            if visit_results {
                                visit(StmtRef::Expr(*result));
                            }
                        }
                        RayQueryFunction::GenerateIntersection { hit_t } => {
                            visit(StmtRef::Expr(*hit_t));
                        }
                        RayQueryFunction::ConfirmIntersection | RayQueryFunction::Terminate => {}
                    }
                }
                Statement::SubgroupBallot { result, predicate } => {
                    if let Some(p) = predicate {
                        visit(StmtRef::Expr(*p));
                    }
                    if visit_results {
                        visit(StmtRef::Expr(*result));
                    }
                }
                Statement::SubgroupCollectiveOperation { argument, result, .. } => {
                    visit(StmtRef::Expr(*argument));
                    if visit_results {
                        visit(StmtRef::Expr(*result));
                    }
                }
                Statement::SubgroupGather { mode, argument, result } => {
                    visit(StmtRef::Expr(*argument));
                    match mode {
                        GatherMode::Broadcast(idx)
                        | GatherMode::Shuffle(idx)
                        | GatherMode::ShuffleDown(idx)
                        | GatherMode::ShuffleUp(idx)
                        | GatherMode::ShuffleXor(idx)
                        | GatherMode::QuadBroadcast(idx) => visit(StmtRef::Expr(*idx)),
                        GatherMode::BroadcastFirst | GatherMode::QuadSwap(_) => {}
                    }
                    if visit_results {
                        visit(StmtRef::Expr(*result));
                    }
                }
                Statement::CooperativeStore { target, data } => {
                    visit(StmtRef::Expr(*target));
                    visit(StmtRef::Expr(data.pointer));
                    visit(StmtRef::Expr(data.stride));
                }
                Statement::RayPipelineFunction(RayPipelineFunction::TraceRay {
                    acceleration_structure,
                    descriptor,
                    payload,
                }) => {
                    visit(StmtRef::Expr(*acceleration_structure));
                    visit(StmtRef::Expr(*descriptor));
                    visit(StmtRef::Expr(*payload));
                }
            }
        }
    }
}

#[inline]
pub(super) fn expr_is_transitively_pure(expr: &Expression, pure: &[bool]) -> bool {
    match expr {
        Expression::Literal(_)
        | Expression::Constant(_)
        | Expression::Override(_)
        | Expression::ZeroValue(_)
        | Expression::FunctionArgument(_)
        | Expression::GlobalVariable(_)
        | Expression::LocalVariable(_) => true,
        Expression::AccessIndex { base, .. }
        | Expression::Splat { value: base, .. }
        | Expression::Swizzle { vector: base, .. }
        | Expression::Unary { expr: base, .. }
        | Expression::As { expr: base, .. }
        | Expression::Relational { argument: base, .. }
        | Expression::ArrayLength(base) => pure[base.index()],
        Expression::Access { base, index } => pure[base.index()] && pure[index.index()],
        Expression::Binary { left, right, .. } => pure[left.index()] && pure[right.index()],
        Expression::Select {
            condition,
            accept,
            reject,
        } => pure[condition.index()] && pure[accept.index()] && pure[reject.index()],
        Expression::Compose { components, .. } => components.iter().all(|c| pure[c.index()]),
        Expression::Math {
            arg,
            arg1,
            arg2,
            arg3,
            ..
        } => {
            pure[arg.index()]
                && arg1.is_none_or(|a| pure[a.index()])
                && arg2.is_none_or(|a| pure[a.index()])
                && arg3.is_none_or(|a| pure[a.index()])
        }
        _ => false,
    }
}

/// Follow a remapping table to its canonical root handle (bounded to prevent cycles).
#[inline]
pub(super) fn resolve_remap(
    remap: &[Handle<Expression>],
    mut h: Handle<Expression>,
) -> Handle<Expression> {
    let next = remap[h.index()];
    if next == h {
        return h;
    }
    h = next;
    for _ in 1..remap.len() {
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
    if func.expressions.is_empty() || ctx.global_variables.is_empty() {
        return is_readonly;
    }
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
    if func.expressions.is_empty() || func.local_variables.is_empty() {
        return origins;
    }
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
    let total_locals = func.local_variables.len();
    if total_locals == 0 {
        return HashSet::new();
    }

    struct EscapeTracker<'a> {
        local_origins: &'a [Option<Handle<LocalVariable>>],
        bits: Vec<bool>,
        count: usize,
        total: usize,
    }
    impl<'a> EscapeTracker<'a> {
        #[inline]
        fn mark(&mut self, h: Handle<Expression>) {
            if let Some(lv) = self.local_origins[h.index()] {
                let slot = &mut self.bits[lv.index()];
                if !*slot {
                    *slot = true;
                    self.count += 1;
                }
            }
        }
        #[inline]
        fn all_escaped(&self) -> bool {
            self.count == self.total
        }
    }

    let mut tracker = EscapeTracker {
        local_origins,
        bits: vec![false; total_locals],
        count: 0,
        total: total_locals,
    };

    // 1. Expression operands: only `Access.base`, `AccessIndex.base`, and `Load.pointer` are
    //    non-escaping local pointer positions.
    for (_, expr) in func.expressions.iter() {
        match expr {
            Expression::LocalVariable(_)
            | Expression::Load { .. }
            | Expression::AccessIndex { base: _, .. } => {}
            Expression::Access { base: _, index } => {
                tracker.mark(*index);
            }
            other => {
                visit_expr_children(other, |c| tracker.mark(c));
            }
        }
        if tracker.all_escaped() {
            break;
        }
    }

    // 2. Statement operands: only `Store.pointer` is a non-escaping local pointer position.
    if !tracker.all_escaped() {
        let mut stack: Vec<&Block> = Vec::new();
        let mut current = &func.body;
        'walk: loop {
            for stmt in current.iter() {
                match stmt {
                    Statement::Emit(_)
                    | Statement::Break
                    | Statement::Continue
                    | Statement::Kill
                    | Statement::ControlBarrier(_)
                    | Statement::MemoryBarrier(_) => {}
                    Statement::Block(inner) => {
                        if !inner.is_empty() {
                            stack.push(inner);
                        }
                    }
                    Statement::If {
                        condition,
                        accept,
                        reject,
                    } => {
                        tracker.mark(*condition);
                        if !reject.is_empty() {
                            stack.push(reject);
                        }
                        if !accept.is_empty() {
                            stack.push(accept);
                        }
                    }
                    Statement::Switch { selector, cases } => {
                        tracker.mark(*selector);
                        for case in cases.iter().rev() {
                            if !case.body.is_empty() {
                                stack.push(&case.body);
                            }
                        }
                    }
                    Statement::Loop {
                        body,
                        continuing,
                        break_if,
                    } => {
                        if let Some(cond) = break_if {
                            tracker.mark(*cond);
                        }
                        if !continuing.is_empty() {
                            stack.push(continuing);
                        }
                        if !body.is_empty() {
                            stack.push(body);
                        }
                    }
                    Statement::Return { value } => {
                        if let Some(v) = value {
                            tracker.mark(*v);
                        }
                    }
                    Statement::Store { pointer: _, value } => {
                        tracker.mark(*value);
                    }
                    Statement::ImageStore {
                        image,
                        coordinate,
                        array_index,
                        value,
                    } => {
                        tracker.mark(*image);
                        tracker.mark(*coordinate);
                        if let Some(a) = array_index {
                            tracker.mark(*a);
                        }
                        tracker.mark(*value);
                    }
                    Statement::ImageAtomic {
                        image,
                        coordinate,
                        array_index,
                        value,
                        ..
                    } => {
                        tracker.mark(*image);
                        tracker.mark(*coordinate);
                        if let Some(a) = array_index {
                            tracker.mark(*a);
                        }
                        tracker.mark(*value);
                    }
                    Statement::Atomic {
                        pointer,
                        fun,
                        value,
                        ..
                    } => {
                        tracker.mark(*pointer);
                        if let AtomicFunction::Exchange {
                            compare: Some(cmp),
                        } = fun
                        {
                            tracker.mark(*cmp);
                        }
                        tracker.mark(*value);
                    }
                    Statement::WorkGroupUniformLoad { pointer, .. } => {
                        tracker.mark(*pointer);
                    }
                    Statement::Call { arguments, .. } => {
                        for arg in arguments {
                            tracker.mark(*arg);
                        }
                    }
                    Statement::RayQuery { query, fun } => {
                        tracker.mark(*query);
                        match fun {
                            RayQueryFunction::Initialize {
                                acceleration_structure,
                                descriptor,
                            } => {
                                tracker.mark(*acceleration_structure);
                                tracker.mark(*descriptor);
                            }
                            RayQueryFunction::GenerateIntersection { hit_t } => {
                                tracker.mark(*hit_t);
                            }
                            RayQueryFunction::Proceed { .. }
                            | RayQueryFunction::ConfirmIntersection
                            | RayQueryFunction::Terminate => {}
                        }
                    }
                    Statement::SubgroupBallot { predicate, .. } => {
                        if let Some(p) = predicate {
                            tracker.mark(*p);
                        }
                    }
                    Statement::SubgroupCollectiveOperation { argument, .. } => {
                        tracker.mark(*argument);
                    }
                    Statement::SubgroupGather { mode, argument, .. } => {
                        tracker.mark(*argument);
                        match mode {
                            GatherMode::Broadcast(idx)
                            | GatherMode::Shuffle(idx)
                            | GatherMode::ShuffleDown(idx)
                            | GatherMode::ShuffleUp(idx)
                            | GatherMode::ShuffleXor(idx)
                            | GatherMode::QuadBroadcast(idx) => {
                                tracker.mark(*idx);
                            }
                            GatherMode::BroadcastFirst | GatherMode::QuadSwap(_) => {}
                        }
                    }
                    Statement::CooperativeStore { target, data } => {
                        tracker.mark(*target);
                        tracker.mark(data.pointer);
                        tracker.mark(data.stride);
                    }
                    Statement::RayPipelineFunction(RayPipelineFunction::TraceRay {
                        acceleration_structure,
                        descriptor,
                        payload,
                    }) => {
                        tracker.mark(*acceleration_structure);
                        tracker.mark(*descriptor);
                        tracker.mark(*payload);
                    }
                }
                if tracker.all_escaped() {
                    break 'walk;
                }
            }
            let Some(next) = stack.pop() else {
                break;
            };
            current = next;
        }
    }

    if !tracker.all_escaped() {
        for (_, local) in func.local_variables.iter() {
            if let Some(init_h) = local.init {
                tracker.mark(init_h);
                if tracker.all_escaped() {
                    break;
                }
            }
        }
    }

    if tracker.count == 0 {
        return HashSet::new();
    }

    let mut escaped = HashSet::with_capacity(tracker.count);
    for (lv, _) in func.local_variables.iter() {
        if tracker.bits[lv.index()] {
            escaped.insert(lv);
        }
    }
    escaped
}

#[cfg(test)]
mod tests {
    use super::*;
    use naga::{BinaryOperator, Literal, Span, SwitchCase, SwitchValue};

    #[test]
    fn safe_wgsl_f32_literal_preserves_bit_exact_boundaries() {
        assert!(is_safe_wgsl_f32_literal(0.0_f32));
        assert!(!is_safe_wgsl_f32_literal(-0.0_f32));
        assert!(!is_safe_wgsl_f32_literal(f32::NAN));
        assert!(!is_safe_wgsl_f32_literal(f32::INFINITY));
        assert!(!is_safe_wgsl_f32_literal(f32::NEG_INFINITY));
        assert!(!is_safe_wgsl_f32_literal(f32::from_bits(1))); // smallest subnormal
        assert!(!is_safe_wgsl_f32_literal(f32::MAX));
        assert!(!is_safe_wgsl_f32_literal(3.4e38_f32));
        assert!(is_safe_wgsl_f32_literal(1.0_f32));
        assert!(is_safe_wgsl_f32_literal(-42.5_f32));
        assert!(is_safe_wgsl_f32_literal(f32::MIN_POSITIVE));
    }

    #[test]
    fn resolve_remap_handles_identity_chains_and_cycles() {
        let mut func = Function::default();
        let h0 = func.expressions.append(Expression::Literal(Literal::U32(0)), Span::UNDEFINED);
        let h1 = func.expressions.append(Expression::Literal(Literal::U32(1)), Span::UNDEFINED);
        let h2 = func.expressions.append(Expression::Literal(Literal::U32(2)), Span::UNDEFINED);

        // Identity and multi-hop chain: h0 -> h1 -> h2 -> h2
        let chain = vec![h1, h2, h2];
        assert_eq!(resolve_remap(&chain, h2), h2);
        assert_eq!(resolve_remap(&chain, h1), h2);
        assert_eq!(resolve_remap(&chain, h0), h2);

        // Defensive cycle bound: h0 -> h1 -> h0 must terminate without hanging.
        let cycle = vec![h1, h0, h2];
        let _ = resolve_remap(&cycle, h0);
    }

    #[test]
    fn expr_is_transitively_pure_matches_node_and_children_short_circuit() {
        let mut func = Function::default();
        let lit0 = func.expressions.append(Expression::Literal(Literal::U32(1)), Span::UNDEFINED);
        let lit1 = func.expressions.append(Expression::Literal(Literal::U32(2)), Span::UNDEFINED);
        let add = func.expressions.append(
            Expression::Binary {
                op: BinaryOperator::Add,
                left: lit0,
                right: lit1,
            },
            Span::UNDEFINED,
        );
        let impure = func.expressions.append(
            Expression::Load { pointer: lit0 },
            Span::UNDEFINED,
        );
        let add_impure = func.expressions.append(
            Expression::Binary {
                op: BinaryOperator::Add,
                left: impure,
                right: lit1,
            },
            Span::UNDEFINED,
        );
        let mut pure = vec![false; func.expressions.len()];
        for (h, e) in func.expressions.iter() {
            pure[h.index()] = expr_is_transitively_pure(e, &pure);
        }
        assert!(pure[lit0.index()]);
        assert!(pure[lit1.index()]);
        assert!(pure[add.index()]);
        assert!(!pure[impure.index()]);
        assert!(!pure[add_impure.index()]);
    }

    #[test]
    fn escaped_locals_and_iterative_remap_handle_nested_control_flow() {
        let wgsl = r#"
fn helper(p: ptr<function, u32>) {
    *p = *p + 1u;
}
@compute @workgroup_size(1, 1, 1)
fn main(@builtin(local_invocation_index) lid: u32) {
    var safe_local: u32 = lid;
    var escaped_local: u32 = 0u;
    if (lid == 0u) {
        switch (lid) {
            case 0u: {
                loop {
                    helper(&escaped_local);
                    break;
                }
            }
            default: {}
        }
    }
    safe_local = safe_local + escaped_local;
}
"#;
        let mut module = naga::front::wgsl::parse_str(wgsl).expect("parse wgsl");
        let ep_func = &mut module.entry_points[0].function;
        let origins = compute_local_ptr_origins(ep_func);
        let escaped = compute_escaped_locals(ep_func, &origins);
        assert_eq!(escaped.len(), 1);
        let escaped_lv = *escaped.iter().next().unwrap();
        assert_eq!(
            ep_func.local_variables[escaped_lv].name.as_deref(),
            Some("escaped_local")
        );

        // Verify iterative remap_block_exprs remaps deeply nested Switch/If/Loop cleanly.
        let mut nested = Block::new();
        let cond = ep_func.expressions.append(Expression::Literal(Literal::Bool(true)), Span::UNDEFINED);
        let alt = ep_func.expressions.append(Expression::Literal(Literal::Bool(false)), Span::UNDEFINED);
        let mut inner_body = Block::new();
        inner_body.push(
            Statement::Loop {
                body: Block::new(),
                continuing: Block::new(),
                break_if: Some(cond),
            },
            Span::UNDEFINED,
        );
        nested.push(
            Statement::Switch {
                selector: cond,
                cases: vec![SwitchCase {
                    value: SwitchValue::Default,
                    body: inner_body,
                    fall_through: false,
                }],
            },
            Span::UNDEFINED,
        );
        remap_block_exprs(&mut nested, false, &|h| if h == cond { alt } else { h });
        match &nested[0] {
            Statement::Switch { selector, cases } => {
                assert_eq!(*selector, alt);
                match &cases[0].body[0] {
                    Statement::Loop { break_if, .. } => assert_eq!(*break_if, Some(alt)),
                    other => panic!("unexpected inner stmt: {other:?}"),
                }
            }
            other => panic!("unexpected outer stmt: {other:?}"),
        }
    }
}
