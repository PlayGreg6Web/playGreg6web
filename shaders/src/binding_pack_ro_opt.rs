#![forbid(unsafe_code)]

//! Post-`ro_pack`/`ro_hoist` redundant guard folding and scoped dynamic call CSE (`#2419`).
//!
//! 1. **Pass A — Redundant zero-OOB guard folding around `pg6_ro_pack_u32_pre`:**
//!    `pg6_ro_pack_u32_pre(base, len, idx)` already returns `0u` whenever `idx >= len`.
//!    Collapses `select(0u, pg6_ro_pack_u32_pre(base, len, min(idx, max(len, 1u) - 1u)), idx < len)`
//!    (plus commuted/negated forms, `len - 1u`, `clamp(idx, 0u, ...)`, and already-unclamped `idx`)
//!    directly to `pg6_ro_pack_u32_pre(base, len, idx)`, retargeting the call's third argument to
//!    `idx` when every live use of the `CallResult` is a matching guard.
//! 2. **Pass B — Scoped dominance-respecting CSE over `pg6_ro_pack_{u32,vec4}_pre`:**
//!    Because `pg6_ro_pack` is read-only (`StorageAccess::LOAD`), identical calls in the same or a
//!    dominating lexical block (respecting `ControlBarrier` scoping inside nested control flow)
//!    return bit-identical values. Deduplicates repeated dynamic-index and overflow constant-index
//!    calls by reusing the dominating `CallResult` and removing the redundant `Statement::Call`.
//! 3. **Safe arena compaction & dead-emit pruning:**
//!    Removes dead pure expressions (`Select`, `Min`, `Max`, comparisons, etc.) and dropped
//!    `CallResult`s while keeping `Statement::Emit` ranges contiguous and topological order intact.

use std::collections::HashMap;

use naga::{
    AddressSpace, Arena, ArraySize, AtomicFunction, BinaryOperator, Block, Constant, Expression,
    FastIndexMap, Function, GatherMode, GlobalVariable, Handle, ImageQuery, Literal, LocalVariable,
    MathFunction, Module, Override, Range, RayPipelineFunction, RayQueryFunction, SampleLevel,
    Scalar, ScalarKind, Statement, StorageAccess, SwitchCase, Type, TypeInner, UnaryOperator,
    VectorSize,
};

use crate::binding_pack::RO_PACK_GLOBAL_NAME;
use crate::binding_pack_ro_hoist::{RO_PACK_FN_U32_PRE, RO_PACK_FN_VEC4_PRE};

const MAX_KEY_DEPTH: usize = 8;
const MAX_PASS_A_ITERS: usize = 4;

/// Sanitized summary counters for post-`ro_pack` redundant guard folding and call CSE.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RoPackOptStats {
    pub redundant_guards_folded: usize,
    pub dynamic_calls_cse: usize,
}

#[derive(Clone, Copy)]
struct PreFns {
    fn_u32_pre: Option<Handle<Function>>,
    fn_vec4_pre: Option<Handle<Function>>,
}

#[derive(Clone, Copy)]
struct U32PreCallInfo {
    len: Handle<Expression>,
    idx_arg: Handle<Expression>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum ArgKey {
    Handle(Handle<Expression>),
    LitU32(u32),
    LitI32(i32),
    LitU16(u16),
    LitI16(i16),
    LitU64(u64),
    LitI64(i64),
    LitF16(u16),
    LitF32(u32),
    LitF64(u64),
    LitBool(bool),
    LitAbstractInt(i64),
    LitAbstractFloat(u64),
    Constant(Handle<Constant>),
    Override(Handle<Override>),
    ZeroValue(Handle<Type>),
    FunctionArgument(u32),
    GlobalVariable(Handle<GlobalVariable>),
    LocalVariable(Handle<LocalVariable>),
    Binary { op: BinaryOperator, left: Box<ArgKey>, right: Box<ArgKey> },
    Unary { op: UnaryOperator, expr: Box<ArgKey> },
    AccessIndex { base: Box<ArgKey>, index: u32 },
    Swizzle { size: VectorSize, vector: Box<ArgKey>, pattern: [u8; 4] },
    As { expr: Box<ArgKey>, kind: ScalarKind, convert: Option<u8> },
    Math {
        fun: MathFunction,
        arg: Box<ArgKey>,
        arg1: Option<Box<ArgKey>>,
        arg2: Option<Box<ArgKey>>,
        arg3: Option<Box<ArgKey>>,
    },
    Select { condition: Box<ArgKey>, accept: Box<ArgKey>, reject: Box<ArgKey> },
    RoPackLoad(Box<ArgKey>),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CallKey {
    func: Handle<Function>,
    arg0: ArgKey,
    arg1: ArgKey,
    arg2: ArgKey,
}

#[inline]
fn is_u32_ty(m: &Module, ty: Handle<Type>) -> bool {
    m.types[ty].inner == TypeInner::Scalar(Scalar::U32)
}

#[inline]
fn is_vec4_u32_ty(m: &Module, ty: Handle<Type>) -> bool {
    m.types[ty].inner == TypeInner::Vector { size: VectorSize::Quad, scalar: Scalar::U32 }
}

fn find_ro_pack_global(m: &Module) -> Option<Handle<GlobalVariable>> {
    m.global_variables.iter().find_map(|(h, v)| {
        (v.name.as_deref() == Some(RO_PACK_GLOBAL_NAME)
            && v.space == (AddressSpace::Storage { access: StorageAccess::LOAD })
            && matches!(
                m.types[v.ty].inner,
                TypeInner::Array { base, size: ArraySize::Dynamic, .. } if is_u32_ty(m, base)
            ))
        .then_some(h)
    })
}

fn find_pre_fns(m: &Module) -> PreFns {
    let mut out = PreFns { fn_u32_pre: None, fn_vec4_pre: None };
    for (fh, f) in m.functions.iter() {
        if f.arguments.len() != 3 || !f.arguments.iter().all(|a| is_u32_ty(m, a.ty)) {
            continue;
        }
        let ret_u32 = f.result.as_ref().is_some_and(|r| is_u32_ty(m, r.ty));
        let ret_v4 = f.result.as_ref().is_some_and(|r| is_vec4_u32_ty(m, r.ty));
        match f.name.as_deref() {
            Some(RO_PACK_FN_U32_PRE) if ret_u32 => out.fn_u32_pre = Some(fh),
            Some(RO_PACK_FN_VEC4_PRE) if ret_v4 => out.fn_vec4_pre = Some(fh),
            _ => {}
        }
    }
    out
}

fn eval_const_u32(m: &Module, f: &Function, h: Handle<Expression>) -> Option<u32> {
    match f.expressions.try_get(h).ok()? {
        Expression::Literal(Literal::U32(v)) => Some(*v),
        Expression::ZeroValue(ty) if is_u32_ty(m, *ty) => Some(0),
        Expression::Constant(c) => match m.global_expressions.try_get(m.constants[*c].init).ok()? {
            Expression::Literal(Literal::U32(v)) => Some(*v),
            Expression::ZeroValue(ty) if is_u32_ty(m, *ty) => Some(0),
            _ => None,
        },
        _ => None,
    }
}

#[inline]
fn resolve_remap(remap: &[Option<Handle<Expression>>], mut h: Handle<Expression>) -> Handle<Expression> {
    for _ in 0..16 {
        match remap.get(h.index()).copied().flatten() {
            Some(next) if next != h => h = next,
            _ => break,
        }
    }
    h
}

fn build_arg_key(
    m: &Module,
    f: &Function,
    pack_global: Handle<GlobalVariable>,
    remap: &[Option<Handle<Expression>>],
    h: Handle<Expression>,
    depth: usize,
) -> ArgKey {
    let h = resolve_remap(remap, h);
    if depth >= MAX_KEY_DEPTH {
        return ArgKey::Handle(h);
    }
    if let Some(v) = eval_const_u32(m, f, h) {
        return ArgKey::LitU32(v);
    }
    let Ok(expr) = f.expressions.try_get(h) else {
        return ArgKey::Handle(h);
    };
    let rec = |c| Box::new(build_arg_key(m, f, pack_global, remap, c, depth + 1));
    match *expr {
        Expression::Literal(lit) => match lit {
            Literal::U32(v) => ArgKey::LitU32(v),
            Literal::I32(v) => ArgKey::LitI32(v),
            Literal::U16(v) => ArgKey::LitU16(v),
            Literal::I16(v) => ArgKey::LitI16(v),
            Literal::U64(v) => ArgKey::LitU64(v),
            Literal::I64(v) => ArgKey::LitI64(v),
            Literal::F16(v) => ArgKey::LitF16(v.to_bits()),
            Literal::F32(v) => ArgKey::LitF32(v.to_bits()),
            Literal::F64(v) => ArgKey::LitF64(v.to_bits()),
            Literal::Bool(v) => ArgKey::LitBool(v),
            Literal::AbstractInt(v) => ArgKey::LitAbstractInt(v),
            Literal::AbstractFloat(v) => ArgKey::LitAbstractFloat(v.to_bits()),
        },
        Expression::Constant(c) => ArgKey::Constant(c),
        Expression::Override(o) => ArgKey::Override(o),
        Expression::ZeroValue(ty) => ArgKey::ZeroValue(ty),
        Expression::FunctionArgument(i) => ArgKey::FunctionArgument(i),
        Expression::GlobalVariable(g) => ArgKey::GlobalVariable(g),
        Expression::LocalVariable(lv) => ArgKey::LocalVariable(lv),
        Expression::Binary { op, left, right } => {
            let (mut lk, mut rk) = (
                build_arg_key(m, f, pack_global, remap, left, depth + 1),
                build_arg_key(m, f, pack_global, remap, right, depth + 1),
            );
            let comm_int = matches!(
                op,
                BinaryOperator::Add
                    | BinaryOperator::Multiply
                    | BinaryOperator::And
                    | BinaryOperator::InclusiveOr
                    | BinaryOperator::ExclusiveOr
            ) && (matches!(lk, ArgKey::LitU32(_) | ArgKey::LitI32(_))
                || matches!(rk, ArgKey::LitU32(_) | ArgKey::LitI32(_)));
            if comm_int && rk < lk {
                std::mem::swap(&mut lk, &mut rk);
            }
            ArgKey::Binary { op, left: Box::new(lk), right: Box::new(rk) }
        }
        Expression::Unary { op, expr: inner } => ArgKey::Unary { op, expr: rec(inner) },
        Expression::AccessIndex { base, index } => ArgKey::AccessIndex { base: rec(base), index },
        Expression::Swizzle { size, vector, pattern } => {
            ArgKey::Swizzle { size, vector: rec(vector), pattern: pattern.map(|c| c as u8) }
        }
        Expression::As { expr: inner, kind, convert } => {
            ArgKey::As { expr: rec(inner), kind, convert }
        }
        Expression::Math { fun, arg, arg1, arg2, arg3 } => ArgKey::Math {
            fun,
            arg: rec(arg),
            arg1: arg1.map(&rec),
            arg2: arg2.map(&rec),
            arg3: arg3.map(&rec),
        },
        Expression::Select { condition, accept, reject } => {
            ArgKey::Select { condition: rec(condition), accept: rec(accept), reject: rec(reject) }
        }
        Expression::Load { pointer } => {
            if let Ok(ptr_expr) = f.expressions.try_get(pointer) {
                match *ptr_expr {
                    Expression::Access { base, index }
                        if matches!(f.expressions.try_get(base), Ok(Expression::GlobalVariable(g)) if *g == pack_global) =>
                    {
                        return ArgKey::RoPackLoad(rec(index));
                    }
                    Expression::AccessIndex { base, index }
                        if matches!(f.expressions.try_get(base), Ok(Expression::GlobalVariable(g)) if *g == pack_global) =>
                    {
                        return ArgKey::RoPackLoad(Box::new(ArgKey::LitU32(index)));
                    }
                    _ => {}
                }
            }
            ArgKey::Handle(h)
        }
        _ => ArgKey::Handle(h),
    }
}

#[inline]
fn exprs_equiv(
    m: &Module,
    f: &Function,
    pack_global: Handle<GlobalVariable>,
    remap: &[Option<Handle<Expression>>],
    a: Handle<Expression>,
    b: Handle<Expression>,
) -> bool {
    let (ra, rb) = (resolve_remap(remap, a), resolve_remap(remap, b));
    ra == rb
        || build_arg_key(m, f, pack_global, remap, ra, 0)
            == build_arg_key(m, f, pack_global, remap, rb, 0)
}

// ============================================================================
// Expression & Statement Traversal / Remap / Compaction Helpers
// ============================================================================

#[inline]
fn is_emittable_expr(e: &Expression) -> bool {
    !matches!(
        e,
        Expression::Literal(_) | Expression::Constant(_) | Expression::Override(_)
        | Expression::ZeroValue(_) | Expression::FunctionArgument(_) | Expression::GlobalVariable(_)
        | Expression::LocalVariable(_) | Expression::CallResult(_) | Expression::AtomicResult { .. }
        | Expression::WorkGroupUniformLoadResult { .. } | Expression::SubgroupBallotResult
        | Expression::SubgroupOperationResult { .. } | Expression::RayQueryProceedResult
    )
}

#[inline]
fn is_pure_expr(e: &Expression) -> bool {
    matches!(
        e,
        Expression::Literal(_) | Expression::Constant(_) | Expression::Override(_)
        | Expression::ZeroValue(_) | Expression::Compose { .. } | Expression::Access { .. }
        | Expression::AccessIndex { .. } | Expression::Splat { .. } | Expression::Swizzle { .. }
        | Expression::FunctionArgument(_) | Expression::GlobalVariable(_) | Expression::LocalVariable(_)
        | Expression::Unary { .. } | Expression::Binary { .. } | Expression::Select { .. }
        | Expression::Relational { .. } | Expression::Math { .. } | Expression::As { .. }
        | Expression::ArrayLength(_)
    )
}

fn visit_expr_children(expr: &Expression, mut f: impl FnMut(Handle<Expression>)) {
    match *expr {
        Expression::Access { base, index } => { f(base); f(index); }
        Expression::AccessIndex { base, .. } | Expression::Splat { value: base, .. }
        | Expression::Swizzle { vector: base, .. } | Expression::Load { pointer: base }
        | Expression::Unary { expr: base, .. } | Expression::As { expr: base, .. }
        | Expression::Derivative { expr: base, .. } | Expression::ArrayLength(base)
        | Expression::Relational { argument: base, .. }
        | Expression::RayQueryGetIntersection { query: base, .. }
        | Expression::RayQueryVertexPositions { query: base, .. } => f(base),
        Expression::Compose { ref components, .. } => components.iter().copied().for_each(f),
        Expression::ImageSample { image, sampler, coordinate, array_index, offset, level, depth_ref, .. } => {
            f(image); f(sampler); f(coordinate);
            for h in [array_index, offset, depth_ref].into_iter().flatten() { f(h); }
            match level {
                SampleLevel::Exact(e) | SampleLevel::Bias(e) => f(e),
                SampleLevel::Gradient { x, y } => { f(x); f(y); }
                SampleLevel::Auto | SampleLevel::Zero => {}
            }
        }
        Expression::ImageLoad { image, coordinate, array_index, sample, level } => {
            f(image); f(coordinate);
            for h in [array_index, sample, level].into_iter().flatten() { f(h); }
        }
        Expression::ImageQuery { image, query } => {
            f(image);
            if let ImageQuery::Size { level: Some(l) } = query { f(l); }
        }
        Expression::Binary { left, right, .. } => { f(left); f(right); }
        Expression::Select { condition, accept, reject } => { f(condition); f(accept); f(reject); }
        Expression::Math { arg, arg1, arg2, arg3, .. } => {
            f(arg);
            for h in [arg1, arg2, arg3].into_iter().flatten() { f(h); }
        }
        Expression::CooperativeLoad { ref data, .. } => { f(data.pointer); f(data.stride); }
        Expression::CooperativeMultiplyAdd { a, b, c } => { f(a); f(b); f(c); }
        _ => {}
    }
}

fn remap_expr_children(expr: &mut Expression, map: &impl Fn(Handle<Expression>) -> Handle<Expression>) {
    match expr {
        Expression::Access { base, index } => { *base = map(*base); *index = map(*index); }
        Expression::AccessIndex { base, .. } | Expression::Splat { value: base, .. }
        | Expression::Swizzle { vector: base, .. } | Expression::Load { pointer: base }
        | Expression::Unary { expr: base, .. } | Expression::As { expr: base, .. }
        | Expression::Derivative { expr: base, .. } | Expression::ArrayLength(base)
        | Expression::Relational { argument: base, .. }
        | Expression::RayQueryGetIntersection { query: base, .. }
        | Expression::RayQueryVertexPositions { query: base, .. } => *base = map(*base),
        Expression::Compose { components, .. } => components.iter_mut().for_each(|c| *c = map(*c)),
        Expression::ImageSample { image, sampler, coordinate, array_index, offset, level, depth_ref, .. } => {
            *image = map(*image); *sampler = map(*sampler); *coordinate = map(*coordinate);
            for o in [array_index.as_mut(), offset.as_mut(), depth_ref.as_mut()].into_iter().flatten() { *o = map(*o); }
            match level {
                SampleLevel::Exact(e) | SampleLevel::Bias(e) => *e = map(*e),
                SampleLevel::Gradient { x, y } => { *x = map(*x); *y = map(*y); }
                SampleLevel::Auto | SampleLevel::Zero => {}
            }
        }
        Expression::ImageLoad { image, coordinate, array_index, sample, level } => {
            *image = map(*image); *coordinate = map(*coordinate);
            for o in [array_index.as_mut(), sample.as_mut(), level.as_mut()].into_iter().flatten() { *o = map(*o); }
        }
        Expression::ImageQuery { image, query } => {
            *image = map(*image);
            if let ImageQuery::Size { level: Some(l) } = query { *l = map(*l); }
        }
        Expression::Binary { left, right, .. } => { *left = map(*left); *right = map(*right); }
        Expression::Select { condition, accept, reject } => {
            *condition = map(*condition); *accept = map(*accept); *reject = map(*reject);
        }
        Expression::Math { arg, arg1, arg2, arg3, .. } => {
            *arg = map(*arg);
            for o in [arg1.as_mut(), arg2.as_mut(), arg3.as_mut()].into_iter().flatten() { *o = map(*o); }
        }
        Expression::CooperativeLoad { data, .. } => { data.pointer = map(data.pointer); data.stride = map(data.stride); }
        Expression::CooperativeMultiplyAdd { a, b, c } => { *a = map(*a); *b = map(*b); *c = map(*c); }
        _ => {}
    }
}

fn visit_stmt_exprs(stmt: &Statement, include_results: bool, mut f: impl FnMut(Handle<Expression>)) {
    match stmt {
        Statement::If { condition, .. } => f(*condition),
        Statement::Switch { selector, .. } => f(*selector),
        Statement::Loop { break_if: Some(c), .. } => f(*c),
        Statement::Return { value: Some(v) } => f(*v),
        Statement::Store { pointer, value } => { f(*pointer); f(*value); }
        Statement::ImageStore { image, coordinate, array_index, value } => {
            f(*image); f(*coordinate); f(*value);
            if let Some(a) = array_index { f(*a); }
        }
        Statement::ImageAtomic { image, coordinate, array_index, fun, value } => {
            f(*image); f(*coordinate); f(*value);
            if let Some(a) = array_index { f(*a); }
            if let AtomicFunction::Exchange { compare: Some(c) } = fun { f(*c); }
        }
        Statement::Atomic { pointer, fun, value, result } => {
            f(*pointer); f(*value);
            if let AtomicFunction::Exchange { compare: Some(c) } = fun { f(*c); }
            if include_results && let Some(r) = result { f(*r); }
        }
        Statement::WorkGroupUniformLoad { pointer, result } => {
            f(*pointer);
            if include_results { f(*result); }
        }
        Statement::Call { arguments, result, .. } => {
            arguments.iter().copied().for_each(&mut f);
            if include_results && let Some(r) = result { f(*r); }
        }
        Statement::RayQuery { query, fun } => {
            f(*query);
            match fun {
                RayQueryFunction::Initialize { acceleration_structure, descriptor } => { f(*acceleration_structure); f(*descriptor); }
                RayQueryFunction::GenerateIntersection { hit_t } => f(*hit_t),
                RayQueryFunction::Proceed { result } => if include_results { f(*result); },
                RayQueryFunction::ConfirmIntersection | RayQueryFunction::Terminate => {}
            }
        }
        Statement::SubgroupBallot { result, predicate } => {
            if let Some(p) = predicate { f(*p); }
            if include_results { f(*result); }
        }
        Statement::SubgroupCollectiveOperation { argument, result, .. } => {
            f(*argument);
            if include_results { f(*result); }
        }
        Statement::SubgroupGather { mode, argument, result } => {
            f(*argument);
            match mode {
                GatherMode::Broadcast(i) | GatherMode::Shuffle(i) | GatherMode::ShuffleDown(i)
                | GatherMode::ShuffleUp(i) | GatherMode::ShuffleXor(i) | GatherMode::QuadBroadcast(i) => f(*i),
                GatherMode::BroadcastFirst | GatherMode::QuadSwap(_) => {}
            }
            if include_results { f(*result); }
        }
        Statement::CooperativeStore { target, data } => { f(*target); f(data.pointer); f(data.stride); }
        Statement::RayPipelineFunction(RayPipelineFunction::TraceRay { acceleration_structure, descriptor, payload }) => {
            f(*acceleration_structure); f(*descriptor); f(*payload);
        }
        _ => {}
    }
}

fn remap_stmt_operands(stmt: &mut Statement, map: &impl Fn(Handle<Expression>) -> Handle<Expression>, map_results: bool) {
    match stmt {
        Statement::If { condition, .. } => *condition = map(*condition),
        Statement::Switch { selector, .. } => *selector = map(*selector),
        Statement::Loop { break_if: Some(c), .. } => *c = map(*c),
        Statement::Return { value: Some(v) } => *v = map(*v),
        Statement::Store { pointer, value } => { *pointer = map(*pointer); *value = map(*value); }
        Statement::ImageStore { image, coordinate, array_index, value } => {
            *image = map(*image); *coordinate = map(*coordinate); *value = map(*value);
            if let Some(a) = array_index { *a = map(*a); }
        }
        Statement::ImageAtomic { image, coordinate, array_index, fun, value } => {
            *image = map(*image); *coordinate = map(*coordinate); *value = map(*value);
            if let Some(a) = array_index { *a = map(*a); }
            if let AtomicFunction::Exchange { compare: Some(c) } = fun { *c = map(*c); }
        }
        Statement::Atomic { pointer, fun, value, result } => {
            *pointer = map(*pointer); *value = map(*value);
            if let AtomicFunction::Exchange { compare: Some(c) } = fun { *c = map(*c); }
            if map_results && let Some(r) = result { *r = map(*r); }
        }
        Statement::WorkGroupUniformLoad { pointer, result } => {
            *pointer = map(*pointer);
            if map_results { *result = map(*result); }
        }
        Statement::Call { arguments, result, .. } => {
            arguments.iter_mut().for_each(|a| *a = map(*a));
            if map_results && let Some(r) = result { *r = map(*r); }
        }
        Statement::RayQuery { query, fun } => {
            *query = map(*query);
            match fun {
                RayQueryFunction::Initialize { acceleration_structure, descriptor } => {
                    *acceleration_structure = map(*acceleration_structure); *descriptor = map(*descriptor);
                }
                RayQueryFunction::GenerateIntersection { hit_t } => *hit_t = map(*hit_t),
                RayQueryFunction::Proceed { result } => if map_results { *result = map(*result); },
                RayQueryFunction::ConfirmIntersection | RayQueryFunction::Terminate => {}
            }
        }
        Statement::SubgroupBallot { result, predicate } => {
            if let Some(p) = predicate { *p = map(*p); }
            if map_results { *result = map(*result); }
        }
        Statement::SubgroupCollectiveOperation { argument, result, .. } => {
            *argument = map(*argument);
            if map_results { *result = map(*result); }
        }
        Statement::SubgroupGather { mode, argument, result } => {
            *argument = map(*argument);
            match mode {
                GatherMode::Broadcast(i) | GatherMode::Shuffle(i) | GatherMode::ShuffleDown(i)
                | GatherMode::ShuffleUp(i) | GatherMode::ShuffleXor(i) | GatherMode::QuadBroadcast(i) => *i = map(*i),
                GatherMode::BroadcastFirst | GatherMode::QuadSwap(_) => {}
            }
            if map_results { *result = map(*result); }
        }
        Statement::CooperativeStore { target, data } => {
            *target = map(*target); data.pointer = map(data.pointer); data.stride = map(data.stride);
        }
        Statement::RayPipelineFunction(RayPipelineFunction::TraceRay { acceleration_structure, descriptor, payload }) => {
            *acceleration_structure = map(*acceleration_structure); *descriptor = map(*descriptor); *payload = map(*payload);
        }
        _ => {}
    }
}

fn compact_function_exprs(func: &mut Function) {
    let mut live = vec![false; func.expressions.len()];
    let mut worklist: Vec<Handle<Expression>> = Vec::new();
    let mark = |h: Handle<Expression>, live: &mut [bool], work: &mut Vec<Handle<Expression>>| {
        if !live[h.index()] { live[h.index()] = true; work.push(h); }
    };

    fn collect_roots(
        block: &Block,
        func: &Function,
        live: &mut [bool],
        work: &mut Vec<Handle<Expression>>,
        mark: &impl Fn(Handle<Expression>, &mut [bool], &mut Vec<Handle<Expression>>),
    ) {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        if let Ok(e) = func.expressions.try_get(h) && !is_pure_expr(e) {
                            mark(h, live, work);
                        }
                    }
                }
                Statement::Block(inner) => collect_roots(inner, func, live, work, mark),
                Statement::If { condition, accept, reject } => {
                    mark(*condition, live, work);
                    collect_roots(accept, func, live, work, mark);
                    collect_roots(reject, func, live, work, mark);
                }
                Statement::Switch { selector, cases } => {
                    mark(*selector, live, work);
                    for c in cases { collect_roots(&c.body, func, live, work, mark); }
                }
                Statement::Loop { body, continuing, break_if } => {
                    collect_roots(body, func, live, work, mark);
                    collect_roots(continuing, func, live, work, mark);
                    if let Some(c) = break_if { mark(*c, live, work); }
                }
                other => visit_stmt_exprs(other, true, |h| mark(h, live, work)),
            }
        }
    }

    collect_roots(&func.body, func, &mut live, &mut worklist, &mark);
    for (_, lv) in func.local_variables.iter() {
        if let Some(init) = lv.init { mark(init, &mut live, &mut worklist); }
    }
    while let Some(h) = worklist.pop() {
        if let Ok(e) = func.expressions.try_get(h) {
            visit_expr_children(e, |c| mark(c, &mut live, &mut worklist));
        }
    }

    let old_exprs = std::mem::take(&mut func.expressions);
    let old_named = std::mem::take(&mut func.named_expressions);
    let mut new_exprs: Arena<Expression> = Arena::new();
    let mut new_named: FastIndexMap<Handle<Expression>, String> = FastIndexMap::default();
    let mut old_to_new: Vec<Option<Handle<Expression>>> = vec![None; old_exprs.len()];

    // Place live `CallResult` leaves first so any remapping to a dominating `CallResult`
    // strictly preserves Naga's topological invariant (`child < parent`) while keeping every
    // emittable expression in its exact original ascending order.
    for (old_h, expr) in old_exprs.iter() {
        if live[old_h.index()] && matches!(expr, Expression::CallResult(_)) {
            let new_h = new_exprs.append(expr.clone(), old_exprs.get_span(old_h));
            old_to_new[old_h.index()] = Some(new_h);
            if let Some(name) = old_named.get(&old_h) { new_named.insert(new_h, name.clone()); }
        }
    }
    for (old_h, expr) in old_exprs.iter() {
        if !live[old_h.index()] || old_to_new[old_h.index()].is_some() { continue; }
        let mut cloned = expr.clone();
        remap_expr_children(&mut cloned, &|c| old_to_new[c.index()].expect("live child precedes parent"));
        let new_h = new_exprs.append(cloned, old_exprs.get_span(old_h));
        old_to_new[old_h.index()] = Some(new_h);
        if let Some(name) = old_named.get(&old_h) { new_named.insert(new_h, name.clone()); }
    }
    for (_, lv) in func.local_variables.iter_mut() {
        if let Some(init) = &mut lv.init { *init = old_to_new[init.index()].expect("live local init"); }
    }

    fn rewrite_block_compact(
        block: &mut Block,
        old_to_new: &[Option<Handle<Expression>>],
        new_exprs: &Arena<Expression>,
    ) {
        let old = std::mem::replace(block, Block::new());
        let map = |h: Handle<Expression>| old_to_new[h.index()].expect("live stmt expr");
        for (mut stmt, span) in old.span_into_iter() {
            match &mut stmt {
                Statement::Emit(range) => {
                    let surv: Vec<Handle<Expression>> = range
                        .clone()
                        .filter_map(|h| old_to_new[h.index()])
                        .filter(|&nh| is_emittable_expr(&new_exprs[nh]))
                        .collect();
                    let mut i = 0;
                    while i < surv.len() {
                        let first = surv[i];
                        let mut last = first;
                        i += 1;
                        while i < surv.len() && surv[i].index() == last.index() + 1 { last = surv[i]; i += 1; }
                        block.push(Statement::Emit(Range::new_from_bounds(first, last)), span);
                    }
                    continue;
                }
                Statement::Block(inner) => rewrite_block_compact(inner, old_to_new, new_exprs),
                Statement::If { condition, accept, reject } => {
                    *condition = map(*condition);
                    rewrite_block_compact(accept, old_to_new, new_exprs);
                    rewrite_block_compact(reject, old_to_new, new_exprs);
                }
                Statement::Switch { selector, cases } => {
                    *selector = map(*selector);
                    for c in cases { rewrite_block_compact(&mut c.body, old_to_new, new_exprs); }
                }
                Statement::Loop { body, continuing, break_if } => {
                    rewrite_block_compact(body, old_to_new, new_exprs);
                    rewrite_block_compact(continuing, old_to_new, new_exprs);
                    if let Some(c) = break_if { *c = map(*c); }
                }
                other => remap_stmt_operands(other, &map, true),
            }
            block.push(stmt, span);
        }
    }

    rewrite_block_compact(&mut func.body, &old_to_new, &new_exprs);
    func.expressions = new_exprs;
    func.named_expressions = new_named;
}

// ============================================================================
// Pass A — Fold redundant zero-OOB guards around `pg6_ro_pack_u32_pre`
// ============================================================================

/// Match `max(len, 1u) - 1u`, `len - 1u`, or constant-folded `N - 1` when `len == N >= 1`.
fn is_last_index_of_len(
    m: &Module,
    f: &Function,
    pack_global: Handle<GlobalVariable>,
    remap: &[Option<Handle<Expression>>],
    h: Handle<Expression>,
    call_len: Handle<Expression>,
) -> bool {
    let h = resolve_remap(remap, h);
    if let Some(len_val) = eval_const_u32(m, f, resolve_remap(remap, call_len))
        && len_val >= 1
        && eval_const_u32(m, f, h) == Some(len_val - 1)
    {
        return true;
    }
    let Ok(Expression::Binary { op: BinaryOperator::Subtract, left, right }) = f.expressions.try_get(h) else {
        return false;
    };
    if eval_const_u32(m, f, resolve_remap(remap, *right)) != Some(1) {
        return false;
    }
    let left = resolve_remap(remap, *left);
    if exprs_equiv(m, f, pack_global, remap, left, call_len) {
        return true;
    }
    if let Ok(Expression::Math { fun: MathFunction::Max, arg, arg1: Some(arg1), arg2: None, arg3: None }) =
        f.expressions.try_get(left)
    {
        let (a, b) = (resolve_remap(remap, *arg), resolve_remap(remap, *arg1));
        return (eval_const_u32(m, f, b) == Some(1) && exprs_equiv(m, f, pack_global, remap, a, call_len))
            || (eval_const_u32(m, f, a) == Some(1) && exprs_equiv(m, f, pack_global, remap, b, call_len));
    }
    false
}

/// Unwrap redundant `u32(x)` / `bitcast<u32>(x)` identity casts emitted by `ro_pack` around
/// already-`u32` index expressions (safe whenever the unwrapped expression is proven `u32` by a
/// `u32` comparison or `max(len, 1u)` clamp).
#[inline]
fn unwrap_u32_cast(
    f: &Function,
    remap: &[Option<Handle<Expression>>],
    mut h: Handle<Expression>,
) -> Handle<Expression> {
    for _ in 0..4 {
        h = resolve_remap(remap, h);
        match f.expressions.try_get(h) {
            Ok(Expression::As { expr, kind: ScalarKind::Uint, convert: Some(4) | None }) => {
                h = *expr;
            }
            _ => break,
        }
    }
    h
}

/// If `idx_arg` is `min(inner, last)` (either order) or `clamp(inner, 0u, last)` (optionally
/// wrapped in `ro_pack`'s `u32(...)` cast) where `last` is `max(len, 1u) - 1u` / `len - 1u`,
/// returns `Some(inner)`.
fn extract_clamped_index(
    m: &Module,
    f: &Function,
    pack_global: Handle<GlobalVariable>,
    remap: &[Option<Handle<Expression>>],
    idx_arg: Handle<Expression>,
    call_len: Handle<Expression>,
) -> Option<Handle<Expression>> {
    let idx_arg = unwrap_u32_cast(f, remap, idx_arg);
    match *f.expressions.try_get(idx_arg).ok()? {
        Expression::Math { fun: MathFunction::Min, arg, arg1: Some(arg1), arg2: None, arg3: None } => {
            if is_last_index_of_len(m, f, pack_global, remap, arg1, call_len) {
                Some(resolve_remap(remap, arg))
            } else if is_last_index_of_len(m, f, pack_global, remap, arg, call_len) {
                Some(resolve_remap(remap, arg1))
            } else {
                None
            }
        }
        Expression::Math { fun: MathFunction::Clamp, arg, arg1: Some(lo), arg2: Some(hi), arg3: None }
            if eval_const_u32(m, f, resolve_remap(remap, lo)) == Some(0)
                && is_last_index_of_len(m, f, pack_global, remap, hi, call_len) =>
        {
            Some(resolve_remap(remap, arg))
        }
        _ => None,
    }
}

/// Match `cond` proving `(idx < len)` when `want_in_bounds` is true, or `(idx >= len)` when false.
fn extract_bounds_cond(
    f: &Function,
    remap: &[Option<Handle<Expression>>],
    mut cond: Handle<Expression>,
    mut want_in_bounds: bool,
) -> Option<(Handle<Expression>, Handle<Expression>)> {
    for _ in 0..8 {
        cond = resolve_remap(remap, cond);
        match *f.expressions.try_get(cond).ok()? {
            Expression::Unary { op: UnaryOperator::LogicalNot, expr } => {
                cond = expr;
                want_in_bounds = !want_in_bounds;
            }
            Expression::Binary { op, left, right } => {
                return match (want_in_bounds, op) {
                    (true, BinaryOperator::Less) => Some((left, right)),
                    (true, BinaryOperator::Greater) => Some((right, left)),
                    (false, BinaryOperator::GreaterEqual) => Some((left, right)),
                    (false, BinaryOperator::LessEqual) => Some((right, left)),
                    _ => None,
                };
            }
            _ => return None,
        }
    }
    None
}

fn collect_emitted_and_u32_pre_calls(
    func: &Function,
    fn_u32_pre: Handle<Function>,
) -> (Vec<bool>, Vec<Option<U32PreCallInfo>>, Vec<usize>) {
    let n = func.expressions.len();
    let (mut emitted, mut calls, mut use_count) = (vec![false; n], vec![None; n], vec![0usize; n]);

    fn walk(
        block: &Block,
        fn_u32_pre: Handle<Function>,
        emitted: &mut [bool],
        calls: &mut [Option<U32PreCallInfo>],
        use_count: &mut [usize],
    ) {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() { emitted[h.index()] = true; }
                }
                Statement::Call { function, arguments, result } => {
                    for &a in arguments { use_count[a.index()] += 1; }
                    if *function == fn_u32_pre && arguments.len() == 3 && let Some(res) = *result {
                        calls[res.index()] = Some(U32PreCallInfo { len: arguments[1], idx_arg: arguments[2] });
                    }
                }
                Statement::Block(inner) => walk(inner, fn_u32_pre, emitted, calls, use_count),
                Statement::If { condition, accept, reject } => {
                    use_count[condition.index()] += 1;
                    walk(accept, fn_u32_pre, emitted, calls, use_count);
                    walk(reject, fn_u32_pre, emitted, calls, use_count);
                }
                Statement::Switch { selector, cases } => {
                    use_count[selector.index()] += 1;
                    for c in cases { walk(&c.body, fn_u32_pre, emitted, calls, use_count); }
                }
                Statement::Loop { body, continuing, break_if } => {
                    walk(body, fn_u32_pre, emitted, calls, use_count);
                    walk(continuing, fn_u32_pre, emitted, calls, use_count);
                    if let Some(c) = break_if { use_count[c.index()] += 1; }
                }
                other => visit_stmt_exprs(other, false, |h| use_count[h.index()] += 1),
            }
        }
    }

    walk(&func.body, fn_u32_pre, &mut emitted, &mut calls, &mut use_count);
    for (_, lv) in func.local_variables.iter() {
        if let Some(init) = lv.init { use_count[init.index()] += 1; }
    }
    for (h, expr) in func.expressions.iter() {
        if emitted[h.index()] { visit_expr_children(expr, |c| use_count[c.index()] += 1); }
    }
    (emitted, calls, use_count)
}

fn fold_redundant_guards_once(
    module: &Module,
    func: &mut Function,
    pack_global: Handle<GlobalVariable>,
    fn_u32_pre: Handle<Function>,
) -> usize {
    let (emitted, calls, use_count) = collect_emitted_and_u32_pre_calls(func, fn_u32_pre);
    if calls.iter().all(Option::is_none) {
        return 0;
    }

    let n = func.expressions.len();
    let mut remap: Vec<Option<Handle<Expression>>> = vec![None; n];
    let mut clamped_cands: HashMap<Handle<Expression>, Vec<(Handle<Expression>, Handle<Expression>)>> =
        HashMap::new();
    let mut folded = 0usize;

    for (h, expr) in func.expressions.iter() {
        if !emitted[h.index()] { continue; }
        let Expression::Select { condition, accept, reject } = *expr else { continue; };
        let (call_res, want_in_bounds) = if eval_const_u32(module, func, reject) == Some(0) {
            (accept, true)
        } else if eval_const_u32(module, func, accept) == Some(0) {
            (reject, false)
        } else {
            continue;
        };
        let Some(info) = calls[call_res.index()] else { continue; };
        let Some((cond_idx, cond_len)) = extract_bounds_cond(func, &remap, condition, want_in_bounds) else {
            continue;
        };
        if !exprs_equiv(module, func, pack_global, &remap, cond_len, info.len) {
            continue;
        }

        let unwrapped_idx_arg = unwrap_u32_cast(func, &remap, info.idx_arg);
        if exprs_equiv(module, func, pack_global, &remap, cond_idx, info.idx_arg)
            || exprs_equiv(module, func, pack_global, &remap, cond_idx, unwrapped_idx_arg)
        {
            remap[h.index()] = Some(call_res);
            folded += 1;
        } else if let Some(inner_idx) =
            extract_clamped_index(module, func, pack_global, &remap, info.idx_arg, info.len)
            && exprs_equiv(module, func, pack_global, &remap, cond_idx, inner_idx)
        {
            clamped_cands.entry(call_res).or_default().push((h, inner_idx));
        }
    }

    let mut call_retarget: Vec<Option<Handle<Expression>>> = vec![None; n];
    for (call_res_h, cands) in clamped_cands {
        if cands.is_empty() || cands.len() != use_count[call_res_h.index()] {
            continue;
        }
        let first_inner = cands[0].1;
        if !cands.iter().all(|&(_, inner)| inner == first_inner) {
            continue;
        }
        call_retarget[call_res_h.index()] = Some(first_inner);
        for (sel_h, _) in cands {
            remap[sel_h.index()] = Some(call_res_h);
            folded += 1;
        }
    }

    if folded == 0 {
        return 0;
    }

    fn apply_pass_a_block(
        block: &mut Block,
        remap: &[Option<Handle<Expression>>],
        call_retarget: &[Option<Handle<Expression>>],
    ) {
        let map = |h: Handle<Expression>| resolve_remap(remap, h);
        for stmt in block.iter_mut() {
            match stmt {
                Statement::Call { arguments, result, .. } => {
                    if let Some(res) = *result && let Some(new_idx) = call_retarget[res.index()] {
                        arguments[2] = new_idx;
                    }
                    arguments.iter_mut().for_each(|a| *a = map(*a));
                }
                Statement::Block(inner) => apply_pass_a_block(inner, remap, call_retarget),
                Statement::If { condition, accept, reject } => {
                    *condition = map(*condition);
                    apply_pass_a_block(accept, remap, call_retarget);
                    apply_pass_a_block(reject, remap, call_retarget);
                }
                Statement::Switch { selector, cases } => {
                    *selector = map(*selector);
                    for c in cases { apply_pass_a_block(&mut c.body, remap, call_retarget); }
                }
                Statement::Loop { body, continuing, break_if } => {
                    apply_pass_a_block(body, remap, call_retarget);
                    apply_pass_a_block(continuing, remap, call_retarget);
                    if let Some(c) = break_if { *c = map(*c); }
                }
                other => remap_stmt_operands(other, &map, false),
            }
        }
    }

    for (_, expr) in func.expressions.iter_mut() {
        remap_expr_children(expr, &|h| resolve_remap(&remap, h));
    }
    for (_, lv) in func.local_variables.iter_mut() {
        if let Some(init) = &mut lv.init { *init = resolve_remap(&remap, *init); }
    }
    apply_pass_a_block(&mut func.body, &remap, &call_retarget);
    compact_function_exprs(func);
    folded
}

// ============================================================================
// Pass B — Scoped dominance-respecting CSE over `pg6_ro_pack_{u32,vec4}_pre`
// ============================================================================

struct CseScope {
    seen: HashMap<CallKey, Handle<Expression>>,
    undo: Vec<(CallKey, Option<Handle<Expression>>)>,
}

impl CseScope {
    fn new() -> Self {
        Self { seen: HashMap::new(), undo: Vec::new() }
    }

    #[inline]
    fn mark(&self) -> usize {
        self.undo.len()
    }

    fn pop_to(&mut self, mark: usize) {
        while self.undo.len() > mark {
            let (key, prev) = self.undo.pop().expect("undo non-empty");
            if let Some(p) = prev { self.seen.insert(key, p); } else { self.seen.remove(&key); }
        }
    }

    fn lookup_or_insert(&mut self, key: CallKey, res: Handle<Expression>) -> Option<Handle<Expression>> {
        if let Some(&dom) = self.seen.get(&key) {
            return Some(dom);
        }
        let prev = self.seen.insert(key.clone(), res);
        self.undo.push((key, prev));
        None
    }
}

fn cse_pre_calls_in_function(
    module: &Module,
    func: &mut Function,
    pack_global: Handle<GlobalVariable>,
    pre: PreFns,
) -> usize {
    let n = func.expressions.len();
    let mut remap: Vec<Option<Handle<Expression>>> = vec![None; n];
    let mut dropped = vec![false; n];
    let mut scope = CseScope::new();
    let mut eliminated = 0usize;

    #[allow(clippy::too_many_arguments)]
    fn walk_cse(
        block: &Block,
        module: &Module,
        func: &Function,
        pack_global: Handle<GlobalVariable>,
        pre: PreFns,
        cf_depth: usize,
        top_mark: usize,
        scope: &mut CseScope,
        remap: &mut [Option<Handle<Expression>>],
        dropped: &mut [bool],
        eliminated: &mut usize,
    ) {
        for stmt in block.iter() {
            match stmt {
                Statement::Call { function, arguments, result: Some(res) }
                    if arguments.len() == 3
                        && (pre.fn_u32_pre == Some(*function) || pre.fn_vec4_pre == Some(*function)) =>
                {
                    let key = CallKey {
                        func: *function,
                        arg0: build_arg_key(module, func, pack_global, remap, arguments[0], 0),
                        arg1: build_arg_key(module, func, pack_global, remap, arguments[1], 0),
                        arg2: build_arg_key(module, func, pack_global, remap, arguments[2], 0),
                    };
                    if let Some(dom) = scope.lookup_or_insert(key, *res) {
                        remap[res.index()] = Some(dom);
                        dropped[res.index()] = true;
                        *eliminated += 1;
                    }
                }
                Statement::ControlBarrier(_) if cf_depth > 0 => {
                    // Inside nested control flow, `split_paired_branch_barriers` may split the
                    // enclosing branch into separate lexical blocks at this barrier. Pop all
                    // branch-local entries while preserving top-level dominating entries.
                    scope.pop_to(top_mark);
                }
                Statement::Block(inner) => {
                    let next_top = if cf_depth == 0 { scope.mark() } else { top_mark };
                    let m = scope.mark();
                    walk_cse(inner, module, func, pack_global, pre, cf_depth + 1, next_top, scope, remap, dropped, eliminated);
                    scope.pop_to(m);
                }
                Statement::If { accept, reject, .. } => {
                    let next_top = if cf_depth == 0 { scope.mark() } else { top_mark };
                    for arm in [accept, reject] {
                        let m = scope.mark();
                        walk_cse(arm, module, func, pack_global, pre, cf_depth + 1, next_top, scope, remap, dropped, eliminated);
                        scope.pop_to(m);
                    }
                }
                Statement::Switch { cases, .. } => {
                    let next_top = if cf_depth == 0 { scope.mark() } else { top_mark };
                    for c in cases {
                        let m = scope.mark();
                        walk_cse(&c.body, module, func, pack_global, pre, cf_depth + 1, next_top, scope, remap, dropped, eliminated);
                        scope.pop_to(m);
                    }
                }
                Statement::Loop { body, continuing, .. } => {
                    let next_top = if cf_depth == 0 { scope.mark() } else { top_mark };
                    for sub in [body, continuing] {
                        let m = scope.mark();
                        walk_cse(sub, module, func, pack_global, pre, cf_depth + 1, next_top, scope, remap, dropped, eliminated);
                        scope.pop_to(m);
                    }
                }
                _ => {}
            }
        }
    }

    walk_cse(&func.body, module, func, pack_global, pre, 0, 0, &mut scope, &mut remap, &mut dropped, &mut eliminated);
    if eliminated == 0 {
        return 0;
    }

    fn apply_cse_block(block: &mut Block, remap: &[Option<Handle<Expression>>], dropped: &[bool]) {
        let old = std::mem::replace(block, Block::new());
        let map = |h: Handle<Expression>| resolve_remap(remap, h);
        for (mut stmt, span) in old.span_into_iter() {
            match &mut stmt {
                Statement::Call { result: Some(res), .. } if dropped[res.index()] => continue,
                Statement::Block(inner) => apply_cse_block(inner, remap, dropped),
                Statement::If { condition, accept, reject } => {
                    *condition = map(*condition);
                    apply_cse_block(accept, remap, dropped);
                    apply_cse_block(reject, remap, dropped);
                }
                Statement::Switch { selector, cases } => {
                    *selector = map(*selector);
                    for SwitchCase { body, .. } in cases { apply_cse_block(body, remap, dropped); }
                }
                Statement::Loop { body, continuing, break_if } => {
                    apply_cse_block(body, remap, dropped);
                    apply_cse_block(continuing, remap, dropped);
                    if let Some(c) = break_if { *c = map(*c); }
                }
                other => remap_stmt_operands(other, &map, false),
            }
            block.push(stmt, span);
        }
    }

    for (_, expr) in func.expressions.iter_mut() {
        remap_expr_children(expr, &|h| resolve_remap(&remap, h));
    }
    for (_, lv) in func.local_variables.iter_mut() {
        if let Some(init) = &mut lv.init { *init = resolve_remap(&remap, *init); }
    }
    apply_cse_block(&mut func.body, &remap, &dropped);
    compact_function_exprs(func);
    eliminated
}

fn optimize_function(
    module: &Module,
    func: &mut Function,
    pack_global: Handle<GlobalVariable>,
    pre: PreFns,
) -> RoPackOptStats {
    let mut stats = RoPackOptStats::default();
    if func.body.is_empty() || func.expressions.is_empty() {
        return stats;
    }
    if let Some(fn_u32_pre) = pre.fn_u32_pre {
        for _ in 0..MAX_PASS_A_ITERS {
            let folded = fold_redundant_guards_once(module, func, pack_global, fn_u32_pre);
            stats.redundant_guards_folded += folded;
            if folded == 0 {
                break;
            }
        }
    }
    stats.dynamic_calls_cse += cse_pre_calls_in_function(module, func, pack_global, pre);
    stats
}

/// Optimize post-`ro_pack`/`ro_hoist` `pg6_ro_pack_{u32,vec4}_pre` call sites across all entry
/// points and helper functions in `module`:
/// 1. Folds redundant zero-OOB `select`+`min`/`max` guards around `pg6_ro_pack_u32_pre`.
/// 2. Deduplicates identical `pg6_ro_pack_{u32,vec4}_pre` calls in dominating scopes (respecting
///    `ControlBarrier` scoping).
/// 3. Prunes dead pure expressions/emits and compacts the expression arena.
pub fn optimize_ro_pack_calls(module: &mut Module) -> RoPackOptStats {
    let mut total = RoPackOptStats::default();
    let Some(pack_global) = find_ro_pack_global(module) else {
        return total;
    };
    let pre = find_pre_fns(module);
    if pre.fn_u32_pre.is_none() && pre.fn_vec4_pre.is_none() {
        return total;
    }

    for i in 0..module.entry_points.len() {
        let mut func = std::mem::take(&mut module.entry_points[i].function);
        let s = optimize_function(module, &mut func, pack_global, pre);
        module.entry_points[i].function = func;
        total.redundant_guards_folded += s.redundant_guards_folded;
        total.dynamic_calls_cse += s.dynamic_calls_cse;
    }

    let fn_handles: Vec<Handle<Function>> = module
        .functions
        .iter()
        .map(|(h, _)| h)
        .filter(|&h| pre.fn_u32_pre != Some(h) && pre.fn_vec4_pre != Some(h))
        .collect();
    for fh in fn_handles {
        let mut func = std::mem::take(&mut module.functions[fh]);
        let s = optimize_function(module, &mut func, pack_global, pre);
        module.functions[fh] = func;
        total.redundant_guards_folded += s.redundant_guards_folded;
        total.dynamic_calls_cse += s.dynamic_calls_cse;
    }

    total
}
