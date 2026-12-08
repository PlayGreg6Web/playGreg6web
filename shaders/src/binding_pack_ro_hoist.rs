#![forbid(unsafe_code)]

//! Post-`ro_pack` directory hoisting, single-check `pg6_ro_pack_vec4_pre`, and constant-read
//! deduplication (`#2419`).
//!
//! Hoists `pg6_ro_pack[2 * s]` (`base`) and `pg6_ro_pack[2 * s + 1]` (`len`) once per constant
//! slot at entry-point start, rewrites `pg6_ro_pack_{len,u32,vec4}` to zero-directory-load
//! equivalents (with a single fast-path `if (w + 3u < len)` for `vec4` and exact OOB-returns-0
//! parity), deduplicates repeated `(const_slot, const_idx)` reads, and prunes dead original
//! `pg6_ro_pack_*` helpers.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};

use naga::{
    AddressSpace, Arena, ArraySize, AtomicFunction, BinaryOperator, Block, Expression,
    FastIndexMap, Function, FunctionArgument, FunctionResult, GatherMode, GlobalVariable, Handle,
    ImageQuery, Literal, MathFunction, Module, Range, RayPipelineFunction, RayQueryFunction,
    SampleLevel, Scalar, Span, Statement, StorageAccess, Type, TypeInner, VectorSize,
};

use crate::binding_pack::{RO_PACK_FN_LEN, RO_PACK_FN_U32, RO_PACK_FN_VEC4, RO_PACK_GLOBAL_NAME};

pub const RO_PACK_FN_U32_PRE: &str = "pg6_ro_pack_u32_pre";
pub const RO_PACK_FN_VEC4_PRE: &str = "pg6_ro_pack_vec4_pre";
pub const MAX_HOISTED_SLOTS: usize = 32;
pub const MAX_HOISTED_CONST_READS: usize = 64;

/// Sanitized counters summarizing post-`ro_pack` directory hoisting and constant-read dedup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RoHoistStats {
    pub entry_points_optimized: usize,
    pub slots_hoisted: usize,
    pub len_calls_inlined: usize,
    pub u32_calls_rewritten: usize,
    pub vec4_calls_rewritten: usize,
    pub const_reads_deduplicated: usize,
    pub dead_helpers_pruned: usize,
}

#[derive(Clone, Copy)]
struct RoPackOrigFns { fn_u32: Option<Handle<Function>>, fn_vec4: Option<Handle<Function>>, fn_len: Option<Handle<Function>> }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum ConstReadKey { U32(u32, u32), Vec4(u32, u32) }

#[derive(Clone, Copy)]
enum CallRewriteAction { InlineLen(u32), RewriteU32(u32), RewriteVec4(u32), DedupConst(ConstReadKey) }

#[derive(Clone, Copy, PartialEq, Eq)]
enum CallKind { Len, U32, Vec4 }

struct EntryHoistPlan {
    slots: Vec<(u32, bool)>,
    const_reads: Vec<ConstReadKey>,
    actions: Vec<Option<CallRewriteAction>>,
    need_u32_pre: bool,
    need_vec4_pre: bool,
    len_calls_inlined: usize,
    u32_calls_rewritten: usize,
    vec4_calls_rewritten: usize,
    const_reads_deduplicated: usize,
}

#[inline]
fn is_u32_ty(m: &Module, ty: Handle<Type>) -> bool { m.types[ty].inner == TypeInner::Scalar(Scalar::U32) }

#[inline]
fn is_vec4_u32_ty(m: &Module, ty: Handle<Type>) -> bool {
    m.types[ty].inner == TypeInner::Vector { size: VectorSize::Quad, scalar: Scalar::U32 }
}

fn find_ro_pack_global(m: &Module) -> Option<Handle<GlobalVariable>> {
    m.global_variables.iter().find_map(|(h, v)| {
        (v.name.as_deref() == Some(RO_PACK_GLOBAL_NAME)
            && v.space == (AddressSpace::Storage { access: StorageAccess::LOAD })
            && matches!(m.types[v.ty].inner, TypeInner::Array { base, size: ArraySize::Dynamic, .. } if is_u32_ty(m, base)))
        .then_some(h)
    })
}

fn find_orig_ro_pack_fns(m: &Module) -> RoPackOrigFns {
    let mut out = RoPackOrigFns { fn_u32: None, fn_vec4: None, fn_len: None };
    for (fh, f) in m.functions.iter() {
        let ret_u32 = f.result.as_ref().is_some_and(|r| is_u32_ty(m, r.ty));
        let ret_v4 = f.result.as_ref().is_some_and(|r| is_vec4_u32_ty(m, r.ty));
        let two_u32 = f.arguments.len() == 2 && is_u32_ty(m, f.arguments[0].ty) && is_u32_ty(m, f.arguments[1].ty);
        match f.name.as_deref() {
            Some(RO_PACK_FN_U32) if two_u32 && ret_u32 => out.fn_u32 = Some(fh),
            Some(RO_PACK_FN_VEC4) if two_u32 && ret_v4 => out.fn_vec4 = Some(fh),
            Some(RO_PACK_FN_LEN) if f.arguments.len() == 1 && is_u32_ty(m, f.arguments[0].ty) && ret_u32 => out.fn_len = Some(fh),
            _ => {}
        }
    }
    out
}

fn eval_const_u32(m: &Module, f: &Function, h: Handle<Expression>) -> Option<u32> {
    match f.expressions.try_get(h).ok()? {
        Expression::Literal(Literal::U32(v)) => Some(*v),
        Expression::Constant(c) => match m.global_expressions.try_get(m.constants[*c].init).ok()? {
            Expression::Literal(Literal::U32(v)) => Some(*v),
            Expression::ZeroValue(ty) if is_u32_ty(m, *ty) => Some(0),
            _ => None,
        },
        Expression::ZeroValue(ty) if is_u32_ty(m, *ty) => Some(0),
        _ => None,
    }
}

#[inline]
fn arg_u32(name: &str, ty: Handle<Type>) -> FunctionArgument {
    FunctionArgument { name: Some(name.to_string()), ty, binding: None }
}

#[inline]
fn e_bin(f: &mut Function, op: BinaryOperator, left: Handle<Expression>, right: Handle<Expression>) -> Handle<Expression> {
    f.expressions.append(Expression::Binary { op, left, right }, Span::UNDEFINED)
}

#[inline]
fn e_pack_load(f: &mut Function, pack: Handle<Expression>, index: Handle<Expression>) -> Handle<Expression> {
    let ptr = f.expressions.append(Expression::Access { base: pack, index }, Span::UNDEFINED);
    f.expressions.append(Expression::Load { pointer: ptr }, Span::UNDEFINED)
}

fn push_if_return(body: &mut Block, cond: Handle<Expression>, emit: Option<(Handle<Expression>, Handle<Expression>)>, ret: Handle<Expression>) {
    let mut accept = Block::new();
    if let Some((lo, hi)) = emit {
        accept.push(Statement::Emit(Range::new_from_bounds(lo, hi)), Span::UNDEFINED);
    }
    accept.push(Statement::Return { value: Some(ret) }, Span::UNDEFINED);
    body.push(Statement::If { condition: cond, accept, reject: Block::new() }, Span::UNDEFINED);
}

fn build_fn_u32_pre(pack_global: Handle<GlobalVariable>, u32_ty: Handle<Type>) -> Function {
    let mut f = Function {
        name: Some(RO_PACK_FN_U32_PRE.to_string()),
        arguments: vec![arg_u32("base", u32_ty), arg_u32("len", u32_ty), arg_u32("word_idx", u32_ty)],
        result: Some(FunctionResult { ty: u32_ty, binding: None }),
        ..Function::default()
    };
    let e_base = f.expressions.append(Expression::FunctionArgument(0), Span::UNDEFINED);
    let e_len = f.expressions.append(Expression::FunctionArgument(1), Span::UNDEFINED);
    let e_idx = f.expressions.append(Expression::FunctionArgument(2), Span::UNDEFINED);
    let e_pack = f.expressions.append(Expression::GlobalVariable(pack_global), Span::UNDEFINED);
    let e_zero = f.expressions.append(Expression::Literal(Literal::U32(0)), Span::UNDEFINED);

    let e_ok = e_bin(&mut f, BinaryOperator::Less, e_idx, e_len);
    let e_p = e_bin(&mut f, BinaryOperator::Add, e_base, e_idx);
    let e_v = e_pack_load(&mut f, e_pack, e_p);

    f.body.push(Statement::Emit(Range::new_from_bounds(e_ok, e_ok)), Span::UNDEFINED);
    push_if_return(&mut f.body, e_ok, Some((e_p, e_v)), e_v);
    f.body.push(Statement::Return { value: Some(e_zero) }, Span::UNDEFINED);
    f
}

/// `pg6_ro_pack_vec4_pre(base, len, vec_idx)`: 2-`if` (3-BB) implementation with an overflow-free
/// fast path `if (len >= 4u && w <= len - 4u)` reading 4 consecutive words, an early zero-load
/// OOB exit `if (w >= len) { return vec4<u32>(0u); }`, and a branchless `select`+`min` partial-tail
/// fallback whose accesses stay strictly within `[base, base + len - 1]`.
fn build_fn_vec4_pre(pack_global: Handle<GlobalVariable>, u32_ty: Handle<Type>, vec4_ty: Handle<Type>) -> Function {
    let mut f = Function {
        name: Some(RO_PACK_FN_VEC4_PRE.to_string()),
        arguments: vec![arg_u32("base", u32_ty), arg_u32("len", u32_ty), arg_u32("vec_idx", u32_ty)],
        result: Some(FunctionResult { ty: vec4_ty, binding: None }),
        ..Function::default()
    };
    let app = |f: &mut Function, e| f.expressions.append(e, Span::UNDEFINED);
    let (e_base, e_len, e_vidx) = (app(&mut f, Expression::FunctionArgument(0)), app(&mut f, Expression::FunctionArgument(1)), app(&mut f, Expression::FunctionArgument(2)));
    let e_pack = app(&mut f, Expression::GlobalVariable(pack_global));
    let [e_0, e_1, e_2, e_3, e_4] = [0, 1, 2, 3, 4].map(|k| app(&mut f, Expression::Literal(Literal::U32(k))));
    let e_z4 = app(&mut f, Expression::ZeroValue(vec4_ty));
    let mk_v4 = |f: &mut Function, c: [Handle<Expression>; 4]| {
        f.expressions.append(Expression::Compose { ty: vec4_ty, components: c.to_vec() }, Span::UNDEFINED)
    };

    // Fast path (overflow-free for all u32 `w`, `len`): `if (len >= 4u && w <= len - 4u)`.
    let e_w = e_bin(&mut f, BinaryOperator::Multiply, e_vidx, e_4);
    let e_len_ge4 = e_bin(&mut f, BinaryOperator::GreaterEqual, e_len, e_4);
    let e_len_m4 = e_bin(&mut f, BinaryOperator::Subtract, e_len, e_4);
    let e_w_le = e_bin(&mut f, BinaryOperator::LessEqual, e_w, e_len_m4);
    let e_fast = e_bin(&mut f, BinaryOperator::LogicalAnd, e_len_ge4, e_w_le);
    f.body.push(Statement::Emit(Range::new_from_bounds(e_w, e_fast)), Span::UNDEFINED);

    let fp0 = e_bin(&mut f, BinaryOperator::Add, e_base, e_w);
    let [fp1, fp2, fp3] = [e_1, e_2, e_3].map(|k| e_bin(&mut f, BinaryOperator::Add, fp0, k));
    let fv = [fp0, fp1, fp2, fp3].map(|p| e_pack_load(&mut f, e_pack, p));
    let fvec = mk_v4(&mut f, fv);
    push_if_return(&mut f.body, e_fast, Some((fp0, fvec)), fvec);

    // Full OOB (including `len == 0u`): `if (w >= len) { return vec4<u32>(0u); }` (0 loads).
    let e_oob = e_bin(&mut f, BinaryOperator::GreaterEqual, e_w, e_len);
    f.body.push(Statement::Emit(Range::new_from_bounds(e_oob, e_oob)), Span::UNDEFINED);
    push_if_return(&mut f.body, e_oob, None, e_z4);

    // Branchless partial tail (`w < len` => `len >= 1u`, `rem = len - w` in 1..=3):
    // clamp indices to `last = len - 1u` so every load is strictly `< base + len`.
    let e_last = e_bin(&mut f, BinaryOperator::Subtract, e_len, e_1);
    let e_rem = e_bin(&mut f, BinaryOperator::Subtract, e_len, e_w);
    let tp0 = e_bin(&mut f, BinaryOperator::Add, e_base, e_w);
    let t0 = e_pack_load(&mut f, e_pack, tp0);

    let e_w1 = e_bin(&mut f, BinaryOperator::Add, e_w, e_1);
    let e_c1 = app(&mut f, Expression::Math { fun: MathFunction::Min, arg: e_w1, arg1: Some(e_last), arg2: None, arg3: None });
    let tp1 = e_bin(&mut f, BinaryOperator::Add, e_base, e_c1);
    let lv1 = e_pack_load(&mut f, e_pack, tp1);
    let has1 = e_bin(&mut f, BinaryOperator::Less, e_1, e_rem);
    let t1 = app(&mut f, Expression::Select { condition: has1, accept: lv1, reject: e_0 });

    let e_w2 = e_bin(&mut f, BinaryOperator::Add, e_w, e_2);
    let e_c2 = app(&mut f, Expression::Math { fun: MathFunction::Min, arg: e_w2, arg1: Some(e_last), arg2: None, arg3: None });
    let tp2 = e_bin(&mut f, BinaryOperator::Add, e_base, e_c2);
    let lv2 = e_pack_load(&mut f, e_pack, tp2);
    let has2 = e_bin(&mut f, BinaryOperator::Less, e_2, e_rem);
    let t2 = app(&mut f, Expression::Select { condition: has2, accept: lv2, reject: e_0 });

    let tvec = mk_v4(&mut f, [t0, t1, t2, e_0]);
    f.body.push(Statement::Emit(Range::new_from_bounds(e_last, tvec)), Span::UNDEFINED);
    f.body.push(Statement::Return { value: Some(tvec) }, Span::UNDEFINED);
    f
}

fn scan_calls(m: &Module, f: &Function, block: &Block, orig: RoPackOrigFns, out: &mut Vec<(Handle<Expression>, CallKind, u32, Option<u32>)>) {
    for stmt in block.iter() {
        match stmt {
            Statement::Call { function, arguments, result: Some(res) } => {
                let kind = match (arguments.len(), *function) {
                    (2, fh) if orig.fn_u32 == Some(fh) => Some(CallKind::U32),
                    (2, fh) if orig.fn_vec4 == Some(fh) => Some(CallKind::Vec4),
                    (1, fh) if orig.fn_len == Some(fh) => Some(CallKind::Len),
                    _ => None,
                };
                if let Some(kind) = kind
                    && let Some(slot) = eval_const_u32(m, f, arguments[0])
                    && slot.checked_mul(2).and_then(|d| d.checked_add(1)).is_some()
                {
                    let cidx = (kind != CallKind::Len).then(|| eval_const_u32(m, f, arguments[1])).flatten();
                    out.push((*res, kind, slot, cidx));
                }
            }
            Statement::Block(b) => scan_calls(m, f, b, orig, out),
            Statement::If { accept, reject, .. } => { scan_calls(m, f, accept, orig, out); scan_calls(m, f, reject, orig, out); }
            Statement::Switch { cases, .. } => cases.iter().for_each(|c| scan_calls(m, f, &c.body, orig, out)),
            Statement::Loop { body, continuing, .. } => { scan_calls(m, f, body, orig, out); scan_calls(m, f, continuing, orig, out); }
            _ => {}
        }
    }
}

fn plan_entry_point_hoist(m: &Module, f: &Function, orig: RoPackOrigFns) -> Option<EntryHoistPlan> {
    let mut calls = Vec::new();
    scan_calls(m, f, &f.body, orig, &mut calls);
    if calls.is_empty() { return None; }

    let mut slot_usage: BTreeMap<u32, (usize, bool)> = BTreeMap::new();
    for &(_, kind, slot, _) in &calls {
        let e = slot_usage.entry(slot).or_insert((0, false));
        e.0 += 1;
        e.1 |= kind != CallKind::Len;
    }
    let mut ranked: Vec<(u32, usize, bool)> = slot_usage.into_iter().map(|(s, (c, b))| (s, c, b)).collect();
    if ranked.len() > MAX_HOISTED_SLOTS {
        ranked.sort_by_key(|&(s, c, _)| (Reverse(c), s));
        ranked.truncate(MAX_HOISTED_SLOTS);
        ranked.sort_by_key(|&(s, _, _)| s);
    }
    let slots: Vec<(u32, bool)> = ranked.iter().map(|&(s, _, b)| (s, b)).collect();
    let slot_set: HashMap<u32, ()> = slots.iter().map(|&(s, _)| (s, ())).collect();

    let mut const_counts: BTreeMap<ConstReadKey, usize> = BTreeMap::new();
    for &(_, kind, slot, cidx) in &calls {
        if slot_set.contains_key(&slot) && let Some(idx) = cidx {
            let key = match kind {
                CallKind::U32 => ConstReadKey::U32(slot, idx),
                CallKind::Vec4 => ConstReadKey::Vec4(slot, idx),
                CallKind::Len => continue,
            };
            *const_counts.entry(key).or_insert(0) += 1;
        }
    }
    let mut repeated: Vec<(ConstReadKey, usize)> = const_counts.into_iter().filter(|&(_, c)| c >= 2).collect();
    if repeated.len() > MAX_HOISTED_CONST_READS {
        repeated.sort_by_key(|&(k, c)| (Reverse(c), k));
        repeated.truncate(MAX_HOISTED_CONST_READS);
        repeated.sort_by_key(|&(k, _)| k);
    }
    let const_reads: Vec<ConstReadKey> = repeated.iter().map(|&(k, _)| k).collect();
    let const_set: HashMap<ConstReadKey, ()> = const_reads.iter().map(|&k| (k, ())).collect();
    let const_reads_deduplicated: usize = repeated.iter().map(|&(_, c)| c - 1).sum();

    let mut actions = vec![None; f.expressions.len()];
    let (mut need_u32_pre, mut need_vec4_pre) = (false, false);
    let (mut len_calls_inlined, mut u32_calls_rewritten, mut vec4_calls_rewritten) = (0, 0, 0);
    for &(res, kind, slot, cidx) in &calls {
        if !slot_set.contains_key(&slot) { continue; }
        actions[res.index()] = Some(match kind {
            CallKind::Len => { len_calls_inlined += 1; CallRewriteAction::InlineLen(slot) }
            CallKind::U32 => {
                need_u32_pre = true; u32_calls_rewritten += 1;
                cidx.map(|i| ConstReadKey::U32(slot, i)).filter(|k| const_set.contains_key(k))
                    .map_or(CallRewriteAction::RewriteU32(slot), CallRewriteAction::DedupConst)
            }
            CallKind::Vec4 => {
                need_vec4_pre = true; vec4_calls_rewritten += 1;
                cidx.map(|i| ConstReadKey::Vec4(slot, i)).filter(|k| const_set.contains_key(k))
                    .map_or(CallRewriteAction::RewriteVec4(slot), CallRewriteAction::DedupConst)
            }
        });
    }
    Some(EntryHoistPlan {
        slots, const_reads, actions, need_u32_pre, need_vec4_pre,
        len_calls_inlined, u32_calls_rewritten, vec4_calls_rewritten, const_reads_deduplicated,
    })
}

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
            for opt in [array_index.as_mut(), offset.as_mut(), depth_ref.as_mut()].into_iter().flatten() { *opt = map(*opt); }
            match level {
                SampleLevel::Exact(e) | SampleLevel::Bias(e) => *e = map(*e),
                SampleLevel::Gradient { x, y } => { *x = map(*x); *y = map(*y); }
                SampleLevel::Auto | SampleLevel::Zero => {}
            }
        }
        Expression::ImageLoad { image, coordinate, array_index, sample, level } => {
            *image = map(*image); *coordinate = map(*coordinate);
            for opt in [array_index.as_mut(), sample.as_mut(), level.as_mut()].into_iter().flatten() { *opt = map(*opt); }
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
            for opt in [arg1.as_mut(), arg2.as_mut(), arg3.as_mut()].into_iter().flatten() { *opt = map(*opt); }
        }
        Expression::CooperativeLoad { data, .. } => { data.pointer = map(data.pointer); data.stride = map(data.stride); }
        Expression::CooperativeMultiplyAdd { a, b, c } => { *a = map(*a); *b = map(*b); *c = map(*c); }
        Expression::Literal(_) | Expression::Constant(_) | Expression::Override(_)
        | Expression::ZeroValue(_) | Expression::FunctionArgument(_) | Expression::LocalVariable(_)
        | Expression::GlobalVariable(_) | Expression::CallResult(_) | Expression::AtomicResult { .. }
        | Expression::WorkGroupUniformLoadResult { .. } | Expression::SubgroupBallotResult
        | Expression::SubgroupOperationResult { .. } | Expression::RayQueryProceedResult => {}
    }
}

struct BlockRewriteCtx<'a> {
    old_to_new: &'a [Handle<Expression>],
    new_exprs: &'a Arena<Expression>,
    actions: &'a [Option<CallRewriteAction>],
    slot_handles: &'a HashMap<u32, (Option<Handle<Expression>>, Handle<Expression>)>,
    fn_u32_pre: Option<Handle<Function>>,
    fn_vec4_pre: Option<Handle<Function>>,
}

fn rewrite_block(block: &mut Block, ctx: &BlockRewriteCtx<'_>) {
    let old = std::mem::replace(block, Block::new());
    let map = |h: Handle<Expression>| ctx.old_to_new[h.index()];
    for (mut stmt, span) in old.span_into_iter() {
        match &mut stmt {
            Statement::Emit(range) => {
                let surv: Vec<_> = range.clone().map(map).filter(|&h| is_emittable_expr(&ctx.new_exprs[h])).collect();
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
            Statement::Call { function, arguments, result } => {
                if let Some(old_res) = *result && let Some(action) = ctx.actions[old_res.index()] {
                    match action {
                        CallRewriteAction::InlineLen(_) | CallRewriteAction::DedupConst(_) => continue,
                        CallRewriteAction::RewriteU32(s) | CallRewriteAction::RewriteVec4(s) => {
                            let (base_h, len_h) = ctx.slot_handles[&s];
                            *function = if matches!(action, CallRewriteAction::RewriteU32(_)) {
                                ctx.fn_u32_pre.expect("pg6_ro_pack_u32_pre")
                            } else {
                                ctx.fn_vec4_pre.expect("pg6_ro_pack_vec4_pre")
                            };
                            *arguments = vec![base_h.expect("hoisted base"), len_h, map(arguments[1])];
                            *result = Some(map(old_res));
                            block.push(stmt, span);
                            continue;
                        }
                    }
                }
                arguments.iter_mut().for_each(|a| *a = map(*a));
                if let Some(r) = result { *r = map(*r); }
            }
            Statement::Block(b) => rewrite_block(b, ctx),
            Statement::If { condition, accept, reject } => {
                *condition = map(*condition); rewrite_block(accept, ctx); rewrite_block(reject, ctx);
            }
            Statement::Switch { selector, cases } => {
                *selector = map(*selector);
                for c in cases { rewrite_block(&mut c.body, ctx); }
            }
            Statement::Loop { body, continuing, break_if } => {
                if let Some(c) = break_if { *c = map(*c); }
                rewrite_block(body, ctx); rewrite_block(continuing, ctx);
            }
            Statement::Return { value } => { if let Some(v) = value { *v = map(*v); } }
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
                if let Some(r) = result { *r = map(*r); }
            }
            Statement::WorkGroupUniformLoad { pointer, result } => { *pointer = map(*pointer); *result = map(*result); }
            Statement::RayQuery { query, fun } => {
                *query = map(*query);
                match fun {
                    RayQueryFunction::Initialize { acceleration_structure, descriptor } => {
                        *acceleration_structure = map(*acceleration_structure); *descriptor = map(*descriptor);
                    }
                    RayQueryFunction::GenerateIntersection { hit_t } => *hit_t = map(*hit_t),
                    RayQueryFunction::Proceed { result } => *result = map(*result),
                    RayQueryFunction::ConfirmIntersection | RayQueryFunction::Terminate => {}
                }
            }
            Statement::SubgroupBallot { result, predicate } => {
                *result = map(*result);
                if let Some(p) = predicate { *p = map(*p); }
            }
            Statement::SubgroupCollectiveOperation { argument, result, .. } => { *argument = map(*argument); *result = map(*result); }
            Statement::SubgroupGather { mode, argument, result } => {
                *argument = map(*argument); *result = map(*result);
                match mode {
                    GatherMode::Broadcast(i) | GatherMode::Shuffle(i) | GatherMode::ShuffleDown(i)
                    | GatherMode::ShuffleUp(i) | GatherMode::ShuffleXor(i) | GatherMode::QuadBroadcast(i) => *i = map(*i),
                    GatherMode::BroadcastFirst | GatherMode::QuadSwap(_) => {}
                }
            }
            Statement::CooperativeStore { target, data } => {
                *target = map(*target); data.pointer = map(data.pointer); data.stride = map(data.stride);
            }
            Statement::RayPipelineFunction(RayPipelineFunction::TraceRay { acceleration_structure, descriptor, payload }) => {
                *acceleration_structure = map(*acceleration_structure); *descriptor = map(*descriptor); *payload = map(*payload);
            }
            Statement::Break | Statement::Continue | Statement::Kill
            | Statement::ControlBarrier(_) | Statement::MemoryBarrier(_) => {}
        }
        block.push(stmt, span);
    }
}

fn apply_entry_hoist(
    func: &mut Function,
    pack_global: Handle<GlobalVariable>,
    fn_u32_pre: Option<Handle<Function>>,
    fn_vec4_pre: Option<Handle<Function>>,
    plan: &EntryHoistPlan,
) {
    let old_exprs = std::mem::take(&mut func.expressions);
    let old_named = std::mem::take(&mut func.named_expressions);
    let mut new_exprs: Arena<Expression> = Arena::new();
    let mut new_named: FastIndexMap<Handle<Expression>, String> = FastIndexMap::default();

    let e_pack = new_exprs.append(Expression::GlobalVariable(pack_global), Span::UNDEFINED);
    let slot_lits: Vec<_> = plan.slots.iter().map(|&(slot, needs_base)| {
        let bl = needs_base.then(|| new_exprs.append(Expression::Literal(Literal::U32(slot * 2)), Span::UNDEFINED));
        let ll = new_exprs.append(Expression::Literal(Literal::U32(slot * 2 + 1)), Span::UNDEFINED);
        (slot, bl, ll)
    }).collect();

    let mut const_setup = Vec::with_capacity(plan.const_reads.len());
    let mut const_res: HashMap<ConstReadKey, Handle<Expression>> = HashMap::with_capacity(plan.const_reads.len());
    for &key in &plan.const_reads {
        let (idx_val, callee) = match key {
            ConstReadKey::U32(_, idx) => (idx, fn_u32_pre.expect("pg6_ro_pack_u32_pre")),
            ConstReadKey::Vec4(_, vidx) => (vidx, fn_vec4_pre.expect("pg6_ro_pack_vec4_pre")),
        };
        let lit = new_exprs.append(Expression::Literal(Literal::U32(idx_val)), Span::UNDEFINED);
        let cr = new_exprs.append(Expression::CallResult(callee), Span::UNDEFINED);
        const_setup.push((key, lit, cr));
        const_res.insert(key, cr);
    }

    let mut slot_handles: HashMap<u32, (Option<Handle<Expression>>, Handle<Expression>)> = HashMap::with_capacity(plan.slots.len());
    let (mut first_dir, mut last_dir) = (None, None);
    let mut track = |h| { if first_dir.is_none() { first_dir = Some(h); } last_dir = Some(h); };
    for (slot, base_lit, len_lit) in slot_lits {
        let val_base = base_lit.map(|lit| {
            let ptr = new_exprs.append(Expression::Access { base: e_pack, index: lit }, Span::UNDEFINED);
            let val = new_exprs.append(Expression::Load { pointer: ptr }, Span::UNDEFINED);
            track(ptr); track(val);
            new_named.insert(val, format!("_pg6_ro_base_{slot}"));
            val
        });
        let lptr = new_exprs.append(Expression::Access { base: e_pack, index: len_lit }, Span::UNDEFINED);
        let vlen = new_exprs.append(Expression::Load { pointer: lptr }, Span::UNDEFINED);
        track(lptr); track(vlen);
        new_named.insert(vlen, format!("_pg6_ro_len_{slot}"));
        slot_handles.insert(slot, (val_base, vlen));
    }

    let mut old_to_new = Vec::with_capacity(old_exprs.len());
    for (old_h, old_expr) in old_exprs.iter() {
        let span = old_exprs.get_span(old_h);
        let new_h = match plan.actions[old_h.index()] {
            Some(CallRewriteAction::InlineLen(s)) => { old_to_new.push(slot_handles[&s].1); continue; }
            Some(CallRewriteAction::DedupConst(k)) => { old_to_new.push(const_res[&k]); continue; }
            Some(CallRewriteAction::RewriteU32(_)) => new_exprs.append(Expression::CallResult(fn_u32_pre.expect("u32_pre")), span),
            Some(CallRewriteAction::RewriteVec4(_)) => new_exprs.append(Expression::CallResult(fn_vec4_pre.expect("vec4_pre")), span),
            None => {
                let mut cloned = old_expr.clone();
                remap_expr_children(&mut cloned, &|h| old_to_new[h.index()]);
                new_exprs.append(cloned, span)
            }
        };
        if let Some(n) = old_named.get(&old_h) { new_named.insert(new_h, n.clone()); }
        old_to_new.push(new_h);
    }
    for (_, lv) in func.local_variables.iter_mut() {
        if let Some(init) = &mut lv.init { *init = old_to_new[init.index()]; }
    }

    rewrite_block(&mut func.body, &BlockRewriteCtx {
        old_to_new: &old_to_new, new_exprs: &new_exprs, actions: &plan.actions,
        slot_handles: &slot_handles, fn_u32_pre, fn_vec4_pre,
    });

    let old_body = std::mem::replace(&mut func.body, Block::new());
    let mut new_body = Block::with_capacity(old_body.len() + const_setup.len() + 1);
    if let (Some(lo), Some(hi)) = (first_dir, last_dir) {
        new_body.push(Statement::Emit(Range::new_from_bounds(lo, hi)), Span::UNDEFINED);
    }
    for (key, lit, cr) in const_setup {
        let (slot, callee) = match key {
            ConstReadKey::U32(s, _) => (s, fn_u32_pre.expect("pg6_ro_pack_u32_pre")),
            ConstReadKey::Vec4(s, _) => (s, fn_vec4_pre.expect("pg6_ro_pack_vec4_pre")),
        };
        let (base_h, len_h) = slot_handles[&slot];
        new_body.push(Statement::Call { function: callee, arguments: vec![base_h.expect("hoisted base"), len_h, lit], result: Some(cr) }, Span::UNDEFINED);
    }
    for (stmt, span) in old_body.span_into_iter() { new_body.push(stmt, span); }

    func.expressions = new_exprs;
    func.named_expressions = new_named;
    func.body = new_body;
}

fn walk_fn_calls(block: &mut Block, f: &mut impl FnMut(&mut Handle<Function>)) {
    for stmt in block.iter_mut() {
        match stmt {
            Statement::Call { function, .. } => f(function),
            Statement::Block(b) => walk_fn_calls(b, f),
            Statement::If { accept, reject, .. } => { walk_fn_calls(accept, f); walk_fn_calls(reject, f); }
            Statement::Switch { cases, .. } => cases.iter_mut().for_each(|c| walk_fn_calls(&mut c.body, f)),
            Statement::Loop { body, continuing, .. } => { walk_fn_calls(body, f); walk_fn_calls(continuing, f); }
            _ => {}
        }
    }
}

fn collect_func_refs(func: &mut Function, out: &mut Vec<Handle<Function>>) {
    walk_fn_calls(&mut func.body, &mut |fh| out.push(*fh));
    for (_, expr) in func.expressions.iter() {
        if let Expression::CallResult(fh) = *expr { out.push(fh); }
    }
}

fn prune_dead_orig_ro_pack_helpers(m: &mut Module, orig: RoPackOrigFns) -> usize {
    let orig_handles: Vec<_> = [orig.fn_u32, orig.fn_vec4, orig.fn_len].into_iter().flatten().collect();
    if orig_handles.is_empty() { return 0; }

    let mut reachable = vec![false; m.functions.len()];
    let mut work = Vec::new();
    for ep in &mut m.entry_points { collect_func_refs(&mut ep.function, &mut work); }
    while let Some(fh) = work.pop() {
        if fh.index() < reachable.len() && !reachable[fh.index()] {
            reachable[fh.index()] = true;
            collect_func_refs(&mut m.functions[fh], &mut work);
        }
    }

    let mut drop_flags = vec![false; m.functions.len()];
    let mut pruned = 0;
    for fh in orig_handles {
        if !reachable[fh.index()] { drop_flags[fh.index()] = true; pruned += 1; }
    }
    if pruned == 0 { return 0; }

    let old_funcs = std::mem::take(&mut m.functions);
    let mut new_funcs = Arena::new();
    let mut fn_map = vec![None; old_funcs.len()];
    for (old_h, func) in old_funcs.iter() {
        if !drop_flags[old_h.index()] {
            fn_map[old_h.index()] = Some(new_funcs.append(func.clone(), old_funcs.get_span(old_h)));
        }
    }
    let remap_fn = |func: &mut Function| {
        for (_, e) in func.expressions.iter_mut() {
            if let Expression::CallResult(ref mut fh) = *e { *fh = fn_map[fh.index()].expect("live callee"); }
        }
        walk_fn_calls(&mut func.body, &mut |fh| *fh = fn_map[fh.index()].expect("live callee"));
    };
    for (_, func) in new_funcs.iter_mut() { remap_fn(func); }
    for ep in &mut m.entry_points { remap_fn(&mut ep.function); }
    m.functions = new_funcs;
    pruned
}

/// Hoist `pg6_ro_pack` directory `(base, len)` loads to entry-point start, lower `pg6_ro_pack_u32`
/// / `pg6_ro_pack_vec4` / `pg6_ro_pack_len` to zero-directory-load `_pre` helpers with a single
/// fast-path `if (w + 3u < len)` for `vec4` reads, deduplicate repeated constant `(slot, idx)`
/// reads, and prune now-unused original `pg6_ro_pack_*` helpers.
pub fn hoist_ro_pack_directory_and_dedup_const_reads(module: &mut Module) -> RoHoistStats {
    let mut stats = RoHoistStats::default();
    // #3378: Direct alternates (`pg6_ro_direct_*`) repurpose `hdr[2*s]` / `hdr[2*s+1]` (bit 31 =
    // direct flag) inside `pg6_ro_pack_{u32,vec4,len}`. Rewriting calls to flat `pg6_ro_pack_*_pre`
    // would clobber direct reads, so bail out whenever any direct alternate binding exists.
    if module.global_variables.iter().any(|(_, v)| {
        v.name
            .as_deref()
            .is_some_and(|n| n.starts_with("pg6_ro_direct_"))
    }) {
        return stats;
    }
    let Some(pack_global) = find_ro_pack_global(module) else { return stats; };
    let orig = find_orig_ro_pack_fns(module);
    if orig.fn_u32.is_none() && orig.fn_vec4.is_none() && orig.fn_len.is_none() { return stats; }

    let mut plans = Vec::with_capacity(module.entry_points.len());
    let (mut any_u32, mut any_vec4, mut any_plan) = (false, false, false);
    for ep in &module.entry_points {
        let p = plan_entry_point_hoist(module, &ep.function, orig);
        if let Some(ref pl) = p { any_plan = true; any_u32 |= pl.need_u32_pre; any_vec4 |= pl.need_vec4_pre; }
        plans.push(p);
    }
    if !any_plan { return stats; }

    let u32_ty = module.types.insert(Type { name: None, inner: TypeInner::Scalar(Scalar::U32) }, Span::UNDEFINED);
    let vec4_ty = module.types.insert(Type { name: None, inner: TypeInner::Vector { size: VectorSize::Quad, scalar: Scalar::U32 } }, Span::UNDEFINED);
    let find_fn = |m: &Module, name: &str| m.functions.iter().find_map(|(h, f)| (f.name.as_deref() == Some(name)).then_some(h));
    let fn_u32_pre = any_u32.then(|| find_fn(module, RO_PACK_FN_U32_PRE).unwrap_or_else(|| {
        module.functions.append(build_fn_u32_pre(pack_global, u32_ty), Span::UNDEFINED)
    }));
    let fn_vec4_pre = any_vec4.then(|| find_fn(module, RO_PACK_FN_VEC4_PRE).unwrap_or_else(|| {
        module.functions.append(build_fn_vec4_pre(pack_global, u32_ty, vec4_ty), Span::UNDEFINED)
    }));

    for (ep, plan_opt) in module.entry_points.iter_mut().zip(plans.into_iter()) {
        let Some(plan) = plan_opt else { continue; };
        apply_entry_hoist(&mut ep.function, pack_global, fn_u32_pre, fn_vec4_pre, &plan);
        stats.entry_points_optimized += 1;
        stats.slots_hoisted += plan.slots.len();
        stats.len_calls_inlined += plan.len_calls_inlined;
        stats.u32_calls_rewritten += plan.u32_calls_rewritten;
        stats.vec4_calls_rewritten += plan.vec4_calls_rewritten;
        stats.const_reads_deduplicated += plan.const_reads_deduplicated;
    }
    stats.dead_helpers_pruned = prune_dead_orig_ro_pack_helpers(module, orig);
    stats
}
