//! Dispatch-invariant constant-index read-only load hoisting (`#663`, `#2419`).
//!
//! Complements `hoist::hoist_dispatch_invariant_array_lengths` and intra-scope `cse` by hoisting
//! repeated (`count >= 2`) cross-branch / cross-case loads from immutable `@group/@binding`
//! globals to function entry (immediately after the leading depth-0 `Statement::Emit` prefix):
//! 1. **Fixed-size `AddressSpace::Uniform` constant-index loads** (`u_cbv.data[K]`) and their
//!    repeated scalar lane extracts (`u_cbv.data[K].x/.y/.z/.w`).
//! 2. **Clamped constant-index `AddressSpace::Storage { access: LOAD }` loads**
//!    (`ro_buf[min(K, depth0_array_length_bound)]`) and their repeated bounds-guarded fetches
//!    (`select(0u, ro_buf[min(K, max_idx)], K < len)`) when the `arrayLength` / clamp bound is
//!    already emitted in the depth-0 prefix.
//!
//! Capped at [`MAX_HOISTED_RO_LOADS`] highest-frequency entries per function to avoid excess
//! entry-point register pressure, and strictly skipped for any key already emitted in the depth-0
//! prefix (which `cse` already deduplicates across the whole function).

use std::collections::HashMap;

use naga::{
    AddressSpace, Arena, BinaryOperator, Block, Expression, Function, GlobalVariable, Handle,
    Literal, MathFunction, Span, Statement, StorageAccess,
};

use super::hoist::{
    collect_emitted_handles_in_order, push_contiguous_emits, rewrite_block_after_hoist,
};
use super::ir_helpers::{is_emittable_expr, remap_expr_children};
use super::{IrOptStats, ModuleContext};

/// Maximum distinct read-only loads hoisted to depth 0 per function (bounds VGPR/SGPR pressure).
const MAX_HOISTED_RO_LOADS: usize = 96;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ConstPtrStep {
    AccessIndex(u32),
    AccessU32(u32),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum RoLoadKey {
    Uniform {
        global: Handle<GlobalVariable>,
        steps: Vec<ConstPtrStep>,
    },
    StorageClamped {
        global: Handle<GlobalVariable>,
        pre_fields: Vec<u32>,
        index_k: u32,
        bound_h: Handle<Expression>,
        post_fields: Vec<u32>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct LaneKey {
    load: RoLoadKey,
    lane: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct GuardedKey {
    load: RoLoadKey,
    len_h: Handle<Expression>,
    index_k: u32,
}

#[inline]
fn is_pre_emitted(expr: &Expression) -> bool {
    matches!(
        expr,
        Expression::Literal(_)
            | Expression::Constant(_)
            | Expression::Override(_)
            | Expression::ZeroValue(_)
            | Expression::FunctionArgument(_)
            | Expression::GlobalVariable(_)
            | Expression::LocalVariable(_)
    )
}

fn canonicalize_ro_load(
    ctx: &ModuleContext<'_>,
    func: &Function,
    ptr: Handle<Expression>,
    in_prefix: &[bool],
    is_al_bound: &[bool],
) -> Option<RoLoadKey> {
    const MAX_CHAIN: usize = 16;
    // Try pure constant Uniform pointer chain first.
    {
        let mut cur = ptr;
        let mut steps: Vec<ConstPtrStep> = Vec::new();
        for _ in 0..MAX_CHAIN {
            match func.expressions[cur] {
                Expression::GlobalVariable(g) => {
                    if ctx.global_variables[g].space == AddressSpace::Uniform {
                        steps.reverse();
                        return Some(RoLoadKey::Uniform { global: g, steps });
                    }
                    break;
                }
                Expression::AccessIndex { base, index } => {
                    steps.push(ConstPtrStep::AccessIndex(index));
                    cur = base;
                }
                Expression::Access { base, index } => {
                    if let Expression::Literal(Literal::U32(k)) = func.expressions[index] {
                        steps.push(ConstPtrStep::AccessU32(k));
                        cur = base;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
    }

    // Try clamped constant-index read-only Storage pointer chain:
    // `GlobalVariable(Storage(LOAD)) -> pre_fields* -> Access(min(K, depth0_al_bound)) -> post_fields*`.
    let mut cur = ptr;
    let mut post_fields: Vec<u32> = Vec::new();
    let mut clamped: Option<(u32, Handle<Expression>)> = None;
    let mut pre_fields: Vec<u32> = Vec::new();
    for _ in 0..MAX_CHAIN {
        match func.expressions[cur] {
            Expression::GlobalVariable(g) => {
                if let (
                    AddressSpace::Storage {
                        access: StorageAccess::LOAD,
                    },
                    Some((index_k, bound_h)),
                ) = (ctx.global_variables[g].space, clamped)
                {
                    pre_fields.reverse();
                    post_fields.reverse();
                    return Some(RoLoadKey::StorageClamped {
                        global: g,
                        pre_fields,
                        index_k,
                        bound_h,
                        post_fields,
                    });
                }
                return None;
            }
            Expression::AccessIndex { base, index } => {
                if clamped.is_none() {
                    post_fields.push(index);
                } else {
                    pre_fields.push(index);
                }
                cur = base;
            }
            Expression::Access { base, index } if clamped.is_none() => {
                if let Expression::Math {
                    fun: MathFunction::Min,
                    arg,
                    arg1: Some(arg1),
                    arg2: None,
                    arg3: None,
                } = func.expressions[index]
                {
                    let matched = match (&func.expressions[arg], &func.expressions[arg1]) {
                        (Expression::Literal(Literal::U32(k)), _)
                            if in_prefix[arg1.index()] && is_al_bound[arg1.index()] =>
                        {
                            Some((*k, arg1))
                        }
                        (_, Expression::Literal(Literal::U32(k)))
                            if in_prefix[arg.index()] && is_al_bound[arg.index()] =>
                        {
                            Some((*k, arg))
                        }
                        _ => None,
                    };
                    if let Some(pair) = matched {
                        clamped = Some(pair);
                        cur = base;
                        continue;
                    }
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

/// Hoist repeated (`count >= 2`) dispatch-invariant constant-index `Uniform` and clamped
/// `Storage(LOAD)` loads (plus repeated lane extracts and bounds-guarded `select(0u, load, K < len)`
/// trees) to function entry immediately after the leading depth-0 `Statement::Emit` prefix.
pub(super) fn hoist_dispatch_invariant_ro_loads(
    ctx: &ModuleContext<'_>,
    func: &mut Function,
    stats: &mut IrOptStats,
) {
    let n = func.expressions.len();
    if n == 0 || func.body.is_empty() {
        return;
    }

    // Identify leading depth-0 `Statement::Emit` prefix at function entry.
    let mut prefix_stmt_count = 0usize;
    let mut in_prefix = vec![false; n];
    let mut is_al = vec![false; n];
    let mut is_al_bound = vec![false; n];
    for stmt in func.body.iter() {
        if let Statement::Emit(range) = stmt {
            for h in range.clone() {
                let idx = h.index();
                in_prefix[idx] = true;
                match func.expressions[h] {
                    Expression::ArrayLength(_) => {
                        is_al[idx] = true;
                        is_al_bound[idx] = true;
                    }
                    Expression::Math {
                        fun: MathFunction::Max,
                        arg,
                        arg1: Some(arg1),
                        arg2: None,
                        arg3: None,
                    } => {
                        let ok = (is_al[arg.index()]
                            && matches!(func.expressions[arg1], Expression::Literal(Literal::U32(_))))
                            || (is_al[arg1.index()]
                                && matches!(func.expressions[arg], Expression::Literal(Literal::U32(_))));
                        if ok {
                            is_al_bound[idx] = true;
                        }
                    }
                    Expression::Binary {
                        op: BinaryOperator::Subtract,
                        left,
                        right,
                    } => {
                        if is_al_bound[left.index()]
                            && matches!(func.expressions[right], Expression::Literal(Literal::U32(_)))
                        {
                            is_al_bound[idx] = true;
                        }
                    }
                    _ => {}
                }
            }
            prefix_stmt_count += 1;
        } else {
            break;
        }
    }

    let mut emitted_order: Vec<Handle<Expression>> = Vec::new();
    collect_emitted_handles_in_order(&func.body, &mut emitted_order);
    if emitted_order.is_empty() {
        return;
    }

    let mut load_counts: HashMap<RoLoadKey, usize> = HashMap::new();
    let mut load_in_prefix: HashMap<RoLoadKey, bool> = HashMap::new();
    let mut load_order: Vec<RoLoadKey> = Vec::new();
    let mut expr_load_key: Vec<Option<RoLoadKey>> = vec![None; n];

    let mut lane_counts: HashMap<LaneKey, usize> = HashMap::new();
    let mut lane_order: Vec<LaneKey> = Vec::new();
    let mut expr_lane_key: Vec<Option<LaneKey>> = vec![None; n];

    let mut guarded_counts: HashMap<GuardedKey, usize> = HashMap::new();
    let mut guarded_order: Vec<GuardedKey> = Vec::new();
    let mut expr_guarded_key: Vec<Option<GuardedKey>> = vec![None; n];

    for &h in &emitted_order {
        let idx = h.index();
        match func.expressions[h] {
            Expression::Load { pointer } => {
                if let Some(key) =
                    canonicalize_ro_load(ctx, func, pointer, &in_prefix, &is_al_bound)
                {
                    if in_prefix[idx] {
                        load_in_prefix.insert(key, true);
                        continue;
                    }
                    let cnt = load_counts.entry(key.clone()).or_insert(0);
                    if *cnt == 0 {
                        load_order.push(key.clone());
                    }
                    *cnt += 1;
                    expr_load_key[idx] = Some(key);
                }
            }
            Expression::AccessIndex { base, index } if !in_prefix[idx] => {
                if let Some(lk) = &expr_load_key[base.index()] {
                    let key = LaneKey {
                        load: lk.clone(),
                        lane: index,
                    };
                    let cnt = lane_counts.entry(key.clone()).or_insert(0);
                    if *cnt == 0 {
                        lane_order.push(key.clone());
                    }
                    *cnt += 1;
                    expr_lane_key[idx] = Some(key);
                }
            }
            Expression::Select {
                condition,
                accept,
                reject,
            } if !in_prefix[idx] => {
                if matches!(func.expressions[reject], Expression::Literal(Literal::U32(0)))
                    && let Some(lk) = &expr_load_key[accept.index()]
                    && let RoLoadKey::StorageClamped { index_k, .. } = lk
                    && let Expression::Binary { op, left, right } = func.expressions[condition]
                {
                    let matched_len = match op {
                        BinaryOperator::Less => {
                            if matches!(func.expressions[left], Expression::Literal(Literal::U32(k)) if k == *index_k)
                                && in_prefix[right.index()]
                                && is_al[right.index()]
                            {
                                Some(right)
                            } else {
                                None
                            }
                        }
                        BinaryOperator::Greater => {
                            if matches!(func.expressions[right], Expression::Literal(Literal::U32(k)) if k == *index_k)
                                && in_prefix[left.index()]
                                && is_al[left.index()]
                            {
                                Some(left)
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    if let Some(len_h) = matched_len {
                        let key = GuardedKey {
                            load: lk.clone(),
                            len_h,
                            index_k: *index_k,
                        };
                        let cnt = guarded_counts.entry(key.clone()).or_insert(0);
                        if *cnt == 0 {
                            guarded_order.push(key.clone());
                        }
                        *cnt += 1;
                        expr_guarded_key[idx] = Some(key);
                    }
                }
            }
            _ => {}
        }
    }

    // Select up to `MAX_HOISTED_RO_LOADS` highest-frequency keys with `count >= 2` that are not
    // already in the depth-0 prefix.
    let mut candidates: Vec<(usize, usize, RoLoadKey)> = load_order
        .into_iter()
        .enumerate()
        .filter_map(|(ord, k)| {
            if load_in_prefix.get(&k).copied().unwrap_or(false) {
                return None;
            }
            let cnt = load_counts.get(&k).copied().unwrap_or(0);
            (cnt >= 2).then_some((cnt, ord, k))
        })
        .collect();
    if candidates.is_empty() {
        return;
    }
    if candidates.len() > MAX_HOISTED_RO_LOADS {
        candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        candidates.truncate(MAX_HOISTED_RO_LOADS);
        candidates.sort_by_key(|c| c.1);
    }
    let hoisted_loads: Vec<RoLoadKey> = candidates.into_iter().map(|c| c.2).collect();

    // Rebuild `func.expressions`:
    //   Phase 1: pre-emitted handles + `in_prefix` handles (exact original order, preserving all
    //            leading depth-0 `ArrayLength` / clamp emits).
    //   Phase 2: hoisted read-only loads + repeated lanes + repeated guarded selects.
    //   Phase 3: remaining expressions (redirecting matched handles to Phase 2).
    let mut new_exprs: Arena<Expression> = Arena::new();
    let mut old_to_new: Vec<Option<Handle<Expression>>> = vec![None; n];
    let mut dropped_emits = vec![false; n];

    // Phase 1: pre-emitted and prefix handles.
    for (old_h, expr) in func.expressions.iter() {
        let idx = old_h.index();
        if is_pre_emitted(expr) || in_prefix[idx] {
            let mut cloned = expr.clone();
            remap_expr_children(&mut cloned, |c| old_to_new[c.index()].unwrap());
            let span = func.expressions.get_span(old_h);
            let new_h = new_exprs.append(cloned, span);
            old_to_new[idx] = Some(new_h);
        }
    }

    // Phase 2: materialize hoisted loads, lanes, and guarded selects.
    let mut hoisted_emits: Vec<Handle<Expression>> = Vec::new();
    let mut hoisted_load_map: HashMap<RoLoadKey, Handle<Expression>> =
        HashMap::with_capacity(hoisted_loads.len());
    let mut hoisted_lane_map: HashMap<LaneKey, Handle<Expression>> = HashMap::new();
    let mut hoisted_guarded_map: HashMap<GuardedKey, Handle<Expression>> = HashMap::new();

    for key in &hoisted_loads {
        let ptr_h = match key {
            RoLoadKey::Uniform { global, steps } => {
                let mut cur = new_exprs.append(Expression::GlobalVariable(*global), Span::UNDEFINED);
                for &step in steps {
                    cur = match step {
                        ConstPtrStep::AccessIndex(field_idx) => new_exprs.append(
                            Expression::AccessIndex {
                                base: cur,
                                index: field_idx,
                            },
                            Span::UNDEFINED,
                        ),
                        ConstPtrStep::AccessU32(k) => {
                            let lit_h = new_exprs
                                .append(Expression::Literal(Literal::U32(k)), Span::UNDEFINED);
                            new_exprs.append(
                                Expression::Access {
                                    base: cur,
                                    index: lit_h,
                                },
                                Span::UNDEFINED,
                            )
                        }
                    };
                    hoisted_emits.push(cur);
                }
                cur
            }
            RoLoadKey::StorageClamped {
                global,
                pre_fields,
                index_k,
                bound_h,
                post_fields,
            } => {
                let mut cur = new_exprs.append(Expression::GlobalVariable(*global), Span::UNDEFINED);
                for &f in pre_fields {
                    cur = new_exprs.append(
                        Expression::AccessIndex {
                            base: cur,
                            index: f,
                        },
                        Span::UNDEFINED,
                    );
                    hoisted_emits.push(cur);
                }
                let lit_k =
                    new_exprs.append(Expression::Literal(Literal::U32(*index_k)), Span::UNDEFINED);
                let new_bound = old_to_new[bound_h.index()].unwrap();
                let min_h = new_exprs.append(
                    Expression::Math {
                        fun: MathFunction::Min,
                        arg: lit_k,
                        arg1: Some(new_bound),
                        arg2: None,
                        arg3: None,
                    },
                    Span::UNDEFINED,
                );
                hoisted_emits.push(min_h);
                cur = new_exprs.append(
                    Expression::Access {
                        base: cur,
                        index: min_h,
                    },
                    Span::UNDEFINED,
                );
                hoisted_emits.push(cur);
                for &f in post_fields {
                    cur = new_exprs.append(
                        Expression::AccessIndex {
                            base: cur,
                            index: f,
                        },
                        Span::UNDEFINED,
                    );
                    hoisted_emits.push(cur);
                }
                cur
            }
        };
        let load_h = new_exprs.append(Expression::Load { pointer: ptr_h }, Span::UNDEFINED);
        hoisted_emits.push(load_h);
        hoisted_load_map.insert(key.clone(), load_h);
    }

    for lk in &lane_order {
        if lane_counts.get(lk).copied().unwrap_or(0) >= 2
            && let Some(&load_h) = hoisted_load_map.get(&lk.load)
            && !hoisted_lane_map.contains_key(lk)
        {
            let lane_h = new_exprs.append(
                Expression::AccessIndex {
                    base: load_h,
                    index: lk.lane,
                },
                Span::UNDEFINED,
            );
            hoisted_emits.push(lane_h);
            hoisted_lane_map.insert(lk.clone(), lane_h);
        }
    }

    for gk in &guarded_order {
        if guarded_counts.get(gk).copied().unwrap_or(0) >= 2
            && let Some(&load_h) = hoisted_load_map.get(&gk.load)
            && !hoisted_guarded_map.contains_key(gk)
        {
            let lit_k =
                new_exprs.append(Expression::Literal(Literal::U32(gk.index_k)), Span::UNDEFINED);
            let new_len = old_to_new[gk.len_h.index()].unwrap();
            let cmp_h = new_exprs.append(
                Expression::Binary {
                    op: BinaryOperator::Less,
                    left: lit_k,
                    right: new_len,
                },
                Span::UNDEFINED,
            );
            hoisted_emits.push(cmp_h);
            let zero_h = new_exprs.append(Expression::Literal(Literal::U32(0)), Span::UNDEFINED);
            let sel_h = new_exprs.append(
                Expression::Select {
                    condition: cmp_h,
                    accept: load_h,
                    reject: zero_h,
                },
                Span::UNDEFINED,
            );
            hoisted_emits.push(sel_h);
            hoisted_guarded_map.insert(gk.clone(), sel_h);
        }
    }

    // Phase 3: remaining expressions.
    let mut replaced_count = 0usize;
    for (old_h, expr) in func.expressions.iter() {
        let idx = old_h.index();
        if old_to_new[idx].is_some() {
            continue;
        }
        if let Some(gk) = &expr_guarded_key[idx]
            && let Some(&hoisted_h) = hoisted_guarded_map.get(gk)
        {
            old_to_new[idx] = Some(hoisted_h);
            dropped_emits[idx] = true;
            replaced_count += 1;
            continue;
        }
        if let Some(lk) = &expr_lane_key[idx]
            && let Some(&hoisted_h) = hoisted_lane_map.get(lk)
        {
            old_to_new[idx] = Some(hoisted_h);
            dropped_emits[idx] = true;
            replaced_count += 1;
            continue;
        }
        if let Some(rk) = &expr_load_key[idx]
            && let Some(&hoisted_h) = hoisted_load_map.get(rk)
        {
            old_to_new[idx] = Some(hoisted_h);
            dropped_emits[idx] = true;
            replaced_count += 1;
            continue;
        }
        let mut cloned = expr.clone();
        remap_expr_children(&mut cloned, |c| old_to_new[c.index()].unwrap());
        let span = func.expressions.get_span(old_h);
        let new_h = new_exprs.append(cloned, span);
        old_to_new[idx] = Some(new_h);
    }

    if replaced_count == 0 {
        return;
    }

    let flat_map: Vec<Handle<Expression>> = old_to_new.into_iter().map(Option::unwrap).collect();
    rewrite_block_after_hoist(&mut func.body, &flat_map, &dropped_emits, None, &new_exprs);

    // Splice `hoisted_emits` immediately after the leading depth-0 `Statement::Emit` prefix.
    let old_body = std::mem::take(&mut func.body);
    let mut combined = Block::with_capacity(old_body.len() + hoisted_emits.len());
    let mut iter = old_body.span_into_iter();
    for _ in 0..prefix_stmt_count {
        if let Some((stmt, span)) = iter.next() {
            combined.push(stmt, span);
        }
    }
    push_contiguous_emits(&mut combined, &hoisted_emits);
    for (stmt, span) in iter {
        combined.push(stmt, span);
    }
    func.body = combined;

    for (_, local) in func.local_variables.iter_mut() {
        if let Some(ref mut init_h) = local.init {
            *init_h = flat_map[init_h.index()];
        }
    }

    let old_named = std::mem::take(&mut func.named_expressions);
    for (old_h, name) in old_named {
        if !dropped_emits[old_h.index()] {
            let new_h = flat_map[old_h.index()];
            if is_emittable_expr(&new_exprs[new_h]) {
                func.named_expressions.insert(new_h, name);
            }
        }
    }

    func.expressions = new_exprs;
    stats.readonly_loads_cse += replaced_count.saturating_sub(hoisted_loads.len());
}
