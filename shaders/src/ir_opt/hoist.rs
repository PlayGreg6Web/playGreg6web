//! Dispatch-invariant hoisting, pure constant-arg helper call deduplication, and diamond
//! `If/Else -> Select` if-conversion (`#663`, `#2419`).
//!
//! Targets the highest-impact structural redundancies observed on large 3D compute shaders:
//! 1. **Dispatch-invariant `ArrayLength` & total buffer-clamp hoisting:**
//!    `arrayLength(&storage_buf)` and its pure total clamping trees (`max(len, 1u)`,
//!    `max(len, 1u) - 1u`, `len - k`) are constant for the entire dispatch. Hoisting duplicates
//!    (`count >= 2`) to function entry (depth 0) eliminates tens of thousands of repeated
//!    `arrayLength` + clamp subtrees across `switch` / `if` / `loop` arms.
//! 2. **Pure constant-arg `pg6_*` helper call deduplication:**
//!    Deduplicates repeated calls to bit-exact constant wrappers (e.g. `pg6_u32_bits_to_float(bits)`
//!    for `-0.0`, `NaN`, `±Inf`, subnormals) with identical scalar integer literals into a single
//!    depth-0 call at function entry.
//! 3. **Diamond `If/Else -> Select` if-conversion:**
//!    Converts single-store diamonds `if (cond) { lv = a; } else { lv = b; }` (with zero emits
//!    inside either arm, same non-escaped scalar/vector local `lv`, and already-in-scope `a`/`b`,
//!    such as dispatcher `_pg6_pc` branch transfers) into `lv = select(b, a, cond);`.

use std::collections::HashMap;

use naga::{
    AddressSpace, Arena, BinaryOperator, Block, Expression, Function, GlobalVariable, Handle,
    Literal, MathFunction, Range, Scalar, Span, Statement, SwitchCase, TypeInner,
};

use super::ir_helpers::{
    compute_escaped_locals, compute_local_ptr_origins, exprs_same_or_bit_equal_literal,
    is_emittable_expr, is_safe_wgsl_f32_literal, remap_block_exprs, remap_expr_children,
    visit_expr_children,
};
use super::type_infer::infer_all_expr_types;
use super::{IrOptStats, ModuleContext};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct AlKey {
    global: Handle<GlobalVariable>,
    fields: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum BoundKey {
    MaxLen(AlKey, u32),
    SubMaxLen(AlKey, u32, u32),
    SubLen(AlKey, u32),
}

fn canonicalize_storage_array_length_chain(
    ctx: &ModuleContext<'_>,
    func: &Function,
    mut cur: Handle<Expression>,
) -> Option<AlKey> {
    const MAX_CHAIN_DEPTH: usize = 32;
    let mut fields: Vec<u32> = Vec::new();
    for _ in 0..MAX_CHAIN_DEPTH {
        match func.expressions[cur] {
            Expression::GlobalVariable(global) => {
                if matches!(ctx.global_variables[global].space, AddressSpace::Storage { .. }) {
                    fields.reverse();
                    return Some(AlKey { global, fields });
                }
                return None;
            }
            Expression::AccessIndex { base, index } => {
                fields.push(index);
                cur = base;
            }
            _ => return None,
        }
    }
    None
}

pub(super) fn collect_emitted_handles_in_order(block: &Block, out: &mut Vec<Handle<Expression>>) {
    for stmt in block.iter() {
        match stmt {
            Statement::Emit(range) => {
                for h in range.clone() {
                    out.push(h);
                }
            }
            Statement::Block(inner) => collect_emitted_handles_in_order(inner, out),
            Statement::If { accept, reject, .. } => {
                collect_emitted_handles_in_order(accept, out);
                collect_emitted_handles_in_order(reject, out);
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    collect_emitted_handles_in_order(&c.body, out);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                collect_emitted_handles_in_order(body, out);
                collect_emitted_handles_in_order(continuing, out);
            }
            _ => {}
        }
    }
}

/// Shared block rewriter for arena-rebuilding hoisting passes:
/// filters out `dropped_emits` from `Statement::Emit`, optionally drops matched `Statement::Call`s,
/// groups surviving handles into maximal contiguous `Range`s, and remaps all statement handles.
pub(super) fn rewrite_block_after_hoist(
    block: &mut Block,
    old_to_new: &[Handle<Expression>],
    dropped_emits: &[bool],
    dropped_call_results: Option<&[bool]>,
    new_exprs: &Arena<Expression>,
) {
    let old_block = std::mem::replace(block, Block::new());
    let mut new_block = Block::with_capacity(old_block.len());
    let map = |h: Handle<Expression>| old_to_new[h.index()];

    for (stmt, span) in old_block.span_into_iter() {
        match stmt {
            Statement::Emit(range) => {
                let mut surviving: Vec<Handle<Expression>> = Vec::new();
                for old_h in range {
                    if dropped_emits[old_h.index()] {
                        continue;
                    }
                    let new_h = old_to_new[old_h.index()];
                    if is_emittable_expr(&new_exprs[new_h]) {
                        surviving.push(new_h);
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
            Statement::Call {
                result: Some(res), ..
            } if dropped_call_results.is_some_and(|d| d[res.index()]) => {
                // Redundant pure helper call replaced by depth-0 canonical entry call.
            }
            Statement::Block(mut inner) => {
                rewrite_block_after_hoist(
                    &mut inner,
                    old_to_new,
                    dropped_emits,
                    dropped_call_results,
                    new_exprs,
                );
                new_block.push(Statement::Block(inner), span);
            }
            Statement::If {
                condition,
                mut accept,
                mut reject,
            } => {
                rewrite_block_after_hoist(
                    &mut accept,
                    old_to_new,
                    dropped_emits,
                    dropped_call_results,
                    new_exprs,
                );
                rewrite_block_after_hoist(
                    &mut reject,
                    old_to_new,
                    dropped_emits,
                    dropped_call_results,
                    new_exprs,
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
                        rewrite_block_after_hoist(
                            &mut c.body,
                            old_to_new,
                            dropped_emits,
                            dropped_call_results,
                            new_exprs,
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
                rewrite_block_after_hoist(
                    &mut body,
                    old_to_new,
                    dropped_emits,
                    dropped_call_results,
                    new_exprs,
                );
                rewrite_block_after_hoist(
                    &mut continuing,
                    old_to_new,
                    dropped_emits,
                    dropped_call_results,
                    new_exprs,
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
            other => {
                let mut tmp = Block::with_capacity(1);
                tmp.push(other, span);
                remap_block_exprs(&mut tmp, true, &map);
                if let Some((remapped, remapped_span)) = tmp.span_into_iter().next() {
                    new_block.push(remapped, remapped_span);
                }
            }
        }
    }

    *block = new_block;
}

/// Push maximal contiguous `Statement::Emit` ranges for `handles` into `out`.
pub(super) fn push_contiguous_emits(out: &mut Block, handles: &[Handle<Expression>]) {
    let mut i = 0;
    while i < handles.len() {
        let first = handles[i];
        let mut last = first;
        i += 1;
        while i < handles.len() && handles[i].index() == last.index() + 1 {
            last = handles[i];
            i += 1;
        }
        out.push(
            Statement::Emit(Range::new_from_bounds(first, last)),
            Span::UNDEFINED,
        );
    }
}

/// Hoist duplicate (`count >= 2`) dispatch-invariant `Expression::ArrayLength` expressions and
/// their repeated total clamping expressions (`max(len, k)`, `max(len, k1) - k2`, `len - k`)
/// to function entry (depth 0).
pub(super) fn hoist_dispatch_invariant_array_lengths(
    ctx: &ModuleContext<'_>,
    func: &mut Function,
    stats: &mut IrOptStats,
) {
    let n = func.expressions.len();
    if n == 0 || func.body.is_empty() {
        return;
    }

    let mut emitted_order: Vec<Handle<Expression>> = Vec::new();
    collect_emitted_handles_in_order(&func.body, &mut emitted_order);
    if emitted_order.is_empty() {
        return;
    }

    let mut al_counts: HashMap<AlKey, usize> = HashMap::new();
    let mut al_order: Vec<AlKey> = Vec::new();
    let mut expr_al_key: Vec<Option<AlKey>> = vec![None; n];

    let mut bound_counts: HashMap<BoundKey, usize> = HashMap::new();
    let mut bound_order: Vec<BoundKey> = Vec::new();
    let mut expr_bound_key: Vec<Option<BoundKey>> = vec![None; n];

    for &h in &emitted_order {
        let idx = h.index();
        match func.expressions[h] {
            Expression::ArrayLength(ptr) => {
                if let Some(key) = canonicalize_storage_array_length_chain(ctx, func, ptr) {
                    let cnt = al_counts.entry(key.clone()).or_insert(0);
                    if *cnt == 0 {
                        al_order.push(key.clone());
                    }
                    *cnt += 1;
                    expr_al_key[idx] = Some(key);
                }
            }
            Expression::Math {
                fun: MathFunction::Max,
                arg,
                arg1: Some(arg1),
                arg2: None,
                arg3: None,
            } => {
                let matched = match (
                    &expr_al_key[arg.index()],
                    &func.expressions[arg1],
                    &expr_al_key[arg1.index()],
                    &func.expressions[arg],
                ) {
                    (Some(al_k), Expression::Literal(Literal::U32(c)), _, _) => {
                        Some(BoundKey::MaxLen(al_k.clone(), *c))
                    }
                    (_, _, Some(al_k), Expression::Literal(Literal::U32(c))) => {
                        Some(BoundKey::MaxLen(al_k.clone(), *c))
                    }
                    _ => None,
                };
                if let Some(bk) = matched {
                    let cnt = bound_counts.entry(bk.clone()).or_insert(0);
                    if *cnt == 0 {
                        bound_order.push(bk.clone());
                    }
                    *cnt += 1;
                    expr_bound_key[idx] = Some(bk);
                }
            }
            Expression::Binary {
                op: BinaryOperator::Subtract,
                left,
                right,
            } => {
                if let Expression::Literal(Literal::U32(c2)) = func.expressions[right] {
                    let matched = if let Some(BoundKey::MaxLen(al_k, c1)) =
                        &expr_bound_key[left.index()]
                    {
                        Some(BoundKey::SubMaxLen(al_k.clone(), *c1, c2))
                    } else if let Some(al_k) = &expr_al_key[left.index()] {
                        Some(BoundKey::SubLen(al_k.clone(), c2))
                    } else {
                        None
                    };
                    if let Some(bk) = matched {
                        let cnt = bound_counts.entry(bk.clone()).or_insert(0);
                        if *cnt == 0 {
                            bound_order.push(bk.clone());
                        }
                        *cnt += 1;
                        expr_bound_key[idx] = Some(bk);
                    }
                }
            }
            _ => {}
        }
    }

    let hoisted_als: Vec<AlKey> = al_order
        .into_iter()
        .filter(|k| al_counts.get(k).copied().unwrap_or(0) >= 2)
        .collect();
    if hoisted_als.is_empty() {
        return;
    }

    let mut new_exprs: Arena<Expression> = Arena::new();
    let mut hoisted_emits: Vec<Handle<Expression>> = Vec::new();
    let mut hoisted_al_map: HashMap<AlKey, Handle<Expression>> =
        HashMap::with_capacity(hoisted_als.len());
    let mut hoisted_bound_map: HashMap<BoundKey, Handle<Expression>> = HashMap::new();

    for key in &hoisted_als {
        let mut cur = new_exprs.append(Expression::GlobalVariable(key.global), Span::UNDEFINED);
        for &field_idx in &key.fields {
            cur = new_exprs.append(
                Expression::AccessIndex {
                    base: cur,
                    index: field_idx,
                },
                Span::UNDEFINED,
            );
            hoisted_emits.push(cur);
        }
        let al_h = new_exprs.append(Expression::ArrayLength(cur), Span::UNDEFINED);
        hoisted_emits.push(al_h);
        hoisted_al_map.insert(key.clone(), al_h);
    }

    // Hoist repeated `MaxLen` first, then `SubMaxLen` / `SubLen` (materializing any needed `MaxLen`
    // parent if `SubMaxLen` occurs >= 2 times).
    for bk in &bound_order {
        if bound_counts.get(bk).copied().unwrap_or(0) < 2 {
            continue;
        }
        if let BoundKey::MaxLen(al_k, c1) = bk
            && let Some(&al_h) = hoisted_al_map.get(al_k)
            && !hoisted_bound_map.contains_key(bk)
        {
            let lit1 = new_exprs.append(Expression::Literal(Literal::U32(*c1)), Span::UNDEFINED);
            let max_h = new_exprs.append(
                Expression::Math {
                    fun: MathFunction::Max,
                    arg: al_h,
                    arg1: Some(lit1),
                    arg2: None,
                    arg3: None,
                },
                Span::UNDEFINED,
            );
            hoisted_emits.push(max_h);
            hoisted_bound_map.insert(bk.clone(), max_h);
        }
    }
    for bk in &bound_order {
        if bound_counts.get(bk).copied().unwrap_or(0) < 2 {
            continue;
        }
        match bk {
            BoundKey::SubMaxLen(al_k, c1, c2) => {
                if let Some(&al_h) = hoisted_al_map.get(al_k)
                    && !hoisted_bound_map.contains_key(bk)
                {
                    let max_key = BoundKey::MaxLen(al_k.clone(), *c1);
                    let max_h = if let Some(&existing) = hoisted_bound_map.get(&max_key) {
                        existing
                    } else {
                        let lit1 = new_exprs
                            .append(Expression::Literal(Literal::U32(*c1)), Span::UNDEFINED);
                        let mh = new_exprs.append(
                            Expression::Math {
                                fun: MathFunction::Max,
                                arg: al_h,
                                arg1: Some(lit1),
                                arg2: None,
                                arg3: None,
                            },
                            Span::UNDEFINED,
                        );
                        hoisted_emits.push(mh);
                        hoisted_bound_map.insert(max_key, mh);
                        mh
                    };
                    let lit2 =
                        new_exprs.append(Expression::Literal(Literal::U32(*c2)), Span::UNDEFINED);
                    let sub_h = new_exprs.append(
                        Expression::Binary {
                            op: BinaryOperator::Subtract,
                            left: max_h,
                            right: lit2,
                        },
                        Span::UNDEFINED,
                    );
                    hoisted_emits.push(sub_h);
                    hoisted_bound_map.insert(bk.clone(), sub_h);
                }
            }
            BoundKey::SubLen(al_k, c2) => {
                if let Some(&al_h) = hoisted_al_map.get(al_k)
                    && !hoisted_bound_map.contains_key(bk)
                {
                    let lit2 =
                        new_exprs.append(Expression::Literal(Literal::U32(*c2)), Span::UNDEFINED);
                    let sub_h = new_exprs.append(
                        Expression::Binary {
                            op: BinaryOperator::Subtract,
                            left: al_h,
                            right: lit2,
                        },
                        Span::UNDEFINED,
                    );
                    hoisted_emits.push(sub_h);
                    hoisted_bound_map.insert(bk.clone(), sub_h);
                }
            }
            BoundKey::MaxLen(_, _) => {}
        }
    }

    let mut old_to_new: Vec<Handle<Expression>> = Vec::with_capacity(n);
    let mut dropped_emits = vec![false; n];
    let mut replaced_count = 0usize;

    for (old_h, expr) in func.expressions.iter() {
        let idx = old_h.index();
        if let Some(bk) = &expr_bound_key[idx]
            && let Some(&hoisted_h) = hoisted_bound_map.get(bk)
        {
            old_to_new.push(hoisted_h);
            dropped_emits[idx] = true;
            replaced_count += 1;
            continue;
        }
        if let Some(al_k) = &expr_al_key[idx]
            && let Some(&hoisted_h) = hoisted_al_map.get(al_k)
        {
            old_to_new.push(hoisted_h);
            dropped_emits[idx] = true;
            replaced_count += 1;
            continue;
        }

        let mut cloned = expr.clone();
        remap_expr_children(&mut cloned, |c| old_to_new[c.index()]);
        let span = func.expressions.get_span(old_h);
        let new_h = new_exprs.append(cloned, span);
        old_to_new.push(new_h);
    }

    if replaced_count == 0 {
        return;
    }

    rewrite_block_after_hoist(&mut func.body, &old_to_new, &dropped_emits, None, &new_exprs);

    // Prepend depth-0 hoisted emits at function entry.
    let old_body = std::mem::take(&mut func.body);
    let mut combined = Block::with_capacity(old_body.len() + hoisted_emits.len());
    push_contiguous_emits(&mut combined, &hoisted_emits);
    for (stmt, span) in old_body.span_into_iter() {
        combined.push(stmt, span);
    }
    func.body = combined;

    for (_, local) in func.local_variables.iter_mut() {
        if let Some(ref mut init_h) = local.init {
            *init_h = old_to_new[init_h.index()];
        }
    }

    let old_named = std::mem::take(&mut func.named_expressions);
    for (old_h, name) in old_named {
        if !dropped_emits[old_h.index()] {
            let new_h = old_to_new[old_h.index()];
            if is_emittable_expr(&new_exprs[new_h]) {
                func.named_expressions.insert(new_h, name);
            }
        }
    }

    func.expressions = new_exprs;
    stats.cse_eliminated += replaced_count.saturating_sub(hoisted_als.len());
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ConstCallArg {
    U32(u32),
    I32(i32),
    /// Bit-exact IEEE-754 `f32` bits (`f.to_bits()`) so `-0.0` vs `+0.0` never collide.
    F32(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ConstCallKey {
    callee: Handle<Function>,
    arg: ConstCallArg,
}

fn collect_pure_const_calls(
    block: &Block,
    ctx: &ModuleContext<'_>,
    func: &Function,
    counts: &mut HashMap<ConstCallKey, usize>,
    order: &mut Vec<ConstCallKey>,
    call_key_of_res: &mut [Option<ConstCallKey>],
) {
    for stmt in block.iter() {
        match stmt {
            Statement::Call {
                function,
                arguments,
                result: Some(res),
            } if ctx.pure_const_helpers.get(function.index()).copied().unwrap_or(false)
                && arguments.len() == 1 =>
            {
                let key = match func.expressions[arguments[0]] {
                    Expression::Literal(Literal::U32(u)) => Some(ConstCallKey {
                        callee: *function,
                        arg: ConstCallArg::U32(u),
                    }),
                    Expression::Literal(Literal::I32(i)) => Some(ConstCallKey {
                        callee: *function,
                        arg: ConstCallArg::I32(i),
                    }),
                    Expression::Literal(Literal::F32(f)) if is_safe_wgsl_f32_literal(f) => {
                        Some(ConstCallKey {
                            callee: *function,
                            arg: ConstCallArg::F32(f.to_bits()),
                        })
                    }
                    _ => None,
                };
                if let Some(k) = key {
                    let cnt = counts.entry(k).or_insert(0);
                    if *cnt == 0 {
                        order.push(k);
                    }
                    *cnt += 1;
                    call_key_of_res[res.index()] = Some(k);
                }
            }
            Statement::Block(inner) => {
                collect_pure_const_calls(inner, ctx, func, counts, order, call_key_of_res);
            }
            Statement::If { accept, reject, .. } => {
                collect_pure_const_calls(accept, ctx, func, counts, order, call_key_of_res);
                collect_pure_const_calls(reject, ctx, func, counts, order, call_key_of_res);
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    collect_pure_const_calls(&c.body, ctx, func, counts, order, call_key_of_res);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                collect_pure_const_calls(body, ctx, func, counts, order, call_key_of_res);
                collect_pure_const_calls(continuing, ctx, func, counts, order, call_key_of_res);
            }
            _ => {}
        }
    }
}

/// Deduplicate repeated (`count >= 2`) calls to pure single-constant-argument runtime helper
/// functions (`pg6_u32_bits_to_float`, `pg6_unpack_half_pair`, `pg6_runtime_*`) into a single
/// depth-0 call per `(callee, bits)` at function entry.
pub(super) fn deduplicate_pure_const_helper_calls(
    ctx: &ModuleContext<'_>,
    func: &mut Function,
    stats: &mut IrOptStats,
) {
    let n = func.expressions.len();
    if n == 0 || func.body.is_empty() || !ctx.pure_const_helpers.iter().any(|&p| p) {
        return;
    }

    let mut counts: HashMap<ConstCallKey, usize> = HashMap::new();
    let mut order: Vec<ConstCallKey> = Vec::new();
    let mut call_key_of_res: Vec<Option<ConstCallKey>> = vec![None; n];
    collect_pure_const_calls(
        &func.body,
        ctx,
        func,
        &mut counts,
        &mut order,
        &mut call_key_of_res,
    );

    let dedup_keys: Vec<ConstCallKey> = order
        .into_iter()
        .filter(|k| counts.get(k).copied().unwrap_or(0) >= 2)
        .collect();
    if dedup_keys.is_empty() {
        return;
    }

    let mut new_exprs: Arena<Expression> = Arena::new();
    let mut entry_calls: Vec<Statement> = Vec::with_capacity(dedup_keys.len());
    let mut canon_res: HashMap<ConstCallKey, Handle<Expression>> =
        HashMap::with_capacity(dedup_keys.len());

    for &key in &dedup_keys {
        let lit = match key.arg {
            ConstCallArg::U32(u) => Literal::U32(u),
            ConstCallArg::I32(i) => Literal::I32(i),
            ConstCallArg::F32(bits) => Literal::F32(f32::from_bits(bits)),
        };
        let lit_h = new_exprs.append(Expression::Literal(lit), Span::UNDEFINED);
        let res_h = new_exprs.append(Expression::CallResult(key.callee), Span::UNDEFINED);
        entry_calls.push(Statement::Call {
            function: key.callee,
            arguments: vec![lit_h],
            result: Some(res_h),
        });
        canon_res.insert(key, res_h);
    }

    let mut old_to_new: Vec<Handle<Expression>> = Vec::with_capacity(n);
    let mut dropped_emits = vec![false; n];
    let mut dropped_call_results = vec![false; n];
    let mut eliminated = 0usize;

    for (old_h, expr) in func.expressions.iter() {
        let idx = old_h.index();
        if let Some(key) = call_key_of_res[idx]
            && let Some(&hoisted_res) = canon_res.get(&key)
        {
            old_to_new.push(hoisted_res);
            dropped_emits[idx] = true;
            dropped_call_results[idx] = true;
            eliminated += 1;
            continue;
        }
        let mut cloned = expr.clone();
        remap_expr_children(&mut cloned, |c| old_to_new[c.index()]);
        let span = func.expressions.get_span(old_h);
        let new_h = new_exprs.append(cloned, span);
        old_to_new.push(new_h);
    }

    if eliminated <= dedup_keys.len() {
        return;
    }

    rewrite_block_after_hoist(
        &mut func.body,
        &old_to_new,
        &dropped_emits,
        Some(&dropped_call_results),
        &new_exprs,
    );

    let old_body = std::mem::take(&mut func.body);
    let mut combined = Block::with_capacity(old_body.len() + entry_calls.len());
    for call_stmt in entry_calls {
        combined.push(call_stmt, Span::UNDEFINED);
    }
    for (stmt, span) in old_body.span_into_iter() {
        combined.push(stmt, span);
    }
    func.body = combined;

    for (_, local) in func.local_variables.iter_mut() {
        if let Some(ref mut init_h) = local.init {
            *init_h = old_to_new[init_h.index()];
        }
    }

    let old_named = std::mem::take(&mut func.named_expressions);
    for (old_h, name) in old_named {
        if !dropped_call_results[old_h.index()] {
            let new_h = old_to_new[old_h.index()];
            if is_emittable_expr(&new_exprs[new_h]) {
                func.named_expressions.insert(new_h, name);
            }
        }
    }

    func.expressions = new_exprs;
    stats.cse_eliminated += eliminated - dedup_keys.len();
}

/// Convert branch-free diamond `If/Else` statements that assign already-in-scope values to the
/// exact same non-escaped scalar/vector `LocalVariable` into a single `Select` + `Store`:
///
/// `if (cond) { lv = a; } else { lv = b; }` -> `lv = select(b, a, cond);`
///
/// Strictly requires ZERO `Statement::Emit`s or side-effecting statements inside either arm,
/// guaranteeing zero speculative evaluation and 100% bit-exact preservation of `NaN`, `-0.0`,
/// `INT_MIN`, and control-flow uniformity.
pub(super) fn convert_diamond_ifs_to_select(
    ctx: &ModuleContext<'_>,
    func: &mut Function,
    stats: &mut IrOptStats,
) {
    let n = func.expressions.len();
    if n == 0 || func.body.is_empty() || func.local_variables.is_empty() {
        return;
    }

    let resolved = infer_all_expr_types(ctx, func);
    let local_origins = compute_local_ptr_origins(func);
    let escaped_locals = compute_escaped_locals(func, &local_origins);

    // Track WGSL const-expressions so we never synthesize a const-eval `select` if `cond` is const.
    let mut is_const = vec![false; n];
    for (h, expr) in func.expressions.iter() {
        is_const[h.index()] = match expr {
            Expression::Literal(_) | Expression::Constant(_) | Expression::ZeroValue(_) => true,
            Expression::Compose { .. }
            | Expression::Splat { .. }
            | Expression::Swizzle { .. }
            | Expression::AccessIndex { .. }
            | Expression::Select { .. }
            | Expression::As { .. }
            | Expression::Binary { .. }
            | Expression::Unary { .. }
            | Expression::Math { .. }
            | Expression::Relational { .. } => {
                let mut all_const = true;
                visit_expr_children(expr, |c| {
                    if !is_const[c.index()] {
                        all_const = false;
                    }
                });
                all_const
            }
            _ => false,
        };
    }

    struct DiamondCtx<'a> {
        ctx: &'a ModuleContext<'a>,
        resolved: &'a [Option<TypeInner>],
        is_const: &'a [bool],
        escaped_locals: &'a std::collections::HashSet<Handle<naga::LocalVariable>>,
    }

    fn walk_block(
        block: &mut Block,
        func: &mut Function,
        dctx: &DiamondCtx<'_>,
        stats: &mut IrOptStats,
    ) {
        let old_block = std::mem::replace(block, Block::new());
        let mut new_block = Block::with_capacity(old_block.len());

        for (stmt, span) in old_block.span_into_iter() {
            match stmt {
                Statement::If {
                    condition,
                    mut accept,
                    mut reject,
                } => {
                    walk_block(&mut accept, func, dctx, stats);
                    walk_block(&mut reject, func, dctx, stats);

                    let converted = if accept.len() == 1
                        && reject.len() == 1
                        && !dctx.is_const[condition.index()]
                        && dctx.resolved[condition.index()].as_ref()
                            == Some(&TypeInner::Scalar(Scalar::BOOL))
                        && let (
                            Statement::Store {
                                pointer: ptr_a,
                                value: val_a,
                            },
                            Statement::Store {
                                pointer: ptr_b,
                                value: val_b,
                            },
                        ) = (&accept[0], &reject[0])
                        && let (
                            Expression::LocalVariable(lv_a),
                            Expression::LocalVariable(lv_b),
                        ) = (&func.expressions[*ptr_a], &func.expressions[*ptr_b])
                        && lv_a == lv_b
                        && !dctx.escaped_locals.contains(lv_a)
                    {
                        let lv_ty = &dctx.ctx.types[func.local_variables[*lv_a].ty].inner;
                        let is_select_ty = matches!(
                            lv_ty,
                            TypeInner::Scalar(Scalar::U32 | Scalar::I32 | Scalar::BOOL)
                        );
                        if is_select_ty
                            && dctx.resolved[val_a.index()].as_ref() == Some(lv_ty)
                            && dctx.resolved[val_b.index()].as_ref() == Some(lv_ty)
                        {
                            Some((*ptr_a, *val_a, *val_b))
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    if let Some((ptr, val_a, val_b)) = converted {
                        if exprs_same_or_bit_equal_literal(&func.expressions, val_a, val_b) {
                            new_block.push(
                                Statement::Store {
                                    pointer: ptr,
                                    value: val_a,
                                },
                                span,
                            );
                        } else {
                            let sel_h = func.expressions.append(
                                Expression::Select {
                                    condition,
                                    accept: val_a,
                                    reject: val_b,
                                },
                                span,
                            );
                            new_block.push(
                                Statement::Emit(Range::new_from_bounds(sel_h, sel_h)),
                                span,
                            );
                            new_block.push(
                                Statement::Store {
                                    pointer: ptr,
                                    value: sel_h,
                                },
                                span,
                            );
                        }
                        stats.dead_branches_folded += 1;
                    } else {
                        new_block.push(
                            Statement::If {
                                condition,
                                accept,
                                reject,
                            },
                            span,
                        );
                    }
                }
                Statement::Block(mut inner) => {
                    walk_block(&mut inner, func, dctx, stats);
                    new_block.push(Statement::Block(inner), span);
                }
                Statement::Switch {
                    selector,
                    mut cases,
                } => {
                    for case in &mut cases {
                        walk_block(&mut case.body, func, dctx, stats);
                    }
                    new_block.push(Statement::Switch { selector, cases }, span);
                }
                Statement::Loop {
                    mut body,
                    mut continuing,
                    break_if,
                } => {
                    walk_block(&mut body, func, dctx, stats);
                    walk_block(&mut continuing, func, dctx, stats);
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

    let dctx = DiamondCtx {
        ctx,
        resolved: &resolved,
        is_const: &is_const,
        escaped_locals: &escaped_locals,
    };
    let mut body = std::mem::take(&mut func.body);
    walk_block(&mut body, func, &dctx, stats);
    func.body = body;
}
