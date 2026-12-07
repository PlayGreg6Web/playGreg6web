//! Single-def local SSA promotion & non-interfering same-type local coalescing (`#2419`).
//!
//! * **Part A ([`promote_single_def_locals`]):** Replaces `Load(LocalVariable(lv))` with a
//!   dominating SSA value (single top-level `Store` before all loads, or zero stores with `init`)
//!   while preserving Naga arena order, lexical scope, barriers, and WGSL/Tint const-eval safety.
//! * **Part B ([`coalesce_non_interfering_locals`]):** Computes conservative top-level live ranges
//!   (locals inside `Loop`/`If`/`Switch` span the whole statement; ranges extend to last consumer),
//!   coalesces trivial copy pairs `lv_b = Load(lv_a)` when `lv_a` is dead afterward, and merges
//!   disjoint same-type locals whose later slot is whole-variable overwritten before any read.

use std::collections::{BTreeMap, HashSet};

use naga::{
    Arena, BinaryOperator, Block, Expression, Function, GlobalVariable, Handle, Literal,
    LocalVariable, Module, RayQueryFunction, Span, Statement, UnaryOperator,
};

use super::hoist::rewrite_block_after_hoist;
use super::ir_helpers::{
    StmtRef, compute_escaped_locals, compute_local_ptr_origins, is_immutable_readonly_global,
    is_safe_wgsl_f32_literal, remap_expr_children, resolve_remap, visit_block_stmt_exprs,
    visit_expr_children,
};

/// Sanitized counters for [`coalesce_function_locals`] / [`coalesce_module_locals`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CoalesceLocalsStats {
    pub single_def_promoted: usize,
    pub copy_pairs_coalesced: usize,
    pub non_interfering_coalesced: usize,
}

impl CoalesceLocalsStats {
    pub const fn total_changes(&self) -> usize {
        self.single_def_promoted + self.copy_pairs_coalesced + self.non_interfering_coalesced
    }
    pub const fn is_zero(&self) -> bool {
        self.total_changes() == 0
    }
    pub fn merge_from(&mut self, other: Self) {
        self.single_def_promoted += other.single_def_promoted;
        self.copy_pairs_coalesced += other.copy_pairs_coalesced;
        self.non_interfering_coalesced += other.non_interfering_coalesced;
    }
}

#[derive(Clone, Default)]
struct LocalBits(Vec<u64>);
impl LocalBits {
    fn new(n: usize) -> Self { Self(vec![0u64; n.div_ceil(64)]) }
    #[inline]
    fn insert(&mut self, i: usize) { self.0[i >> 6] |= 1u64 << (i & 63); }
    #[inline]
    fn union_with(&mut self, o: &Self) {
        for (d, &s) in self.0.iter_mut().zip(&o.0) { *d |= s; }
    }
    fn for_each(&self, mut f: impl FnMut(usize)) {
        for (wi, &word) in self.0.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                f((wi << 6) + w.trailing_zeros() as usize);
                w &= w - 1;
            }
        }
    }
}

pub(super) fn for_each_child_block<'a>(stmt: &'a Statement, mut f: impl FnMut(&'a Block)) {
    match stmt {
        Statement::Block(b) => f(b),
        Statement::If { accept, reject, .. } => { f(accept); f(reject); }
        Statement::Switch { cases, .. } => cases.iter().for_each(|c| f(&c.body)),
        Statement::Loop { body, continuing, .. } => { f(body); f(continuing); }
        _ => {}
    }
}

fn compute_readonly_global_ptrs(globals: &Arena<GlobalVariable>, func: &Function) -> Vec<bool> {
    let mut ro = vec![false; func.expressions.len()];
    if !globals.is_empty() {
        for (h, expr) in func.expressions.iter() {
            ro[h.index()] = match expr {
                Expression::GlobalVariable(g) => is_immutable_readonly_global(&globals[*g]),
                Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => ro[base.index()],
                _ => false,
            };
        }
    }
    ro
}

pub(super) fn compute_is_const_expr(func: &Function) -> Vec<bool> {
    let mut is_const = vec![false; func.expressions.len()];
    for (h, expr) in func.expressions.iter() {
        is_const[h.index()] = match expr {
            Expression::Literal(_) | Expression::Constant(_) | Expression::ZeroValue(_) => true,
            Expression::Access { .. } | Expression::AccessIndex { .. } | Expression::Splat { .. }
            | Expression::Swizzle { .. } | Expression::Compose { .. } | Expression::Unary { .. }
            | Expression::Binary { .. } | Expression::Select { .. } | Expression::Relational { .. }
            | Expression::Math { .. } | Expression::As { .. } => {
                let mut all = true;
                visit_expr_children(expr, |c| all &= is_const[c.index()]);
                all
            }
            _ => false,
        };
    }
    is_const
}

/// Guards WGSL/Tint const-eval traps (`-INT_MIN`, `bitcast<f32>(NaN)`, OOB fixed index,
/// div-by-zero, shift `>= 32`, domain-restricted math, unsafe `f32` literal).
pub(super) fn is_const_promotion_safe(
    func: &Function,
    val: Handle<Expression>,
    loads: &[Handle<Expression>],
    is_const: &[bool],
) -> bool {
    if !is_const[val.index()] {
        return true;
    }
    if matches!(func.expressions[val], Expression::Literal(Literal::F32(f)) if !is_safe_wgsl_f32_literal(f)) {
        return false;
    }
    let load_set: HashSet<Handle<Expression>> = loads.iter().copied().collect();
    for (_, expr) in func.expressions.iter() {
        let (mut uses_load, mut other_all_const) = (false, true);
        visit_expr_children(expr, |c| {
            if load_set.contains(&c) { uses_load = true; } else if !is_const[c.index()] { other_all_const = false; }
        });
        if !uses_load { continue; }
        let unsafe_op = other_all_const || match expr {
            Expression::Access { index, .. } => load_set.contains(index),
            Expression::As { .. } | Expression::Unary { op: UnaryOperator::Negate, .. }
            | Expression::Math { .. } | Expression::Relational { .. } => true,
            Expression::Binary { op, .. } => matches!(
                op,
                BinaryOperator::Divide | BinaryOperator::Modulo | BinaryOperator::ShiftLeft | BinaryOperator::ShiftRight
            ) || (matches!(op, BinaryOperator::Add | BinaryOperator::Subtract | BinaryOperator::Multiply)
                && !matches!(func.expressions[val], Expression::Literal(Literal::U32(_)))),
            _ => false,
        };
        if unsafe_op { return false; }
    }
    true
}

struct PromoScan {
    store_count: Vec<usize>,
    top_store: Vec<Option<(usize, Handle<Expression>)>>,
    last_write_top: Vec<Option<usize>>,
    first_load_top: Vec<Option<usize>>,
    last_load_top: Vec<Option<usize>>,
    loads: Vec<Vec<Handle<Expression>>>,
    emit_top_idx: Vec<Option<usize>>,
}

impl PromoScan {
    fn scan(&mut self, stmt: &Statement, top_i: usize, is_top: bool, func: &Function, origins: &[Option<Handle<LocalVariable>>]) {
        match stmt {
            Statement::Emit(range) => {
                for h in range.clone() {
                    self.emit_top_idx[h.index()] = Some(top_i);
                    if let Expression::Load { pointer } = func.expressions[h]
                        && let Some(lv) = origins[pointer.index()]
                    {
                        let idx = lv.index();
                        self.first_load_top[idx] = Some(self.first_load_top[idx].map_or(top_i, |f| f.min(top_i)));
                        self.last_load_top[idx] = Some(self.last_load_top[idx].map_or(top_i, |l| l.max(top_i)));
                        self.loads[idx].push(h);
                    }
                }
            }
            Statement::Store { pointer, value } => {
                if let Some(lv) = origins[pointer.index()] {
                    let idx = lv.index();
                    self.store_count[idx] += 1;
                    self.last_write_top[idx] = Some(self.last_write_top[idx].map_or(top_i, |l| l.max(top_i)));
                    self.top_store[idx] = (is_top
                        && self.store_count[idx] == 1
                        && matches!(func.expressions[*pointer], Expression::LocalVariable(h) if h == lv))
                    .then_some((top_i, *value));
                }
            }
            Statement::Call { result: Some(r), .. }
            | Statement::Atomic { result: Some(r), .. }
            | Statement::WorkGroupUniformLoad { result: r, .. }
            | Statement::SubgroupBallot { result: r, .. }
            | Statement::SubgroupCollectiveOperation { result: r, .. }
            | Statement::SubgroupGather { result: r, .. }
            | Statement::RayQuery { fun: RayQueryFunction::Proceed { result: r }, .. } => {
                self.emit_top_idx[r.index()] = Some(top_i);
            }
            _ => for_each_child_block(stmt, |b| b.iter().for_each(|s| self.scan(s, top_i, false, func, origins))),
        }
    }
}

fn val_safe_to_promote(
    func: &Function,
    val: Handle<Expression>,
    target_lv: Handle<LocalVariable>,
    last_load_top: usize,
    origins: &[Option<Handle<LocalVariable>>],
    escaped: &HashSet<Handle<LocalVariable>>,
    ro_globals: &[bool],
    scan: &PromoScan,
    top_has_mem_or_cf: &[bool],
) -> bool {
    let (mut visited, mut stack) = (vec![false; func.expressions.len()], vec![val]);
    while let Some(h) = stack.pop() {
        if std::mem::replace(&mut visited[h.index()], true) { continue; }
        match &func.expressions[h] {
            Expression::CallResult(_)
            | Expression::AtomicResult { .. }
            | Expression::WorkGroupUniformLoadResult { .. }
            | Expression::RayQueryProceedResult => {}
            Expression::SubgroupBallotResult
            | Expression::SubgroupOperationResult { .. }
            | Expression::Derivative { .. }
            | Expression::ImageSample { .. }
            | Expression::ImageLoad { .. } | Expression::ImageQuery { .. }
            | Expression::CooperativeLoad { .. } | Expression::CooperativeMultiplyAdd { .. }
            | Expression::RayQueryGetIntersection { .. } | Expression::RayQueryVertexPositions { .. } => return false,
            Expression::Load { pointer } => {
                if !ro_globals[pointer.index()] {
                    let Some(e_top) = scan.emit_top_idx[h.index()] else { return false };
                    if let Some(other_lv) = origins[pointer.index()] && !escaped.contains(&other_lv) {
                        if other_lv == target_lv || scan.last_write_top[other_lv.index()].is_some_and(|w| w >= e_top) {
                            return false;
                        }
                    } else if top_has_mem_or_cf[e_top..=last_load_top].iter().any(|&b| b) {
                        return false;
                    }
                }
                stack.push(*pointer);
            }
            other => visit_expr_children(other, |c| stack.push(c)),
        }
    }
    true
}

pub(super) fn compact_removed_locals(func: &mut Function, removed: &[bool]) {
    if !removed.iter().any(|&r| r) { return; }
    let origins = compute_local_ptr_origins(func);
    let mut new_locals: Arena<LocalVariable> = Arena::new();
    let mut lv_remap: Vec<Option<Handle<LocalVariable>>> = vec![None; func.local_variables.len()];
    for (old_lv, var) in func.local_variables.iter() {
        if !removed[old_lv.index()] {
            lv_remap[old_lv.index()] = Some(new_locals.append(var.clone(), Span::UNDEFINED));
        }
    }
    for (h, expr) in func.expressions.iter_mut() {
        match *expr {
            Expression::LocalVariable(ref mut lv) => {
                if let Some(m) = lv_remap[lv.index()] { *lv = m; } else {
                    *expr = Expression::Literal(Literal::Bool(false));
                    func.named_expressions.shift_remove(&h);
                }
            }
            Expression::Load { pointer } if origins[pointer.index()].is_some_and(|lv| removed[lv.index()]) => {
                *expr = Expression::Literal(Literal::Bool(false));
                func.named_expressions.shift_remove(&h);
            }
            _ => {}
        }
    }
    func.local_variables = new_locals;
}

/// Part A: Promote single-dominating-def (or zero-store `init`) non-escaped locals directly to SSA.
pub(super) fn promote_single_def_locals(globals: &Arena<GlobalVariable>, func: &mut Function) -> usize {
    let (n_exprs, n_locals) = (func.expressions.len(), func.local_variables.len());
    if n_exprs == 0 || n_locals == 0 || func.body.is_empty() { return 0; }
    let origins = compute_local_ptr_origins(func);
    let escaped = compute_escaped_locals(func, &origins);
    let ro_globals = compute_readonly_global_ptrs(globals, func);

    let mut has_sub_access = vec![false; n_locals];
    for (h, expr) in func.expressions.iter() {
        if matches!(expr, Expression::Access { .. } | Expression::AccessIndex { .. })
            && let Some(lv) = origins[h.index()]
        {
            has_sub_access[lv.index()] = true;
        }
    }

    let mut scan = PromoScan {
        store_count: vec![0; n_locals],
        top_store: vec![None; n_locals],
        last_write_top: vec![None; n_locals],
        first_load_top: vec![None; n_locals],
        last_load_top: vec![None; n_locals],
        loads: vec![Vec::new(); n_locals],
        emit_top_idx: vec![None; n_exprs],
    };
    let mut top_has_mem_or_cf = vec![false; func.body.len()];
    for (top_i, stmt) in func.body.iter().enumerate() {
        top_has_mem_or_cf[top_i] = match stmt {
            Statement::Emit(_) => false,
            Statement::Store { pointer, .. } => !origins[pointer.index()].is_some_and(|lv| !escaped.contains(&lv)),
            _ => true,
        };
        scan.scan(stmt, top_i, true, func, &origins);
    }

    let is_const = compute_is_const_expr(func);
    let mut remap: Vec<Handle<Expression>> = func.expressions.iter().map(|(h, _)| h).collect();
    let (mut dropped_emits, mut pinned) = (vec![false; n_exprs], vec![false; n_exprs]);
    let (mut dropped_top, mut removed_locals) = (vec![false; func.body.len()], vec![false; n_locals]);
    let mut promoted = 0usize;

    for (lv, local) in func.local_variables.iter() {
        let idx = lv.index();
        if escaped.contains(&lv) || has_sub_access[idx] || scan.loads[idx].is_empty()
            || scan.loads[idx].iter().any(|lh| pinned[lh.index()])
        {
            continue;
        }
        let replacement = if scan.store_count[idx] == 0 {
            local.init.map(|init_h| (init_h, None))
        } else if scan.store_count[idx] == 1
            && let Some((store_i, val)) = scan.top_store[idx]
            && scan.first_load_top[idx].is_some_and(|f| f > store_i)
            && let Some(last_l) = scan.last_load_top[idx]
            && val_safe_to_promote(func, val, lv, last_l, &origins, &escaped, &ro_globals, &scan, &top_has_mem_or_cf)
        {
            Some((val, Some(store_i)))
        } else {
            None
        };
        let Some((val, store_i_opt)) = replacement else { continue };
        if !scan.loads[idx].iter().all(|&lh| val.index() < lh.index())
            || !is_const_promotion_safe(func, val, &scan.loads[idx], &is_const)
        {
            continue;
        }
        let (mut hits_dropped, mut stack, mut seen) = (false, vec![val], HashSet::new());
        while let Some(h) = stack.pop() {
            if !seen.insert(h) { continue; }
            if dropped_emits[h.index()] { hits_dropped = true; break; }
            visit_expr_children(&func.expressions[h], |c| stack.push(c));
        }
        if hits_dropped { continue; }
        seen.into_iter().for_each(|h| pinned[h.index()] = true);
        for &lh in &scan.loads[idx] {
            remap[lh.index()] = val;
            dropped_emits[lh.index()] = true;
            promoted += 1;
        }
        if let Some(store_i) = store_i_opt { dropped_top[store_i] = true; }
        removed_locals[idx] = true;
    }

    if promoted == 0 { return 0; }
    let flat_remap: Vec<Handle<Expression>> = (0..n_exprs).map(|i| resolve_remap(&remap, remap[i])).collect();
    for (_, expr) in func.expressions.iter_mut() {
        remap_expr_children(expr, |c| flat_remap[c.index()]);
    }
    let old = std::mem::take(&mut func.body);
    let mut trimmed = Block::with_capacity(old.len());
    for (i, (stmt, span)) in old.span_into_iter().enumerate() {
        if !dropped_top[i] { trimmed.push(stmt, span); }
    }
    func.body = trimmed;
    rewrite_block_after_hoist(&mut func.body, &flat_remap, &dropped_emits, None, &func.expressions);
    for (eh, _) in func.expressions.iter() {
        if dropped_emits[eh.index()] { func.named_expressions.shift_remove(&eh); }
    }
    compact_removed_locals(func, &removed_locals);
    promoted
}

/// Returns `Ok(must_have_written)` iff along every path in `block`, `target_lv` is whole-variable
/// overwritten before any read or partial write.
fn check_overwritten_before_read(
    block: &Block,
    target_lv: Handle<LocalVariable>,
    mut written: bool,
    func: &Function,
    origins: &[Option<Handle<LocalVariable>>],
) -> Result<bool, ()> {
    for stmt in block.iter() {
        match stmt {
            Statement::Emit(range) if !written => {
                if range.clone().any(|h| matches!(func.expressions[h], Expression::Load { pointer } if origins[pointer.index()] == Some(target_lv))) {
                    return Err(());
                }
            }
            Statement::Store { pointer, .. } if origins[pointer.index()] == Some(target_lv) => {
                if matches!(func.expressions[*pointer], Expression::LocalVariable(h) if h == target_lv) {
                    written = true;
                } else if !written {
                    return Err(());
                }
            }
            Statement::Block(b) => written = check_overwritten_before_read(b, target_lv, written, func, origins)?,
            Statement::If { accept, reject, .. } => {
                // Conservative across `If` branches: check each arm, but do not treat a branch-only
                // write as proving overwritten-before-read for statements after the `If`.
                let _ = check_overwritten_before_read(accept, target_lv, written, func, origins)?;
                let _ = check_overwritten_before_read(reject, target_lv, written, func, origins)?;
            }
            Statement::Switch { cases, .. } => {
                // Conservative across `Switch` cases: check each case, keeping `written` unchanged.
                for c in cases {
                    if c.fall_through && !written { return Err(()); }
                    let _ = check_overwritten_before_read(&c.body, target_lv, written, func, origins)?;
                }
            }
            Statement::Loop { body, continuing, .. } => {
                let _ = check_overwritten_before_read(body, target_lv, written, func, origins)?;
                let _ = check_overwritten_before_read(continuing, target_lv, written, func, origins)?;
            }
            Statement::Return { .. } | Statement::Break | Statement::Continue | Statement::Kill => return Ok(written),
            _ => {}
        }
    }
    Ok(written)
}

fn record_writes(stmt: &Statement, top_i: usize, origins: &[Option<Handle<LocalVariable>>], escaped: &HashSet<Handle<LocalVariable>>, writes: &mut [Vec<usize>]) {
    if let Statement::Store { pointer, .. } = stmt {
        if let Some(lv) = origins[pointer.index()] && !escaped.contains(&lv) && writes[lv.index()].last().copied() != Some(top_i) {
            writes[lv.index()].push(top_i);
        }
    } else {
        for_each_child_block(stmt, |b| b.iter().for_each(|s| record_writes(s, top_i, origins, escaped, writes)));
    }
}

/// Part B: Coalesce trivial copy pairs `lv_b = Load(lv_a)` and non-interfering same-type locals.
pub(super) fn coalesce_non_interfering_locals(func: &mut Function) -> CoalesceLocalsStats {
    let (n_locals, n_exprs) = (func.local_variables.len(), func.expressions.len());
    if n_locals < 2 || n_exprs == 0 || func.body.is_empty() { return CoalesceLocalsStats::default(); }
    let origins = compute_local_ptr_origins(func);
    let escaped = compute_escaped_locals(func, &origins);

    let mut expr_reads: Vec<LocalBits> = vec![LocalBits::new(n_locals); n_exprs];
    for (h, expr) in func.expressions.iter() {
        let mut bits = LocalBits::new(n_locals);
        visit_expr_children(expr, |c| bits.union_with(&expr_reads[c.index()]));
        if let Expression::Load { pointer } = expr
            && let Some(lv) = origins[pointer.index()]
            && !escaped.contains(&lv)
        {
            bits.insert(lv.index());
        }
        expr_reads[h.index()] = bits;
    }

    let mut range: Vec<Option<(usize, usize)>> = vec![None; n_locals];
    let mut emit_top_idx: Vec<Option<usize>> = vec![None; n_exprs];
    let mut writes: Vec<Vec<usize>> = vec![Vec::new(); n_locals];

    // Move each top-level statement transiently into a 1-slot `Block` (zero clones) so we reuse
    // `visit_block_stmt_exprs` for exact statement-level liveness over all Naga Statement variants.
    let old_body = std::mem::take(&mut func.body);
    let mut rebuilt = Block::with_capacity(old_body.len());
    let mut slot = Block::with_capacity(1);
    for (top_i, (stmt, span)) in old_body.span_into_iter().enumerate() {
        if let Statement::Emit(ref r) = stmt {
            r.clone().for_each(|h| emit_top_idx[h.index()] = Some(top_i));
        }
        record_writes(&stmt, top_i, &origins, &escaped, &mut writes);
        slot.push(stmt, span);
        let mut touch = |h: Handle<Expression>| {
            let mut mark = |idx: usize| {
                range[idx] = Some(range[idx].map_or((top_i, top_i), |(f, l)| (f.min(top_i), l.max(top_i))));
            };
            if let Some(lv) = origins[h.index()] && !escaped.contains(&lv) { mark(lv.index()); }
            expr_reads[h.index()].for_each(mark);
        };
        visit_block_stmt_exprs(&slot, false, |r| match r {
            StmtRef::Expr(h) => touch(h),
            StmtRef::Emit(er) => er.for_each(&mut touch),
            StmtRef::Call(_) => {}
        });
        if let Some((s, sp)) = std::mem::take(&mut slot).span_into_iter().next() {
            rebuilt.push(s, sp);
        }
    }
    func.body = rebuilt;

    let handles: Vec<Handle<LocalVariable>> = func.local_variables.iter().map(|(h, _)| h).collect();
    let mut parent: Vec<usize> = (0..n_locals).collect();
    let find = |p: &mut [usize], mut x: usize| -> usize {
        while p[x] != x { p[x] = p[p[x]]; x = p[x]; }
        x
    };

    let mut stats = CoalesceLocalsStats::default();
    let (mut dropped_copy, mut copy_merged) = (vec![false; func.body.len()], vec![false; n_locals]);

    for (top_i, stmt) in func.body.iter().enumerate() {
        let Statement::Store { pointer, value } = stmt else { continue };
        let Expression::LocalVariable(lv_b) = func.expressions[*pointer] else { continue };
        let Expression::Load { pointer: src_ptr } = func.expressions[*value] else { continue };
        let Expression::LocalVariable(lv_a) = func.expressions[src_ptr] else { continue };
        if escaped.contains(&lv_a) || escaped.contains(&lv_b) { continue; }
        let (ra, rb) = (find(&mut parent, lv_a.index()), find(&mut parent, lv_b.index()));
        if ra == rb || func.local_variables[handles[ra]].ty != func.local_variables[handles[rb]].ty { continue; }
        let Some(emit_i) = emit_top_idx[value.index()] else { continue };
        if emit_i >= top_i || writes[ra].iter().any(|&w| w > emit_i && w < top_i) { continue; }
        let (Some((fa, la)), Some((fb, lb))) = (range[ra], range[rb]) else { continue };
        if la <= top_i && fb == top_i {
            parent[rb] = ra;
            range[ra] = Some((fa, lb.max(la)));
            let mut mw = std::mem::take(&mut writes[rb]);
            mw.retain(|&w| w != top_i);
            writes[ra].extend(mw);
            writes[ra].sort_unstable();
            writes[ra].dedup();
            copy_merged[ra] = true;
            dropped_copy[top_i] = true;
            stats.copy_pairs_coalesced += 1;
        }
    }

    let mut by_type: BTreeMap<usize, Vec<(usize, usize, usize, bool)>> = BTreeMap::new();
    for (lv, var) in func.local_variables.iter() {
        let idx = lv.index();
        if escaped.contains(&lv) || find(&mut parent, idx) != idx { continue; }
        let Some((first, last)) = range[idx] else { continue };
        let overwritten = !copy_merged[idx]
            && check_overwritten_before_read(&func.body, lv, false, func, &origins).is_ok();
        by_type.entry(var.ty.index()).or_default().push((first, last, idx, overwritten));
    }
    for mut group in by_type.into_values() {
        if group.len() < 2 { continue; }
        group.sort_by_key(|&(first, last, idx, _)| (first, last, idx));
        let mut slots: Vec<(usize, usize)> = Vec::new();
        for (first, last, idx, overwritten) in group {
            if overwritten && let Some(slot) = slots.iter_mut().find(|&&mut (_, end)| end < first) {
                parent[idx] = slot.0;
                slot.1 = last;
                stats.non_interfering_coalesced += 1;
            } else {
                slots.push((idx, last));
            }
        }
    }

    if stats.is_zero() { return stats; }
    if stats.copy_pairs_coalesced > 0 {
        let old = std::mem::take(&mut func.body);
        let mut new_body = Block::with_capacity(old.len());
        for (i, (stmt, span)) in old.span_into_iter().enumerate() {
            if !dropped_copy[i] { new_body.push(stmt, span); }
        }
        func.body = new_body;
    }
    let mut removed = vec![false; n_locals];
    for i in 0..n_locals {
        if find(&mut parent, i) != i { removed[i] = true; }
    }
    for (_, expr) in func.expressions.iter_mut() {
        if let Expression::LocalVariable(ref mut lv) = *expr {
            *lv = handles[find(&mut parent, lv.index())];
        }
    }
    compact_removed_locals(func, &removed);
    stats
}

/// Run single-def SSA promotion (Part A) and non-interfering local coalescing (Part B) on `func`.
pub fn coalesce_function_locals(module: &Module, func: &mut Function) -> CoalesceLocalsStats {
    let mut stats = CoalesceLocalsStats::default();
    stats.single_def_promoted = promote_single_def_locals(&module.global_variables, func);
    stats.merge_from(coalesce_non_interfering_locals(func));
    stats
}

/// Run single-def SSA promotion and non-interfering local coalescing on every function in `module`.
pub fn coalesce_module_locals(module: &mut Module) -> CoalesceLocalsStats {
    let mut total = CoalesceLocalsStats::default();
    let globals = &module.global_variables;
    for ep in &mut module.entry_points {
        total.single_def_promoted += promote_single_def_locals(globals, &mut ep.function);
        total.merge_from(coalesce_non_interfering_locals(&mut ep.function));
    }
    let fn_handles: Vec<Handle<Function>> = module.functions.iter().map(|(h, _)| h).collect();
    for fh in fn_handles {
        let func = &mut module.functions[fh];
        total.single_def_promoted += promote_single_def_locals(&module.global_variables, func);
        total.merge_from(coalesce_non_interfering_locals(func));
    }
    total
}
