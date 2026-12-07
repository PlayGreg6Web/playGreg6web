#![forbid(unsafe_code)]

//! Post-`bounds_guard_opt` cleanup: explicit-LOD-safe adjacent `If` merging and bounded 2-pass
//! convergence (`#2419`).
//!
//! 1. **Part A — Explicit-LOD-safe adjacent identical-condition `If` merging:**
//!    `bounds_guard_opt` conservatively rejects adjacent `If` merging whenever either branch
//!    contains *any* `Expression::ImageSample`. In WGSL/WebGPU, only implicit-LOD sampling
//!    (`SampleLevel::Auto` and `SampleLevel::Bias`) requires uniform control flow; explicit-LOD
//!    sampling (`SampleLevel::Zero`, `SampleLevel::Exact`, `SampleLevel::Gradient`) has zero
//!    uniformity requirement. This pass safely merges adjacent identical-condition `If` blocks
//!    whose branches contain explicit-LOD `ImageSample`s while strictly rejecting barriers,
//!    `WorkGroupUniformLoad`, `Derivative`, `Subgroup*`, implicit-LOD `ImageSample`
//!    (`Auto`/`Bias`), `Cooperative*`, control transfers (`Kill`/`Return`/`Break`/`Continue`),
//!    and any write in the first `If` that mutates a local or mutable global read by the shared
//!    condition.
//! 2. **Part B — Bounded 2-pass convergence after `bounds_guard_opt`:**
//!    Runs at most 2 iterations (stopping early if pass 1 makes 0 changes) of:
//!    1. `hoist_dispatch_invariant_array_lengths` + repeated/loop-enclosed `max(len, k) - k`
//!       bound hoisting,
//!    2. `forward_local_loads`,
//!    3. `promote_scoped_single_def_locals`,
//!    4. `eliminate_common_subexpressions`,
//!    5. `eliminate_dead_stores`,
//!    6. `prune_dead_locals`,
//!    7. `compact_live_expressions_and_emits`.

use std::collections::{HashMap, HashSet, VecDeque};

use naga::{
    AddressSpace, Arena, BinaryOperator, Block, Expression, Function, GlobalVariable, Handle,
    Literal, LocalVariable, MathFunction, Range, RayQueryFunction, Span, Statement,
};

use super::compact::compact_live_expressions_and_emits;
use super::cse::eliminate_common_subexpressions;
use super::dead_locals::prune_dead_locals;
use super::dead_stores::eliminate_dead_stores;
use super::dispatch_cfg::block_has_barrier_or_uniform_op;
use super::hoist::{
    hoist_dispatch_invariant_array_lengths, push_contiguous_emits, rewrite_block_after_hoist,
};
use super::ir_helpers::{
    StmtRef, compute_escaped_locals, compute_local_ptr_origins, is_emittable_expr,
    is_immutable_readonly_global, is_pure_expr_node, remap_block_exprs, remap_expr_children,
    visit_block_stmt_exprs, visit_expr_children,
};
use super::local_forward::forward_local_loads;
use super::scoped_single_def::promote_scoped_single_def_locals;
use super::{IrOptStats, ModuleContext};

const MAX_POST_BOUNDS_PASSES: usize = 2;
const MAX_MERGE_SCAN_WINDOW: usize = 32;

/// Run explicit-LOD-safe adjacent `If` merging and bounded 2-pass post-`bounds_guard_opt`
/// convergence on `func`, accumulating stats into `total` and returning total changes applied.
#[allow(dead_code)]
pub(super) fn run_post_bounds_cleanup(
    ctx: &ModuleContext<'_>,
    func: &mut Function,
    total: &mut IrOptStats,
) -> usize {
    if func.body.is_empty() || func.expressions.is_empty() {
        return 0;
    }

    let mut cleanup_total = IrOptStats::default();

    for _ in 0..MAX_POST_BOUNDS_PASSES {
        let mut pass = IrOptStats::default();

        // Part A: Explicit-LOD-safe adjacent identical-condition `If` merging.
        if merge_explicit_lod_adjacent_ifs(ctx, func, &mut pass) {
            compact_live_expressions_and_emits(func, &mut pass);
        }

        // Part B: 7-step convergence sequence.
        // 1. Hoist newly synthesized `arrayLength` and `max(len, k) - k` bounds out of
        //    loops and branches.
        hoist_dispatch_invariant_array_lengths(ctx, func, &mut pass);
        hoist_repeated_array_length_bounds(ctx, func, &mut pass);

        // 2. Forward dominating local stores across merged branches.
        forward_local_loads(ctx, func, &mut pass);

        // 3. Promote scoped single-def locals (`var` -> `let`).
        pass.locals_forwarded += promote_scoped_single_def_locals(func);

        // 4. Scoped CSE across merged `If` arms.
        eliminate_common_subexpressions(ctx, func, &mut pass);

        // 5. Structured-CFG dead store elimination.
        eliminate_dead_stores(func, &mut pass);

        // 6. Dead local-variable pruning.
        prune_dead_locals(func, &mut pass);

        // 7. Dead pure-expression Emit trimming and arena compaction.
        compact_live_expressions_and_emits(func, &mut pass);

        let pass_changes = pass.total_changes();
        cleanup_total.merge_from(pass);
        if pass_changes == 0 {
            break;
        }
    }

    total.merge_from(cleanup_total);
    cleanup_total.total_changes()
}

// ============================================================================
// Part A: Explicit-LOD-Safe Adjacent Identical-Condition `If` Merging
// ============================================================================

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

fn grouped_emit_ranges(handles: &[Handle<Expression>]) -> Vec<Range<Expression>> {
    let mut ranges = Vec::new();
    let mut i = 0;
    while i < handles.len() {
        let first = handles[i];
        let mut last = first;
        i += 1;
        while i < handles.len() && handles[i].index() == last.index() + 1 {
            last = handles[i];
            i += 1;
        }
        ranges.push(Range::new_from_bounds(first, last));
    }
    ranges
}

fn append_block(dst: &mut Block, src: Block) {
    for (stmt, span) in src.span_into_iter() {
        dst.push(stmt, span);
    }
}

fn block_has_control_transfer(block: &Block) -> bool {
    block.iter().any(|stmt| match stmt {
        Statement::Break | Statement::Continue | Statement::Return { .. } | Statement::Kill => true,
        Statement::Block(inner) => block_has_control_transfer(inner),
        Statement::If { accept, reject, .. } => {
            block_has_control_transfer(accept) || block_has_control_transfer(reject)
        }
        Statement::Switch { cases, .. } => cases.iter().any(|c| block_has_control_transfer(&c.body)),
        Statement::Loop {
            body, continuing, ..
        } => block_has_control_transfer(body) || block_has_control_transfer(continuing),
        _ => false,
    })
}

/// Returns `true` iff `block` contains any uniformity-sensitive or barrier operation:
/// `ControlBarrier`, `MemoryBarrier`, `WorkGroupUniformLoad`, `Derivative`, `Subgroup*`,
/// implicit-LOD `ImageSample` (`SampleLevel::Auto` / `SampleLevel::Bias`), `Cooperative*`, or
/// a call to a helper flagged in `func_has_barrier`.
///
/// Explicit-LOD `ImageSample` (`SampleLevel::Zero`, `SampleLevel::Exact`, `SampleLevel::Gradient`)
/// has zero uniformity requirement in WGSL/WebGPU and returns `false`.
fn block_has_unsafe_uniform_or_barrier_op(
    block: &Block,
    exprs: &Arena<Expression>,
    func_has_barrier: &[bool],
) -> bool {
    if block_has_barrier_or_uniform_op(block, exprs, func_has_barrier) {
        return true;
    }
    let mut found_coop = false;
    for stmt in block.iter() {
        match stmt {
            Statement::CooperativeStore { .. } => return true,
            Statement::Emit(range) => {
                for h in range.clone() {
                    if matches!(
                        exprs.try_get(h),
                        Ok(Expression::CooperativeLoad { .. }
                            | Expression::CooperativeMultiplyAdd { .. })
                    ) {
                        return true;
                    }
                }
            }
            Statement::Block(inner) => {
                found_coop |= block_has_unsafe_uniform_or_barrier_op(inner, exprs, func_has_barrier);
            }
            Statement::If { accept, reject, .. } => {
                found_coop |= block_has_unsafe_uniform_or_barrier_op(accept, exprs, func_has_barrier)
                    || block_has_unsafe_uniform_or_barrier_op(reject, exprs, func_has_barrier);
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    found_coop |=
                        block_has_unsafe_uniform_or_barrier_op(&c.body, exprs, func_has_barrier);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                found_coop |= block_has_unsafe_uniform_or_barrier_op(body, exprs, func_has_barrier)
                    || block_has_unsafe_uniform_or_barrier_op(continuing, exprs, func_has_barrier);
            }
            _ => {}
        }
        if found_coop {
            return true;
        }
    }
    false
}

/// Compute, for every expression handle, whether it is a pointer rooted in a `GlobalVariable`.
fn compute_global_ptr_origins(func: &Function) -> Vec<Option<Handle<GlobalVariable>>> {
    let mut origins = vec![None; func.expressions.len()];
    for (h, expr) in func.expressions.iter() {
        origins[h.index()] = match *expr {
            Expression::GlobalVariable(gv) => Some(gv),
            Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => {
                origins[base.index()]
            }
            _ => None,
        };
    }
    origins
}

struct CondReadDeps {
    locals: HashSet<Handle<LocalVariable>>,
    mutable_globals: HashSet<Handle<GlobalVariable>>,
}

/// Collect every `LocalVariable` and mutable `GlobalVariable` transitively read by `cond`.
fn collect_cond_read_deps(
    ctx: &ModuleContext<'_>,
    exprs: &Arena<Expression>,
    cond: Handle<Expression>,
    local_origins: &[Option<Handle<LocalVariable>>],
    global_origins: &[Option<Handle<GlobalVariable>>],
) -> CondReadDeps {
    let mut deps = CondReadDeps {
        locals: HashSet::new(),
        mutable_globals: HashSet::new(),
    };
    let mut visited = HashSet::new();
    let mut stack = vec![cond];
    while let Some(h) = stack.pop() {
        if !visited.insert(h) {
            continue;
        }
        let Ok(expr) = exprs.try_get(h) else {
            continue;
        };
        if let Expression::Load { pointer } = *expr {
            if let Some(lv) = local_origins.get(pointer.index()).copied().flatten() {
                deps.locals.insert(lv);
            }
            if let Some(gv) = global_origins.get(pointer.index()).copied().flatten()
                && !is_immutable_readonly_global(&ctx.global_variables[gv])
            {
                deps.mutable_globals.insert(gv);
            }
        }
        visit_expr_children(expr, |child| {
            stack.push(child);
        });
    }
    deps
}

/// Returns `true` if `block` may mutate any local or mutable global read by the shared condition.
fn block_mutates_cond_deps(
    block: &Block,
    ctx: &ModuleContext<'_>,
    local_origins: &[Option<Handle<LocalVariable>>],
    global_origins: &[Option<Handle<GlobalVariable>>],
    escaped_locals: &HashSet<Handle<LocalVariable>>,
    deps: &CondReadDeps,
) -> bool {
    if deps.locals.is_empty() && deps.mutable_globals.is_empty() {
        return false;
    }
    for stmt in block.iter() {
        match stmt {
            Statement::Store { pointer, .. } | Statement::Atomic { pointer, .. } => {
                if let Some(lv) = local_origins.get(pointer.index()).copied().flatten()
                    && deps.locals.contains(&lv)
                {
                    return true;
                }
                if let Some(gv) = global_origins.get(pointer.index()).copied().flatten()
                    && deps.mutable_globals.contains(&gv)
                {
                    return true;
                }
            }
            Statement::ImageStore { image, .. } | Statement::ImageAtomic { image, .. } => {
                if let Some(gv) = global_origins.get(image.index()).copied().flatten()
                    && deps.mutable_globals.contains(&gv)
                {
                    return true;
                }
            }
            Statement::Call { function, .. } => {
                let is_pure = ctx
                    .pure_const_helpers
                    .get(function.index())
                    .copied()
                    .unwrap_or(false);
                if !deps.mutable_globals.is_empty() && !is_pure {
                    return true;
                }
                if deps.locals.iter().any(|lv| escaped_locals.contains(lv)) {
                    return true;
                }
            }
            Statement::CooperativeStore { .. } => return true,
            Statement::Block(inner) => {
                if block_mutates_cond_deps(
                    inner,
                    ctx,
                    local_origins,
                    global_origins,
                    escaped_locals,
                    deps,
                ) {
                    return true;
                }
            }
            Statement::If { accept, reject, .. } => {
                if block_mutates_cond_deps(
                    accept,
                    ctx,
                    local_origins,
                    global_origins,
                    escaped_locals,
                    deps,
                ) || block_mutates_cond_deps(
                    reject,
                    ctx,
                    local_origins,
                    global_origins,
                    escaped_locals,
                    deps,
                ) {
                    return true;
                }
            }
            Statement::Switch { cases, .. } => {
                if cases.iter().any(|c| {
                    block_mutates_cond_deps(
                        &c.body,
                        ctx,
                        local_origins,
                        global_origins,
                        escaped_locals,
                        deps,
                    )
                }) {
                    return true;
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                if block_mutates_cond_deps(
                    body,
                    ctx,
                    local_origins,
                    global_origins,
                    escaped_locals,
                    deps,
                ) || block_mutates_cond_deps(
                    continuing,
                    ctx,
                    local_origins,
                    global_origins,
                    escaped_locals,
                    deps,
                ) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

#[derive(Default)]
struct StmtSideInfo {
    reads: HashSet<Handle<LocalVariable>>,
    writes: HashSet<Handle<LocalVariable>>,
    emitted: HashSet<Handle<Expression>>,
    used_exprs: HashSet<Handle<Expression>>,
}

fn collect_block_side_info(
    block: &Block,
    exprs: &Arena<Expression>,
    local_origins: &[Option<Handle<LocalVariable>>],
    info: &mut StmtSideInfo,
) {
    visit_block_stmt_exprs(block, false, |r| match r {
        StmtRef::Expr(h) => {
            info.used_exprs.insert(h);
        }
        StmtRef::Emit(range) => {
            for h in range {
                info.emitted.insert(h);
                if let Ok(expr) = exprs.try_get(h) {
                    if let Expression::Load { pointer } = *expr
                        && let Some(lv) = local_origins[pointer.index()]
                    {
                        info.reads.insert(lv);
                    }
                    visit_expr_children(expr, |c| {
                        info.used_exprs.insert(c);
                    });
                }
            }
        }
        StmtRef::Call(_) => {}
    });
    fn walk_writes(
        block: &Block,
        origins: &[Option<Handle<LocalVariable>>],
        info: &mut StmtSideInfo,
    ) {
        for stmt in block.iter() {
            match stmt {
                Statement::Store { pointer, .. } => {
                    if let Some(lv) = origins[pointer.index()] {
                        info.writes.insert(lv);
                    }
                }
                Statement::Call {
                    result: Some(r), ..
                }
                | Statement::Atomic {
                    result: Some(r), ..
                }
                | Statement::WorkGroupUniformLoad { result: r, .. }
                | Statement::RayQuery {
                    fun: RayQueryFunction::Proceed { result: r },
                    ..
                }
                | Statement::SubgroupBallot { result: r, .. }
                | Statement::SubgroupCollectiveOperation { result: r, .. }
                | Statement::SubgroupGather { result: r, .. } => {
                    info.emitted.insert(*r);
                }
                Statement::Block(inner) => walk_writes(inner, origins, info),
                Statement::If { accept, reject, .. } => {
                    walk_writes(accept, origins, info);
                    walk_writes(reject, origins, info);
                }
                Statement::Switch { cases, .. } => {
                    for c in cases {
                        walk_writes(&c.body, origins, info);
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    walk_writes(body, origins, info);
                    walk_writes(continuing, origins, info);
                }
                _ => {}
            }
        }
    }
    walk_writes(block, local_origins, info);
}

fn collect_if_side_info(
    stmt: &Statement,
    exprs: &Arena<Expression>,
    local_origins: &[Option<Handle<LocalVariable>>],
) -> StmtSideInfo {
    let mut info = StmtSideInfo::default();
    if let Statement::If {
        condition,
        accept,
        reject,
    } = stmt
    {
        info.used_exprs.insert(*condition);
        collect_block_side_info(accept, exprs, local_origins, &mut info);
        collect_block_side_info(reject, exprs, local_origins, &mut info);
    }
    info
}

struct ExplicitLodMergeCtx<'a> {
    ctx: &'a ModuleContext<'a>,
    exprs: &'a Arena<Expression>,
    local_origins: &'a [Option<Handle<LocalVariable>>],
    global_origins: &'a [Option<Handle<GlobalVariable>>],
    escaped_locals: &'a HashSet<Handle<LocalVariable>>,
}

impl ExplicitLodMergeCtx<'_> {
    fn if_is_mergeable_first(&self, stmt: &Statement) -> Option<(Handle<Expression>, CondReadDeps)> {
        let Statement::If {
            condition,
            accept,
            reject,
        } = stmt
        else {
            return None;
        };
        if block_has_control_transfer(accept)
            || block_has_control_transfer(reject)
            || block_has_unsafe_uniform_or_barrier_op(
                accept,
                self.exprs,
                self.ctx.func_has_barrier_or_uniform_op,
            )
            || block_has_unsafe_uniform_or_barrier_op(
                reject,
                self.exprs,
                self.ctx.func_has_barrier_or_uniform_op,
            )
        {
            return None;
        }
        let cond_deps = collect_cond_read_deps(
            self.ctx,
            self.exprs,
            *condition,
            self.local_origins,
            self.global_origins,
        );
        if block_mutates_cond_deps(
            accept,
            self.ctx,
            self.local_origins,
            self.global_origins,
            self.escaped_locals,
            &cond_deps,
        ) || block_mutates_cond_deps(
            reject,
            self.ctx,
            self.local_origins,
            self.global_origins,
            self.escaped_locals,
            &cond_deps,
        ) {
            return None;
        }
        Some((*condition, cond_deps))
    }

    fn if_matches_second(&self, first_cond: Handle<Expression>, second: &Statement) -> bool {
        let Statement::If {
            condition: c2,
            accept: a2,
            reject: r2,
        } = second
        else {
            return false;
        };
        *c2 == first_cond
            && !block_has_control_transfer(a2)
            && !block_has_control_transfer(r2)
            && !block_has_unsafe_uniform_or_barrier_op(
                a2,
                self.exprs,
                self.ctx.func_has_barrier_or_uniform_op,
            )
            && !block_has_unsafe_uniform_or_barrier_op(
                r2,
                self.exprs,
                self.ctx.func_has_barrier_or_uniform_op,
            )
    }

    fn merge_block(&self, block: &mut Block, stats: &mut IrOptStats) -> bool {
        let mut changed = false;

        if block.len() >= 2 {
            let old = std::mem::replace(block, Block::new());
            let mut pending: VecDeque<(Statement, Span)> = old.span_into_iter().collect();
            let mut out: Vec<(Statement, Span)> = Vec::with_capacity(pending.len());

            while let Some((mut cur_stmt, cur_span)) = pending.pop_front() {
                while let Some((first_cond, cond_deps)) = self.if_is_mergeable_first(&cur_stmt) {
                    let cur_info = collect_if_side_info(&cur_stmt, self.exprs, self.local_origins);
                    let (mut hoisted_stmts, mut sunk_stmts) = (Vec::new(), Vec::new());
                    let (mut sunk_exprs, mut sunk_reads, mut sunk_writes, mut hoisted_writes) = (
                        HashSet::new(),
                        HashSet::new(),
                        HashSet::new(),
                        HashSet::new(),
                    );

                    let scan_limit = pending.len().min(MAX_MERGE_SCAN_WINDOW + 1);
                    let mut matched_idx = None;

                    for k in 0..scan_limit {
                        let (cand_stmt, cand_span) = &pending[k];
                        if self.if_matches_second(first_cond, cand_stmt) {
                            let b_info =
                                collect_if_side_info(cand_stmt, self.exprs, self.local_origins);
                            if b_info.writes.is_disjoint(&sunk_reads)
                                && b_info.writes.is_disjoint(&sunk_writes)
                                && b_info.reads.is_disjoint(&sunk_writes)
                                && b_info.used_exprs.is_disjoint(&sunk_exprs)
                            {
                                matched_idx = Some(k);
                            }
                            break;
                        }
                        if k == MAX_MERGE_SCAN_WINDOW {
                            break;
                        }

                        match cand_stmt {
                            Statement::Emit(range) => {
                                let (mut this_hoist, mut this_sink, mut ok) =
                                    (Vec::new(), Vec::new(), true);
                                for h in range.clone() {
                                    let Ok(expr) = self.exprs.try_get(h) else {
                                        ok = false;
                                        break;
                                    };
                                    let (mut dep_cur, mut dep_sunk) = (false, false);
                                    visit_expr_children(expr, |c| {
                                        dep_cur |= cur_info.emitted.contains(&c);
                                        dep_sunk |= sunk_exprs.contains(&c);
                                    });
                                    if dep_cur {
                                        ok = false;
                                        break;
                                    }
                                    if is_pure_expr_node(expr) {
                                        if !dep_sunk {
                                            this_hoist.push(h);
                                        } else {
                                            this_sink.push(h);
                                            sunk_exprs.insert(h);
                                        }
                                    } else if let Expression::Load { pointer } = *expr
                                        && let Expression::LocalVariable(lv) = self.exprs[pointer]
                                        && !self.escaped_locals.contains(&lv)
                                        && !hoisted_writes.contains(&lv)
                                    {
                                        if !dep_sunk
                                            && !cur_info.writes.contains(&lv)
                                            && !sunk_writes.contains(&lv)
                                        {
                                            this_hoist.push(h);
                                        } else {
                                            this_sink.push(h);
                                            sunk_exprs.insert(h);
                                            sunk_reads.insert(lv);
                                        }
                                    } else {
                                        ok = false;
                                        break;
                                    }
                                }
                                if !ok {
                                    break;
                                }
                                hoisted_stmts.extend(
                                    grouped_emit_ranges(&this_hoist)
                                        .into_iter()
                                        .map(|r| (Statement::Emit(r), *cand_span)),
                                );
                                sunk_stmts.extend(
                                    grouped_emit_ranges(&this_sink)
                                        .into_iter()
                                        .map(|r| (Statement::Emit(r), *cand_span)),
                                );
                            }
                            Statement::Store { pointer, value } => {
                                let Expression::LocalVariable(lv) = self.exprs[*pointer] else {
                                    break;
                                };
                                if self.escaped_locals.contains(&lv)
                                    || cur_info.emitted.contains(value)
                                    || cond_deps.locals.contains(&lv)
                                {
                                    break;
                                }
                                let can_hoist = !cur_info.reads.contains(&lv)
                                    && !cur_info.writes.contains(&lv)
                                    && !sunk_reads.contains(&lv)
                                    && !sunk_writes.contains(&lv)
                                    && !sunk_exprs.contains(value);
                                if can_hoist {
                                    hoisted_stmts.push((cand_stmt.clone(), *cand_span));
                                    hoisted_writes.insert(lv);
                                } else if !hoisted_writes.contains(&lv) {
                                    sunk_stmts.push((cand_stmt.clone(), *cand_span));
                                    sunk_writes.insert(lv);
                                } else {
                                    break;
                                }
                            }
                            _ => break,
                        }
                    }

                    let Some(k) = matched_idx else {
                        break;
                    };
                    out.extend(hoisted_stmts);
                    for _ in 0..k {
                        let _ = pending.pop_front();
                    }
                    let (second_stmt, _) =
                        pending.pop_front().expect("matched If statement must exist");
                    match (&mut cur_stmt, second_stmt) {
                        (
                            Statement::If {
                                accept: a1,
                                reject: r1,
                                ..
                            },
                            Statement::If {
                                accept: a2,
                                reject: r2,
                                ..
                            },
                        ) => {
                            append_block(a1, a2);
                            append_block(r1, r2);
                        }
                        _ => unreachable!("matched statements must both be Statement::If"),
                    }
                    for item in sunk_stmts.into_iter().rev() {
                        pending.push_front(item);
                    }
                    stats.dead_branches_folded += 1;
                    changed = true;
                }
                out.push((cur_stmt, cur_span));
            }

            let mut new_block = Block::with_capacity(out.len());
            for (s, sp) in out {
                new_block.push(s, sp);
            }
            *block = new_block;
        }

        // Recurse top-down so nested `If`s exposed by an outer merge also merge in the same pass.
        for stmt in block.iter_mut() {
            match stmt {
                Statement::Block(inner) => changed |= self.merge_block(inner, stats),
                Statement::If { accept, reject, .. } => {
                    changed |= self.merge_block(accept, stats) | self.merge_block(reject, stats);
                }
                Statement::Switch { cases, .. } => {
                    for c in cases {
                        changed |= self.merge_block(&mut c.body, stats);
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    changed |= self.merge_block(body, stats) | self.merge_block(continuing, stats);
                }
                _ => {}
            }
        }

        changed
    }
}

fn map_block_emits(
    block: &mut Block,
    on_emit: &mut impl FnMut(Range<Expression>, Span, &mut Block),
) {
    let old = std::mem::replace(block, Block::new());
    let mut out = Block::with_capacity(old.len());
    for (stmt, span) in old.span_into_iter() {
        match stmt {
            Statement::Emit(range) => on_emit(range, span, &mut out),
            Statement::Block(mut inner) => {
                map_block_emits(&mut inner, on_emit);
                out.push(Statement::Block(inner), span);
            }
            Statement::If {
                condition,
                mut accept,
                mut reject,
            } => {
                map_block_emits(&mut accept, on_emit);
                map_block_emits(&mut reject, on_emit);
                out.push(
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
                for c in &mut cases {
                    map_block_emits(&mut c.body, on_emit);
                }
                out.push(Statement::Switch { selector, cases }, span);
            }
            Statement::Loop {
                mut body,
                mut continuing,
                break_if,
            } => {
                map_block_emits(&mut body, on_emit);
                map_block_emits(&mut continuing, on_emit);
                out.push(
                    Statement::Loop {
                        body,
                        continuing,
                        break_if,
                    },
                    span,
                );
            }
            other => out.push(other, span),
        }
    }
    *block = out;
}

/// Rebuild `func.expressions` in strict pre-emitted + statement-walk execution order.
/// Returns `true` when the arena was rebuilt cleanly; returns `false` without mutating `func`
/// if any expression dependency violated emit order.
pub(super) fn rebuild_expressions_in_emit_order(func: &mut Function) -> bool {
    let n = func.expressions.len();
    if n == 0 {
        return true;
    }

    let mut new_exprs: Arena<Expression> = Arena::new();
    let mut old_to_new: Vec<Option<Handle<Expression>>> = vec![None; n];
    for (old_h, expr) in func.expressions.iter() {
        if is_pre_emitted(expr) {
            old_to_new[old_h.index()] =
                Some(new_exprs.append(expr.clone(), func.expressions.get_span(old_h)));
        }
    }

    struct EmitOrderCollector<'a> {
        old_exprs: &'a Arena<Expression>,
        new_exprs: &'a mut Arena<Expression>,
        old_to_new: &'a mut [Option<Handle<Expression>>],
        ranges: Vec<Option<Range<Expression>>>,
    }
    impl EmitOrderCollector<'_> {
        fn collect(&mut self, block: &Block) -> Result<(), ()> {
            for stmt in block.iter() {
                match stmt {
                    Statement::Emit(range) => {
                        let (mut first_new, mut last_new) = (None, None);
                        for old_h in range.clone() {
                            if self.old_to_new[old_h.index()].is_some() {
                                return Err(());
                            }
                            let mut cloned = self.old_exprs[old_h].clone();
                            let mut missing = false;
                            visit_expr_children(&cloned, |c| {
                                missing |= self.old_to_new.get(c.index()).and_then(|o| *o).is_none();
                            });
                            if missing {
                                return Err(());
                            }
                            remap_expr_children(&mut cloned, |c| {
                                self.old_to_new[c.index()].unwrap()
                            });
                            let new_h = self
                                .new_exprs
                                .append(cloned, self.old_exprs.get_span(old_h));
                            self.old_to_new[old_h.index()] = Some(new_h);
                            first_new.get_or_insert(new_h);
                            last_new = Some(new_h);
                        }
                        self.ranges
                            .push(first_new.zip(last_new).map(|(f, l)| Range::new_from_bounds(f, l)));
                    }
                    Statement::Call {
                        result: Some(r), ..
                    }
                    | Statement::Atomic {
                        result: Some(r), ..
                    }
                    | Statement::WorkGroupUniformLoad { result: r, .. }
                    | Statement::RayQuery {
                        fun: RayQueryFunction::Proceed { result: r },
                        ..
                    }
                    | Statement::SubgroupBallot { result: r, .. }
                    | Statement::SubgroupCollectiveOperation { result: r, .. }
                    | Statement::SubgroupGather { result: r, .. } => {
                        if self.old_to_new[r.index()].is_some() {
                            return Err(());
                        }
                        self.old_to_new[r.index()] = Some(
                            self.new_exprs
                                .append(self.old_exprs[*r].clone(), self.old_exprs.get_span(*r)),
                        );
                    }
                    Statement::Block(inner) => self.collect(inner)?,
                    Statement::If { accept, reject, .. } => {
                        self.collect(accept)?;
                        self.collect(reject)?;
                    }
                    Statement::Switch { cases, .. } => {
                        for c in cases {
                            self.collect(&c.body)?;
                        }
                    }
                    Statement::Loop {
                        body, continuing, ..
                    } => {
                        self.collect(body)?;
                        self.collect(continuing)?;
                    }
                    _ => {}
                }
            }
            Ok(())
        }
    }

    let mut body = std::mem::take(&mut func.body);
    let mut collector = EmitOrderCollector {
        old_exprs: &func.expressions,
        new_exprs: &mut new_exprs,
        old_to_new: &mut old_to_new,
        ranges: Vec::new(),
    };
    if collector.collect(&body).is_err() {
        func.body = body;
        return false;
    }
    let new_emit_ranges = collector.ranges;

    let mut refs_ok = func.local_variables.iter().all(|(_, lv)| {
        lv.init
            .is_none_or(|h| old_to_new.get(h.index()).and_then(|o| *o).is_some())
    });
    visit_block_stmt_exprs(&body, true, |r| {
        if let StmtRef::Expr(h) = r
            && old_to_new.get(h.index()).and_then(|o| *o).is_none()
        {
            refs_ok = false;
        }
    });
    if !refs_ok {
        func.body = body;
        return false;
    }

    let mut cursor = 0usize;
    map_block_emits(&mut body, &mut |_, span, out| {
        if let Some(new_r) = new_emit_ranges[cursor].clone() {
            out.push(Statement::Emit(new_r), span);
        }
        cursor += 1;
    });
    let map = |h: Handle<Expression>| old_to_new[h.index()].unwrap();
    remap_block_exprs(&mut body, true, &map);
    for (_, local) in func.local_variables.iter_mut() {
        if let Some(ref mut init_h) = local.init {
            *init_h = map(*init_h);
        }
    }
    let old_named = std::mem::take(&mut func.named_expressions);
    for (old_h, name) in old_named {
        if let Some(new_h) = old_to_new[old_h.index()]
            && is_emittable_expr(&new_exprs[new_h])
        {
            func.named_expressions.insert(new_h, name);
        }
    }
    func.expressions = new_exprs;
    func.body = body;
    true
}

fn merge_explicit_lod_adjacent_ifs(
    ctx: &ModuleContext<'_>,
    func: &mut Function,
    stats: &mut IrOptStats,
) -> bool {
    if func.body.is_empty() {
        return false;
    }
    let local_origins = compute_local_ptr_origins(func);
    let global_origins = compute_global_ptr_origins(func);
    let escaped_locals = compute_escaped_locals(func, &local_origins);

    let saved_body = func.body.clone();
    let saved_folded = stats.dead_branches_folded;
    let mctx = ExplicitLodMergeCtx {
        ctx,
        exprs: &func.expressions,
        local_origins: &local_origins,
        global_origins: &global_origins,
        escaped_locals: &escaped_locals,
    };
    let mut body = std::mem::take(&mut func.body);
    let changed = mctx.merge_block(&mut body, stats);
    func.body = body;
    if changed && !rebuild_expressions_in_emit_order(func) {
        func.body = saved_body;
        stats.dead_branches_folded = saved_folded;
        return false;
    }
    changed
}

// ============================================================================
// Part B Helper: Hoist Synthesized `max(len, k) - k` Bounds When `arrayLength`
// Was Already Hoisted Once Before `bounds_guard_opt`
// ============================================================================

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

impl BoundKey {
    fn al_key(&self) -> &AlKey {
        match self {
            BoundKey::MaxLen(k, _) | BoundKey::SubMaxLen(k, _, _) | BoundKey::SubLen(k, _) => k,
        }
    }
}

fn canonicalize_storage_array_length_chain(
    ctx: &ModuleContext<'_>,
    func: &Function,
    mut cur: Handle<Expression>,
) -> Option<AlKey> {
    const MAX_CHAIN_DEPTH: usize = 32;
    let mut fields = Vec::new();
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

fn collect_emitted_with_loop_flag(
    block: &Block,
    in_loop: bool,
    out: &mut Vec<(Handle<Expression>, bool)>,
) {
    for stmt in block.iter() {
        match stmt {
            Statement::Emit(range) => {
                for h in range.clone() {
                    out.push((h, in_loop));
                }
            }
            Statement::Block(inner) => collect_emitted_with_loop_flag(inner, in_loop, out),
            Statement::If { accept, reject, .. } => {
                collect_emitted_with_loop_flag(accept, in_loop, out);
                collect_emitted_with_loop_flag(reject, in_loop, out);
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    collect_emitted_with_loop_flag(&c.body, in_loop, out);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                collect_emitted_with_loop_flag(body, true, out);
                collect_emitted_with_loop_flag(continuing, true, out);
            }
            _ => {}
        }
    }
}

/// Hoist dispatch-invariant `max(len, k)`, `max(len, k1) - k2`, and `len - k` bounds to depth 0
/// when they appear `>= 2` times or inside a `Loop`, even if the underlying `arrayLength(&buf)`
/// was already hoisted once to depth 0 prior to `bounds_guard_opt`.
fn hoist_repeated_array_length_bounds(
    ctx: &ModuleContext<'_>,
    func: &mut Function,
    stats: &mut IrOptStats,
) {
    let n = func.expressions.len();
    if n == 0 || func.body.is_empty() {
        return;
    }

    let mut emitted: Vec<(Handle<Expression>, bool)> = Vec::new();
    collect_emitted_with_loop_flag(&func.body, false, &mut emitted);
    if emitted.is_empty() {
        return;
    }

    let mut expr_al_key: Vec<Option<AlKey>> = vec![None; n];
    let mut expr_bound_key: Vec<Option<BoundKey>> = vec![None; n];
    let mut bound_counts: HashMap<BoundKey, usize> = HashMap::new();
    let mut bound_in_loop: HashMap<BoundKey, bool> = HashMap::new();
    let mut bound_order: Vec<BoundKey> = Vec::new();

    for &(h, in_loop) in &emitted {
        let idx = h.index();
        match func.expressions[h] {
            Expression::ArrayLength(ptr) => {
                expr_al_key[idx] = canonicalize_storage_array_length_chain(ctx, func, ptr);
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
                    if in_loop {
                        bound_in_loop.insert(bk.clone(), true);
                    }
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
                        if in_loop {
                            bound_in_loop.insert(bk.clone(), true);
                        }
                        expr_bound_key[idx] = Some(bk);
                    }
                }
            }
            _ => {}
        }
    }

    let qualifies = |bk: &BoundKey| -> bool {
        bound_counts.get(bk).copied().unwrap_or(0) >= 2
            || bound_in_loop.get(bk).copied().unwrap_or(false)
    };

    let qualifying_bounds: Vec<BoundKey> = bound_order
        .into_iter()
        .filter(|bk| qualifies(bk))
        .collect();
    if qualifying_bounds.is_empty() {
        return;
    }

    let mut needed_als: Vec<AlKey> = Vec::new();
    let mut needed_al_set: HashSet<AlKey> = HashSet::new();
    for bk in &qualifying_bounds {
        let ak = bk.al_key();
        if needed_al_set.insert(ak.clone()) {
            needed_als.push(ak.clone());
        }
    }

    let mut new_exprs: Arena<Expression> = Arena::new();
    let mut hoisted_emits: Vec<Handle<Expression>> = Vec::new();
    let mut hoisted_al_map: HashMap<AlKey, Handle<Expression>> =
        HashMap::with_capacity(needed_als.len());
    let mut hoisted_bound_map: HashMap<BoundKey, Handle<Expression>> = HashMap::new();

    for key in &needed_als {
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

    for bk in &qualifying_bounds {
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
    for bk in &qualifying_bounds {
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
    let mut replaced_bounds = 0usize;

    for (old_h, expr) in func.expressions.iter() {
        let idx = old_h.index();
        if let Some(bk) = &expr_bound_key[idx]
            && let Some(&hoisted_h) = hoisted_bound_map.get(bk)
        {
            old_to_new.push(hoisted_h);
            dropped_emits[idx] = true;
            replaced_bounds += 1;
            continue;
        }
        if let Some(al_k) = &expr_al_key[idx]
            && let Some(&hoisted_h) = hoisted_al_map.get(al_k)
        {
            old_to_new.push(hoisted_h);
            dropped_emits[idx] = true;
            continue;
        }

        let mut cloned = expr.clone();
        remap_expr_children(&mut cloned, |c| old_to_new[c.index()]);
        let span = func.expressions.get_span(old_h);
        let new_h = new_exprs.append(cloned, span);
        old_to_new.push(new_h);
    }

    if replaced_bounds == 0 {
        return;
    }

    rewrite_block_after_hoist(&mut func.body, &old_to_new, &dropped_emits, None, &new_exprs);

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
    stats.cse_eliminated += replaced_bounds;
}
