//! Structured-CFG Graph-Coloring Register Coalescing for scalar `LocalVariable`s (`#2419`).
//!
//! `coalesce_locals.rs` computes coarse top-level live ranges where every `Loop`/`Switch`/`If`
//! collapses into a single statement index `top_i`. When a shader's body is a top-level
//! `loop { switch (pc) { ... } }` dispatcher, every local inside the loop collapses to `[0, 0]`,
//! preventing coalescing and leaving 200–300+ scalar `var` locals that spill to local VRAM on
//! Turing/RDNA/Metal GPUs.
//!
//! This pass performs exact structured-CFG backward bitset liveness (`LocalBits`) across `Block`,
//! `If`, `Switch` (including `fall_through` and `loop { switch (pc) }` fixpoint up to 32
//! iterations), and `Loop` (`body`/`continuing`/`break_if`), matching `dead_stores.rs`'s sound
//! liveness rules:
//!
//! * Conservatively excludes escaped locals (pointers passed to `Call`, `Atomic`,
//!   `WorkGroupUniformLoad`, `RayQuery`, `Image*`, `Subgroup*`, `Cooperative*`, etc.), non-scalar
//!   locals, and any local with sub-accesses.
//! * Tracks both `Statement::Emit(Load(lv))` reads AND transitive `expr_reads` at statement
//!   consumers so hoisted `Load` expressions can never be clobbered before use.
//! * Records interference at every `Statement::Store(dst, ..)` (even dead stores) against all
//!   currently live locals, plus a full clique over `live_at_entry` so distinct live-in
//!   initializers/default-zeros never collide.
//! * Builds a compact symmetric bitset interference matrix (bounded at `N <= 512` candidates),
//!   greedily colors each same-type scalar group in descending interference-degree order, preserves
//!   the unique `live_at_entry` variable (if any) as each color class's canonical representative,
//!   remaps `Expression::LocalVariable` handles, and compacts `func.local_variables`.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashSet};

use naga::{
    Arena, AtomicFunction, Block, Expression, Function, GatherMode, Handle, LocalVariable,
    RayPipelineFunction, RayQueryFunction, Span, Statement, SwitchValue, Type, TypeInner,
    UniqueArena,
};

use super::ir_helpers::{compute_escaped_locals, compute_local_ptr_origins, visit_expr_children};

/// Maximum scalar candidate locals tracked by the bitset interference matrix (`512` bits = 8 `u64`
/// words per row -> `<= 32 KiB` matrix in L1 cache).
const MAX_COLORING_LOCALS: usize = 512;

/// Maximum monotone backward fixpoint iterations for a top-level loop (e.g. `loop { switch }`).
const MAX_OUTER_LOOP_LIVENESS_ITERS: usize = 32;

/// Maximum monotone backward fixpoint iterations for nested inner loops before falling back
/// conservatively to marking every candidate read inside the loop as live across iterations.
const MAX_INNER_LOOP_LIVENESS_ITERS: usize = 16;

/// Sanitized counters for [`coalesce_cfg_non_interfering_locals`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CfgCoalesceStats {
    /// Number of scalar `LocalVariable`s merged into another same-type local.
    pub locals_coalesced: usize,
    /// Number of non-escaped scalar candidate locals analyzed.
    pub candidates_analyzed: usize,
    /// Number of distinct colors (surviving scalar slots) assigned across coalesced type groups.
    pub colors_assigned: usize,
}

impl CfgCoalesceStats {
    pub const fn is_zero(&self) -> bool {
        self.locals_coalesced == 0
    }
}

/// Compact bitset over candidate indices `0..n_cands`.
#[derive(Clone, PartialEq, Eq)]
struct LocalBits {
    words: Vec<u64>,
}

impl LocalBits {
    #[inline]
    fn new(num_words: usize) -> Self {
        Self {
            words: vec![0u64; num_words],
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.words.fill(0);
    }

    #[inline]
    fn copy_from(&mut self, other: &Self) {
        self.words.copy_from_slice(&other.words);
    }

    #[inline]
    fn fill_all(&mut self, n_cands: usize) {
        self.words.fill(u64::MAX);
        let rem = n_cands & 63;
        if rem != 0
            && let Some(last) = self.words.last_mut()
        {
            *last = (1u64 << rem) - 1;
        }
    }

    #[inline]
    fn insert(&mut self, idx: usize) {
        self.words[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline]
    fn remove(&mut self, idx: usize) {
        self.words[idx >> 6] &= !(1u64 << (idx & 63));
    }

    #[inline]
    fn contains(&self, idx: usize) -> bool {
        (self.words[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    /// `self |= other`; returns `true` iff any bit changed from `0` to `1`.
    #[inline]
    fn union_with(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (dst, &src) in self.words.iter_mut().zip(&other.words) {
            let next = *dst | src;
            if next != *dst {
                *dst = next;
                changed = true;
            }
        }
        changed
    }

    #[inline]
    fn union_slice(&mut self, src: &[u64]) {
        for (dst, &s) in self.words.iter_mut().zip(src) {
            *dst |= s;
        }
    }

    fn for_each(&self, mut f: impl FnMut(usize)) {
        for (wi, &word) in self.words.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                f((wi << 6) + w.trailing_zeros() as usize);
                w &= w - 1;
            }
        }
    }
}

#[inline]
fn slice_intersects(a: &[u64], b: &[u64]) -> bool {
    a.iter().zip(b).any(|(&x, &y)| (x & y) != 0)
}

#[inline]
fn popcount_intersection(a: &[u64], b: &[u64]) -> u32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x & y).count_ones())
        .sum()
}

#[inline]
fn or_into_row(adj: &mut [u64], num_words: usize, row_idx: usize, bits: &[u64]) {
    let start = row_idx * num_words;
    let row = &mut adj[start..start + num_words];
    for (dst, &src) in row.iter_mut().zip(bits) {
        *dst |= src;
    }
}

/// Mark every `LocalVariable` that is actually loaded or stored anywhere in `block`.
fn mark_used_locals_in_block(
    block: &Block,
    exprs: &Arena<Expression>,
    local_origins: &[Option<Handle<LocalVariable>>],
    used: &mut [bool],
) {
    for stmt in block.iter() {
        match stmt {
            Statement::Emit(range) => {
                for h in range.clone() {
                    if let Ok(Expression::Load { pointer }) = exprs.try_get(h)
                        && let Some(lv) = local_origins[pointer.index()]
                    {
                        used[lv.index()] = true;
                    }
                }
            }
            Statement::Store { pointer, .. } => {
                if let Some(lv) = local_origins[pointer.index()] {
                    used[lv.index()] = true;
                }
            }
            Statement::Block(inner) => {
                mark_used_locals_in_block(inner, exprs, local_origins, used);
            }
            Statement::If { accept, reject, .. } => {
                mark_used_locals_in_block(accept, exprs, local_origins, used);
                mark_used_locals_in_block(reject, exprs, local_origins, used);
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    mark_used_locals_in_block(&c.body, exprs, local_origins, used);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                mark_used_locals_in_block(body, exprs, local_origins, used);
                mark_used_locals_in_block(continuing, exprs, local_origins, used);
            }
            _ => {}
        }
    }
}

/// Visit every direct expression operand of a non-control-flow, non-Store, non-Emit statement.
fn visit_other_stmt_exprs(stmt: &Statement, mut f: impl FnMut(Handle<Expression>)) {
    match stmt {
        Statement::ImageStore {
            image,
            coordinate,
            array_index,
            value,
        }
        | Statement::ImageAtomic {
            image,
            coordinate,
            array_index,
            value,
            ..
        } => {
            f(*image);
            f(*coordinate);
            if let Some(a) = array_index {
                f(*a);
            }
            f(*value);
        }
        Statement::Atomic {
            pointer,
            fun,
            value,
            ..
        } => {
            f(*pointer);
            if let AtomicFunction::Exchange { compare: Some(c) } = fun {
                f(*c);
            }
            f(*value);
        }
        Statement::WorkGroupUniformLoad { pointer, .. } => {
            f(*pointer);
        }
        Statement::Call { arguments, .. } => {
            for &arg in arguments {
                f(arg);
            }
        }
        Statement::RayQuery { query, fun } => {
            f(*query);
            match fun {
                RayQueryFunction::Initialize {
                    acceleration_structure,
                    descriptor,
                } => {
                    f(*acceleration_structure);
                    f(*descriptor);
                }
                RayQueryFunction::GenerateIntersection { hit_t } => {
                    f(*hit_t);
                }
                RayQueryFunction::Proceed { .. }
                | RayQueryFunction::ConfirmIntersection
                | RayQueryFunction::Terminate => {}
            }
        }
        Statement::SubgroupBallot { predicate, .. } => {
            if let Some(p) = predicate {
                f(*p);
            }
        }
        Statement::SubgroupCollectiveOperation { argument, .. } => {
            f(*argument);
        }
        Statement::SubgroupGather { mode, argument, .. } => {
            f(*argument);
            match mode {
                GatherMode::Broadcast(i)
                | GatherMode::Shuffle(i)
                | GatherMode::ShuffleDown(i)
                | GatherMode::ShuffleUp(i)
                | GatherMode::ShuffleXor(i)
                | GatherMode::QuadBroadcast(i) => f(*i),
                GatherMode::BroadcastFirst | GatherMode::QuadSwap(_) => {}
            }
        }
        Statement::CooperativeStore { target, data } => {
            f(*target);
            f(data.pointer);
            f(data.stride);
        }
        Statement::RayPipelineFunction(RayPipelineFunction::TraceRay {
            acceleration_structure,
            descriptor,
            payload,
        }) => {
            f(*acceleration_structure);
            f(*descriptor);
            f(*payload);
        }
        Statement::Emit(_)
        | Statement::Block(_)
        | Statement::If { .. }
        | Statement::Switch { .. }
        | Statement::Loop { .. }
        | Statement::Break
        | Statement::Continue
        | Statement::Return { .. }
        | Statement::Kill
        | Statement::ControlBarrier(_)
        | Statement::MemoryBarrier(_)
        | Statement::Store { .. } => {}
    }
}

struct CfgLivenessCtx<'a> {
    func: &'a Function,
    local_origins: &'a [Option<Handle<LocalVariable>>],
    cand_of_local: &'a [Option<usize>],
    expr_reads: &'a [u64],
    n_cands: usize,
    num_words: usize,
}

impl CfgLivenessCtx<'_> {
    #[inline]
    fn cand_of_ptr(&self, ptr: Handle<Expression>) -> Option<usize> {
        self.local_origins[ptr.index()].and_then(|lv| self.cand_of_local[lv.index()])
    }

    #[inline]
    fn mark_expr_reads(&self, h: Handle<Expression>, live: &mut LocalBits) {
        let off = h.index() * self.num_words;
        live.union_slice(&self.expr_reads[off..off + self.num_words]);
    }

    /// Collect every candidate local read anywhere inside `block` (conservative fallback when a
    /// loop's backward fixpoint reaches its iteration budget).
    fn collect_all_reads_in_block(&self, block: &Block, out: &mut LocalBits) {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        if let Ok(Expression::Load { pointer }) = self.func.expressions.try_get(h)
                            && let Some(cid) = self.cand_of_ptr(*pointer)
                        {
                            out.insert(cid);
                        }
                    }
                }
                Statement::Store { pointer, value } => {
                    self.mark_expr_reads(*pointer, out);
                    self.mark_expr_reads(*value, out);
                }
                Statement::Return { value } => {
                    if let Some(v) = value {
                        self.mark_expr_reads(*v, out);
                    }
                }
                Statement::Block(inner) => self.collect_all_reads_in_block(inner, out),
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    self.mark_expr_reads(*condition, out);
                    self.collect_all_reads_in_block(accept, out);
                    self.collect_all_reads_in_block(reject, out);
                }
                Statement::Switch { selector, cases } => {
                    self.mark_expr_reads(*selector, out);
                    for c in cases {
                        self.collect_all_reads_in_block(&c.body, out);
                    }
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    if let Some(cond) = break_if {
                        self.mark_expr_reads(*cond, out);
                    }
                    self.collect_all_reads_in_block(body, out);
                    self.collect_all_reads_in_block(continuing, out);
                }
                other => {
                    visit_other_stmt_exprs(other, |h| self.mark_expr_reads(h, out));
                }
            }
        }
    }

    /// Compute `(live_body_entry, live_cont_entry)` for a `Loop` via monotone backward fixpoint
    /// iteration (analysis-only; never mutates `adj`).
    fn compute_loop_fixpoint(
        &self,
        body: &Block,
        continuing: &Block,
        break_if: Option<Handle<Expression>>,
        live_after_loop: &LocalBits,
        loop_depth: usize,
    ) -> (LocalBits, LocalBits) {
        // A one-shot loop (empty `continuing`, no `break_if`, no direct `Continue`, body
        // unconditionally exits) has no back edge, so 1 backward pass is exact — eliminating
        // `O(2^D)` blowup and `MAX_INNER_LOOP_LIVENESS_ITERS` conservative all-interfere
        // fallbacks on nested `#3253` breakable ladders.
        if super::oneshot_loop_opt::is_one_shot_loop(body, continuing, break_if) {
            let live_cont_entry = LocalBits::new(self.num_words);
            let mut live_body_entry = LocalBits::new(self.num_words);
            self.walk_block(
                body,
                &mut live_body_entry,
                Some(live_after_loop),
                Some(&live_cont_entry),
                loop_depth + 1,
                None,
            );
            return (live_body_entry, live_cont_entry);
        }

        let max_iters = if loop_depth == 0 {
            MAX_OUTER_LOOP_LIVENESS_ITERS
        } else {
            MAX_INNER_LOOP_LIVENESS_ITERS
        };
        let mut live_body_entry = LocalBits::new(self.num_words);
        let mut live_cont_entry = LocalBits::new(self.num_words);

        for _ in 0..max_iters {
            let mut cont_live = live_body_entry.clone();
            if let Some(cond) = break_if {
                cont_live.union_with(live_after_loop);
                self.mark_expr_reads(cond, &mut cont_live);
            }
            self.walk_block(
                continuing,
                &mut cont_live,
                Some(live_after_loop),
                None,
                loop_depth + 1,
                None,
            );

            let mut body_live = cont_live.clone();
            self.walk_block(
                body,
                &mut body_live,
                Some(live_after_loop),
                Some(&cont_live),
                loop_depth + 1,
                None,
            );

            let changed_cont = live_cont_entry.union_with(&cont_live);
            let changed_body = live_body_entry.union_with(&body_live);
            if !changed_cont && !changed_body {
                return (live_body_entry, live_cont_entry);
            }
        }

        // Conservative fallback: mark every candidate read anywhere in the loop as live across
        // iterations (always sound, never causes false coalescing).
        let mut fallback = live_after_loop.clone();
        if let Some(cond) = break_if {
            self.mark_expr_reads(cond, &mut fallback);
        }
        self.collect_all_reads_in_block(body, &mut fallback);
        self.collect_all_reads_in_block(continuing, &mut fallback);
        live_cont_entry.union_with(&fallback);
        live_body_entry.union_with(&fallback);
        (live_body_entry, live_cont_entry)
    }

    /// Backward liveness walk over `block`. When `adj` is `Some`, also records interference edges
    /// for every `Statement::Store` to a candidate local against `live_after`.
    fn walk_block(
        &self,
        block: &Block,
        live: &mut LocalBits,
        break_live: Option<&LocalBits>,
        continue_live: Option<&LocalBits>,
        loop_depth: usize,
        mut adj: Option<&mut [u64]>,
    ) {
        for stmt in block.iter().rev() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        if let Ok(Expression::Load { pointer }) = self.func.expressions.try_get(h)
                            && let Some(cid) = self.cand_of_ptr(*pointer)
                        {
                            live.insert(cid);
                        }
                    }
                }
                Statement::Store { pointer, value } => {
                    if let Expression::LocalVariable(lv) = self.func.expressions[*pointer]
                        && let Some(cid) = self.cand_of_local[lv.index()]
                    {
                        // Every store (even a dead store!) writes `cid`, so `cid` interferes with
                        // every variable live immediately after this store.
                        if let Some(adj_buf) = adj.as_deref_mut() {
                            or_into_row(adj_buf, self.num_words, cid, &live.words);
                        }
                        live.remove(cid);
                        self.mark_expr_reads(*value, live);
                    } else {
                        self.mark_expr_reads(*pointer, live);
                        self.mark_expr_reads(*value, live);
                    }
                }
                Statement::Return { value } => {
                    live.clear();
                    if let Some(v) = value {
                        self.mark_expr_reads(*v, live);
                    }
                }
                Statement::Break => {
                    if let Some(bl) = break_live {
                        live.copy_from(bl);
                    } else {
                        live.fill_all(self.n_cands);
                    }
                }
                Statement::Continue => {
                    if let Some(cl) = continue_live {
                        live.copy_from(cl);
                    } else {
                        live.fill_all(self.n_cands);
                    }
                }
                Statement::Block(inner) => {
                    self.walk_block(
                        inner,
                        live,
                        break_live,
                        continue_live,
                        loop_depth,
                        adj.as_deref_mut(),
                    );
                }
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    let mut live_accept = live.clone();
                    let mut live_reject = live.clone();
                    self.walk_block(
                        accept,
                        &mut live_accept,
                        break_live,
                        continue_live,
                        loop_depth,
                        adj.as_deref_mut(),
                    );
                    self.walk_block(
                        reject,
                        &mut live_reject,
                        break_live,
                        continue_live,
                        loop_depth,
                        adj.as_deref_mut(),
                    );
                    live_accept.union_with(&live_reject);
                    self.mark_expr_reads(*condition, &mut live_accept);
                    *live = live_accept;
                }
                Statement::Switch { selector, cases } => {
                    let live_after = live.clone();
                    let has_default = cases
                        .iter()
                        .any(|c| matches!(c.value, SwitchValue::Default));
                    let mut joined = if has_default {
                        LocalBits::new(self.num_words)
                    } else {
                        live_after.clone()
                    };
                    let mut next_case_entry = live_after.clone();
                    for (idx, case) in cases.iter().enumerate().rev() {
                        let mut case_live = if case.fall_through && idx + 1 < cases.len() {
                            next_case_entry.clone()
                        } else {
                            live_after.clone()
                        };
                        self.walk_block(
                            &case.body,
                            &mut case_live,
                            Some(&live_after),
                            continue_live,
                            loop_depth,
                            adj.as_deref_mut(),
                        );
                        joined.union_with(&case_live);
                        next_case_entry = case_live;
                    }
                    self.mark_expr_reads(*selector, &mut joined);
                    *live = joined;
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    let live_after = live.clone();
                    if super::oneshot_loop_opt::is_one_shot_loop(body, continuing, *break_if) {
                        // One-shot loop has no back edge and empty `continuing`: a single
                        // backward walk computes exact liveness and interference in strictly
                        // linear `O(D)` time across nested breakable ladders.
                        let empty_cont = LocalBits::new(self.num_words);
                        let mut body_live = LocalBits::new(self.num_words);
                        self.walk_block(
                            body,
                            &mut body_live,
                            Some(&live_after),
                            Some(&empty_cont),
                            loop_depth + 1,
                            adj.as_deref_mut(),
                        );
                        *live = body_live;
                    } else {
                        let (live_body_entry, live_cont_entry) = self.compute_loop_fixpoint(
                            body,
                            continuing,
                            *break_if,
                            &live_after,
                            loop_depth,
                        );
                        if let Some(adj_buf) = adj.as_deref_mut() {
                            let mut cont_live = live_body_entry.clone();
                            if let Some(cond) = *break_if {
                                cont_live.union_with(&live_after);
                                self.mark_expr_reads(cond, &mut cont_live);
                            }
                            self.walk_block(
                                continuing,
                                &mut cont_live,
                                Some(&live_after),
                                None,
                                loop_depth + 1,
                                Some(adj_buf),
                            );

                            let mut body_live = live_cont_entry.clone();
                            self.walk_block(
                                body,
                                &mut body_live,
                                Some(&live_after),
                                Some(&live_cont_entry),
                                loop_depth + 1,
                                Some(adj_buf),
                            );
                        }
                        *live = live_body_entry;
                    }
                }
                // `Kill` (WGSL `discard`) demotes to helper invocation and may continue executing
                // subsequent statements; conservatively keep `live` intact (matching `dead_stores`).
                Statement::Kill
                | Statement::ControlBarrier(_)
                | Statement::MemoryBarrier(_) => {}
                other => {
                    visit_other_stmt_exprs(other, |h| self.mark_expr_reads(h, live));
                }
            }
        }
    }
}

/// Coalesce non-interfering same-type scalar `LocalVariable`s across structured control flow
/// (`Block`, `If`, `Switch`, `Loop`, including `loop { switch (pc) }`) via exact backward
/// bitset liveness and greedy descending-degree interference graph coloring.
pub(super) fn coalesce_cfg_non_interfering_locals(
    types: &UniqueArena<Type>,
    func: &mut Function,
) -> CfgCoalesceStats {
    let n_locals = func.local_variables.len();
    let n_exprs = func.expressions.len();
    if n_locals < 2 || n_exprs == 0 || func.body.is_empty() {
        return CfgCoalesceStats::default();
    }

    let local_origins = compute_local_ptr_origins(func);
    let escaped: HashSet<Handle<LocalVariable>> = compute_escaped_locals(func, &local_origins);

    // Exclude any local accessed through `Access`/`AccessIndex` (defensive against non-whole ops).
    let mut has_sub_access = vec![false; n_locals];
    for (h, expr) in func.expressions.iter() {
        if matches!(
            expr,
            Expression::Access { .. } | Expression::AccessIndex { .. }
        ) && let Some(lv) = local_origins[h.index()]
        {
            has_sub_access[lv.index()] = true;
        }
    }

    // Track which locals actually appear in `func.body`.
    let mut used_in_body = vec![false; n_locals];
    mark_used_locals_in_block(&func.body, &func.expressions, &local_origins, &mut used_in_body);

    // Select up to `MAX_COLORING_LOCALS` non-escaped scalar candidates.
    // Keep dedicated dispatcher/watchdog control-flow locals (`_pg6_pc*`, `_pg6_loop*`,
    // `_pg6_iter*`) unmerged so they remain clean scalar CF state for multi-pass structuring,
    // subgroup lockstep (`subgroupMin`), and hardware SGPR allocation.
    let mut cand_locals: Vec<Handle<LocalVariable>> = Vec::new();
    let mut cand_of_local: Vec<Option<usize>> = vec![None; n_locals];
    let mut by_type: BTreeMap<usize, Vec<usize>> = BTreeMap::new();

    for (lv, local) in func.local_variables.iter() {
        let idx = lv.index();
        let is_cf_state = local.name.as_deref().is_some_and(|n| {
            n.starts_with("_pg6_pc") || n.starts_with("_pg6_loop") || n.starts_with("_pg6_iter")
        });
        if is_cf_state
            || escaped.contains(&lv)
            || has_sub_access[idx]
            || !used_in_body[idx]
            || !matches!(types[local.ty].inner, TypeInner::Scalar(_))
        {
            continue;
        }
        if cand_locals.len() >= MAX_COLORING_LOCALS {
            break;
        }
        let cid = cand_locals.len();
        cand_locals.push(lv);
        cand_of_local[idx] = Some(cid);
        by_type.entry(local.ty.index()).or_default().push(cid);
    }

    let n_cands = cand_locals.len();
    if n_cands < 2 || !by_type.values().any(|g| g.len() >= 2) {
        return CfgCoalesceStats::default();
    }

    let num_words = n_cands.div_ceil(64);

    // Precompute flat transitive `expr_reads` bitset table: `expr_reads[h]` contains every
    // candidate local read by `h` or any transitive child expression of `h`.
    let mut expr_reads = vec![0u64; n_exprs * num_words];
    for (h, expr) in func.expressions.iter() {
        let hi = h.index();
        let dst_off = hi * num_words;
        visit_expr_children(expr, |c| {
            let ci = c.index();
            if ci < hi {
                let src_off = ci * num_words;
                for w in 0..num_words {
                    expr_reads[dst_off + w] |= expr_reads[src_off + w];
                }
            }
        });
        if let Expression::Load { pointer } = expr
            && let Some(lv) = local_origins[pointer.index()]
            && let Some(cid) = cand_of_local[lv.index()]
        {
            expr_reads[dst_off + (cid >> 6)] |= 1u64 << (cid & 63);
        }
    }

    // Run exact structured-CFG backward liveness and build interference matrix `adj`.
    let mut adj = vec![0u64; n_cands * num_words];
    let mut live_at_entry = LocalBits::new(num_words);
    {
        let lctx = CfgLivenessCtx {
            func,
            local_origins: &local_origins,
            cand_of_local: &cand_of_local,
            expr_reads: &expr_reads,
            n_cands,
            num_words,
        };
        lctx.walk_block(&func.body, &mut live_at_entry, None, None, 0, Some(&mut adj));
    }

    // All variables live at function entry (reading their `init` or default-zero value) form a
    // clique in the interference graph so distinct initial values can never collide.
    live_at_entry.for_each(|u| {
        or_into_row(&mut adj, num_words, u, &live_at_entry.words);
    });

    // Symmetrize `adj` and clear diagonal self-edges.
    for i in 0..n_cands {
        let row_off = i * num_words;
        adj[row_off + (i >> 6)] &= !(1u64 << (i & 63));
        for w in 0..num_words {
            let mut bits = adj[row_off + w];
            while bits != 0 {
                let j = (w << 6) + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                adj[j * num_words + (i >> 6)] |= 1u64 << (i & 63);
            }
        }
    }

    // Greedy descending-degree graph coloring per scalar type group.
    let mut stats = CfgCoalesceStats {
        locals_coalesced: 0,
        candidates_analyzed: n_cands,
        colors_assigned: 0,
    };
    let mut remap_local: Vec<Handle<LocalVariable>> =
        func.local_variables.iter().map(|(h, _)| h).collect();
    let mut removed = vec![false; n_locals];

    for mut group in by_type.into_values() {
        if group.len() < 2 {
            continue;
        }
        let mut type_mask = LocalBits::new(num_words);
        for &u in &group {
            type_mask.insert(u);
        }
        let degrees: Vec<u32> = (0..n_cands)
            .map(|u| {
                let row = &adj[u * num_words..(u + 1) * num_words];
                popcount_intersection(row, &type_mask.words)
            })
            .collect();

        // Sort by descending same-type interference degree (deterministic tie-break by candidate id).
        group.sort_by_key(|&u| (Reverse(degrees[u]), u));

        let mut color_sets: Vec<LocalBits> = Vec::new();
        let mut color_members: Vec<Vec<usize>> = Vec::new();

        for &u in &group {
            let u_row = &adj[u * num_words..(u + 1) * num_words];
            let chosen = color_sets
                .iter()
                .position(|cset| !slice_intersects(u_row, &cset.words));
            match chosen {
                Some(c) => {
                    color_sets[c].insert(u);
                    color_members[c].push(u);
                }
                None => {
                    let mut cset = LocalBits::new(num_words);
                    cset.insert(u);
                    color_sets.push(cset);
                    color_members.push(vec![u]);
                }
            }
        }

        stats.colors_assigned += color_members.len();

        for members in color_members {
            if members.len() < 2 {
                continue;
            }
            // Because `live_at_entry` forms a clique in `adj`, at most one member of any color
            // class can be live at function entry. When present, it MUST be the canonical slot so
            // its `LocalVariable.init` (or default zero) is preserved verbatim.
            debug_assert!(
                members
                    .iter()
                    .filter(|&&m| live_at_entry.contains(m))
                    .count()
                    <= 1
            );
            let rep = members
                .iter()
                .copied()
                .find(|&m| live_at_entry.contains(m))
                .unwrap_or_else(|| *members.iter().min().unwrap());
            let rep_lv = cand_locals[rep];
            for &m in &members {
                if m != rep {
                    let old_lv = cand_locals[m];
                    remap_local[old_lv.index()] = rep_lv;
                    removed[old_lv.index()] = true;
                    stats.locals_coalesced += 1;
                }
            }
        }
    }

    if stats.locals_coalesced == 0 {
        return stats;
    }

    // Step 1: Remap all `Expression::LocalVariable` handles to their color-class representatives.
    for (_, expr) in func.expressions.iter_mut() {
        if let Expression::LocalVariable(ref mut lv) = *expr {
            *lv = remap_local[lv.index()];
        }
    }

    // Step 2: Compact `func.local_variables` and update surviving `Expression::LocalVariable`s.
    let mut new_locals: Arena<LocalVariable> = Arena::new();
    let mut compact_remap: Vec<Option<Handle<LocalVariable>>> = vec![None; n_locals];
    for (old_lv, var) in func.local_variables.iter() {
        if !removed[old_lv.index()] {
            compact_remap[old_lv.index()] = Some(new_locals.append(var.clone(), Span::UNDEFINED));
        }
    }
    for (_, expr) in func.expressions.iter_mut() {
        if let Expression::LocalVariable(ref mut lv) = *expr {
            *lv = compact_remap[lv.index()].expect("remapped local must survive compaction");
        }
    }
    func.local_variables = new_locals;

    stats
}
