//! Structured-CFG Dead Store Elimination (DSE) for non-escaped `LocalVariable`s.
//!
//! Performs exact backward liveness analysis over Naga's structured `Block` AST (`Block`, `If`,
//! `Switch` with `fall_through`, `Loop` with bounded monotone fixpoint over `body`/`continuing`/
//! `break_if`, `Break`, `Continue`, `Return`, `Kill`) and removes `Statement::Store` writes to
//! non-escaped locals that are never read before being overwritten or exiting the function.
//!
//! Safety invariants:
//! * Escaped locals (pointers passed to `Call`, `Atomic`, `WorkGroupUniformLoad`, `RayQuery`,
//!   `RayPipelineFunction`, `Cooperative*`, etc.) are NEVER killed or eliminated.
//! * Global stores, atomics, barriers, calls, texture ops, and `Emit` statements are NEVER
//!   removed by this pass; only dead `Statement::Store` writes to non-escaped locals are dropped.
//!   Subsequent `compact_live_expressions_and_emits` trims any pure expressions and unreferenced
//!   non-escaped local `Load`s that fed only the eliminated stores.

use std::collections::HashSet;

use naga::{Block, Expression, Function, Handle, LocalVariable, Span, Statement, SwitchValue};

use super::IrOptStats;
use super::ir_helpers::{compute_escaped_locals, compute_local_ptr_origins};

/// Maximum monotone fixpoint iterations per `Loop` before falling back conservatively to marking
/// every non-escaped local read anywhere inside the loop as live across iterations.
const MAX_LOOP_LIVENESS_ITERS: usize = 64;

/// Compact bitset over `Function::local_variables` indices (`0..num_locals`).
#[derive(Debug, Clone, PartialEq, Eq)]
struct LocalBits {
    words: Vec<u64>,
}

impl LocalBits {
    fn new(num_locals: usize) -> Self {
        Self {
            words: vec![0u64; num_locals.div_ceil(64)],
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.words.fill(0);
    }

    #[inline]
    fn insert(&mut self, lv: Handle<LocalVariable>) {
        let idx = lv.index();
        self.words[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline]
    fn remove(&mut self, lv: Handle<LocalVariable>) {
        let idx = lv.index();
        self.words[idx >> 6] &= !(1u64 << (idx & 63));
    }

    #[inline]
    fn contains(&self, lv: Handle<LocalVariable>) -> bool {
        let idx = lv.index();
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
}

struct DseContext<'a> {
    func: &'a Function,
    local_origins: &'a [Option<Handle<LocalVariable>>],
    escaped_locals: &'a HashSet<Handle<LocalVariable>>,
    num_locals: usize,
}

impl DseContext<'_> {
    #[inline]
    fn non_escaped_origin(&self, expr: Handle<Expression>) -> Option<Handle<LocalVariable>> {
        self.local_origins[expr.index()].filter(|lv| !self.escaped_locals.contains(lv))
    }

    /// Collect every non-escaped local read by any `Expression::Load` emitted in `block`
    /// (used only as a conservative fallback if a deeply nested loop exceeds the fixpoint cap).
    fn collect_all_reads_in_block(&self, block: &Block, out: &mut LocalBits) {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        if let Ok(Expression::Load { pointer }) = self.func.expressions.try_get(h)
                            && let Some(lv) = self.non_escaped_origin(*pointer)
                        {
                            out.insert(lv);
                        }
                    }
                }
                Statement::Block(inner) => self.collect_all_reads_in_block(inner, out),
                Statement::If { accept, reject, .. } => {
                    self.collect_all_reads_in_block(accept, out);
                    self.collect_all_reads_in_block(reject, out);
                }
                Statement::Switch { cases, .. } => {
                    for c in cases {
                        self.collect_all_reads_in_block(&c.body, out);
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    self.collect_all_reads_in_block(body, out);
                    self.collect_all_reads_in_block(continuing, out);
                }
                _ => {}
            }
        }
    }

    /// Compute `(live_body_entry, live_cont_entry)` for a `Loop { body, continuing, .. }` given
    /// `live_after_loop` using monotone backward fixpoint iteration (analysis-only).
    fn compute_loop_fixpoint(
        &self,
        body: &Block,
        continuing: &Block,
        has_break_if: bool,
        live_after_loop: &LocalBits,
    ) -> (LocalBits, LocalBits) {
        let mut live_body_entry = LocalBits::new(self.num_locals);
        let mut live_cont_entry = LocalBits::new(self.num_locals);
        // A one-shot loop (no `continue`, no `break_if`, body never reaches `continuing`) has no
        // back edge, so one backward pass is exact. Skipping the confirming second pass keeps
        // nests of such loops (multi-level exits from the CFG structurer) linear, not 2^depth.
        let one_shot =
            !has_break_if && !block_has_direct_continue(body) && block_never_falls_through(body);

        for _ in 0..MAX_LOOP_LIVENESS_ITERS {
            let mut cont_live = live_body_entry.clone();
            if has_break_if {
                cont_live.union_with(live_after_loop);
            }
            self.analyze_block(continuing, &mut cont_live, Some(live_after_loop), None);

            let mut body_live = cont_live.clone();
            self.analyze_block(body, &mut body_live, Some(live_after_loop), Some(&cont_live));

            let changed_cont = live_cont_entry.union_with(&cont_live);
            let changed_body = live_body_entry.union_with(&body_live);
            if one_shot || (!changed_cont && !changed_body) {
                return (live_body_entry, live_cont_entry);
            }
        }

        // Conservative fallback: mark every local read anywhere in `body` or `continuing` as live
        // across loop iterations (never unsound).
        let mut fallback = live_after_loop.clone();
        self.collect_all_reads_in_block(body, &mut fallback);
        self.collect_all_reads_in_block(continuing, &mut fallback);
        live_cont_entry.union_with(&fallback);
        live_body_entry.union_with(&fallback);
        (live_body_entry, live_cont_entry)
    }

    /// Analysis-only backward transfer over `block`, updating `live` from post-block to pre-block.
    fn analyze_block(
        &self,
        block: &Block,
        live: &mut LocalBits,
        break_live: Option<&LocalBits>,
        continue_live: Option<&LocalBits>,
    ) {
        for stmt in block.iter().rev() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        if let Ok(Expression::Load { pointer }) = self.func.expressions.try_get(h)
                            && let Some(lv) = self.non_escaped_origin(*pointer)
                        {
                            live.insert(lv);
                        }
                    }
                }
                Statement::Store { pointer, .. } => {
                    if let Expression::LocalVariable(lv) = self.func.expressions[*pointer]
                        && !self.escaped_locals.contains(&lv)
                    {
                        // Whole-local write kills prior value of `lv`.
                        live.remove(lv);
                    }
                }
                Statement::Return { .. } => {
                    // Nothing after `return` executes; any `Load`s feeding `Return.value` were
                    // emitted in preceding `Statement::Emit`s and will be marked when walking
                    // backward past them.
                    live.clear();
                }
                Statement::Break => {
                    if let Some(bl) = break_live {
                        *live = bl.clone();
                    } else {
                        // Defensive: unknown break target -> keep everything conservatively live.
                        self.mark_all_non_escaped_live(live);
                    }
                }
                Statement::Continue => {
                    if let Some(cl) = continue_live {
                        *live = cl.clone();
                    } else {
                        self.mark_all_non_escaped_live(live);
                    }
                }
                Statement::Block(inner) => {
                    self.analyze_block(inner, live, break_live, continue_live);
                }
                Statement::If { accept, reject, .. } => {
                    let mut live_accept = live.clone();
                    let mut live_reject = live.clone();
                    self.analyze_block(accept, &mut live_accept, break_live, continue_live);
                    self.analyze_block(reject, &mut live_reject, break_live, continue_live);
                    live_accept.union_with(&live_reject);
                    *live = live_accept;
                }
                Statement::Switch { cases, .. } => {
                    let live_after = live.clone();
                    let has_default = cases.iter().any(|c| matches!(c.value, SwitchValue::Default));
                    let mut joined = if has_default {
                        LocalBits::new(self.num_locals)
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
                        self.analyze_block(&case.body, &mut case_live, Some(&live_after), continue_live);
                        joined.union_with(&case_live);
                        next_case_entry = case_live;
                    }
                    *live = joined;
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    let live_after = live.clone();
                    let (live_body_entry, _) = self.compute_loop_fixpoint(
                        body,
                        continuing,
                        break_if.is_some(),
                        &live_after,
                    );
                    *live = live_body_entry;
                }
                Statement::Kill
                | Statement::ImageStore { .. }
                | Statement::ImageAtomic { .. }
                | Statement::Atomic { .. }
                | Statement::WorkGroupUniformLoad { .. }
                | Statement::Call { .. }
                | Statement::RayQuery { .. }
                | Statement::RayPipelineFunction(_)
                | Statement::SubgroupBallot { .. }
                | Statement::SubgroupCollectiveOperation { .. }
                | Statement::SubgroupGather { .. }
                | Statement::CooperativeStore { .. }
                | Statement::ControlBarrier(_)
                | Statement::MemoryBarrier(_) => {}
            }
        }
    }

    fn mark_all_non_escaped_live(&self, live: &mut LocalBits) {
        for (lv, _) in self.func.local_variables.iter() {
            if !self.escaped_locals.contains(&lv) {
                live.insert(lv);
            }
        }
    }

    /// Rewrite `block` backward using exact liveness, dropping every dead `Statement::Store` to a
    /// non-escaped `LocalVariable` (whole or partial when the local is completely dead after).
    fn rewrite_block(
        &self,
        block: &mut Block,
        live: &mut LocalBits,
        break_live: Option<&LocalBits>,
        continue_live: Option<&LocalBits>,
        stats: &mut IrOptStats,
    ) {
        let old_block = std::mem::replace(block, Block::new());
        let stmts: Vec<(Statement, Span)> = old_block.span_into_iter().collect();
        let mut kept_rev: Vec<(Statement, Span)> = Vec::with_capacity(stmts.len());

        for (stmt, span) in stmts.into_iter().rev() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        if let Ok(Expression::Load { pointer }) = self.func.expressions.try_get(h)
                            && let Some(lv) = self.non_escaped_origin(*pointer)
                        {
                            live.insert(lv);
                        }
                    }
                    kept_rev.push((Statement::Emit(range), span));
                }
                Statement::Store { pointer, value } => {
                    if let Some(lv) = self.non_escaped_origin(pointer) {
                        if !live.contains(lv) {
                            // Dead store: `lv` is never read after this point before overwrite/exit.
                            stats.dead_stores_eliminated += 1;
                            continue;
                        }
                        if matches!(self.func.expressions[pointer], Expression::LocalVariable(_)) {
                            // Whole-local write satisfies current liveness and kills prior stores.
                            live.remove(lv);
                        }
                    }
                    kept_rev.push((Statement::Store { pointer, value }, span));
                }
                Statement::Return { value } => {
                    live.clear();
                    kept_rev.push((Statement::Return { value }, span));
                }
                Statement::Break => {
                    if let Some(bl) = break_live {
                        *live = bl.clone();
                    } else {
                        self.mark_all_non_escaped_live(live);
                    }
                    kept_rev.push((Statement::Break, span));
                }
                Statement::Continue => {
                    if let Some(cl) = continue_live {
                        *live = cl.clone();
                    } else {
                        self.mark_all_non_escaped_live(live);
                    }
                    kept_rev.push((Statement::Continue, span));
                }
                Statement::Block(mut inner) => {
                    self.rewrite_block(&mut inner, live, break_live, continue_live, stats);
                    kept_rev.push((Statement::Block(inner), span));
                }
                Statement::If {
                    condition,
                    mut accept,
                    mut reject,
                } => {
                    let mut live_accept = live.clone();
                    let mut live_reject = live.clone();
                    self.rewrite_block(&mut accept, &mut live_accept, break_live, continue_live, stats);
                    self.rewrite_block(&mut reject, &mut live_reject, break_live, continue_live, stats);
                    live_accept.union_with(&live_reject);
                    *live = live_accept;
                    kept_rev.push((
                        Statement::If {
                            condition,
                            accept,
                            reject,
                        },
                        span,
                    ));
                }
                Statement::Switch {
                    selector,
                    mut cases,
                } => {
                    let live_after = live.clone();
                    let has_default = cases.iter().any(|c| matches!(c.value, SwitchValue::Default));
                    let mut joined = if has_default {
                        LocalBits::new(self.num_locals)
                    } else {
                        live_after.clone()
                    };
                    let mut next_case_entry = live_after.clone();
                    let num_cases = cases.len();
                    for idx in (0..num_cases).rev() {
                        let fall_through = cases[idx].fall_through;
                        let mut case_live = if fall_through && idx + 1 < num_cases {
                            next_case_entry.clone()
                        } else {
                            live_after.clone()
                        };
                        self.rewrite_block(
                            &mut cases[idx].body,
                            &mut case_live,
                            Some(&live_after),
                            continue_live,
                            stats,
                        );
                        joined.union_with(&case_live);
                        next_case_entry = case_live;
                    }
                    *live = joined;
                    kept_rev.push((Statement::Switch { selector, cases }, span));
                }
                Statement::Loop {
                    mut body,
                    mut continuing,
                    break_if,
                } => {
                    let live_after = live.clone();
                    let (live_body_entry, live_cont_entry) = self.compute_loop_fixpoint(
                        &body,
                        &continuing,
                        break_if.is_some(),
                        &live_after,
                    );

                    let mut cont_live = live_body_entry.clone();
                    if break_if.is_some() {
                        cont_live.union_with(&live_after);
                    }
                    self.rewrite_block(
                        &mut continuing,
                        &mut cont_live,
                        Some(&live_after),
                        None,
                        stats,
                    );

                    let mut body_live = live_cont_entry.clone();
                    self.rewrite_block(
                        &mut body,
                        &mut body_live,
                        Some(&live_after),
                        Some(&live_cont_entry),
                        stats,
                    );

                    *live = live_body_entry;
                    kept_rev.push((
                        Statement::Loop {
                            body,
                            continuing,
                            break_if,
                        },
                        span,
                    ));
                }
                other => {
                    kept_rev.push((other, span));
                }
            }
        }

        let mut new_block = Block::with_capacity(kept_rev.len());
        for (stmt, span) in kept_rev.into_iter().rev() {
            new_block.push(stmt, span);
        }
        *block = new_block;
    }
}

pub(super) fn eliminate_dead_stores(func: &mut Function, stats: &mut IrOptStats) {
    if func.local_variables.is_empty() || func.body.is_empty() {
        return;
    }

    let local_origins = compute_local_ptr_origins(func);
    let escaped_locals = compute_escaped_locals(func, &local_origins);
    let num_locals = func.local_variables.len();
    if escaped_locals.len() == num_locals {
        return;
    }

    // Temporarily move `func.body` out so `DseContext` can borrow `func` immutably while rewriting
    // the statement tree in place without cloning `func.expressions`.
    let mut body = std::mem::replace(&mut func.body, Block::new());
    {
        let dctx = DseContext {
            func,
            local_origins: &local_origins,
            escaped_locals: &escaped_locals,
            num_locals,
        };
        let mut live = LocalBits::new(num_locals);
        dctx.rewrite_block(&mut body, &mut live, None, None, stats);
    }
    func.body = body;
}

/// `true` iff `block` contains a `Continue` targeting the immediately enclosing `Loop`.
fn block_has_direct_continue(block: &Block) -> bool {
    block.iter().any(|stmt| match stmt {
        Statement::Continue => true,
        Statement::Block(inner) => block_has_direct_continue(inner),
        Statement::If { accept, reject, .. } => {
            block_has_direct_continue(accept) || block_has_direct_continue(reject)
        }
        Statement::Switch { cases, .. } => cases.iter().any(|c| block_has_direct_continue(&c.body)),
        _ => false,
    })
}

/// `true` iff control can never run off the end of `block`.
fn block_never_falls_through(block: &Block) -> bool {
    block.iter().any(|stmt| match stmt {
        Statement::Break | Statement::Continue | Statement::Return { .. } | Statement::Kill => true,
        Statement::Block(inner) => block_never_falls_through(inner),
        Statement::If { accept, reject, .. } => {
            block_never_falls_through(accept) && block_never_falls_through(reject)
        }
        _ => false,
    })
}

