//! Natural-loop extraction for `Switch`-dispatcher CFG structuring (`#2419`).
//!
//! Complements `dispatch_cfg.rs`'s strictly acyclic reductions by turning single-entry natural
//! loops inside barrier-free `loop { switch (pc) { ... } }` dispatchers into structured
//! `Statement::Loop` statements:
//!
//! 1. **Pattern 1 — Self-loop:**
//!    `case X` with `Cond { cond, accept_dst: X, reject_dst: Y }` (or swapped `accept_dst: Y,
//!    reject_dst: X`, where `X != Y` and `exit_pc != Some(X)`) is wrapped in a `Statement::Loop`
//!    preserving the dispatcher's watchdog guard (if present) and breaking on `!cond` (or `cond`),
//!    rewriting `X`'s transfer to `Uncond(Y)` and dropping `in_deg[X]` by 1.
//! 2. **Pattern 2 — 2-node natural loop:**
//!    `case H` with `Cond { cond, accept_dst: B, reject_dst: Exit }` (or swapped) where
//!    `in_deg[B] == 1`, `B != H`, `B != entry_pc`, `exit_pc != Some(B)`, and `B` transfers
//!    `Uncond(H)` is fused into a single `Statement::Loop` on `H` (`[watchdog]; H.body;
//!    if (break_cond) { break; }; B.body`), erasing `B`, rewriting `H` to `Uncond(Exit)`, and
//!    dropping `in_deg[H]` by 1.
//!
//! Once a loop's backedge is extracted, `in_deg[X]` / `in_deg[H]` drops from `2 -> 1`, allowing
//! `dispatch_cfg.rs`'s existing straight-line, hammock, diamond, early-return, and single-case
//! unwrapping passes to absorb the entire enclosing region (including nested natural loops).

use std::collections::HashMap;

use naga::{
    Arena, BinaryOperator, Block, Expression, Handle, Literal, Range, Span, Statement,
};

use super::IrOptStats;
use super::dispatch_cfg::{
    CaseNode, CaseTransfer, MAX_STRUCTURED_NESTING, WatchdogSpec, block_has_direct_break,
    block_has_direct_continue, emit_negated_cond,
};

/// Emit the dispatcher's monotonic watchdog guard at the top of an extracted `Statement::Loop`:
///
/// ```wgsl
/// if (watchdog >= limit) { break; }
/// watchdog = watchdog + 1u;
/// ```
///
/// Appends all pre-emitted expressions (`LocalVariable`, `Literal`) before emittable expressions
/// (`Load`, `Binary`) so every `Statement::Emit` range stays strictly contiguous and Naga-valid.
fn emit_watchdog_guard(
    dst: &mut Block,
    watchdog: WatchdogSpec,
    exprs: &mut Arena<Expression>,
) {
    let ptr = exprs.append(Expression::LocalVariable(watchdog.local), Span::UNDEFINED);
    let lim = exprs.append(
        Expression::Literal(Literal::U32(watchdog.limit)),
        Span::UNDEFINED,
    );
    let one = exprs.append(Expression::Literal(Literal::U32(1)), Span::UNDEFINED);

    let load = exprs.append(Expression::Load { pointer: ptr }, Span::UNDEFINED);
    let cmp = exprs.append(
        Expression::Binary {
            op: BinaryOperator::GreaterEqual,
            left: load,
            right: lim,
        },
        Span::UNDEFINED,
    );
    let inc = exprs.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: load,
            right: one,
        },
        Span::UNDEFINED,
    );

    dst.push(
        Statement::Emit(Range::new_from_bounds(load, cmp)),
        Span::UNDEFINED,
    );
    let mut brk = Block::with_capacity(1);
    brk.push(Statement::Break, Span::UNDEFINED);
    dst.push(
        Statement::If {
            condition: cmp,
            accept: brk,
            reject: Block::new(),
        },
        Span::UNDEFINED,
    );
    dst.push(
        Statement::Emit(Range::new_from_bounds(inc, inc)),
        Span::UNDEFINED,
    );
    dst.push(
        Statement::Store {
            pointer: ptr,
            value: inc,
        },
        Span::UNDEFINED,
    );
}

#[inline]
fn push_break_if(
    dst: &mut Block,
    cond: Handle<Expression>,
    break_when_true: bool,
    exprs: &mut Arena<Expression>,
) {
    let break_cond = if break_when_true {
        cond
    } else {
        emit_negated_cond(cond, dst, exprs)
    };
    let mut brk = Block::with_capacity(1);
    brk.push(Statement::Break, Span::UNDEFINED);
    dst.push(
        Statement::If {
            condition: break_cond,
            accept: brk,
            reject: Block::new(),
        },
        Span::UNDEFINED,
    );
}

#[inline]
fn dec_in_deg(in_deg: &mut HashMap<u32, usize>, k: u32, amt: usize) {
    if let Some(v) = in_deg.get_mut(&k) {
        *v = v.saturating_sub(amt);
    }
}

/// Pattern 1: Self-loop extraction on case `u`.
///
/// Matches `u -> Cond { cond, accept_dst: u, reject_dst: y }` (or swapped) where `y != u`,
/// `exit_pc != Some(u)`, `u.nest_depth < MAX_STRUCTURED_NESTING`, and `u.body` has no uncaptured
/// direct `Break` or `Continue`.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_extract_self_loop(
    u: u32,
    cond: Handle<Expression>,
    accept_dst: u32,
    reject_dst: u32,
    exit_pc: Option<u32>,
    watchdog: Option<WatchdogSpec>,
    nodes: &mut HashMap<u32, CaseNode>,
    in_deg: &mut HashMap<u32, usize>,
    exprs: &mut Arena<Expression>,
    stats: &mut IrOptStats,
) -> bool {
    if accept_dst == reject_dst || exit_pc == Some(u) {
        return false;
    }
    let (exit_dst, break_when_true) = if accept_dst == u {
        (reject_dst, false)
    } else if reject_dst == u {
        (accept_dst, true)
    } else {
        return false;
    };

    let Some(u_node) = nodes.get(&u) else {
        return false;
    };
    if u_node.nest_depth >= MAX_STRUCTURED_NESTING
        || block_has_direct_break(&u_node.body)
        || block_has_direct_continue(&u_node.body)
    {
        return false;
    }

    dec_in_deg(in_deg, u, 1);
    let u_node = nodes.get_mut(&u).unwrap();
    let old_body = std::mem::replace(&mut u_node.body, Block::with_capacity(1));
    let old_depth = u_node.nest_depth;

    let mut loop_body = Block::with_capacity(old_body.len() + 6);
    if let Some(w) = watchdog {
        emit_watchdog_guard(&mut loop_body, w, exprs);
    }
    for (st, sp) in old_body.span_into_iter() {
        loop_body.push(st, sp);
    }
    push_break_if(&mut loop_body, cond, break_when_true, exprs);

    u_node.body.push(
        Statement::Loop {
            body: loop_body,
            continuing: Block::new(),
            break_if: None,
        },
        Span::UNDEFINED,
    );
    u_node.transfer = CaseTransfer::Uncond(exit_dst);
    u_node.nest_depth = 1 + old_depth.max(1);
    u_node.modified = true;
    u_node.orig_body = None;
    stats.dead_branches_folded += 1;
    true
}

/// Pattern 2: 2-node natural loop extraction on header `h`.
///
/// Matches `h -> Cond { cond, accept_dst: b, reject_dst: exit_dst }` (or swapped) where
/// `b != h`, `b != entry_pc`, `exit_pc != Some(h)`, `exit_pc != Some(b)`, `in_deg[b] == 1`,
/// `b.transfer == Uncond(h)`, nesting depth stays within `MAX_STRUCTURED_NESTING`, and neither
/// `h.body` nor `b.body` contains an uncaptured direct `Break` or `Continue`.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_extract_two_node_loop(
    h: u32,
    cond: Handle<Expression>,
    accept_dst: u32,
    reject_dst: u32,
    entry_pc: u32,
    exit_pc: Option<u32>,
    watchdog: Option<WatchdogSpec>,
    nodes: &mut HashMap<u32, CaseNode>,
    in_deg: &mut HashMap<u32, usize>,
    exprs: &mut Arena<Expression>,
    stats: &mut IrOptStats,
) -> bool {
    if accept_dst == reject_dst || accept_dst == h || reject_dst == h || exit_pc == Some(h) {
        return false;
    }

    let Some(h_node) = nodes.get(&h) else {
        return false;
    };
    if h_node.nest_depth >= MAX_STRUCTURED_NESTING
        || block_has_direct_break(&h_node.body)
        || block_has_direct_continue(&h_node.body)
    {
        return false;
    }

    let candidates = [(accept_dst, reject_dst, false), (reject_dst, accept_dst, true)];
    let mut chosen: Option<(u32, u32, bool)> = None;
    for (b_id, exit_dst, break_when_true) in candidates {
        if b_id == h
            || b_id == entry_pc
            || exit_pc == Some(b_id)
            || in_deg.get(&b_id).copied().unwrap_or(0) != 1
        {
            continue;
        }
        if let Some(b_node) = nodes.get(&b_id)
            && matches!(b_node.transfer, CaseTransfer::Uncond(dst) if dst == h)
            && b_node.nest_depth < MAX_STRUCTURED_NESTING
            && !block_has_direct_break(&b_node.body)
            && !block_has_direct_continue(&b_node.body)
        {
            chosen = Some((b_id, exit_dst, break_when_true));
            break;
        }
    }

    let Some((b_id, exit_dst, break_when_true)) = chosen else {
        return false;
    };

    let b_node = nodes.remove(&b_id).unwrap();
    dec_in_deg(in_deg, b_id, 1);
    dec_in_deg(in_deg, h, 1);

    let h_node = nodes.get_mut(&h).unwrap();
    let old_h_body = std::mem::replace(&mut h_node.body, Block::with_capacity(1));
    let old_h_depth = h_node.nest_depth;

    let mut loop_body = Block::with_capacity(old_h_body.len() + b_node.body.len() + 6);
    if let Some(w) = watchdog {
        emit_watchdog_guard(&mut loop_body, w, exprs);
    }
    for (st, sp) in old_h_body.span_into_iter() {
        loop_body.push(st, sp);
    }
    push_break_if(&mut loop_body, cond, break_when_true, exprs);
    for (st, sp) in b_node.body.span_into_iter() {
        loop_body.push(st, sp);
    }

    h_node.body.push(
        Statement::Loop {
            body: loop_body,
            continuing: Block::new(),
            break_if: None,
        },
        Span::UNDEFINED,
    );
    h_node.transfer = CaseTransfer::Uncond(exit_dst);
    h_node.nest_depth = 1 + old_h_depth.max(b_node.nest_depth).max(1);
    h_node.modified = true;
    h_node.orig_body = None;
    stats.dead_branches_folded += 2;
    true
}
