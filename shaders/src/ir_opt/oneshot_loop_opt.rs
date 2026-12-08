#![forbid(unsafe_code)]

//! One-shot `Statement::Loop` detection and barrier-free structured unwrapping (`#3253`).
//!
//! Structured CFG lowering often emits single-iteration "breakable block" loops (`loop { ...;
//! break; }` with no `continuing` block, no `break_if`, and no direct `continue`) to represent
//! multi-exit or forward-branch regions. Treating these loops as general multi-iteration loops
//! causes:
//! 1. Exponential `O(2^D)` blowup and conservative all-interfere fallbacks in nested backward
//!    liveness passes (`cfg_coalesce`).
//! 2. Unprofitable LICM hoisting that saves zero dynamic work while extending VGPR live ranges.
//! 3. Extra `loop` scoping barriers that block downstream forwarding, CSE, and DSE.
//!
//! This module provides:
//! - [`is_one_shot_loop`]: exact, `O(local AST)` predicate for single-iteration loops with no
//!   reachable back edge.
//! - [`unwrap_one_shot_loops`]: semantics- and scope-preserving unwrapping of barrier-free
//!   one-shot loops with up to 3 top-level early-exit `If`s and/or a trailing dual-break `If`,
//!   strictly bounded to structured nesting depth `<= 16`.

use naga::{Arena, Block, Expression, Function, Handle, Span, Statement, SwitchCase, SwitchValue};

use super::ModuleContext;
use super::dispatch_cfg::block_has_barrier_or_uniform_op;

/// Maximum structured control-flow nesting depth (`Block`/`If`/`Switch`/`Loop`) permitted in any
/// rewritten output of [`unwrap_one_shot_loops`].
const MAX_UNWRAP_NESTING_DEPTH: usize = 16;

/// Maximum number of top-level early-exit `If { ..., Break }` statements unwrapped per one-shot
/// loop.
const MAX_EARLY_EXITS: usize = 3;

#[derive(Debug, Clone, Copy)]
struct SwitchBlockFlow {
    /// `true` if a path may execute a `Statement::Break` targeting the immediately enclosing
    /// `Switch` (reaching the statement after the `Switch` in the enclosing `Loop`).
    can_break_switch: bool,
    /// `true` if control may fall off the end of this block normally.
    can_fall_through: bool,
}

/// Returns `true` iff `block` contains a `Statement::Continue` targeting the immediately
/// enclosing `Loop` (recursing into `Block`, `If`, and `Switch`, but stopping at nested `Loop`s).
fn block_has_direct_continue(block: &Block) -> bool {
    block.iter().any(stmt_has_direct_continue)
}

fn stmt_has_direct_continue(stmt: &Statement) -> bool {
    match stmt {
        Statement::Continue => true,
        Statement::Block(inner) => block_has_direct_continue(inner),
        Statement::If { accept, reject, .. } => {
            block_has_direct_continue(accept) || block_has_direct_continue(reject)
        }
        Statement::Switch { cases, .. } => {
            cases.iter().any(|c| block_has_direct_continue(&c.body))
        }
        Statement::Loop { .. } => false,
        _ => false,
    }
}

/// Returns `true` iff `block` contains a `Statement::Break` targeting the immediately enclosing
/// `Loop` (recursing into `Block` and `If`, stopping at nested `Loop`s and `Switch`es).
fn block_has_direct_break(block: &Block) -> bool {
    slice_has_direct_break(block)
}

fn slice_has_direct_break(stmts: &[Statement]) -> bool {
    stmts.iter().any(stmt_has_direct_break)
}

fn stmt_has_direct_break(stmt: &Statement) -> bool {
    match stmt {
        Statement::Break => true,
        Statement::Block(inner) => block_has_direct_break(inner),
        Statement::If { accept, reject, .. } => {
            block_has_direct_break(accept) || block_has_direct_break(reject)
        }
        Statement::Loop { .. } | Statement::Switch { .. } => false,
        _ => false,
    }
}

/// Analyze control flow of a block inside a `Switch` arm (where `Statement::Break` exits the
/// `Switch`, NOT the enclosing `Loop`, and no direct `Continue` targeting the enclosing `Loop`
/// is present).
fn analyze_switch_block(block: &Block) -> SwitchBlockFlow {
    let mut can_break_switch = false;
    let mut can_fall_through = true;

    for stmt in block.iter() {
        if !can_fall_through {
            break;
        }
        match stmt {
            Statement::Return { .. } | Statement::Continue => {
                can_fall_through = false;
            }
            // Note: `Statement::Kill` (`discard;`) demotes the fragment invocation to a helper
            // lane in WGSL/RDNA2 rather than transferring control out of the block/loop (#3378).
            Statement::Break => {
                can_break_switch = true;
                can_fall_through = false;
            }
            Statement::Block(inner) => {
                let f = analyze_switch_block(inner);
                can_break_switch |= f.can_break_switch;
                can_fall_through = f.can_fall_through;
            }
            Statement::If { accept, reject, .. } => {
                let a = analyze_switch_block(accept);
                let r = analyze_switch_block(reject);
                can_break_switch |= a.can_break_switch || r.can_break_switch;
                can_fall_through = a.can_fall_through || r.can_fall_through;
            }
            Statement::Switch { cases, .. } => {
                // A `Break` inside a nested `Switch` only exits the nested `Switch`; it never
                // breaks the outer `Switch`. The nested `Switch` stops fall-through iff every
                // case unconditionally exits the enclosing `Loop`.
                if switch_unconditionally_exits_loop(cases) {
                    can_fall_through = false;
                }
            }
            Statement::Loop { .. } => {
                // Conservatively assume an inner loop may break and fall through.
            }
            _ => {}
        }
    }

    SwitchBlockFlow {
        can_break_switch,
        can_fall_through,
    }
}

/// Returns `true` iff an exhaustive `Switch` exits the enclosing `Loop` on every path (without
/// breaking out of the `Switch` or falling off the end of any case into code after the `Switch`).
fn switch_unconditionally_exits_loop(cases: &[SwitchCase]) -> bool {
    if !cases
        .iter()
        .any(|c| matches!(c.value, SwitchValue::Default))
    {
        return false;
    }

    let mut next_case_exits_loop = false;
    for (idx, case) in cases.iter().enumerate().rev() {
        let flow = analyze_switch_block(&case.body);
        if flow.can_break_switch {
            return false;
        }
        let this_exits = if flow.can_fall_through {
            case.fall_through && idx + 1 < cases.len() && next_case_exits_loop
        } else {
            true
        };
        if !this_exits {
            return false;
        }
        next_case_exits_loop = true;
    }
    true
}

/// Returns `true` iff control can never fall off the end of `block` to reach the enclosing
/// `Loop`'s back edge (assuming `block` has no direct `Statement::Continue`).
fn block_unconditionally_exits_loop(block: &Block) -> bool {
    for stmt in block.iter() {
        let exits = match stmt {
            // Do NOT treat `Statement::Kill` (`discard;`) as a loop exit: WGSL `discard;`
            // demotes the lane to a helper invocation and continues executing the loop (#3378).
            Statement::Break | Statement::Return { .. } => true,
            Statement::Block(inner) => block_unconditionally_exits_loop(inner),
            Statement::If { accept, reject, .. } => {
                block_unconditionally_exits_loop(accept) && block_unconditionally_exits_loop(reject)
            }
            Statement::Switch { cases, .. } => switch_unconditionally_exits_loop(cases),
            Statement::Loop { .. } => false,
            _ => false,
        };
        if exits {
            return true;
        }
    }
    false
}

/// Returns `true` iff `Statement::Loop { body, continuing, break_if }` is provably a one-shot
/// loop (executes at most one iteration with no reachable back edge):
/// - `continuing` is empty and `break_if` is `None`,
/// - `body` contains no direct `Statement::Continue` targeting this loop, and
/// - `body` unconditionally exits via `Break`, `Return`, or an exhaustive `If`/`Switch`
///   where every path exits the enclosing loop without falling through to the back edge.
pub(super) fn is_one_shot_loop(
    body: &Block,
    continuing: &Block,
    break_if: Option<Handle<Expression>>,
) -> bool {
    if !continuing.is_empty() || break_if.is_some() {
        return false;
    }
    !block_has_direct_continue(body) && block_unconditionally_exits_loop(body)
}

/// Returns `true` iff every path through `block` exits the function via `Statement::Return`
/// (strictly excluding `Break`, `Continue`, and `Kill`).
fn block_always_returns(block: &Block) -> bool {
    block.iter().any(stmt_always_returns)
}

fn stmt_always_returns(stmt: &Statement) -> bool {
    match stmt {
        Statement::Return { .. } => true,
        Statement::Block(inner) => block_always_returns(inner),
        Statement::If { accept, reject, .. } => {
            block_always_returns(accept) && block_always_returns(reject)
        }
        _ => false,
    }
}

/// Maximum structured control-flow nesting depth (`Block`/`If`/`Switch`/`Loop`) inside `stmts`.
fn slice_max_cf_depth(stmts: &[Statement]) -> usize {
    let mut max_d = 0usize;
    for stmt in stmts {
        let d = match stmt {
            Statement::Block(inner) => 1 + slice_max_cf_depth(inner),
            Statement::If { accept, reject, .. } => {
                1 + slice_max_cf_depth(accept).max(slice_max_cf_depth(reject))
            }
            Statement::Switch { cases, .. } => {
                1 + cases
                    .iter()
                    .map(|c| slice_max_cf_depth(&c.body))
                    .max()
                    .unwrap_or(0)
            }
            Statement::Loop {
                body, continuing, ..
            } => 1 + slice_max_cf_depth(body).max(slice_max_cf_depth(continuing)),
            _ => 0,
        };
        if d > max_d {
            max_d = d;
        }
    }
    max_d
}

#[derive(Debug, Clone, Copy)]
enum EarlyExitArm {
    /// `If { accept: [..., Break], reject: [] }`
    AcceptBreaks,
    /// `If { accept: [], reject: [..., Break] }`
    RejectBreaks,
}

#[derive(Debug, Clone, Copy)]
struct EarlyExitSite {
    stmt_idx: usize,
    arm: EarlyExitArm,
}

#[derive(Debug, Clone, Copy)]
enum TrailingArmKind {
    TrailingBreak,
    AlwaysReturns,
}

#[derive(Debug, Clone, Copy)]
enum TrailingExit {
    Break,
    Return,
    DualIf {
        accept_kind: TrailingArmKind,
        reject_kind: TrailingArmKind,
    },
}

struct UnwrapPlan {
    early_exits: Vec<EarlyExitSite>,
    trailing_exit: TrailingExit,
}

fn classify_trailing_arm(arm: &Block) -> Option<TrailingArmKind> {
    if !arm.is_empty()
        && matches!(arm[arm.len() - 1], Statement::Break)
        && !slice_has_direct_break(&arm[..arm.len() - 1])
    {
        Some(TrailingArmKind::TrailingBreak)
    } else if !block_has_direct_break(arm) && block_always_returns(arm) {
        Some(TrailingArmKind::AlwaysReturns)
    } else {
        None
    }
}

fn plan_one_shot_unwrap(
    ctx: &ModuleContext<'_>,
    exprs: &Arena<Expression>,
    body: &Block,
    continuing: &Block,
    break_if: Option<Handle<Expression>>,
    depth: usize,
) -> Option<UnwrapPlan> {
    if depth > MAX_UNWRAP_NESTING_DEPTH || body.is_empty() {
        return None;
    }
    if !is_one_shot_loop(body, continuing, break_if) {
        return None;
    }
    if block_has_barrier_or_uniform_op(body, exprs, ctx.func_has_barrier_or_uniform_op) {
        return None;
    }

    let n = body.len();
    let trailing_exit = match &body[n - 1] {
        Statement::Break => TrailingExit::Break,
        Statement::Return { .. } => TrailingExit::Return,
        Statement::If { accept, reject, .. } => {
            let accept_kind = classify_trailing_arm(accept)?;
            let reject_kind = classify_trailing_arm(reject)?;
            TrailingExit::DualIf {
                accept_kind,
                reject_kind,
            }
        }
        _ => return None,
    };

    let mut early_exits: Vec<EarlyExitSite> = Vec::new();
    for (idx, stmt) in body[..n - 1].iter().enumerate() {
        if !stmt_has_direct_break(stmt) {
            continue;
        }
        let Statement::If { accept, reject, .. } = stmt else {
            return None;
        };
        let arm = if reject.is_empty()
            && !accept.is_empty()
            && matches!(accept[accept.len() - 1], Statement::Break)
            && !slice_has_direct_break(&accept[..accept.len() - 1])
        {
            EarlyExitArm::AcceptBreaks
        } else if accept.is_empty()
            && !reject.is_empty()
            && matches!(reject[reject.len() - 1], Statement::Break)
            && !slice_has_direct_break(&reject[..reject.len() - 1])
        {
            EarlyExitArm::RejectBreaks
        } else {
            return None;
        };
        if early_exits.len() >= MAX_EARLY_EXITS {
            return None;
        }
        early_exits.push(EarlyExitSite { stmt_idx: idx, arm });
    }

    // Compute exact post-unwrap max CF depth and enforce `depth + new_cf_depth <= 16`.
    let last_seg_start = early_exits.last().map_or(0, |e| e.stmt_idx + 1);
    let mut cur_depth = slice_max_cf_depth(&body[last_seg_start..n - 1]);
    if let TrailingExit::DualIf {
        accept_kind,
        reject_kind,
    } = trailing_exit
        && let Statement::If { accept, reject, .. } = &body[n - 1]
    {
        let acc_len = match accept_kind {
            TrailingArmKind::TrailingBreak => accept.len() - 1,
            TrailingArmKind::AlwaysReturns => accept.len(),
        };
        let rej_len = match reject_kind {
            TrailingArmKind::TrailingBreak => reject.len() - 1,
            TrailingArmKind::AlwaysReturns => reject.len(),
        };
        let dual_depth =
            1 + slice_max_cf_depth(&accept[..acc_len]).max(slice_max_cf_depth(&reject[..rej_len]));
        cur_depth = cur_depth.max(dual_depth);
    }

    for pos in (0..early_exits.len()).rev() {
        let site = early_exits[pos];
        let prev_seg_start = if pos == 0 {
            0
        } else {
            early_exits[pos - 1].stmt_idx + 1
        };
        let exit_depth = match (&body[site.stmt_idx], site.arm) {
            (Statement::If { accept, .. }, EarlyExitArm::AcceptBreaks) => {
                slice_max_cf_depth(&accept[..accept.len() - 1])
            }
            (Statement::If { reject, .. }, EarlyExitArm::RejectBreaks) => {
                slice_max_cf_depth(&reject[..reject.len() - 1])
            }
            _ => unreachable!("verified EarlyExitSite must be Statement::If"),
        };
        let seg_depth = slice_max_cf_depth(&body[prev_seg_start..site.stmt_idx]);
        cur_depth = seg_depth.max(1 + exit_depth.max(cur_depth));
    }

    if depth + cur_depth > MAX_UNWRAP_NESTING_DEPTH {
        return None;
    }

    Some(UnwrapPlan {
        early_exits,
        trailing_exit,
    })
}

fn strip_trailing_break(block: Block) -> Block {
    let keep = block.len().saturating_sub(1);
    let mut out = Block::with_capacity(keep);
    for (stmt, span) in block.span_into_iter().take(keep) {
        out.push(stmt, span);
    }
    out
}

fn vec_to_block(stmts: Vec<(Statement, Span)>) -> Block {
    let mut out = Block::with_capacity(stmts.len());
    for (stmt, span) in stmts {
        out.push(stmt, span);
    }
    out
}

fn apply_one_shot_unwrap(body: Block, plan: UnwrapPlan) -> Vec<(Statement, Span)> {
    let mut stmts: Vec<(Statement, Span)> = body.span_into_iter().collect();
    let (last_stmt, last_span) = stmts
        .pop()
        .expect("verified non-empty one-shot loop body must have trailing exit");

    let last_seg_start = plan.early_exits.last().map_or(0, |e| e.stmt_idx + 1);
    let mut tail: Vec<(Statement, Span)> = stmts.drain(last_seg_start..).collect();
    match plan.trailing_exit {
        TrailingExit::Break => {}
        TrailingExit::Return => tail.push((last_stmt, last_span)),
        TrailingExit::DualIf {
            accept_kind,
            reject_kind,
        } => {
            let Statement::If {
                condition,
                accept,
                reject,
            } = last_stmt
            else {
                unreachable!("verified TrailingExit::DualIf must be Statement::If");
            };
            let new_accept = match accept_kind {
                TrailingArmKind::TrailingBreak => strip_trailing_break(accept),
                TrailingArmKind::AlwaysReturns => accept,
            };
            let new_reject = match reject_kind {
                TrailingArmKind::TrailingBreak => strip_trailing_break(reject),
                TrailingArmKind::AlwaysReturns => reject,
            };
            tail.push((
                Statement::If {
                    condition,
                    accept: new_accept,
                    reject: new_reject,
                },
                last_span,
            ));
        }
    }

    for pos in (0..plan.early_exits.len()).rev() {
        let site = plan.early_exits[pos];
        let (if_stmt, if_span) = stmts
            .pop()
            .expect("verified EarlyExitSite must exist at end of remaining prefix");
        let Statement::If {
            condition,
            accept,
            reject,
        } = if_stmt
        else {
            unreachable!("verified EarlyExitSite must be Statement::If");
        };
        let cont_block = vec_to_block(tail);
        let (new_accept, new_reject) = match site.arm {
            EarlyExitArm::AcceptBreaks => (strip_trailing_break(accept), cont_block),
            EarlyExitArm::RejectBreaks => (cont_block, strip_trailing_break(reject)),
        };

        let prev_seg_start = if pos == 0 {
            0
        } else {
            plan.early_exits[pos - 1].stmt_idx + 1
        };
        let mut next_tail: Vec<(Statement, Span)> = stmts.drain(prev_seg_start..).collect();
        next_tail.push((
            Statement::If {
                condition,
                accept: new_accept,
                reject: new_reject,
            },
            if_span,
        ));
        tail = next_tail;
    }

    debug_assert!(stmts.is_empty());
    tail
}

fn unwrap_block(
    ctx: &ModuleContext<'_>,
    exprs: &Arena<Expression>,
    block: &mut Block,
    depth: usize,
    unwrapped: &mut usize,
) {
    if depth > MAX_UNWRAP_NESTING_DEPTH || block.is_empty() {
        return;
    }

    let old_block = std::mem::replace(block, Block::new());
    let mut new_block = Block::with_capacity(old_block.len());

    for (stmt, span) in old_block.span_into_iter() {
        match stmt {
            Statement::Block(mut inner) => {
                unwrap_block(ctx, exprs, &mut inner, depth + 1, unwrapped);
                new_block.push(Statement::Block(inner), span);
            }
            Statement::If {
                condition,
                mut accept,
                mut reject,
            } => {
                unwrap_block(ctx, exprs, &mut accept, depth + 1, unwrapped);
                unwrap_block(ctx, exprs, &mut reject, depth + 1, unwrapped);
                new_block.push(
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
                for case in &mut cases {
                    unwrap_block(ctx, exprs, &mut case.body, depth + 1, unwrapped);
                }
                new_block.push(Statement::Switch { selector, cases }, span);
            }
            Statement::Loop {
                mut body,
                mut continuing,
                break_if,
            } => {
                unwrap_block(ctx, exprs, &mut body, depth + 1, unwrapped);
                unwrap_block(ctx, exprs, &mut continuing, depth + 1, unwrapped);
                if let Some(plan) =
                    plan_one_shot_unwrap(ctx, exprs, &body, &continuing, break_if, depth)
                {
                    *unwrapped += 1;
                    for (rewritten_stmt, rewritten_span) in apply_one_shot_unwrap(body, plan) {
                        new_block.push(rewritten_stmt, rewritten_span);
                    }
                } else {
                    new_block.push(
                        Statement::Loop {
                            body,
                            continuing,
                            break_if,
                        },
                        span,
                    );
                }
            }
            other => new_block.push(other, span),
        }
    }

    *block = new_block;
}

/// Unwrap barrier-free one-shot `Statement::Loop`s in `func` into structured `If`/`else` chains,
/// strictly preserving WGSL lexical expression scopes and keeping nesting depth `<= 16`.
///
/// Returns the number of one-shot loops unwrapped.
#[allow(dead_code)]
pub(super) fn unwrap_one_shot_loops(ctx: &ModuleContext<'_>, func: &mut Function) -> usize {
    if func.body.is_empty() {
        return 0;
    }
    let mut unwrapped = 0usize;
    let mut body = std::mem::replace(&mut func.body, Block::new());
    unwrap_block(ctx, &func.expressions, &mut body, 0, &mut unwrapped);
    func.body = body;
    unwrapped
}
