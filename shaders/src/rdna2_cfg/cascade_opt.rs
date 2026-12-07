#![forbid(unsafe_code)]
//! `O(1)` exit-selector (`_pg6_sel`) cascade collapse and trivial-`Breakable` elimination (#3253).
//!
//! 1. **Cascade collapse:** Because `_pg6_sel` is strictly `0u` on normal construct exit and
//!    `>= 1u` on any pending multi-level exit, an `O(K)` sequence of per-code equality checks
//!    after a construct at depth `d` collapses to at most ONE outer guard (`if (_pg6_sel != 0u)`
//!    or a single `if (_pg6_sel == code)` when only one immediate-parent exit exists). At the
//!    immediate-parent exit boundary, clearing `break_code` while forwarding outer codes uses a
//!    branchless `_pg6_sel = select(_pg6_sel, 0u, _pg6_sel == bc)`.
//! 2. **Trivial-`Breakable` elimination:** One-shot `Breakable` wrappers with no outer/self
//!    selector exits that either have no inner `Break` or only flat `if (cond) { break; }`
//!    early-exit guards are rewritten directly to plain `If` / `Seq` nodes so no fake WGSL
//!    `loop` is emitted.

use super::{BlockId, BranchKind, MAX_STRUCTURE_DEPTH, StructuredNode, seq};

/// Maximum number of flat `if (cond) { break; }` guards folded inside a single trivial
/// `Breakable` before keeping the one-shot block to cap nested `if` depth.
const MAX_TRIVIAL_BREAKABLE_GUARDS: usize = 4;

/// Collapsed exit-selector dispatch plan for a construct opened at stack depth `d`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CascadePlan {
    /// Selector code that breaks the immediately enclosing construct (`td + 1 == d`, `!cont`).
    pub break_code: Option<u32>,
    /// Selector code that continues the immediately enclosing construct (`td + 1 == d`, `cont`).
    pub cont_code: Option<u32>,
    /// Whether any selector code inside the construct targets an outer ancestor (`td + 1 < d`).
    pub has_outer: bool,
}

impl CascadePlan {
    /// `true` when no multi-level exit targets any enclosing construct.
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) const fn is_empty(self) -> bool {
        self.break_code.is_none() && self.cont_code.is_none() && !self.has_outer
    }
}

/// Returns `true` when `IfSel { value, then_branch }` encodes a branchless selector clear:
/// `_pg6_sel = select(_pg6_sel, 0u, _pg6_sel == value)`.
#[inline]
pub(crate) fn is_branchless_sel_clear(value: u32, then_branch: &StructuredNode) -> bool {
    value != 0 && matches!(then_branch, StructuredNode::SetSel(0))
}

/// Collapse a construct's exit-selector cascade into at most ONE [`StructuredNode::IfSel`].
///
/// Convention for [`StructuredNode::IfSel`]:
/// - `value == 0` tests `_pg6_sel != 0u` (any multi-level exit active).
/// - `value != 0` tests `_pg6_sel == value`, and when `then_branch` is `SetSel(0)` lowers
///   branchlessly to `_pg6_sel = select(_pg6_sel, 0u, _pg6_sel == value)`.
pub(crate) fn collapse_cascade(plan: CascadePlan) -> Option<StructuredNode> {
    match (plan.break_code, plan.cont_code, plan.has_outer) {
        (None, None, false) => None,

        // Only immediate-parent break: `if (_pg6_sel == bc) { _pg6_sel = 0u; break; }`.
        (Some(bc), None, false) => Some(StructuredNode::IfSel {
            value: bc,
            then_branch: Box::new(StructuredNode::Seq(vec![
                StructuredNode::SetSel(0),
                StructuredNode::Break,
            ])),
        }),

        // Only immediate-parent continue: `if (_pg6_sel == cc) { _pg6_sel = 0u; continue; }`.
        (None, Some(cc), false) => Some(StructuredNode::IfSel {
            value: cc,
            then_branch: Box::new(StructuredNode::Seq(vec![
                StructuredNode::SetSel(0),
                StructuredNode::Continue,
            ])),
        }),

        // Immediate-parent break + continue, no outer exits:
        // `if (_pg6_sel != 0u) { if (_pg6_sel == cc) { _pg6_sel = 0u; continue; } _pg6_sel = 0u; break; }`.
        (Some(_bc), Some(cc), false) => Some(StructuredNode::IfSel {
            value: 0,
            then_branch: Box::new(StructuredNode::Seq(vec![
                StructuredNode::IfSel {
                    value: cc,
                    then_branch: Box::new(StructuredNode::Seq(vec![
                        StructuredNode::SetSel(0),
                        StructuredNode::Continue,
                    ])),
                },
                StructuredNode::SetSel(0),
                StructuredNode::Break,
            ])),
        }),

        // Outer exits only (any K >= 1 outer targets): `if (_pg6_sel != 0u) { break; }`.
        (None, None, true) => Some(StructuredNode::IfSel {
            value: 0,
            then_branch: Box::new(StructuredNode::Break),
        }),

        // Immediate-parent break + outer exits:
        // `if (_pg6_sel != 0u) { _pg6_sel = select(_pg6_sel, 0u, _pg6_sel == bc); break; }`.
        (Some(bc), None, true) => Some(StructuredNode::IfSel {
            value: 0,
            then_branch: Box::new(StructuredNode::Seq(vec![
                StructuredNode::IfSel {
                    value: bc,
                    then_branch: Box::new(StructuredNode::SetSel(0)),
                },
                StructuredNode::Break,
            ])),
        }),

        // Immediate-parent continue + outer exits:
        // `if (_pg6_sel != 0u) { if (_pg6_sel == cc) { _pg6_sel = 0u; continue; } break; }`.
        (None, Some(cc), true) => Some(StructuredNode::IfSel {
            value: 0,
            then_branch: Box::new(StructuredNode::Seq(vec![
                StructuredNode::IfSel {
                    value: cc,
                    then_branch: Box::new(StructuredNode::Seq(vec![
                        StructuredNode::SetSel(0),
                        StructuredNode::Continue,
                    ])),
                },
                StructuredNode::Break,
            ])),
        }),

        // Immediate-parent break + continue + outer exits:
        // `if (_pg6_sel != 0u) {
        //     if (_pg6_sel == cc) { _pg6_sel = 0u; continue; }
        //     _pg6_sel = select(_pg6_sel, 0u, _pg6_sel == bc);
        //     break;
        // }`.
        (Some(bc), Some(cc), true) => Some(StructuredNode::IfSel {
            value: 0,
            then_branch: Box::new(StructuredNode::Seq(vec![
                StructuredNode::IfSel {
                    value: cc,
                    then_branch: Box::new(StructuredNode::Seq(vec![
                        StructuredNode::SetSel(0),
                        StructuredNode::Continue,
                    ])),
                },
                StructuredNode::IfSel {
                    value: bc,
                    then_branch: Box::new(StructuredNode::SetSel(0)),
                },
                StructuredNode::Break,
            ])),
        }),
    }
}

/// Bottom-up post-pass eliminating trivial and redundant [`StructuredNode::Breakable`] nodes
/// and flattening trivial sequences.
pub(crate) fn optimize_structured(node: StructuredNode) -> StructuredNode {
    optimize_bounded(node, 0)
}

fn optimize_bounded(node: StructuredNode, depth: usize) -> StructuredNode {
    if depth > MAX_STRUCTURE_DEPTH * 4 {
        return node;
    }
    match node {
        StructuredNode::Seq(items) => {
            let mut flat = Vec::with_capacity(items.len());
            for item in items {
                let opt = optimize_bounded(item, depth + 1);
                push_flattened(opt, &mut flat);
            }
            seq(flat)
        }
        StructuredNode::If {
            cond_block,
            cond,
            then_branch,
            else_branch,
        } => {
            let then_branch = Box::new(optimize_bounded(*then_branch, depth + 1));
            let else_branch = else_branch.and_then(|e| {
                let opt = optimize_bounded(*e, depth + 1);
                (!is_empty_node(&opt)).then(|| Box::new(opt))
            });
            StructuredNode::If {
                cond_block,
                cond,
                then_branch,
                else_branch,
            }
        }
        StructuredNode::Loop { body } => StructuredNode::Loop {
            body: Box::new(optimize_bounded(*body, depth + 1)),
        },
        StructuredNode::IfSel { value, then_branch } => StructuredNode::IfSel {
            value,
            then_branch: Box::new(optimize_bounded(*then_branch, depth + 1)),
        },
        StructuredNode::Breakable { body } => {
            let opt_body = optimize_bounded(*body, depth + 1);
            if !contains_nonzero_set_sel(&opt_body)
                && !contains_local_if_sel(&opt_body)
                && let Some(eliminated) = try_eliminate_trivial_breakable(&opt_body)
            {
                return seq(eliminated);
            }
            StructuredNode::Breakable {
                body: Box::new(opt_body),
            }
        }
        leaf => leaf,
    }
}

/// Attempt to eliminate a [`StructuredNode::Breakable`] whose body has no `SetSel` targeting
/// this block or any enclosing construct.
///
/// Returns `Some(replacement_nodes)` when the one-shot block can be expressed directly without
/// a `Breakable` (`Statement::Loop`):
/// - Redundant `Breakable { [..., Break] }` (or `Return`-terminated) with no inner `Break` ->
///   inline the body (dropping any trailing `Break`).
/// - Trivial `If`-`Breakable` matching `[prefix..., If { cond, then: [Break], else: [] },
///   suffix..., Break]` (plus `else: Some([Break])`, `then: [Break], else: Some(E)`, and up to
///   4 flat sequential `If`-`Break` guards) -> rewrite directly to `[prefix..., If { ... }]`.
pub(crate) fn try_eliminate_trivial_breakable(body: &StructuredNode) -> Option<Vec<StructuredNode>> {
    let mut stmts = Vec::new();
    flatten_ref(body, &mut stmts);
    if stmts.is_empty() {
        return None;
    }

    let ended_with_break = matches!(stmts.last(), Some(StructuredNode::Break));
    if ended_with_break {
        stmts.pop();
    } else if !stmts.last().is_some_and(escapes_without_continue) {
        return None;
    }

    // Collect every statement index that contains a local `Break` or `Continue`.
    let mut guard_indices = Vec::new();
    for (idx, stmt) in stmts.iter().enumerate() {
        if has_local_break_or_continue(stmt) {
            guard_indices.push(idx);
        }
    }

    // Case 1: Redundant `Breakable` (no inner `Break` or `Continue`).
    if guard_indices.is_empty() {
        return Some(stmts);
    }

    // Case 2: Trivial `Breakable` with 1..=MAX_TRIVIAL_BREAKABLE_GUARDS flat `If`-`Break` guards.
    if guard_indices.len() > MAX_TRIVIAL_BREAKABLE_GUARDS {
        return None;
    }
    let mut guards = Vec::with_capacity(guard_indices.len());
    for &idx in &guard_indices {
        guards.push(classify_simple_break_guard(&stmts[idx])?);
    }

    // Fold right-to-left from the last guard so sequential guards nest cleanly without
    // duplicating any suffix blocks.
    let mut tail = stmts[guard_indices[guard_indices.len() - 1] + 1..].to_vec();
    for k in (0..guard_indices.len()).rev() {
        let g_idx = guard_indices[k];
        let guard_node = match &guards[k] {
            SimpleBreakGuard::ThenBreak { cond_block, cond } => {
                let neg = cond.negate()?;
                (!tail.is_empty()).then(|| StructuredNode::If {
                    cond_block: *cond_block,
                    cond: neg,
                    then_branch: Box::new(seq(tail)),
                    else_branch: None,
                })
            }
            SimpleBreakGuard::ThenBreakElseBody {
                cond_block,
                cond,
                else_body,
            } => {
                let neg = cond.negate()?;
                let mut combined = Vec::new();
                flatten_ref(else_body, &mut combined);
                combined.extend(tail);
                (!combined.is_empty()).then(|| StructuredNode::If {
                    cond_block: *cond_block,
                    cond: neg,
                    then_branch: Box::new(seq(combined)),
                    else_branch: None,
                })
            }
            SimpleBreakGuard::ElseBreakThenBody {
                cond_block,
                cond,
                then_body,
            } => {
                let mut combined = Vec::new();
                flatten_ref(then_body, &mut combined);
                combined.extend(tail);
                (!combined.is_empty()).then(|| StructuredNode::If {
                    cond_block: *cond_block,
                    cond: *cond,
                    then_branch: Box::new(seq(combined)),
                    else_branch: None,
                })
            }
        };
        let prev_start = if k == 0 { 0 } else { guard_indices[k - 1] + 1 };
        let mut next_tail = stmts[prev_start..g_idx].to_vec();
        if let Some(gn) = guard_node {
            next_tail.push(gn);
        }
        tail = next_tail;
    }

    Some(tail)
}

enum SimpleBreakGuard {
    ThenBreak {
        cond_block: BlockId,
        cond: BranchKind,
    },
    ThenBreakElseBody {
        cond_block: BlockId,
        cond: BranchKind,
        else_body: StructuredNode,
    },
    ElseBreakThenBody {
        cond_block: BlockId,
        cond: BranchKind,
        then_body: StructuredNode,
    },
}

fn classify_simple_break_guard(node: &StructuredNode) -> Option<SimpleBreakGuard> {
    let StructuredNode::If {
        cond_block,
        cond,
        then_branch,
        else_branch,
    } = node
    else {
        return None;
    };
    if !cond.is_conditional() {
        return None;
    }
    if is_pure_break(then_branch) {
        match else_branch {
            None => Some(SimpleBreakGuard::ThenBreak {
                cond_block: *cond_block,
                cond: *cond,
            }),
            Some(e) if is_empty_node(e) => Some(SimpleBreakGuard::ThenBreak {
                cond_block: *cond_block,
                cond: *cond,
            }),
            Some(e) if !has_local_break_or_continue(e) => {
                Some(SimpleBreakGuard::ThenBreakElseBody {
                    cond_block: *cond_block,
                    cond: *cond,
                    else_body: (**e).clone(),
                })
            }
            Some(_) => None,
        }
    } else if let Some(e) = else_branch
        && is_pure_break(e)
        && !has_local_break_or_continue(then_branch)
    {
        Some(SimpleBreakGuard::ElseBreakThenBody {
            cond_block: *cond_block,
            cond: *cond,
            then_body: (**then_branch).clone(),
        })
    } else {
        None
    }
}

fn is_pure_break(node: &StructuredNode) -> bool {
    match node {
        StructuredNode::Break => true,
        StructuredNode::Seq(items) => items.len() == 1 && is_pure_break(&items[0]),
        _ => false,
    }
}

fn is_empty_node(node: &StructuredNode) -> bool {
    match node {
        StructuredNode::Seq(items) => items.iter().all(is_empty_node),
        _ => false,
    }
}

fn push_flattened(node: StructuredNode, out: &mut Vec<StructuredNode>) {
    match node {
        StructuredNode::Seq(items) => {
            for item in items {
                push_flattened(item, out);
            }
        }
        other => out.push(other),
    }
}

fn flatten_ref(node: &StructuredNode, out: &mut Vec<StructuredNode>) {
    match node {
        StructuredNode::Seq(items) => {
            for item in items {
                flatten_ref(item, out);
            }
        }
        other => out.push(other.clone()),
    }
}

/// `true` when `node` contains a `Break` or `Continue` targeting the immediately enclosing
/// construct (does not descend into nested `Loop` or `Breakable` bodies).
fn has_local_break_or_continue(node: &StructuredNode) -> bool {
    let mut stack = vec![node];
    while let Some(n) = stack.pop() {
        match n {
            StructuredNode::Break | StructuredNode::Continue => return true,
            StructuredNode::Seq(nodes) => stack.extend(nodes.iter()),
            StructuredNode::If {
                then_branch,
                else_branch,
                ..
            } => {
                stack.push(then_branch);
                if let Some(e) = else_branch {
                    stack.push(e);
                }
            }
            StructuredNode::IfSel { then_branch, .. } => stack.push(then_branch),
            StructuredNode::Loop { .. }
            | StructuredNode::Breakable { .. }
            | StructuredNode::Block(_)
            | StructuredNode::Return
            | StructuredNode::SetSel(_)
            | StructuredNode::Dispatch { .. } => {}
        }
    }
    false
}

/// `true` when `node` unconditionally escapes via `Break` or `Return` (never `Continue`).
fn escapes_without_continue(node: &StructuredNode) -> bool {
    escapes_without_continue_bounded(node, 0)
}

fn escapes_without_continue_bounded(node: &StructuredNode, depth: usize) -> bool {
    if depth > MAX_STRUCTURE_DEPTH * 4 {
        return false;
    }
    match node {
        StructuredNode::Break | StructuredNode::Return => true,
        StructuredNode::Seq(nodes) => nodes
            .last()
            .is_some_and(|n| escapes_without_continue_bounded(n, depth + 1)),
        StructuredNode::If {
            then_branch,
            else_branch: Some(else_branch),
            ..
        } => {
            escapes_without_continue_bounded(then_branch, depth + 1)
                && escapes_without_continue_bounded(else_branch, depth + 1)
        }
        _ => false,
    }
}

/// `true` when any descendant sets a non-zero exit selector.
fn contains_nonzero_set_sel(node: &StructuredNode) -> bool {
    let mut stack = vec![node];
    while let Some(n) = stack.pop() {
        match n {
            StructuredNode::SetSel(v) if *v != 0 => return true,
            StructuredNode::Seq(nodes) => stack.extend(nodes.iter()),
            StructuredNode::If {
                then_branch,
                else_branch,
                ..
            } => {
                stack.push(then_branch);
                if let Some(e) = else_branch {
                    stack.push(e);
                }
            }
            StructuredNode::IfSel { then_branch, .. } => stack.push(then_branch),
            StructuredNode::Loop { body } | StructuredNode::Breakable { body } => stack.push(body),
            _ => {}
        }
    }
    false
}

/// `true` when `node` has an `IfSel` at the immediately enclosing construct level.
fn contains_local_if_sel(node: &StructuredNode) -> bool {
    let mut stack = vec![node];
    while let Some(n) = stack.pop() {
        match n {
            StructuredNode::IfSel { .. } => return true,
            StructuredNode::Seq(nodes) => stack.extend(nodes.iter()),
            StructuredNode::If {
                then_branch,
                else_branch,
                ..
            } => {
                stack.push(then_branch);
                if let Some(e) = else_branch {
                    stack.push(e);
                }
            }
            StructuredNode::Loop { .. }
            | StructuredNode::Breakable { .. }
            | StructuredNode::Block(_)
            | StructuredNode::Break
            | StructuredNode::Continue
            | StructuredNode::Return
            | StructuredNode::SetSel(_)
            | StructuredNode::Dispatch { .. } => {}
        }
    }
    false
}
