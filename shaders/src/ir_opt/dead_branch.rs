//! Pass 2: Constant-condition dead-branch folding, empty pure `If` pruning, and unreachable
//! statement trimming (`#2178`).

use naga::{Arena, Block, Expression, Function, Literal, Span, Statement};

use super::IrOptStats;
use super::ir_helpers::{is_pure_expr_node, visit_expr_children};

/// Compute `transitively_pure[h]`: `true` iff `h` and all of its transitive expression operands
/// satisfy [`is_pure_expr_node`].
fn compute_transitively_pure_exprs(func: &Function) -> Vec<bool> {
    let mut pure = vec![false; func.expressions.len()];
    for (h, expr) in func.expressions.iter() {
        if !is_pure_expr_node(expr) {
            continue;
        }
        let mut all_children_pure = true;
        visit_expr_children(expr, |c| {
            if !pure[c.index()] {
                all_children_pure = false;
            }
        });
        pure[h.index()] = all_children_pure;
    }
    pure
}

fn stmt_contains_return(stmt: &Statement) -> bool {
    match stmt {
        Statement::Return { .. } => true,
        Statement::Block(inner) => inner.iter().any(stmt_contains_return),
        Statement::If { accept, reject, .. } => {
            accept.iter().any(stmt_contains_return) || reject.iter().any(stmt_contains_return)
        }
        Statement::Switch { cases, .. } => cases
            .iter()
            .any(|c| c.body.iter().any(stmt_contains_return)),
        Statement::Loop {
            body, continuing, ..
        } => body.iter().any(stmt_contains_return) || continuing.iter().any(stmt_contains_return),
        _ => false,
    }
}

fn fold_and_trim_block(
    block: &mut Block,
    exprs: &Arena<Expression>,
    transitively_pure: &[bool],
    func_is_void: bool,
    stats: &mut IrOptStats,
) {
    let old_block = std::mem::replace(block, Block::new());
    let mut folded_stmts: Vec<(Statement, Span)> = Vec::with_capacity(old_block.len());

    for (stmt, span) in old_block.span_into_iter() {
        match stmt {
            Statement::Block(mut inner) => {
                fold_and_trim_block(&mut inner, exprs, transitively_pure, func_is_void, stats);
                if !inner.is_empty() {
                    folded_stmts.push((Statement::Block(inner), span));
                }
            }
            Statement::If {
                condition,
                mut accept,
                mut reject,
            } => {
                fold_and_trim_block(&mut accept, exprs, transitively_pure, func_is_void, stats);
                fold_and_trim_block(&mut reject, exprs, transitively_pure, func_is_void, stats);
                match exprs[condition] {
                    Expression::Literal(Literal::Bool(true)) => {
                        stats.dead_branches_folded += 1;
                        folded_stmts.extend(accept.span_into_iter());
                    }
                    Expression::Literal(Literal::Bool(false)) => {
                        stats.dead_branches_folded += 1;
                        folded_stmts.extend(reject.span_into_iter());
                    }
                    _ if accept.is_empty()
                        && reject.is_empty()
                        && transitively_pure[condition.index()] =>
                    {
                        stats.dead_branches_folded += 1;
                    }
                    _ => {
                        folded_stmts.push((
                            Statement::If {
                                condition,
                                accept,
                                reject,
                            },
                            span,
                        ));
                    }
                }
            }
            Statement::Switch {
                selector,
                mut cases,
            } => {
                for case in &mut cases {
                    fold_and_trim_block(
                        &mut case.body,
                        exprs,
                        transitively_pure,
                        func_is_void,
                        stats,
                    );
                }
                folded_stmts.push((Statement::Switch { selector, cases }, span));
            }
            Statement::Loop {
                mut body,
                mut continuing,
                break_if,
            } => {
                fold_and_trim_block(&mut body, exprs, transitively_pure, func_is_void, stats);
                fold_and_trim_block(
                    &mut continuing,
                    exprs,
                    transitively_pure,
                    func_is_void,
                    stats,
                );
                folded_stmts.push((
                    Statement::Loop {
                        body,
                        continuing,
                        break_if,
                    },
                    span,
                ));
            }
            other => folded_stmts.push((other, span)),
        }
    }

    // Trim unreachable statements following an unconditional terminator (`Return`, `Break`,
    // `Continue`, or `Kill` when dropping the tail cannot remove a `Return` required by WGSL
    // control-flow analysis on non-void functions).
    let mut new_block = Block::with_capacity(folded_stmts.len());
    let total_len = folded_stmts.len();
    for (idx, (stmt, span)) in folded_stmts.iter().enumerate() {
        let is_hard_term = matches!(
            stmt,
            Statement::Return { .. } | Statement::Break | Statement::Continue
        );
        let is_trim_kill = matches!(stmt, Statement::Kill)
            && (func_is_void
                || !folded_stmts[idx + 1..]
                    .iter()
                    .any(|(s, _)| stmt_contains_return(s)));
        new_block.push(stmt.clone(), *span);
        if (is_hard_term || is_trim_kill) && idx + 1 < total_len {
            stats.dead_branches_folded += 1;
            break;
        }
    }

    *block = new_block;
}

pub(super) fn fold_dead_branches_and_trim_unreachable(func: &mut Function, stats: &mut IrOptStats) {
    if func.body.is_empty() {
        return;
    }
    let transitively_pure = compute_transitively_pure_exprs(func);
    let func_is_void = func.result.is_none();
    fold_and_trim_block(
        &mut func.body,
        &func.expressions,
        &transitively_pure,
        func_is_void,
        stats,
    );
}
