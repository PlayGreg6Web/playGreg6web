//! Scoped single-def local promotion: function-scope `var` -> `let` (`#2419`).
//!
//! Pipeline compile time in Dawn/Tint/DXC tracks the number of function-scope `var`s. A non-escaped
//! local whose only whole-variable `Store` sits at index `i` of some block `B` (at any nesting
//! depth), and whose every `Load` is emitted inside `B` at an index `> i` (directly or in a nested
//! statement), always reads that one stored value: every path to a load passes through the store,
//! and no other write exists. Its loads are therefore replaced by the stored value, the store and
//! the local are dropped, and Naga's WGSL backend emits the value once as a `let` at the store
//! point. Loads before the store, after `B`, in a sibling branch, or in a loop's `continuing` /
//! `break_if` keep the `var`. The local's `init` is dead once every load follows the store.
//!
//! Unlike the top-level-only `promote_single_def_locals`, the stored value may contain loads of
//! mutable memory, texture samples or derivatives: Naga evaluates an expression once at its `Emit`
//! (and its WGSL backend always bakes `Load`, `ImageSample`, `ImageLoad` and `Derivative` into a
//! `let`), so reusing the handle later observes exactly the value the store wrote. The stored value
//! is already in scope at the store, so it is in scope at every load after it in `B`.
//!
//! A nested store is not promoted across a `ControlBarrier` in `B`: `split_paired_branch_barriers`
//! (#2578) may later split that branch at the barrier, which would leave the `let` out of scope.

use std::collections::HashSet;

use naga::{Block, Expression, Function, Handle, LocalVariable, Statement};

use super::coalesce_locals::{
    compact_removed_locals, compute_is_const_expr, for_each_child_block, is_const_promotion_safe,
};
use super::hoist::rewrite_block_after_hoist;
use super::ir_helpers::{
    compute_escaped_locals, compute_local_ptr_origins, remap_expr_children, resolve_remap,
    visit_expr_children,
};

/// `(block id, statement index)` from the function body down to a statement.
type Path = Vec<(u32, u32)>;

struct Scan<'a> {
    func: &'a Function,
    origins: &'a [Option<Handle<LocalVariable>>],
    next_block: u32,
    path: Path,
    /// Per local: every store (whole-variable or partial) with its path and value.
    stores: Vec<Vec<(Path, Handle<Expression>, bool)>>,
    /// Per local: every emitted `Load` with the path of its `Emit`.
    loads: Vec<Vec<(Handle<Expression>, Path)>>,
    barriers: Vec<Path>,
}

impl<'a> Scan<'a> {
    fn block(&mut self, block: &'a Block) {
        let id = self.next_block;
        self.next_block += 1;
        for (i, stmt) in block.iter().enumerate() {
            self.path.push((id, i as u32));
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        if let Expression::Load { pointer } = self.func.expressions[h]
                            && let Some(lv) = self.origins[pointer.index()]
                        {
                            self.loads[lv.index()].push((h, self.path.clone()));
                        }
                    }
                }
                Statement::Store { pointer, value } => {
                    if let Some(lv) = self.origins[pointer.index()] {
                        let whole = matches!(self.func.expressions[*pointer], Expression::LocalVariable(h) if h == lv);
                        self.stores[lv.index()].push((self.path.clone(), *value, whole));
                    }
                }
                Statement::ControlBarrier(_) => self.barriers.push(self.path.clone()),
                _ => for_each_child_block(stmt, |b| self.block(b)),
            }
            self.path.pop();
        }
    }
}

fn drop_stores_to(block: &mut Block, origins: &[Option<Handle<LocalVariable>>], removed: &[bool]) {
    let old = std::mem::take(block);
    for (mut stmt, span) in old.span_into_iter() {
        match &mut stmt {
            Statement::Store { pointer, .. }
                if origins[pointer.index()].is_some_and(|lv| removed[lv.index()]) =>
            {
                continue;
            }
            Statement::Block(b) => drop_stores_to(b, origins, removed),
            Statement::If { accept, reject, .. } => {
                drop_stores_to(accept, origins, removed);
                drop_stores_to(reject, origins, removed);
            }
            Statement::Switch { cases, .. } => {
                cases
                    .iter_mut()
                    .for_each(|c| drop_stores_to(&mut c.body, origins, removed));
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                drop_stores_to(body, origins, removed);
                drop_stores_to(continuing, origins, removed);
            }
            _ => {}
        }
        block.push(stmt, span);
    }
}

/// Promotes every non-escaped local with one whole-variable store that precedes all of its loads
/// in the store's own block (see the module docs). Returns the number of loads replaced.
pub(super) fn promote_scoped_single_def_locals(func: &mut Function) -> usize {
    let (n_exprs, n_locals) = (func.expressions.len(), func.local_variables.len());
    if n_exprs == 0 || n_locals == 0 || func.body.is_empty() {
        return 0;
    }
    let origins = compute_local_ptr_origins(func);
    let escaped = compute_escaped_locals(func, &origins);
    let mut has_sub_access = vec![false; n_locals];
    for (h, expr) in func.expressions.iter() {
        if matches!(
            expr,
            Expression::Access { .. } | Expression::AccessIndex { .. }
        ) && let Some(lv) = origins[h.index()]
        {
            has_sub_access[lv.index()] = true;
        }
    }
    let mut scan = Scan {
        func,
        origins: &origins,
        next_block: 0,
        path: Vec::new(),
        stores: vec![Vec::new(); n_locals],
        loads: vec![Vec::new(); n_locals],
        barriers: Vec::new(),
    };
    scan.block(&func.body);
    let (stores, loads, barriers) = (scan.stores, scan.loads, scan.barriers);

    let is_const = compute_is_const_expr(func);
    let mut remap: Vec<Handle<Expression>> = func.expressions.iter().map(|(h, _)| h).collect();
    let (mut dropped_emits, mut pinned) = (vec![false; n_exprs], vec![false; n_exprs]);
    let mut removed_locals = vec![false; n_locals];
    let mut promoted = 0usize;

    for (lv, _) in func.local_variables.iter() {
        let idx = lv.index();
        if escaped.contains(&lv) || has_sub_access[idx] || loads[idx].is_empty() {
            continue;
        }
        let [(store_path, val, true)] = stores[idx].as_slice() else {
            continue;
        };
        let val = *val;
        let depth = store_path.len() - 1;
        let (block_id, store_i) = store_path[depth];
        let dominated = loads[idx].iter().all(|(lh, load_path)| {
            load_path
                .get(depth)
                .is_some_and(|&(b, i)| b == block_id && i > store_i)
                && val.index() < lh.index()
                && !pinned[lh.index()]
        });
        let last_load_i = loads[idx]
            .iter()
            .map(|(_, p)| p.get(depth).map_or(0, |&(_, i)| i))
            .max();
        let splits_at_barrier = depth > 0
            && barriers.iter().any(|bp| {
                bp.get(depth)
                    .is_some_and(|&(b, i)| b == block_id && i > store_i && Some(i) <= last_load_i)
            });
        if splits_at_barrier {
            continue;
        }
        let load_handles: Vec<Handle<Expression>> = loads[idx].iter().map(|(lh, _)| *lh).collect();
        if !dominated || !is_const_promotion_safe(func, val, &load_handles, &is_const) {
            continue;
        }
        let (mut hits_dropped, mut stack, mut seen) = (false, vec![val], HashSet::new());
        while let Some(h) = stack.pop() {
            if !seen.insert(h) {
                continue;
            }
            if dropped_emits[h.index()] {
                hits_dropped = true;
                break;
            }
            visit_expr_children(&func.expressions[h], |c| stack.push(c));
        }
        if hits_dropped {
            continue;
        }
        seen.into_iter().for_each(|h| pinned[h.index()] = true);
        for &lh in &load_handles {
            remap[lh.index()] = val;
            dropped_emits[lh.index()] = true;
            promoted += 1;
        }
        removed_locals[idx] = true;
    }

    if promoted == 0 {
        return 0;
    }
    let flat_remap: Vec<Handle<Expression>> = (0..n_exprs)
        .map(|i| resolve_remap(&remap, remap[i]))
        .collect();
    for (_, expr) in func.expressions.iter_mut() {
        remap_expr_children(expr, |c| flat_remap[c.index()]);
    }
    drop_stores_to(&mut func.body, &origins, &removed_locals);
    rewrite_block_after_hoist(
        &mut func.body,
        &flat_remap,
        &dropped_emits,
        None,
        &func.expressions,
    );
    for (eh, _) in func.expressions.iter() {
        if dropped_emits[eh.index()] {
            func.named_expressions.shift_remove(&eh);
        }
    }
    compact_removed_locals(func, &removed_locals);
    promoted
}
