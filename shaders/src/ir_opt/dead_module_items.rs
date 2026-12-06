//! Module-scope dead global variable and dead helper function elimination (`#2419`).
//!
//! Starting from all `module.entry_points`, computes exact transitive reachability across all
//! statements, live expressions, local variable initializers, `Statement::Call` targets, and
//! entry-point stage metadata (`task_payload`, `mesh_info.output_variable`,
//! `incoming_ray_payload`).
//!
//! Removes:
//! - Unreachable `AddressSpace::WorkGroup` globals (e.g. unused `lds`, `pg6_wave_lds`).
//! - Unreachable `AddressSpace::Private` globals (e.g. promoted or dead `pg6_rodata_*`).
//! - Unreachable helper functions in `module.functions` (e.g. unused `pg6_u32_bits_to_float`,
//!   `pg6_unpack_half_pair`, `pg6_pack_half_pair`, `pg6_perm_b32`).
//!
//! Safety invariants:
//! - NEVER touches globals with `binding.is_some()` or address spaces other than
//!   `AddressSpace::WorkGroup` / `AddressSpace::Private` (`Uniform`, `Storage`, `Handle`,
//!   `PushConstant`, `Immediate`, `TaskPayload`, `IncomingRayPayload` are always preserved).
//! - No-op when `module.entry_points.is_empty()` (preserves library modules).
//! - Preserves strictly ascending handle order in `module.functions` (maintaining Naga's
//!   `callee < caller` topological ordering) and remaps every surviving `Handle<GlobalVariable>`
//!   and `Handle<Function>` across functions, entry points, stage metadata, and doc comments.

use naga::{
    AddressSpace, Arena, Block, Expression, Function, GlobalVariable, Handle, Literal, Module,
    Statement,
};

use super::IrOptStats;
use super::compact::compact_live_expressions_and_emits;
use super::ir_helpers::{StmtRef, is_pure_expr_node, visit_block_stmt_exprs, visit_expr_children};

/// Summary counters for [`prune_dead_module_items`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DeadModuleItemsStats {
    /// Number of unreachable `WorkGroup` / `Private` globals removed from `module.global_variables`.
    pub dead_globals_removed: usize,
    /// Number of unreachable helper functions removed from `module.functions`.
    pub dead_functions_removed: usize,
}

#[inline]
fn mark_expr(h: Handle<Expression>, seen: &mut [bool], worklist: &mut Vec<Handle<Expression>>) {
    if !seen[h.index()] {
        seen[h.index()] = true;
        worklist.push(h);
    }
}

#[inline]
fn mark_func(
    fh: Handle<Function>,
    live_funcs: &mut [bool],
    func_worklist: &mut Vec<Handle<Function>>,
) {
    if !live_funcs[fh.index()] {
        live_funcs[fh.index()] = true;
        func_worklist.push(fh);
    }
}

fn trace_function_reachability(
    func: &Function,
    live_globals: &mut [bool],
    live_funcs: &mut [bool],
    func_worklist: &mut Vec<Handle<Function>>,
) {
    let mut expr_seen = vec![false; func.expressions.len()];
    let mut expr_worklist: Vec<Handle<Expression>> = Vec::new();

    for (_, local) in func.local_variables.iter() {
        if let Some(init_h) = local.init {
            mark_expr(init_h, &mut expr_seen, &mut expr_worklist);
        }
    }

    visit_block_stmt_exprs(&func.body, true, |ev| match ev {
        StmtRef::Expr(h) => mark_expr(h, &mut expr_seen, &mut expr_worklist),
        StmtRef::Emit(range) => {
            for h in range {
                if let Ok(expr) = func.expressions.try_get(h)
                    && !is_pure_expr_node(expr)
                {
                    mark_expr(h, &mut expr_seen, &mut expr_worklist);
                }
            }
        }
        StmtRef::Call(fh) => mark_func(fh, live_funcs, func_worklist),
    });

    while let Some(h) = expr_worklist.pop() {
        let Ok(expr) = func.expressions.try_get(h) else {
            continue;
        };
        match *expr {
            Expression::GlobalVariable(g) => {
                live_globals[g.index()] = true;
            }
            Expression::CallResult(fh) => {
                mark_func(fh, live_funcs, func_worklist);
            }
            _ => {}
        }
        visit_expr_children(expr, |c| mark_expr(c, &mut expr_seen, &mut expr_worklist));
    }
}

fn remap_block_calls(block: &mut Block, func_remap: &[Option<Handle<Function>>]) {
    let mut stack: Vec<&mut Block> = vec![block];
    while let Some(cur) = stack.pop() {
        for stmt in cur.iter_mut() {
            match stmt {
                Statement::Call { function, .. } => {
                    *function = func_remap[function.index()]
                        .expect("reachable Statement::Call target must survive pruning");
                }
                Statement::Block(inner) => {
                    if !inner.is_empty() {
                        stack.push(inner);
                    }
                }
                Statement::If { accept, reject, .. } => {
                    if !reject.is_empty() {
                        stack.push(reject);
                    }
                    if !accept.is_empty() {
                        stack.push(accept);
                    }
                }
                Statement::Switch { cases, .. } => {
                    for case in cases.iter_mut().rev() {
                        if !case.body.is_empty() {
                            stack.push(&mut case.body);
                        }
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    if !continuing.is_empty() {
                        stack.push(continuing);
                    }
                    if !body.is_empty() {
                        stack.push(body);
                    }
                }
                _ => {}
            }
        }
    }
}

fn remap_function_module_handles(
    func: &mut Function,
    global_remap: &[Option<Handle<GlobalVariable>>],
    func_remap: &[Option<Handle<Function>>],
) {
    // If `func.expressions` still contains unreferenced dead `GlobalVariable`/`CallResult`
    // expressions (e.g. when called standalone before compaction), compact first so no live
    // `Statement::Emit` references a dead global or function handle.
    let has_dead_ref = func.expressions.iter().any(|(_, expr)| match *expr {
        Expression::GlobalVariable(g) => global_remap[g.index()].is_none(),
        Expression::CallResult(f) => func_remap[f.index()].is_none(),
        _ => false,
    });
    if has_dead_ref {
        let mut dummy = IrOptStats::default();
        compact_live_expressions_and_emits(func, &mut dummy);
    }

    let mut neutralized_any = false;
    let mut neutralized: Vec<Handle<Expression>> = Vec::new();
    for (h, expr) in func.expressions.iter_mut() {
        match *expr {
            Expression::GlobalVariable(ref mut g) => {
                if let Some(mapped) = global_remap[g.index()] {
                    *g = mapped;
                } else {
                    *expr = Expression::Literal(Literal::Bool(false));
                    neutralized.push(h);
                    neutralized_any = true;
                }
            }
            Expression::CallResult(ref mut f) => {
                if let Some(mapped) = func_remap[f.index()] {
                    *f = mapped;
                } else {
                    *expr = Expression::Literal(Literal::Bool(false));
                    neutralized.push(h);
                    neutralized_any = true;
                }
            }
            _ => {}
        }
    }
    for h in neutralized {
        func.named_expressions.shift_remove(&h);
    }
    if neutralized_any {
        let mut dummy = IrOptStats::default();
        compact_live_expressions_and_emits(func, &mut dummy);
    }

    remap_block_calls(&mut func.body, func_remap);
}

/// Prune unreachable `WorkGroup` / `Private` globals and unreachable helper functions from
/// `module`, remapping all surviving `Handle<GlobalVariable>` and `Handle<Function>` references.
pub fn prune_dead_module_items(module: &mut Module) -> DeadModuleItemsStats {
    let mut stats = DeadModuleItemsStats::default();
    if module.entry_points.is_empty() {
        return stats;
    }

    let num_globals = module.global_variables.len();
    let num_funcs = module.functions.len();
    if num_globals == 0 && num_funcs == 0 {
        return stats;
    }

    let mut live_globals = vec![false; num_globals];
    let mut live_funcs = vec![false; num_funcs];
    let mut func_worklist: Vec<Handle<Function>> = Vec::new();

    // Never prune globals with `@group/@binding` or non-{WorkGroup, Private} address spaces.
    for (gh, gv) in module.global_variables.iter() {
        if gv.binding.is_some()
            || !matches!(gv.space, AddressSpace::WorkGroup | AddressSpace::Private)
        {
            live_globals[gh.index()] = true;
        }
    }

    // Entry-point metadata roots + entry-point bodies.
    for ep in &module.entry_points {
        if let Some(tp) = ep.task_payload {
            live_globals[tp.index()] = true;
        }
        if let Some(irp) = ep.incoming_ray_payload {
            live_globals[irp.index()] = true;
        }
        if let Some(ref mi) = ep.mesh_info {
            live_globals[mi.output_variable.index()] = true;
        }
        trace_function_reachability(
            &ep.function,
            &mut live_globals,
            &mut live_funcs,
            &mut func_worklist,
        );
    }

    // Transitive reachability across helper functions.
    while let Some(fh) = func_worklist.pop() {
        trace_function_reachability(
            &module.functions[fh],
            &mut live_globals,
            &mut live_funcs,
            &mut func_worklist,
        );
    }

    let dead_globals = live_globals.iter().filter(|&&l| !l).count();
    let dead_funcs = live_funcs.iter().filter(|&&l| !l).count();
    if dead_globals == 0 && dead_funcs == 0 {
        return stats;
    }

    stats.dead_globals_removed = dead_globals;
    stats.dead_functions_removed = dead_funcs;

    // Rebuild `module.global_variables` in ascending handle order.
    let mut global_remap: Vec<Option<Handle<GlobalVariable>>> = vec![None; num_globals];
    if dead_globals > 0 {
        let mut new_globals: Arena<GlobalVariable> = Arena::new();
        for (old_h, gv) in module.global_variables.iter() {
            if live_globals[old_h.index()] {
                let span = module.global_variables.get_span(old_h);
                let new_h = new_globals.append(gv.clone(), span);
                global_remap[old_h.index()] = Some(new_h);
            }
        }
        module.global_variables = new_globals;
    } else {
        for (h, _) in module.global_variables.iter() {
            global_remap[h.index()] = Some(h);
        }
    }

    // Rebuild `module.functions` in ascending handle order (preserving callee < caller invariant).
    let mut func_remap: Vec<Option<Handle<Function>>> = vec![None; num_funcs];
    if dead_funcs > 0 {
        let mut new_funcs: Arena<Function> = Arena::new();
        for (old_h, func) in module.functions.iter() {
            if live_funcs[old_h.index()] {
                let span = module.functions.get_span(old_h);
                let new_h = new_funcs.append(func.clone(), span);
                func_remap[old_h.index()] = Some(new_h);
            }
        }
        module.functions = new_funcs;
    } else {
        for (h, _) in module.functions.iter() {
            func_remap[h.index()] = Some(h);
        }
    }

    // Remap every surviving function and entry point.
    for (_, func) in module.functions.iter_mut() {
        remap_function_module_handles(func, &global_remap, &func_remap);
    }
    for ep in &mut module.entry_points {
        if let Some(ref mut tp) = ep.task_payload {
            *tp = global_remap[tp.index()].expect("entry point task_payload must remain live");
        }
        if let Some(ref mut irp) = ep.incoming_ray_payload {
            *irp = global_remap[irp.index()]
                .expect("entry point incoming_ray_payload must remain live");
        }
        if let Some(ref mut mi) = ep.mesh_info {
            mi.output_variable = global_remap[mi.output_variable.index()]
                .expect("entry point mesh output_variable must remain live");
        }
        remap_function_module_handles(&mut ep.function, &global_remap, &func_remap);
    }

    // Remap doc comments if present.
    if let Some(ref mut docs) = module.doc_comments {
        if dead_globals > 0 && !docs.global_variables.is_empty() {
            let old = std::mem::take(&mut docs.global_variables);
            for (old_h, comments) in old {
                if let Some(new_h) = global_remap[old_h.index()] {
                    docs.global_variables.insert(new_h, comments);
                }
            }
        }
        if dead_funcs > 0 && !docs.functions.is_empty() {
            let old = std::mem::take(&mut docs.functions);
            for (old_h, comments) in old {
                if let Some(new_h) = func_remap[old_h.index()] {
                    docs.functions.insert(new_h, comments);
                }
            }
        }
    }

    stats
}
