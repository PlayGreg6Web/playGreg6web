//! Acyclic `Switch`-dispatcher CFG structuring and unreachable-case pruning (`#663`, `#2419`).
//!
//! RDNA2 shaders with irreducible control-flow regions or deep CFG nesting are lowered into a
//! bounded state-machine dispatcher:
//!
//! ```wgsl
//! var _pg6_pc: u32 = entry_pc;
//! loop {
//!     if (_pg6_iter >= MAX) { break; }
//!     _pg6_iter = _pg6_iter + 1u;
//!     let cur = _pg6_pc;
//!     if (cur == EXIT_PC) { break; }
//!     switch cur {
//!         case 0u: { ...; _pg6_pc = select(2u, 1u, cond); }
//!         case 1u: { ...; _pg6_pc = 2u; }
//!         case 2u: { ...; _pg6_pc = EXIT_PC; }
//!         default: { _pg6_pc = EXIT_PC; }
//!     }
//! }
//! ```
//!
//! In large 3D fragment and compute shaders, 80–85%+ of those flat `switch` cases form strictly
//! acyclic regions (straight-line chains, 1-sided hammocks, 2-sided `if/else` diamonds, early
//! returns, trampolines, and dead cases orphaned by prior dead-branch folding). Flattening them
//! across `switch` arms forces every VGPR/SGPR local to flush to `var` and reload in the next
//! case, blocking `local_forward`, `cse`, `dead_stores`, `dead_locals`, and `retype_locals`.
//!
//! This pass performs 100% bit-exact, bounded-depth structuring:
//! 1. **Unreachable case pruning** (always safe, even when the loop contains barriers): BFS from
//!    the known `entry_pc` drops `SwitchValue::U32` arms unreachable from entry.
//! 2. **Acyclic case structuring** (strictly skipped whenever the loop contains any
//!    `ControlBarrier`, `MemoryBarrier`, `WorkGroupUniformLoad`, `Subgroup*`, `Derivative`,
//!    implicit-LOD `ImageSample` (`Auto`/`Bias`), or call to a helper with any of those ops):
//!    - Trampoline forwarding (`case T: { pc = X; }`)
//!    - Same-target conditional collapse (`pc = select(X, X, c)` -> `pc = X`)
//!    - Single-predecessor straight-line merging (`A -> B`)
//!    - Single-predecessor 1-sided hammock folding (`A -> select(C, B, c)` with `B -> C`)
//!    - Single-predecessor 2-sided diamond folding (`A -> select(C, B, c)` with `B -> M`, `C -> M`)
//!    - Single-predecessor early-return folding (`A -> select(C, B, c)` with `B` returning)
//!    - Single-case acyclic dispatcher unwrapping (when only `entry_pc` remains and exits directly)
//! 3. **Order-preserving expression arena rebuild** in exact statement-emission order so every
//!    dominating expression in a merged predecessor has a strictly lower handle index than every
//!    expression in its merged successor, preserving Naga validation and unlocking full
//!    `local_forward` / `cse` / `dead_stores` across merged regions.

use std::collections::{HashMap, HashSet, VecDeque};

use naga::{
    Arena, AtomicFunction, BinaryOperator, Block, Expression, Function, GatherMode, Handle,
    Literal, LocalVariable, Range, RayPipelineFunction, RayQueryFunction, SampleLevel, Scalar,
    Span, Statement, SwitchCase, SwitchValue, TypeInner, UnaryOperator,
};

use super::dispatch_loops::{try_extract_self_loop, try_extract_two_node_loop};
use super::ir_helpers::{
    compute_escaped_locals, compute_local_ptr_origins, is_emittable_expr, remap_block_exprs,
    remap_expr_children, visit_expr_children,
};
use super::type_infer::infer_all_expr_types;
use super::{IrOptStats, ModuleContext};

/// Maximum structured control-flow nesting depth (`if`/`loop`/`switch`) allowed inside any merged
/// case body (well below Dawn/Tint's 128-bracket parser recursion limit and `expr_depth.rs`'s
/// 48-bracket budget).
pub(super) const MAX_STRUCTURED_NESTING: usize = 22;

/// Returns `true` iff `block` contains a `ControlBarrier`, `MemoryBarrier`,
/// `WorkGroupUniformLoad`, `Subgroup*`, `Derivative`, implicit-LOD `ImageSample` (`Auto`/`Bias`),
/// or `Statement::Call` to a helper flagged in `func_has_barrier_or_uniform_op`.
pub(super) fn block_has_barrier_or_uniform_op(
    block: &Block,
    exprs: &Arena<Expression>,
    func_has_barrier_or_uniform_op: &[bool],
) -> bool {
    for stmt in block.iter() {
        match stmt {
            Statement::ControlBarrier(_)
            | Statement::MemoryBarrier(_)
            | Statement::WorkGroupUniformLoad { .. }
            | Statement::SubgroupBallot { .. }
            | Statement::SubgroupCollectiveOperation { .. }
            | Statement::SubgroupGather { .. } => return true,
            Statement::Call { function, .. } => {
                if func_has_barrier_or_uniform_op
                    .get(function.index())
                    .copied()
                    .unwrap_or(true)
                {
                    return true;
                }
            }
            Statement::Emit(range) => {
                for h in range.clone() {
                    if let Ok(expr) = exprs.try_get(h) {
                        match expr {
                            Expression::Derivative { .. } => return true,
                            Expression::ImageSample {
                                level: SampleLevel::Auto | SampleLevel::Bias(_),
                                ..
                            } => return true,
                            _ => {}
                        }
                    }
                }
            }
            Statement::Block(inner) => {
                if block_has_barrier_or_uniform_op(inner, exprs, func_has_barrier_or_uniform_op) {
                    return true;
                }
            }
            Statement::If { accept, reject, .. } => {
                if block_has_barrier_or_uniform_op(accept, exprs, func_has_barrier_or_uniform_op)
                    || block_has_barrier_or_uniform_op(
                        reject,
                        exprs,
                        func_has_barrier_or_uniform_op,
                    )
                {
                    return true;
                }
            }
            Statement::Switch { cases, .. } => {
                if cases.iter().any(|c| {
                    block_has_barrier_or_uniform_op(&c.body, exprs, func_has_barrier_or_uniform_op)
                }) {
                    return true;
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                if block_has_barrier_or_uniform_op(body, exprs, func_has_barrier_or_uniform_op)
                    || block_has_barrier_or_uniform_op(
                        continuing,
                        exprs,
                        func_has_barrier_or_uniform_op,
                    )
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Compute per-function conservative flags for whether calling `module.functions[fh]` may execute
/// any barrier, `WorkGroupUniformLoad`, `Subgroup*`, `Derivative`, or implicit-LOD `ImageSample`
/// (including transitively across helper calls).
pub(super) fn compute_func_barrier_or_uniform_flags(module: &naga::Module) -> Vec<bool> {
    let n = module.functions.len();
    let mut flags = vec![false; n];
    // Direct check (ignoring calls first).
    let no_calls = vec![false; n];
    for (fh, f) in module.functions.iter() {
        flags[fh.index()] = block_has_barrier_or_uniform_op(&f.body, &f.expressions, &no_calls);
    }
    // Propagate through helper call graph to fixpoint.
    for _ in 0..n.min(16) {
        let mut changed = false;
        for (fh, f) in module.functions.iter() {
            if !flags[fh.index()]
                && block_has_barrier_or_uniform_op(&f.body, &f.expressions, &flags)
            {
                flags[fh.index()] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    flags
}

fn block_max_cf_depth(block: &Block) -> usize {
    let mut max_d = 0usize;
    for stmt in block.iter() {
        let d = match stmt {
            Statement::Block(inner) => 1 + block_max_cf_depth(inner),
            Statement::If { accept, reject, .. } => {
                1 + block_max_cf_depth(accept).max(block_max_cf_depth(reject))
            }
            Statement::Switch { cases, .. } => {
                1 + cases
                    .iter()
                    .map(|c| block_max_cf_depth(&c.body))
                    .max()
                    .unwrap_or(0)
            }
            Statement::Loop {
                body, continuing, ..
            } => 1 + block_max_cf_depth(body).max(block_max_cf_depth(continuing)),
            _ => 0,
        };
        if d > max_d {
            max_d = d;
        }
    }
    max_d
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

pub(super) fn block_has_direct_break(block: &Block) -> bool {
    block.iter().any(stmt_has_direct_break)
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

pub(super) fn block_has_direct_continue(block: &Block) -> bool {
    block.iter().any(stmt_has_direct_continue)
}

/// Count how many `Expression::Load`s of `lv` appear in `Statement::Emit` ranges in `stmt`, and
/// how many `Statement::Store`s write to `lv` in `stmt`.
fn count_local_loads_and_stores_in_stmt(
    stmt: &Statement,
    exprs: &Arena<Expression>,
    local_origins: &[Option<Handle<LocalVariable>>],
    lv: Handle<LocalVariable>,
    loads: &mut usize,
    stores: &mut usize,
) {
    match stmt {
        Statement::Emit(range) => {
            for h in range.clone() {
                if let Ok(Expression::Load { pointer }) = exprs.try_get(h)
                    && local_origins[pointer.index()] == Some(lv)
                {
                    *loads += 1;
                }
            }
        }
        Statement::Store { pointer, .. } => {
            if local_origins[pointer.index()] == Some(lv) {
                *stores += 1;
            }
        }
        Statement::Block(inner) => {
            count_local_loads_and_stores_in_block(inner, exprs, local_origins, lv, loads, stores);
        }
        Statement::If { accept, reject, .. } => {
            count_local_loads_and_stores_in_block(accept, exprs, local_origins, lv, loads, stores);
            count_local_loads_and_stores_in_block(reject, exprs, local_origins, lv, loads, stores);
        }
        Statement::Switch { cases, .. } => {
            for c in cases {
                count_local_loads_and_stores_in_block(
                    &c.body,
                    exprs,
                    local_origins,
                    lv,
                    loads,
                    stores,
                );
            }
        }
        Statement::Loop {
            body, continuing, ..
        } => {
            count_local_loads_and_stores_in_block(body, exprs, local_origins, lv, loads, stores);
            count_local_loads_and_stores_in_block(
                continuing,
                exprs,
                local_origins,
                lv,
                loads,
                stores,
            );
        }
        _ => {}
    }
}

/// Count how many `Expression::Load`s of `lv` appear in `Statement::Emit` ranges in `block`, and
/// how many `Statement::Store`s write to `lv` in `block`.
fn count_local_loads_and_stores_in_block(
    block: &Block,
    exprs: &Arena<Expression>,
    local_origins: &[Option<Handle<LocalVariable>>],
    lv: Handle<LocalVariable>,
    loads: &mut usize,
    stores: &mut usize,
) {
    for stmt in block.iter() {
        count_local_loads_and_stores_in_stmt(stmt, exprs, local_origins, lv, loads, stores);
    }
}

/// Extract a literal `u32` value from `h` (handling `Literal::U32` and `ZeroValue` of `u32`).
#[inline]
fn extract_u32_lit(ctx: &ModuleContext<'_>, exprs: &Arena<Expression>, h: Handle<Expression>) -> Option<u32> {
    match exprs[h] {
        Expression::Literal(Literal::U32(k)) => Some(k),
        Expression::ZeroValue(ty) if ctx.types[ty].inner == TypeInner::Scalar(Scalar::U32) => {
            Some(0)
        }
        _ => None,
    }
}

/// Collect every `u32` literal target that `block` may store into `pc_lv`. Returns `Err(())` if
/// any store to `pc_lv` writes a non-literal / non-constant-select expression.
fn collect_pc_targets_in_block(
    ctx: &ModuleContext<'_>,
    block: &Block,
    exprs: &Arena<Expression>,
    local_origins: &[Option<Handle<LocalVariable>>],
    pc_lv: Handle<LocalVariable>,
    out: &mut HashSet<u32>,
) -> Result<(), ()> {
    for stmt in block.iter() {
        match stmt {
            Statement::Store { pointer, value } => {
                if local_origins[pointer.index()] == Some(pc_lv) {
                    if !matches!(exprs[*pointer], Expression::LocalVariable(lv) if lv == pc_lv) {
                        return Err(());
                    }
                    if let Some(k) = extract_u32_lit(ctx, exprs, *value) {
                        out.insert(k);
                    } else if let Expression::Select { accept, reject, .. } = exprs[*value]
                        && let (Some(a), Some(b)) = (
                            extract_u32_lit(ctx, exprs, accept),
                            extract_u32_lit(ctx, exprs, reject),
                        )
                    {
                        out.insert(a);
                        out.insert(b);
                    } else {
                        return Err(());
                    }
                }
            }
            Statement::Block(inner) => {
                collect_pc_targets_in_block(ctx, inner, exprs, local_origins, pc_lv, out)?;
            }
            Statement::If { accept, reject, .. } => {
                collect_pc_targets_in_block(ctx, accept, exprs, local_origins, pc_lv, out)?;
                collect_pc_targets_in_block(ctx, reject, exprs, local_origins, pc_lv, out)?;
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    collect_pc_targets_in_block(ctx, &c.body, exprs, local_origins, pc_lv, out)?;
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                collect_pc_targets_in_block(ctx, body, exprs, local_origins, pc_lv, out)?;
                collect_pc_targets_in_block(ctx, continuing, exprs, local_origins, pc_lv, out)?;
            }
            _ => {}
        }
    }
    Ok(())
}

/// Identify non-escaped `u32` locals that are ONLY ever used as monotonic loop-iteration
/// watchdogs (`if (g >= K) { break; }` and `g = g + 1u;`), so they can never affect any shader
/// output, memory write, or non-watchdog branch.
fn compute_watchdog_only_locals(
    ctx: &ModuleContext<'_>,
    func: &Function,
    local_origins: &[Option<Handle<LocalVariable>>],
    escaped_locals: &HashSet<Handle<LocalVariable>>,
) -> Vec<bool> {
    let n = func.expressions.len();
    let num_locals = func.local_variables.len();
    let mut is_watchdog = vec![false; num_locals];
    for (lv, local) in func.local_variables.iter() {
        if !escaped_locals.contains(&lv)
            && ctx.types[local.ty].inner == TypeInner::Scalar(Scalar::U32)
        {
            is_watchdog[lv.index()] = true;
        }
    }

    // Map each `Load` of a candidate local -> its `LocalVariable`.
    let mut load_of: Vec<Option<Handle<LocalVariable>>> = vec![None; n];
    for (h, expr) in func.expressions.iter() {
        if let Expression::Load { pointer } = *expr
            && let Some(lv) = local_origins[pointer.index()]
            && is_watchdog[lv.index()]
        {
            if matches!(func.expressions[pointer], Expression::LocalVariable(l) if l == lv) {
                load_of[h.index()] = Some(lv);
            } else {
                is_watchdog[lv.index()] = false;
            }
        }
    }

    // Classify every expression consuming a `load_of`:
    //   - `add_of[h] = Some(lv)` for `load(lv) + 1u`
    //   - `cmp_of[h] = Some(lv)` for `load(lv) >= K` / `> K` / `K <= load(lv)` / `K < load(lv)`
    // Any other expression consuming `load_of`, `add_of`, or `cmp_of` disqualifies `lv`.
    let mut add_of: Vec<Option<Handle<LocalVariable>>> = vec![None; n];
    let mut cmp_of: Vec<Option<Handle<LocalVariable>>> = vec![None; n];

    for (h, expr) in func.expressions.iter() {
        let mut handled_binary = false;
        if let Expression::Binary { op, left, right } = *expr {
            match op {
                BinaryOperator::Add => {
                    if let Some(lv) = load_of[left.index()]
                        && extract_u32_lit(ctx, &func.expressions, right) == Some(1)
                    {
                        add_of[h.index()] = Some(lv);
                        handled_binary = true;
                    } else if let Some(lv) = load_of[right.index()]
                        && extract_u32_lit(ctx, &func.expressions, left) == Some(1)
                    {
                        add_of[h.index()] = Some(lv);
                        handled_binary = true;
                    }
                }
                BinaryOperator::GreaterEqual
                | BinaryOperator::Greater
                | BinaryOperator::LessEqual
                | BinaryOperator::Less => {
                    let matched = match op {
                        BinaryOperator::GreaterEqual => load_of[left.index()].filter(|_| {
                            extract_u32_lit(ctx, &func.expressions, right).is_some_and(|k| k >= 2)
                        }),
                        BinaryOperator::Greater => load_of[left.index()].filter(|_| {
                            extract_u32_lit(ctx, &func.expressions, right).is_some_and(|k| k >= 1)
                        }),
                        BinaryOperator::LessEqual => load_of[right.index()].filter(|_| {
                            extract_u32_lit(ctx, &func.expressions, left).is_some_and(|k| k >= 2)
                        }),
                        BinaryOperator::Less => load_of[right.index()].filter(|_| {
                            extract_u32_lit(ctx, &func.expressions, left).is_some_and(|k| k >= 1)
                        }),
                        _ => None,
                    };
                    if let Some(lv) = matched {
                        cmp_of[h.index()] = Some(lv);
                        handled_binary = true;
                    }
                }
                _ => {}
            }
        }
        if !handled_binary {
            visit_expr_children(expr, |c| {
                let ci = c.index();
                if let Some(lv) = load_of[ci].or(add_of[ci]).or(cmp_of[ci]) {
                    is_watchdog[lv.index()] = false;
                }
            });
        }
    }

    // Verify statement-level uses: `add_of[h]` may only be stored back into `lv`, `cmp_of[h]` may
    // only guard `if (cmp) { break; }`, and `load_of[h]` may never be used directly in a statement.
    fn check_stmts(
        block: &Block,
        exprs: &Arena<Expression>,
        load_of: &[Option<Handle<LocalVariable>>],
        add_of: &[Option<Handle<LocalVariable>>],
        cmp_of: &[Option<Handle<LocalVariable>>],
        is_watchdog: &mut [bool],
    ) {
        let disq = |h: Handle<Expression>, w: &mut [bool]| {
            let i = h.index();
            if let Some(lv) = load_of[i].or(add_of[i]).or(cmp_of[i]) {
                w[lv.index()] = false;
            }
        };
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(_)
                | Statement::Break
                | Statement::Continue
                | Statement::Kill
                | Statement::ControlBarrier(_)
                | Statement::MemoryBarrier(_) => {}
                Statement::Block(inner) => {
                    check_stmts(inner, exprs, load_of, add_of, cmp_of, is_watchdog);
                }
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    let is_break_guard = accept.len() == 1
                        && matches!(accept[0], Statement::Break)
                        && reject.is_empty();
                    if !(is_break_guard && cmp_of[condition.index()].is_some()) {
                        disq(*condition, is_watchdog);
                    }
                    check_stmts(accept, exprs, load_of, add_of, cmp_of, is_watchdog);
                    check_stmts(reject, exprs, load_of, add_of, cmp_of, is_watchdog);
                }
                Statement::Switch { selector, cases } => {
                    disq(*selector, is_watchdog);
                    for c in cases {
                        check_stmts(&c.body, exprs, load_of, add_of, cmp_of, is_watchdog);
                    }
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    check_stmts(body, exprs, load_of, add_of, cmp_of, is_watchdog);
                    check_stmts(continuing, exprs, load_of, add_of, cmp_of, is_watchdog);
                    if let Some(c) = break_if {
                        disq(*c, is_watchdog);
                    }
                }
                Statement::Return { value } => {
                    if let Some(v) = value {
                        disq(*v, is_watchdog);
                    }
                }
                Statement::Store { pointer, value } => {
                    let ok_self_inc = matches!(exprs[*pointer], Expression::LocalVariable(dst_lv) if add_of[value.index()] == Some(dst_lv));
                    if !ok_self_inc {
                        disq(*pointer, is_watchdog);
                        disq(*value, is_watchdog);
                    }
                }
                Statement::ImageStore {
                    image,
                    coordinate,
                    array_index,
                    value,
                } => {
                    disq(*image, is_watchdog);
                    disq(*coordinate, is_watchdog);
                    if let Some(a) = array_index {
                        disq(*a, is_watchdog);
                    }
                    disq(*value, is_watchdog);
                }
                Statement::ImageAtomic {
                    image,
                    coordinate,
                    array_index,
                    value,
                    ..
                } => {
                    disq(*image, is_watchdog);
                    disq(*coordinate, is_watchdog);
                    if let Some(a) = array_index {
                        disq(*a, is_watchdog);
                    }
                    disq(*value, is_watchdog);
                }
                Statement::Atomic {
                    pointer,
                    fun,
                    value,
                    ..
                } => {
                    disq(*pointer, is_watchdog);
                    disq(*value, is_watchdog);
                    if let AtomicFunction::Exchange { compare: Some(c) } = fun {
                        disq(*c, is_watchdog);
                    }
                }
                Statement::WorkGroupUniformLoad { pointer, .. } => {
                    disq(*pointer, is_watchdog);
                }
                Statement::Call { arguments, .. } => {
                    for a in arguments {
                        disq(*a, is_watchdog);
                    }
                }
                Statement::RayQuery { query, fun } => {
                    disq(*query, is_watchdog);
                    match fun {
                        RayQueryFunction::Initialize {
                            acceleration_structure,
                            descriptor,
                        } => {
                            disq(*acceleration_structure, is_watchdog);
                            disq(*descriptor, is_watchdog);
                        }
                        RayQueryFunction::GenerateIntersection { hit_t } => {
                            disq(*hit_t, is_watchdog);
                        }
                        RayQueryFunction::Proceed { .. }
                        | RayQueryFunction::ConfirmIntersection
                        | RayQueryFunction::Terminate => {}
                    }
                }
                Statement::SubgroupBallot { predicate, .. } => {
                    if let Some(p) = predicate {
                        disq(*p, is_watchdog);
                    }
                }
                Statement::SubgroupCollectiveOperation { argument, .. } => {
                    disq(*argument, is_watchdog);
                }
                Statement::SubgroupGather { mode, argument, .. } => {
                    disq(*argument, is_watchdog);
                    match mode {
                        GatherMode::Broadcast(i)
                        | GatherMode::Shuffle(i)
                        | GatherMode::ShuffleDown(i)
                        | GatherMode::ShuffleUp(i)
                        | GatherMode::ShuffleXor(i)
                        | GatherMode::QuadBroadcast(i) => disq(*i, is_watchdog),
                        GatherMode::BroadcastFirst | GatherMode::QuadSwap(_) => {}
                    }
                }
                Statement::CooperativeStore { target, data } => {
                    disq(*target, is_watchdog);
                    disq(data.pointer, is_watchdog);
                    disq(data.stride, is_watchdog);
                }
                Statement::RayPipelineFunction(RayPipelineFunction::TraceRay {
                    acceleration_structure,
                    descriptor,
                    payload,
                }) => {
                    disq(*acceleration_structure, is_watchdog);
                    disq(*descriptor, is_watchdog);
                    disq(*payload, is_watchdog);
                }
            }
        }
    }

    check_stmts(
        &func.body,
        &func.expressions,
        &load_of,
        &add_of,
        &cmp_of,
        &mut is_watchdog,
    );
    is_watchdog
}

#[derive(Debug, Clone, Copy)]
pub(super) struct WatchdogSpec {
    pub(super) local: Handle<LocalVariable>,
    pub(super) limit: u32,
}

struct DispatcherHeaderInfo {
    exit_pc: Option<u32>,
    header_pc_loads: usize,
    /// `true` iff every statement in the loop header is purely `Emit`, `if (selector == EXIT_PC) { break; }`,
    /// or a dead-outside-header iteration-guard counter check/increment (no observable side effects
    /// that would be skipped when merging acyclic cases or unwrapping a single-case loop).
    pure_for_structuring: bool,
    /// Monotonic loop-iteration watchdog `(local, limit)` detected in the dispatcher header
    /// (preferring a shared function-wide `_pg6_loop` watchdog over a local-only `_pg6_iter`).
    watchdog: Option<WatchdogSpec>,
}

/// Inspect `body[..switch_idx]` of a dispatcher loop to verify it never writes `pc_lv`, extract
/// optional `EXIT_PC`, count `pc_lv` loads in the header, and determine whether the header has no
/// observable side effects outside itself (required for Stage B merging & Stage C unwrapping).
#[allow(clippy::too_many_arguments)]
fn analyze_dispatcher_header(
    ctx: &ModuleContext<'_>,
    header: &[Statement],
    exprs: &Arena<Expression>,
    local_origins: &[Option<Handle<LocalVariable>>],
    escaped_locals: &HashSet<Handle<LocalVariable>>,
    total_local_loads: &[usize],
    watchdog_locals: &[bool],
    pc_lv: Handle<LocalVariable>,
    selector: Handle<Expression>,
) -> Option<DispatcherHeaderInfo> {
    let mut header_pc_loads = 0usize;
    let mut exit_pc: Option<u32> = None;
    let mut pure_for_structuring = true;
    let mut header_other_loads: HashMap<Handle<LocalVariable>, usize> = HashMap::new();
    let mut header_stored_locals: Vec<Handle<LocalVariable>> = Vec::new();
    let mut guard_locals: Vec<(Handle<LocalVariable>, u32)> = Vec::new();

    for stmt in header {
        let mut l = 0usize;
        let mut s = 0usize;
        count_local_loads_and_stores_in_stmt(stmt, exprs, local_origins, pc_lv, &mut l, &mut s);
        if s > 0 {
            return None;
        }
        header_pc_loads += l;

        match stmt {
            Statement::Emit(range) => {
                for h in range.clone() {
                    if let Ok(Expression::Load { pointer }) = exprs.try_get(h)
                        && let Some(lv) = local_origins[pointer.index()]
                        && lv != pc_lv
                    {
                        *header_other_loads.entry(lv).or_insert(0) += 1;
                    }
                }
            }
            Statement::Store { pointer, .. } => {
                if let Expression::LocalVariable(lv) = exprs[*pointer]
                    && !escaped_locals.contains(&lv)
                {
                    header_stored_locals.push(lv);
                } else {
                    pure_for_structuring = false;
                }
            }
            Statement::If {
                condition,
                accept,
                reject,
            } if accept.len() == 1
                && matches!(accept[0], Statement::Break)
                && reject.is_empty() =>
            {
                let mut recognized = false;
                if let Expression::Binary { op, left, right } = exprs[*condition] {
                    if op == BinaryOperator::Equal {
                        if left == selector
                            && let Some(k) = extract_u32_lit(ctx, exprs, right)
                        {
                            exit_pc = Some(k);
                            recognized = true;
                        } else if right == selector
                            && let Some(k) = extract_u32_lit(ctx, exprs, left)
                        {
                            exit_pc = Some(k);
                            recognized = true;
                        }
                    } else if matches!(
                        op,
                        BinaryOperator::GreaterEqual
                            | BinaryOperator::Greater
                            | BinaryOperator::LessEqual
                            | BinaryOperator::Less
                    ) {
                        // Iteration watchdog: `iter >= K` / `iter > K` (with `K >= 2` so iteration 0
                        // never breaks immediately on a zero-initialized watchdog).
                        let iter_check = match op {
                            BinaryOperator::GreaterEqual => {
                                if let Expression::Load { pointer } = exprs[left]
                                    && let Expression::LocalVariable(lv) = exprs[pointer]
                                    && lv != pc_lv
                                    && let Some(k) =
                                        extract_u32_lit(ctx, exprs, right).filter(|&k| k >= 2)
                                {
                                    Some((lv, k))
                                } else {
                                    None
                                }
                            }
                            BinaryOperator::Greater => {
                                if let Expression::Load { pointer } = exprs[left]
                                    && let Expression::LocalVariable(lv) = exprs[pointer]
                                    && lv != pc_lv
                                    && let Some(k) =
                                        extract_u32_lit(ctx, exprs, right).filter(|&k| k >= 1)
                                {
                                    Some((lv, k.saturating_add(1)))
                                } else {
                                    None
                                }
                            }
                            BinaryOperator::LessEqual => {
                                if let Expression::Load { pointer } = exprs[right]
                                    && let Expression::LocalVariable(lv) = exprs[pointer]
                                    && lv != pc_lv
                                    && let Some(k) =
                                        extract_u32_lit(ctx, exprs, left).filter(|&k| k >= 2)
                                {
                                    Some((lv, k))
                                } else {
                                    None
                                }
                            }
                            BinaryOperator::Less => {
                                if let Expression::Load { pointer } = exprs[right]
                                    && let Expression::LocalVariable(lv) = exprs[pointer]
                                    && lv != pc_lv
                                    && let Some(k) =
                                        extract_u32_lit(ctx, exprs, left).filter(|&k| k >= 1)
                                {
                                    Some((lv, k.saturating_add(1)))
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        };
                        if let Some((lv, limit)) = iter_check {
                            guard_locals.push((lv, limit));
                            recognized = true;
                        }
                    }
                }
                if !recognized {
                    pure_for_structuring = false;
                }
            }
            _ => {
                pure_for_structuring = false;
            }
        }
    }

    let mut watchdog: Option<WatchdogSpec> = None;
    if pure_for_structuring {
        // Every local written in the header (or checked as an iteration watchdog) must be
        // unescaped and either private to this header or a pure monotonic watchdog local.
        for lv in header_stored_locals
            .iter()
            .copied()
            .chain(guard_locals.iter().map(|&(lv, _)| lv))
        {
            let private_to_header =
                total_local_loads[lv.index()] == header_other_loads.get(&lv).copied().unwrap_or(0);
            if escaped_locals.contains(&lv) || (!private_to_header && !watchdog_locals[lv.index()])
            {
                pure_for_structuring = false;
                break;
            }
        }
    }
    if pure_for_structuring {
        // Pick the preferred monotonic watchdog guard (preferring a shared function-wide
        // watchdog like `_pg6_loop` over a header-private `_pg6_iter`).
        let mut preferred_shared = false;
        for &(lv, limit) in &guard_locals {
            if !watchdog_locals[lv.index()] || !header_stored_locals.contains(&lv) {
                continue;
            }
            let is_shared =
                total_local_loads[lv.index()] != header_other_loads.get(&lv).copied().unwrap_or(0);
            if watchdog.is_none() || (is_shared && !preferred_shared) {
                watchdog = Some(WatchdogSpec { local: lv, limit });
                preferred_shared = is_shared;
            }
        }
    }

    Some(DispatcherHeaderInfo {
        exit_pc,
        header_pc_loads,
        pure_for_structuring,
        watchdog,
    })
}

#[derive(Debug, Clone)]
pub(super) enum CaseTransfer {
    Uncond(u32),
    Cond {
        cond: Handle<Expression>,
        accept_dst: u32,
        reject_dst: u32,
    },
    AlwaysReturns,
    Other(Vec<u32>),
}

pub(super) struct CaseNode {
    /// Body statements with trailing `Break` and (for `Uncond`/`Cond`) trailing `pc` transfer
    /// stripped so merges only append/wrap `body`.
    pub(super) body: Block,
    pub(super) transfer: CaseTransfer,
    pub(super) nest_depth: usize,
    /// `true` once modified by any merge/redirect; unmodified nodes can be re-emitted verbatim.
    pub(super) modified: bool,
    /// Original `SwitchCase` body saved for zero-churn re-emission when `!modified`.
    pub(super) orig_body: Option<Block>,
}

/// Extract a single `Store(pc_lv, Lit(k))` (with optional trailing `Break`) from an `If` arm.
fn extract_single_pc_store_arm(
    ctx: &ModuleContext<'_>,
    arm: &Block,
    exprs: &Arena<Expression>,
    pc_lv: Handle<LocalVariable>,
) -> Option<u32> {
    let eff_len = if matches!(arm.last(), Some(Statement::Break)) {
        arm.len() - 1
    } else {
        arm.len()
    };
    if eff_len != 1 {
        return None;
    }
    if let Statement::Store { pointer, value } = arm[0]
        && matches!(exprs[pointer], Expression::LocalVariable(lv) if lv == pc_lv)
    {
        extract_u32_lit(ctx, exprs, value)
    } else {
        None
    }
}

/// Classify a `SwitchValue::U32` case and split off its trailing transfer when clean.
fn classify_case(
    ctx: &ModuleContext<'_>,
    case_body: Block,
    exprs: &Arena<Expression>,
    resolved: &[Option<TypeInner>],
    local_origins: &[Option<Handle<LocalVariable>>],
    pc_lv: Handle<LocalVariable>,
) -> Result<CaseNode, ()> {
    // Collect all pc targets first (fails with Err(()) if any non-literal pc write exists).
    let mut all_targets: HashSet<u32> = HashSet::new();
    collect_pc_targets_in_block(ctx, &case_body, exprs, local_origins, pc_lv, &mut all_targets)?;
    let mut sorted_targets: Vec<u32> = all_targets.into_iter().collect();
    sorted_targets.sort_unstable();

    let nest_depth = block_max_cf_depth(&case_body);

    // Count direct breaks/continues in body excluding an optional trailing Break.
    let has_trailing_break = matches!(case_body.last(), Some(Statement::Break));
    let eff_len = if has_trailing_break {
        case_body.len() - 1
    } else {
        case_body.len()
    };

    let mut prefix_has_break_or_continue = false;
    let mut prefix_pc_stores = 0usize;
    let mut dummy_loads = 0usize;
    for stmt in case_body.iter().take(eff_len.saturating_sub(1)) {
        if stmt_has_direct_break(stmt) || stmt_has_direct_continue(stmt) {
            prefix_has_break_or_continue = true;
            break;
        }
        count_local_loads_and_stores_in_stmt(
            stmt,
            exprs,
            local_origins,
            pc_lv,
            &mut dummy_loads,
            &mut prefix_pc_stores,
        );
    }

    if !prefix_has_break_or_continue && prefix_pc_stores == 0 && eff_len > 0 {
        let last_stmt = &case_body[eff_len - 1];
        let transfer_opt = match last_stmt {
            Statement::Return { .. } => Some((CaseTransfer::AlwaysReturns, false)),
            Statement::Store { pointer, value }
                if matches!(exprs[*pointer], Expression::LocalVariable(lv) if lv == pc_lv) =>
            {
                if let Some(dst) = extract_u32_lit(ctx, exprs, *value) {
                    Some((CaseTransfer::Uncond(dst), true))
                } else if let Expression::Select {
                    condition,
                    accept,
                    reject,
                } = exprs[*value]
                    && resolved[condition.index()].as_ref() == Some(&TypeInner::Scalar(Scalar::BOOL))
                    && let (Some(acc_dst), Some(rej_dst)) = (
                        extract_u32_lit(ctx, exprs, accept),
                        extract_u32_lit(ctx, exprs, reject),
                    )
                {
                    Some((
                        CaseTransfer::Cond {
                            cond: condition,
                            accept_dst: acc_dst,
                            reject_dst: rej_dst,
                        },
                        true,
                    ))
                } else {
                    None
                }
            }
            Statement::If {
                condition,
                accept,
                reject,
            } if resolved[condition.index()].as_ref() == Some(&TypeInner::Scalar(Scalar::BOOL)) => {
                if let (Some(acc_dst), Some(rej_dst)) = (
                    extract_single_pc_store_arm(ctx, accept, exprs, pc_lv),
                    extract_single_pc_store_arm(ctx, reject, exprs, pc_lv),
                ) {
                    Some((
                        CaseTransfer::Cond {
                            cond: *condition,
                            accept_dst: acc_dst,
                            reject_dst: rej_dst,
                        },
                        true,
                    ))
                } else {
                    None
                }
            }
            _ => None,
        };

        if let Some((transfer, strip_last)) = transfer_opt {
            let orig_body = case_body.clone();
            let keep = if strip_last { eff_len - 1 } else { eff_len };
            let mut stripped = Block::with_capacity(keep);
            for (stmt, span) in case_body.span_into_iter().take(keep) {
                stripped.push(stmt, span);
            }
            return Ok(CaseNode {
                body: stripped,
                transfer,
                nest_depth,
                modified: false,
                orig_body: Some(orig_body),
            });
        }
    }

    Ok(CaseNode {
        body: case_body,
        transfer: CaseTransfer::Other(sorted_targets),
        nest_depth,
        modified: false,
        orig_body: None,
    })
}

/// Return a handle representing `!cond` (unwrapping `Unary::LogicalNot` when possible, otherwise
/// appending a fresh `Unary::LogicalNot` expression and pushing its `Statement::Emit` to `dst`).
pub(super) fn emit_negated_cond(
    cond: Handle<Expression>,
    dst: &mut Block,
    exprs: &mut Arena<Expression>,
) -> Handle<Expression> {
    if let Expression::Unary {
        op: UnaryOperator::LogicalNot,
        expr: inner,
    } = exprs[cond]
    {
        return inner;
    }
    let not_h = exprs.append(
        Expression::Unary {
            op: UnaryOperator::LogicalNot,
            expr: cond,
        },
        Span::UNDEFINED,
    );
    dst.push(
        Statement::Emit(Range::new_from_bounds(not_h, not_h)),
        Span::UNDEFINED,
    );
    not_h
}

/// Materialize a `CaseNode` back into a `SwitchCase` body.
fn materialize_case_body(
    mut node: CaseNode,
    pc_ptr: Handle<Expression>,
    exprs: &mut Arena<Expression>,
) -> Block {
    if !node.modified
        && let Some(orig) = node.orig_body
    {
        return orig;
    }
    match node.transfer {
        CaseTransfer::Uncond(dst) => {
            let lit = exprs.append(Expression::Literal(Literal::U32(dst)), Span::UNDEFINED);
            node.body.push(
                Statement::Store {
                    pointer: pc_ptr,
                    value: lit,
                },
                Span::UNDEFINED,
            );
        }
        CaseTransfer::Cond {
            cond,
            accept_dst,
            reject_dst,
        } => {
            let acc_lit = exprs.append(
                Expression::Literal(Literal::U32(accept_dst)),
                Span::UNDEFINED,
            );
            let rej_lit = exprs.append(
                Expression::Literal(Literal::U32(reject_dst)),
                Span::UNDEFINED,
            );
            let sel = exprs.append(
                Expression::Select {
                    condition: cond,
                    accept: acc_lit,
                    reject: rej_lit,
                },
                Span::UNDEFINED,
            );
            node.body.push(
                Statement::Emit(Range::new_from_bounds(sel, sel)),
                Span::UNDEFINED,
            );
            node.body.push(
                Statement::Store {
                    pointer: pc_ptr,
                    value: sel,
                },
                Span::UNDEFINED,
            );
        }
        CaseTransfer::AlwaysReturns | CaseTransfer::Other(_) => {}
    }
    node.body
}

/// Attempt to prune unreachable cases and structure acyclic regions of a single dispatcher `Loop`.
///
/// Returns:
/// * `None` if no transformation applied.
/// * `Some(DispatcherResult::ModifiedLoop)` if the `Loop`'s `Switch` was updated in place.
/// * `Some(DispatcherResult::Unwrapped(block))` if the entire dispatcher collapsed into a single
///   acyclic `Block`.
enum DispatcherResult {
    ModifiedLoop,
    Unwrapped(Block),
}

#[allow(clippy::too_many_arguments)]
fn try_structure_dispatcher_loop(
    ctx: &ModuleContext<'_>,
    loop_body: &mut Block,
    exprs: &mut Arena<Expression>,
    resolved: &[Option<TypeInner>],
    local_origins: &[Option<Handle<LocalVariable>>],
    escaped_locals: &HashSet<Handle<LocalVariable>>,
    total_local_loads: &[usize],
    watchdog_locals: &[bool],
    pc_entry_hint: Option<(Handle<LocalVariable>, u32)>,
    func_local_tys: &[Handle<naga::Type>],
    stats: &mut IrOptStats,
) -> Option<DispatcherResult> {
    let switch_idx = loop_body.len().checked_sub(1)?;
    let (selector, pc_lv, pc_ptr) = match &loop_body[switch_idx] {
        Statement::Switch { selector, cases } if !cases.is_empty() => {
            let Expression::Load { pointer } = exprs[*selector] else {
                return None;
            };
            let Expression::LocalVariable(pc_lv) = exprs[pointer] else {
                return None;
            };
            if escaped_locals.contains(&pc_lv)
                || ctx.types[func_local_tys[pc_lv.index()]].inner != TypeInner::Scalar(Scalar::U32)
            {
                return None;
            }
            // Skip switches with any `fall_through` case.
            if cases.iter().any(|c| c.fall_through) {
                return None;
            }
            (*selector, pc_lv, pointer)
        }
        _ => return None,
    };

    // Must know the exact `entry_pc` entering this dispatcher loop.
    let entry_pc = match pc_entry_hint {
        Some((hint_lv, k)) if hint_lv == pc_lv => k,
        _ => return None,
    };

    // Verify pre-switch header only loads `pc_lv` (never writes it) and extract optional `exit_pc`.
    let header_info = analyze_dispatcher_header(
        ctx,
        &loop_body[..switch_idx],
        exprs,
        local_origins,
        escaped_locals,
        total_local_loads,
        watchdog_locals,
        pc_lv,
        selector,
    )?;
    let exit_pc = header_info.exit_pc;
    let watchdog = header_info.watchdog;

    // Exclusivity check: `pc_lv` must NEVER be loaded anywhere outside this loop's header
    // (proving no case body or post-loop code observes the raw `_pg6_pc` value).
    if total_local_loads[pc_lv.index()] != header_info.header_pc_loads {
        return None;
    }

    // Check whether Stage B (acyclic structuring) is safe for this loop.
    let can_structure = header_info.pure_for_structuring
        && !block_has_barrier_or_uniform_op(loop_body, exprs, ctx.func_has_barrier_or_uniform_op);

    // Take the `Switch`'s cases for analysis.
    let old_cases = match &mut loop_body[switch_idx] {
        Statement::Switch { cases, .. } => std::mem::take(cases),
        _ => unreachable!(),
    };

    let mut nodes: HashMap<u32, CaseNode> = HashMap::with_capacity(old_cases.len());
    let mut order: Vec<u32> = Vec::with_capacity(old_cases.len());
    let mut default_case: Option<SwitchCase> = None;
    let mut default_exits_loop = false;
    let mut bail = false;

    for case in old_cases {
        match case.value {
            SwitchValue::U32(id) => {
                if nodes.contains_key(&id) {
                    bail = true;
                    break;
                }
                match classify_case(ctx, case.body, exprs, resolved, local_origins, pc_lv) {
                    Ok(node) => {
                        order.push(id);
                        nodes.insert(id, node);
                    }
                    Err(()) => {
                        bail = true;
                        break;
                    }
                }
            }
            SwitchValue::Default => {
                // Check if default simply sets `pc = exit_pc` (or returns).
                if let Some(ex) = exit_pc
                    && extract_single_pc_store_arm(ctx, &case.body, exprs, pc_lv) == Some(ex)
                {
                    default_exits_loop = true;
                }
                default_case = Some(case);
            }
            SwitchValue::I32(_) => {
                bail = true;
                break;
            }
        }
    }

    if bail || nodes.is_empty() {
        // Restore original cases untouched.
        let mut restored: Vec<SwitchCase> = Vec::with_capacity(order.len() + 1);
        for id in order {
            if let Some(node) = nodes.remove(&id) {
                restored.push(SwitchCase {
                    value: SwitchValue::U32(id),
                    body: materialize_case_body(node, pc_ptr, exprs),
                    fall_through: false,
                });
            }
        }
        if let Some(def) = default_case {
            restored.push(def);
        }
        if let Statement::Switch { cases, .. } = &mut loop_body[switch_idx] {
            *cases = restored;
        }
        return None;
    }

    let mut changed = false;

    // ---- Stage A: Reachable-case BFS pruning (always safe, even with barriers) ----
    let mut reachable: HashSet<u32> = HashSet::with_capacity(nodes.len());
    let mut queue: VecDeque<u32> = VecDeque::new();
    queue.push_back(entry_pc);
    while let Some(u) = queue.pop_front() {
        if !reachable.insert(u) {
            continue;
        }
        let Some(node) = nodes.get(&u) else {
            continue;
        };
        match &node.transfer {
            CaseTransfer::Uncond(dst) => queue.push_back(*dst),
            CaseTransfer::Cond {
                accept_dst,
                reject_dst,
                ..
            } => {
                queue.push_back(*accept_dst);
                queue.push_back(*reject_dst);
            }
            CaseTransfer::Other(targs) => {
                for &t in targs {
                    queue.push_back(t);
                }
            }
            CaseTransfer::AlwaysReturns => {}
        }
    }

    let dead_count = order.iter().filter(|id| !reachable.contains(id)).count();
    if dead_count > 0 {
        order.retain(|id| reachable.contains(id));
        nodes.retain(|id, _| reachable.contains(id));
        stats.dead_branches_folded += dead_count;
        changed = true;
    }

    // ---- Stage B: Acyclic CFG structuring (only when barrier/uniform-op free) ----
    if can_structure && !nodes.is_empty() {
        let mut in_deg: HashMap<u32, usize> = HashMap::with_capacity(nodes.len());
        *in_deg.entry(entry_pc).or_insert(0) += 1;
        for node in nodes.values() {
            match &node.transfer {
                CaseTransfer::Uncond(dst) => {
                    *in_deg.entry(*dst).or_insert(0) += 1;
                }
                CaseTransfer::Cond {
                    accept_dst,
                    reject_dst,
                    ..
                } => {
                    *in_deg.entry(*accept_dst).or_insert(0) += 1;
                    *in_deg.entry(*reject_dst).or_insert(0) += 1;
                }
                CaseTransfer::Other(targs) => {
                    for &t in targs {
                        *in_deg.entry(t).or_insert(0) += 2;
                    }
                }
                CaseTransfer::AlwaysReturns => {}
            }
        }

        let dec_in_deg = |in_deg: &mut HashMap<u32, usize>, k: u32, amt: usize| {
            if let Some(v) = in_deg.get_mut(&k) {
                *v = v.saturating_sub(amt);
            }
        };

        // Pass 1: Collapse pure empty trampolines (`case T: { pc = X; }` with `T != entry_pc`,
        // `T != X`, not targeted by any `Other` case).
        let other_targets: HashSet<u32> = nodes
            .values()
            .filter_map(|n| match &n.transfer {
                CaseTransfer::Other(ts) => Some(ts.iter().copied()),
                _ => None,
            })
            .flatten()
            .collect();
        let mut tramp_map: HashMap<u32, u32> = HashMap::new();
        for (&id, node) in &nodes {
            if id != entry_pc
                && !other_targets.contains(&id)
                && node.body.is_empty()
                && let CaseTransfer::Uncond(dst) = node.transfer
                && dst != id
            {
                tramp_map.insert(id, dst);
            }
        }
        if !tramp_map.is_empty() {
            let resolve_tramp = |mut t: u32| -> u32 {
                for _ in 0..32 {
                    if let Some(&next) = tramp_map.get(&t)
                        && next != t
                    {
                        t = next;
                    } else {
                        break;
                    }
                }
                t
            };
            let mut any_tramp = false;
            for node in nodes.values_mut() {
                match &mut node.transfer {
                    CaseTransfer::Uncond(dst) => {
                        let resolved_dst = resolve_tramp(*dst);
                        if resolved_dst != *dst {
                            dec_in_deg(&mut in_deg, *dst, 1);
                            *in_deg.entry(resolved_dst).or_insert(0) += 1;
                            *dst = resolved_dst;
                            node.modified = true;
                            any_tramp = true;
                        }
                    }
                    CaseTransfer::Cond {
                        accept_dst,
                        reject_dst,
                        ..
                    } => {
                        let ra = resolve_tramp(*accept_dst);
                        if ra != *accept_dst {
                            dec_in_deg(&mut in_deg, *accept_dst, 1);
                            *in_deg.entry(ra).or_insert(0) += 1;
                            *accept_dst = ra;
                            node.modified = true;
                            any_tramp = true;
                        }
                        let rr = resolve_tramp(*reject_dst);
                        if rr != *reject_dst {
                            dec_in_deg(&mut in_deg, *reject_dst, 1);
                            *in_deg.entry(rr).or_insert(0) += 1;
                            *reject_dst = rr;
                            node.modified = true;
                            any_tramp = true;
                        }
                    }
                    _ => {}
                }
            }
            if any_tramp {
                let mut removed = 0usize;
                order.retain(|id| {
                    if tramp_map.contains_key(id) && in_deg.get(id).copied().unwrap_or(0) == 0 {
                        if let Some(n) = nodes.remove(id)
                            && let CaseTransfer::Uncond(dst) = n.transfer
                        {
                            dec_in_deg(&mut in_deg, dst, 1);
                        }
                        removed += 1;
                        false
                    } else {
                        true
                    }
                });
                if removed > 0 {
                    stats.dead_branches_folded += removed;
                    changed = true;
                }
            }
        }

        // Pass 2: Iterated acyclic CFG reductions (bounded O(N) total merges since every merge
        // strictly reduces `nodes.len()` or turns a `Cond` into `Uncond`).
        let mut work: VecDeque<u32> = order.iter().copied().collect();
        let mut in_work: HashSet<u32> = order.iter().copied().collect();
        let mut steps = 0usize;
        let max_steps = nodes.len().saturating_mul(16) + 32;

        while let Some(u) = work.pop_front() {
            in_work.remove(&u);
            if steps >= max_steps {
                break;
            }
            let Some(transfer) = nodes.get(&u).map(|n| n.transfer.clone()) else {
                continue;
            };

            let mut did_reduce = false;
            match transfer {
                // Rule 1: Straight-line merge `u -> b` (`in_deg[b] == 1`).
                CaseTransfer::Uncond(b)
                    if b != u
                        && in_deg.get(&b).copied().unwrap_or(0) == 1
                        && nodes.contains_key(&b) =>
                {
                    let b_node = nodes.remove(&b).unwrap();
                    dec_in_deg(&mut in_deg, b, 1);
                    let u_node = nodes.get_mut(&u).unwrap();
                    for (st, sp) in b_node.body.span_into_iter() {
                        u_node.body.push(st, sp);
                    }
                    u_node.transfer = b_node.transfer;
                    u_node.nest_depth = u_node.nest_depth.max(b_node.nest_depth);
                    u_node.modified = true;
                    stats.dead_branches_folded += 1;
                    did_reduce = true;
                    changed = true;
                }
                CaseTransfer::Cond {
                    cond,
                    accept_dst: b,
                    reject_dst: c,
                } => {
                    // Rule 2: Same-target conditional collapse `select(X, X, cond) -> X`.
                    if b == c {
                        dec_in_deg(&mut in_deg, b, 1);
                        let u_node = nodes.get_mut(&u).unwrap();
                        u_node.transfer = CaseTransfer::Uncond(b);
                        u_node.modified = true;
                        stats.dead_branches_folded += 1;
                        did_reduce = true;
                        changed = true;
                    }
                    // Rule 2b (Pattern 1): Self-loop extraction `u -> cond(u, y)` (or swapped).
                    else if try_extract_self_loop(
                        u,
                        cond,
                        b,
                        c,
                        exit_pc,
                        watchdog,
                        &mut nodes,
                        &mut in_deg,
                        exprs,
                        stats,
                    ) {
                        did_reduce = true;
                        changed = true;
                    }
                    // Rule 3a: 1-sided hammock `u -> cond(b, c)` where `in_deg[b] == 1` & `b -> c`.
                    else if b != u
                        && in_deg.get(&b).copied().unwrap_or(0) == 1
                        && nodes.get(&b).is_some_and(|bn| {
                            matches!(bn.transfer, CaseTransfer::Uncond(dst) if dst == c)
                                && bn.nest_depth < MAX_STRUCTURED_NESTING
                        })
                    {
                        let b_node = nodes.remove(&b).unwrap();
                        dec_in_deg(&mut in_deg, b, 1);
                        dec_in_deg(&mut in_deg, c, 1);
                        let u_node = nodes.get_mut(&u).unwrap();
                        u_node.body.push(
                            Statement::If {
                                condition: cond,
                                accept: b_node.body,
                                reject: Block::new(),
                            },
                            Span::UNDEFINED,
                        );
                        u_node.transfer = CaseTransfer::Uncond(c);
                        u_node.nest_depth = u_node.nest_depth.max(b_node.nest_depth + 1);
                        u_node.modified = true;
                        stats.dead_branches_folded += 1;
                        did_reduce = true;
                        changed = true;
                    }
                    // Rule 3b: Symmetric 1-sided hammock `u -> cond(b, c)` where `in_deg[c] == 1` & `c -> b`.
                    else if c != u
                        && in_deg.get(&c).copied().unwrap_or(0) == 1
                        && nodes.get(&c).is_some_and(|cn| {
                            matches!(cn.transfer, CaseTransfer::Uncond(dst) if dst == b)
                                && cn.nest_depth < MAX_STRUCTURED_NESTING
                        })
                    {
                        let c_node = nodes.remove(&c).unwrap();
                        dec_in_deg(&mut in_deg, c, 1);
                        dec_in_deg(&mut in_deg, b, 1);
                        let u_node = nodes.get_mut(&u).unwrap();
                        let not_cond = emit_negated_cond(cond, &mut u_node.body, exprs);
                        u_node.body.push(
                            Statement::If {
                                condition: not_cond,
                                accept: c_node.body,
                                reject: Block::new(),
                            },
                            Span::UNDEFINED,
                        );
                        u_node.transfer = CaseTransfer::Uncond(b);
                        u_node.nest_depth = u_node.nest_depth.max(c_node.nest_depth + 1);
                        u_node.modified = true;
                        stats.dead_branches_folded += 1;
                        did_reduce = true;
                        changed = true;
                    }
                    // Rule 4: 2-sided diamond `u -> cond(b, c)` where `in_deg[b]==1, in_deg[c]==1`,
                    // `b -> m`, `c -> m`.
                    else if b != u
                        && c != u
                        && in_deg.get(&b).copied().unwrap_or(0) == 1
                        && in_deg.get(&c).copied().unwrap_or(0) == 1
                        && let (Some(bn), Some(cn)) = (nodes.get(&b), nodes.get(&c))
                        && let (CaseTransfer::Uncond(mb), CaseTransfer::Uncond(mc)) =
                            (&bn.transfer, &cn.transfer)
                        && mb == mc
                        && bn.nest_depth.max(cn.nest_depth) < MAX_STRUCTURED_NESTING
                    {
                        let m = *mb;
                        let b_node = nodes.remove(&b).unwrap();
                        let c_node = nodes.remove(&c).unwrap();
                        dec_in_deg(&mut in_deg, b, 1);
                        dec_in_deg(&mut in_deg, c, 1);
                        dec_in_deg(&mut in_deg, m, 1);
                        let u_node = nodes.get_mut(&u).unwrap();
                        u_node.body.push(
                            Statement::If {
                                condition: cond,
                                accept: b_node.body,
                                reject: c_node.body,
                            },
                            Span::UNDEFINED,
                        );
                        u_node.transfer = CaseTransfer::Uncond(m);
                        u_node.nest_depth = u_node
                            .nest_depth
                            .max(b_node.nest_depth.max(c_node.nest_depth) + 1);
                        u_node.modified = true;
                        stats.dead_branches_folded += 2;
                        did_reduce = true;
                        changed = true;
                    }
                    // Rule 5a: 1-sided early return `u -> cond(b, c)` where `in_deg[b] == 1` & `b` returns.
                    else if b != u
                        && in_deg.get(&b).copied().unwrap_or(0) == 1
                        && nodes.get(&b).is_some_and(|bn| {
                            matches!(bn.transfer, CaseTransfer::AlwaysReturns)
                                && bn.nest_depth < MAX_STRUCTURED_NESTING
                        })
                    {
                        let b_node = nodes.remove(&b).unwrap();
                        dec_in_deg(&mut in_deg, b, 1);
                        let u_node = nodes.get_mut(&u).unwrap();
                        u_node.body.push(
                            Statement::If {
                                condition: cond,
                                accept: b_node.body,
                                reject: Block::new(),
                            },
                            Span::UNDEFINED,
                        );
                        u_node.transfer = CaseTransfer::Uncond(c);
                        u_node.nest_depth = u_node.nest_depth.max(b_node.nest_depth + 1);
                        u_node.modified = true;
                        stats.dead_branches_folded += 1;
                        did_reduce = true;
                        changed = true;
                    }
                    // Rule 5b: Symmetric 1-sided early return `u -> cond(b, c)` where `in_deg[c] == 1` & `c` returns.
                    else if c != u
                        && in_deg.get(&c).copied().unwrap_or(0) == 1
                        && nodes.get(&c).is_some_and(|cn| {
                            matches!(cn.transfer, CaseTransfer::AlwaysReturns)
                                && cn.nest_depth < MAX_STRUCTURED_NESTING
                        })
                    {
                        let c_node = nodes.remove(&c).unwrap();
                        dec_in_deg(&mut in_deg, c, 1);
                        let u_node = nodes.get_mut(&u).unwrap();
                        let not_cond = emit_negated_cond(cond, &mut u_node.body, exprs);
                        u_node.body.push(
                            Statement::If {
                                condition: not_cond,
                                accept: c_node.body,
                                reject: Block::new(),
                            },
                            Span::UNDEFINED,
                        );
                        u_node.transfer = CaseTransfer::Uncond(b);
                        u_node.nest_depth = u_node.nest_depth.max(c_node.nest_depth + 1);
                        u_node.modified = true;
                        stats.dead_branches_folded += 1;
                        did_reduce = true;
                        changed = true;
                    }
                    // Rule 6 (Pattern 2): 2-node natural loop `u -> cond(b, exit)` with `in_deg[b] == 1` & `b -> u`.
                    else if try_extract_two_node_loop(
                        u,
                        cond,
                        b,
                        c,
                        entry_pc,
                        exit_pc,
                        watchdog,
                        &mut nodes,
                        &mut in_deg,
                        exprs,
                        stats,
                    ) {
                        did_reduce = true;
                        changed = true;
                    }
                }
                CaseTransfer::Uncond(_) | CaseTransfer::AlwaysReturns | CaseTransfer::Other(_) => {}
            }

            if did_reduce {
                steps += 1;
                // Re-enqueue `u` to cascade straight-line + hammock merges immediately!
                if in_work.insert(u) {
                    work.push_front(u);
                }
                // Also re-enqueue any predecessor whose successor `u` just became `Uncond`/`AlwaysReturns`
                // (note: only needed when `nodes` shrank and `in_deg[u] == 1`).
                if in_deg.get(&u).copied().unwrap_or(0) == 1 {
                    for (&pred_id, pred_node) in &nodes {
                        if pred_id == u {
                            continue;
                        }
                        let targets_u = match &pred_node.transfer {
                            CaseTransfer::Uncond(d) => *d == u,
                            CaseTransfer::Cond {
                                accept_dst,
                                reject_dst,
                                ..
                            } => *accept_dst == u || *reject_dst == u,
                            _ => false,
                        };
                        if targets_u && in_work.insert(pred_id) {
                            work.push_back(pred_id);
                        }
                    }
                }
            }
        }

        order.retain(|id| nodes.contains_key(id));
    }

    // ---- Stage C: Single-case acyclic dispatcher unwrapping ----
    if can_structure
        && exit_pc != Some(entry_pc)
        && nodes.len() == 1
        && let Some(entry_node) = nodes.get(&entry_pc)
    {
        let exits_immediately = match &entry_node.transfer {
            CaseTransfer::AlwaysReturns => true,
            CaseTransfer::Uncond(dst) => {
                *dst != entry_pc
                    && (exit_pc == Some(*dst) || (default_exits_loop && !nodes.contains_key(dst)))
            }
            _ => false,
        };
        if exits_immediately
            && !block_has_direct_break(&entry_node.body)
            && !block_has_direct_continue(&entry_node.body)
        {
            let entry_node = nodes.remove(&entry_pc).unwrap();
            stats.dead_branches_folded += 1;
            return Some(DispatcherResult::Unwrapped(entry_node.body));
        }
    }

    // Reconstruct the `Switch` cases in deterministic order.
    let mut new_cases: Vec<SwitchCase> = Vec::with_capacity(order.len() + 1);
    for id in order {
        if let Some(node) = nodes.remove(&id) {
            new_cases.push(SwitchCase {
                value: SwitchValue::U32(id),
                body: materialize_case_body(node, pc_ptr, exprs),
                fall_through: false,
            });
        }
    }
    if let Some(def) = default_case {
        new_cases.push(def);
    }
    if let Statement::Switch { cases, .. } = &mut loop_body[switch_idx] {
        *cases = new_cases;
    }

    changed.then_some(DispatcherResult::ModifiedLoop)
}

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

/// Rebuild `func.expressions` in exact topological pre-emit + statement-walk emission order so
/// that after merging cases, every dominating expression has a strictly lower handle index than
/// every dominated expression (satisfying Naga's arena-index invariant and enabling full
/// `local_forward` / `cse` across merged blocks).
fn rebuild_expressions_in_emit_order(func: &mut Function) {
    let n = func.expressions.len();
    if n == 0 {
        return;
    }

    let mut new_exprs: Arena<Expression> = Arena::new();
    let mut old_to_new: Vec<Option<Handle<Expression>>> = vec![None; n];

    // Phase 1: Copy all pre-emitted handles first.
    for (old_h, expr) in func.expressions.iter() {
        if is_pre_emitted(expr) {
            let span = func.expressions.get_span(old_h);
            let new_h = new_exprs.append(expr.clone(), span);
            old_to_new[old_h.index()] = Some(new_h);
        }
    }

    // Phase 2: Walk `func.body` in exact execution order, appending emitted & statement-result
    // expressions sequentially without mutating `body` until validation succeeds.
    fn collect_block(
        block: &Block,
        old_exprs: &Arena<Expression>,
        new_exprs: &mut Arena<Expression>,
        old_to_new: &mut [Option<Handle<Expression>>],
        new_emit_ranges: &mut Vec<Option<Range<Expression>>>,
    ) -> Result<(), ()> {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(range) => {
                    let mut first_new: Option<Handle<Expression>> = None;
                    let mut last_new: Option<Handle<Expression>> = None;
                    for old_h in range.clone() {
                        if old_to_new[old_h.index()].is_some() {
                            return Err(());
                        }
                        let mut cloned = old_exprs[old_h].clone();
                        let mut missing = false;
                        visit_expr_children(&cloned, |c| {
                            if old_to_new.get(c.index()).and_then(|o| *o).is_none() {
                                missing = true;
                            }
                        });
                        if missing {
                            return Err(());
                        }
                        remap_expr_children(&mut cloned, |c| old_to_new[c.index()].unwrap());
                        let span = old_exprs.get_span(old_h);
                        let new_h = new_exprs.append(cloned, span);
                        old_to_new[old_h.index()] = Some(new_h);
                        if first_new.is_none() {
                            first_new = Some(new_h);
                        }
                        last_new = Some(new_h);
                    }
                    new_emit_ranges.push(first_new.zip(last_new).map(|(f, l)| {
                        Range::new_from_bounds(f, l)
                    }));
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
                    let old_r = *r;
                    if old_to_new[old_r.index()].is_some() {
                        return Err(());
                    }
                    let span = old_exprs.get_span(old_r);
                    let new_r = new_exprs.append(old_exprs[old_r].clone(), span);
                    old_to_new[old_r.index()] = Some(new_r);
                }
                Statement::Block(inner) => {
                    collect_block(inner, old_exprs, new_exprs, old_to_new, new_emit_ranges)?;
                }
                Statement::If { accept, reject, .. } => {
                    collect_block(accept, old_exprs, new_exprs, old_to_new, new_emit_ranges)?;
                    collect_block(reject, old_exprs, new_exprs, old_to_new, new_emit_ranges)?;
                }
                Statement::Switch { cases, .. } => {
                    for c in cases {
                        collect_block(&c.body, old_exprs, new_exprs, old_to_new, new_emit_ranges)?;
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    collect_block(body, old_exprs, new_exprs, old_to_new, new_emit_ranges)?;
                    collect_block(
                        continuing,
                        old_exprs,
                        new_exprs,
                        old_to_new,
                        new_emit_ranges,
                    )?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn apply_emit_ranges(
        block: &mut Block,
        ranges: &[Option<Range<Expression>>],
        cursor: &mut usize,
    ) {
        for stmt in block.iter_mut() {
            match stmt {
                Statement::Emit(range) => {
                    if let Some(new_r) = ranges[*cursor].clone() {
                        *range = new_r;
                    }
                    *cursor += 1;
                }
                Statement::Block(inner) => apply_emit_ranges(inner, ranges, cursor),
                Statement::If { accept, reject, .. } => {
                    apply_emit_ranges(accept, ranges, cursor);
                    apply_emit_ranges(reject, ranges, cursor);
                }
                Statement::Switch { cases, .. } => {
                    for c in cases {
                        apply_emit_ranges(&mut c.body, ranges, cursor);
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    apply_emit_ranges(body, ranges, cursor);
                    apply_emit_ranges(continuing, ranges, cursor);
                }
                _ => {}
            }
        }
    }

    let mut body = std::mem::take(&mut func.body);
    let mut new_emit_ranges: Vec<Option<Range<Expression>>> = Vec::new();
    if collect_block(
        &body,
        &func.expressions,
        &mut new_exprs,
        &mut old_to_new,
        &mut new_emit_ranges,
    )
    .is_err()
    {
        func.body = body;
        return;
    }

    // Verify every handle referenced in statements (other than Emit which was already rewritten)
    // is mapped in `old_to_new`.
    fn verify_stmt_refs(block: &Block, old_to_new: &[Option<Handle<Expression>>]) -> bool {
        let ok = |h: Handle<Expression>| old_to_new.get(h.index()).and_then(|o| *o).is_some();
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(_)
                | Statement::Break
                | Statement::Continue
                | Statement::Kill
                | Statement::ControlBarrier(_)
                | Statement::MemoryBarrier(_) => {}
                Statement::Block(inner) => {
                    if !verify_stmt_refs(inner, old_to_new) {
                        return false;
                    }
                }
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    if !ok(*condition)
                        || !verify_stmt_refs(accept, old_to_new)
                        || !verify_stmt_refs(reject, old_to_new)
                    {
                        return false;
                    }
                }
                Statement::Switch { selector, cases } => {
                    if !ok(*selector)
                        || !cases.iter().all(|c| verify_stmt_refs(&c.body, old_to_new))
                    {
                        return false;
                    }
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    if !verify_stmt_refs(body, old_to_new)
                        || !verify_stmt_refs(continuing, old_to_new)
                        || break_if.is_some_and(|c| !ok(c))
                    {
                        return false;
                    }
                }
                Statement::Return { value } => {
                    if value.is_some_and(|v| !ok(v)) {
                        return false;
                    }
                }
                Statement::Store { pointer, value } => {
                    if !ok(*pointer) || !ok(*value) {
                        return false;
                    }
                }
                Statement::ImageStore {
                    image,
                    coordinate,
                    array_index,
                    value,
                } => {
                    if !ok(*image)
                        || !ok(*coordinate)
                        || array_index.is_some_and(|a| !ok(a))
                        || !ok(*value)
                    {
                        return false;
                    }
                }
                Statement::ImageAtomic {
                    image,
                    coordinate,
                    array_index,
                    value,
                    ..
                } => {
                    if !ok(*image)
                        || !ok(*coordinate)
                        || array_index.is_some_and(|a| !ok(a))
                        || !ok(*value)
                    {
                        return false;
                    }
                }
                Statement::Atomic {
                    pointer,
                    fun,
                    value,
                    result,
                } => {
                    if !ok(*pointer)
                        || !ok(*value)
                        || result.is_some_and(|r| !ok(r))
                        || matches!(
                            fun,
                            AtomicFunction::Exchange { compare: Some(c) } if !ok(*c)
                        )
                    {
                        return false;
                    }
                }
                Statement::WorkGroupUniformLoad { pointer, result } => {
                    if !ok(*pointer) || !ok(*result) {
                        return false;
                    }
                }
                Statement::Call {
                    arguments, result, ..
                } => {
                    if !arguments.iter().all(|&a| ok(a)) || result.is_some_and(|r| !ok(r)) {
                        return false;
                    }
                }
                Statement::RayQuery { query, fun } => {
                    if !ok(*query) {
                        return false;
                    }
                    match fun {
                        RayQueryFunction::Initialize {
                            acceleration_structure,
                            descriptor,
                        } => {
                            if !ok(*acceleration_structure) || !ok(*descriptor) {
                                return false;
                            }
                        }
                        RayQueryFunction::Proceed { result } => {
                            if !ok(*result) {
                                return false;
                            }
                        }
                        RayQueryFunction::GenerateIntersection { hit_t } => {
                            if !ok(*hit_t) {
                                return false;
                            }
                        }
                        RayQueryFunction::ConfirmIntersection | RayQueryFunction::Terminate => {}
                    }
                }
                Statement::SubgroupBallot { result, predicate } => {
                    if !ok(*result) || predicate.is_some_and(|p| !ok(p)) {
                        return false;
                    }
                }
                Statement::SubgroupCollectiveOperation {
                    argument, result, ..
                } => {
                    if !ok(*argument) || !ok(*result) {
                        return false;
                    }
                }
                Statement::SubgroupGather {
                    mode,
                    argument,
                    result,
                } => {
                    if !ok(*argument) || !ok(*result) {
                        return false;
                    }
                    match mode {
                        GatherMode::Broadcast(i)
                        | GatherMode::Shuffle(i)
                        | GatherMode::ShuffleDown(i)
                        | GatherMode::ShuffleUp(i)
                        | GatherMode::ShuffleXor(i)
                        | GatherMode::QuadBroadcast(i) => {
                            if !ok(*i) {
                                return false;
                            }
                        }
                        GatherMode::BroadcastFirst | GatherMode::QuadSwap(_) => {}
                    }
                }
                Statement::CooperativeStore { target, data } => {
                    if !ok(*target) || !ok(data.pointer) || !ok(data.stride) {
                        return false;
                    }
                }
                Statement::RayPipelineFunction(RayPipelineFunction::TraceRay {
                    acceleration_structure,
                    descriptor,
                    payload,
                }) => {
                    if !ok(*acceleration_structure) || !ok(*descriptor) || !ok(*payload) {
                        return false;
                    }
                }
            }
        }
        true
    }

    if !verify_stmt_refs(&body, &old_to_new) {
        func.body = body;
        return;
    }

    let mut emit_cursor = 0usize;
    apply_emit_ranges(&mut body, &new_emit_ranges, &mut emit_cursor);
    remap_block_exprs(&mut body, true, &|h| old_to_new[h.index()].unwrap());
    for (_, local) in func.local_variables.iter_mut() {
        if let Some(ref mut init_h) = local.init
            && let Some(new_h) = old_to_new[init_h.index()]
        {
            *init_h = new_h;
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
}

/// Prune unreachable cases and structure acyclic CFG regions inside `loop { switch pc { ... } }`
/// state-machine dispatchers in `func`.
pub(super) fn structure_dispatch_switches(
    ctx: &ModuleContext<'_>,
    func: &mut Function,
    stats: &mut IrOptStats,
) {
    if func.body.is_empty() || func.local_variables.is_empty() {
        return;
    }

    let local_origins = compute_local_ptr_origins(func);
    let escaped_locals = compute_escaped_locals(func, &local_origins);
    let resolved = infer_all_expr_types(ctx, func);
    let watchdog_locals = compute_watchdog_only_locals(ctx, func, &local_origins, &escaped_locals);

    // Precompute total loads per local across the entire function in a single O(E + S) pass.
    let num_locals = func.local_variables.len();
    let mut total_local_loads = vec![0usize; num_locals];
    fn count_all_loads(
        block: &Block,
        exprs: &Arena<Expression>,
        local_origins: &[Option<Handle<LocalVariable>>],
        counts: &mut [usize],
    ) {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        if let Ok(Expression::Load { pointer }) = exprs.try_get(h)
                            && let Some(lv) = local_origins[pointer.index()]
                        {
                            counts[lv.index()] += 1;
                        }
                    }
                }
                Statement::Block(inner) => count_all_loads(inner, exprs, local_origins, counts),
                Statement::If { accept, reject, .. } => {
                    count_all_loads(accept, exprs, local_origins, counts);
                    count_all_loads(reject, exprs, local_origins, counts);
                }
                Statement::Switch { cases, .. } => {
                    for c in cases {
                        count_all_loads(&c.body, exprs, local_origins, counts);
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    count_all_loads(body, exprs, local_origins, counts);
                    count_all_loads(continuing, exprs, local_origins, counts);
                }
                _ => {}
            }
        }
    }
    count_all_loads(&func.body, &func.expressions, &local_origins, &mut total_local_loads);

    let func_local_tys: Vec<Handle<naga::Type>> =
        func.local_variables.iter().map(|(_, lv)| lv.ty).collect();
    let func_local_inits: Vec<Option<u32>> = func
        .local_variables
        .iter()
        .map(|(_, lv)| {
            lv.init
                .and_then(|h| extract_u32_lit(ctx, &func.expressions, h))
        })
        .collect();

    struct WalkCtx<'a> {
        ctx: &'a ModuleContext<'a>,
        resolved: &'a [Option<TypeInner>],
        local_origins: &'a [Option<Handle<LocalVariable>>],
        escaped_locals: &'a HashSet<Handle<LocalVariable>>,
        total_local_loads: &'a [usize],
        watchdog_locals: &'a [bool],
        func_local_tys: &'a [Handle<naga::Type>],
        func_local_inits: &'a [Option<u32>],
        any_changed: bool,
    }

    fn walk_block(
        block: &mut Block,
        is_root: bool,
        exprs: &mut Arena<Expression>,
        wctx: &mut WalkCtx<'_>,
        stats: &mut IrOptStats,
    ) {
        let old_block = std::mem::replace(block, Block::new());
        let mut new_block = Block::with_capacity(old_block.len());
        // Track straight-line literal `u32` stores to locals immediately preceding a `Loop`.
        let mut known_u32_local: HashMap<Handle<LocalVariable>, u32> = HashMap::new();
        let mut seen_nested_cf = false;

        for (stmt, span) in old_block.span_into_iter() {
            match stmt {
                Statement::Store { pointer, value } => {
                    if let Expression::LocalVariable(lv) = exprs[pointer] {
                        if let Some(k) = extract_u32_lit(wctx.ctx, exprs, value) {
                            known_u32_local.insert(lv, k);
                        } else {
                            known_u32_local.remove(&lv);
                        }
                    } else if let Some(lv) = wctx.local_origins[pointer.index()] {
                        known_u32_local.remove(&lv);
                    }
                    new_block.push(Statement::Store { pointer, value }, span);
                }
                Statement::Loop {
                    mut body,
                    mut continuing,
                    break_if,
                } => {
                    let mut unwrapped_block: Option<Block> = None;
                    let mut structured_this_loop = false;
                    if !wctx.any_changed
                        && continuing.is_empty()
                        && break_if.is_none()
                        && !body.is_empty()
                    {
                        // Determine `entry_pc` hint for this loop's switch selector local (if any).
                        let pc_hint = body.last().and_then(|last| {
                            if let Statement::Switch { selector, .. } = last
                                && let Expression::Load { pointer } = exprs[*selector]
                                && let Expression::LocalVariable(pc_lv) = exprs[pointer]
                            {
                                if let Some(&k) = known_u32_local.get(&pc_lv) {
                                    Some((pc_lv, k))
                                } else if is_root && !seen_nested_cf {
                                    wctx.func_local_inits[pc_lv.index()].map(|k| (pc_lv, k))
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        });

                        if let Some(res) = try_structure_dispatcher_loop(
                            wctx.ctx,
                            &mut body,
                            exprs,
                            wctx.resolved,
                            wctx.local_origins,
                            wctx.escaped_locals,
                            wctx.total_local_loads,
                            wctx.watchdog_locals,
                            pc_hint,
                            wctx.func_local_tys,
                            stats,
                        ) {
                            wctx.any_changed = true;
                            structured_this_loop = true;
                            if let DispatcherResult::Unwrapped(ub) = res {
                                unwrapped_block = Some(ub);
                            }
                        }
                    }

                    known_u32_local.clear();
                    seen_nested_cf = true;

                    if let Some(ub) = unwrapped_block {
                        for (s, sp) in ub.span_into_iter() {
                            new_block.push(s, sp);
                        }
                    } else {
                        if !structured_this_loop {
                            walk_block(&mut body, false, exprs, wctx, stats);
                            walk_block(&mut continuing, false, exprs, wctx, stats);
                        }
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
                Statement::Block(mut inner) => {
                    walk_block(&mut inner, false, exprs, wctx, stats);
                    known_u32_local.clear();
                    seen_nested_cf = true;
                    new_block.push(Statement::Block(inner), span);
                }
                Statement::If {
                    condition,
                    mut accept,
                    mut reject,
                } => {
                    walk_block(&mut accept, false, exprs, wctx, stats);
                    walk_block(&mut reject, false, exprs, wctx, stats);
                    known_u32_local.clear();
                    seen_nested_cf = true;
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
                    for c in &mut cases {
                        walk_block(&mut c.body, false, exprs, wctx, stats);
                    }
                    known_u32_local.clear();
                    seen_nested_cf = true;
                    new_block.push(Statement::Switch { selector, cases }, span);
                }
                other => {
                    new_block.push(other, span);
                }
            }
        }

        *block = new_block;
    }

    let mut wctx = WalkCtx {
        ctx,
        resolved: &resolved,
        local_origins: &local_origins,
        escaped_locals: &escaped_locals,
        total_local_loads: &total_local_loads,
        watchdog_locals: &watchdog_locals,
        func_local_tys: &func_local_tys,
        func_local_inits: &func_local_inits,
        any_changed: false,
    };
    let mut body = std::mem::take(&mut func.body);
    walk_block(&mut body, true, &mut func.expressions, &mut wctx, stats);
    func.body = body;

    if wctx.any_changed {
        rebuild_expressions_in_emit_order(func);
    }
}
