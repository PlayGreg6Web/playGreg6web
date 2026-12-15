#![forbid(unsafe_code)]

//! Post-lowering semantics-preserving Naga IR optimization pass (`#2137`, `#2164`, Refs `#663`, `#482`).
//!
//! Runs after `compact_module_bindings` and before `naga::valid::Validator` / WGSL emission to
//! shrink emitted WGSL size, reduce Dawn/Tint compilation latency, and lower GPU VGPR register
//! pressure while preserving 100% of observable shader semantics (including IEEE-754 `NaN` /
//! `-0.0` float edge cases, `@group/@binding` globals, entry-point interfaces, and reflection
//! metadata).
//!
//! Passes applied to each entry point and helper function (iterated to a bounded fixpoint):
//! 1. **Identity & round-trip `As` / bitcast cancellation:**
//!    * `bitcast<T>(x)` where `type(x) == T` -> `x`
//!    * `T(x)` (numeric identity conversion with matching scalar kind & width) -> `x`
//!    * `bitcast<T>(bitcast<U>(x))` where `type(x) == T` and bitwidths match -> `x`
//! 2. **Exact constant folding on pure expressions:**
//!    * `Unary` / `Binary` on scalar `u32`, `i32`, `bool` literals (WGSL wrapping integer
//!      arithmetic, safe `Div`/`Mod` skipping division by zero and `i32::MIN / -1`, shifts
//!      masking shift count `< 32`).
//!    * `Select { condition: Literal(Bool(b)), accept, reject }` -> `accept` or `reject`.
//!    * `AccessIndex { base: Splat { value, .. }, .. }` -> `value`.
//!    * `AccessIndex { base: Compose { components, .. }, index }` -> `components[index]`
//!      (strictly when components map 1-to-1 to elements, never mis-indexing flattened vectors).
//!    * Pure scalar literal bitcasts (`u32 <-> i32`, `f32 -> u32/i32`, and safe finite normal
//!      `u32/i32 -> f32` matching Tint const-eval rules).
//! 3. **Safe integer/boolean algebraic identities (strictly preserving IEEE-754 float semantics):**
//!    * `x + 0`, `0 + x`, `x - 0`, `x * 1`, `1 * x`, `x | 0`, `0 | x`, `x ^ 0`, `0 ^ x`,
//!      `x & ~0`, `~0 & x`, `x << 0`, `x >> 0`, `x & x`, `x | x` -> `x` (integer only).
//!    * `x ^ x` -> `0` (scalar integer, pure `x`).
//!    * `select(a, a, c)` -> `a`.
//!    * `!!b` -> `b`.
//!    * Never folds float `x * 0.0` or `x + 0.0` (`NaN` / `-0.0` preserved).
//! 4. **Cross-block & loop-invariant Store-to-Load local variable forwarding (`#2164`, `#2419`):**
//!    * Tracks non-escaped `LocalVariable`s across straight-line `Block`s (including pre-emitted
//!      `LocalVariable.init` values at function entry), propagates CF-safe known values into
//!      `Block`/`If`/`Switch` branches and loop-invariant entries into `Loop` bodies/continuing,
//!      invalidates written locals and load-dependent values across mutations/barriers/control flow,
//!      and drops provably redundant identical stores (`v = v`).
//!    * Forwards dominating SSA values directly into `Expression::Load { pointer: LocalVariable }`,
//!      enabling dead-store elimination, dead-local pruning, and further bitcast/constant folding.
//! 5. **Intra-block Common Subexpression Elimination (CSE) & post-CSE chained bitcast collapse:**
//!    * Scoped dominance-respecting value numbering over pure value expressions (`Binary`, `Unary`,
//!      `As`, `Splat`, `Compose`, `Swizzle`, value `Access`/`AccessIndex`, `Select`, `Math`,
//!      `Relational`) and immutable read-only global `Load`s.
//!    * Collapses single-use transitive bitcasts (`bitcast<T>(bitcast<U>(x)) -> bitcast<T>(x)`).
//! 6. **Structured-CFG Dead Store Elimination (DSE), dead-local pruning & arena compaction:**
//!    * Backward liveness analysis over `Block`/`If`/`Switch`/`Loop` drops overwritten or
//!      dead-at-exit `Statement::Store` writes to non-escaped locals.
//!    * Removes `LocalVariable`s that are never loaded and never escaped by pointer (`Call`,
//!      `Atomic`, `WorkGroupUniformLoad`, `RayQuery`, etc.) and whose `Store`s have transitively
//!      pure values/indices.
//!    * Prunes unreferenced pure expressions and unreferenced non-escaped local `Load`s from
//!      `Statement::Emit` ranges while strictly preserving side-effecting / memory / derivative
//!      expressions (`ImageSample`, `ImageLoad`, `ImageQuery`, `Derivative`, `CallResult`,
//!      `AtomicResult`, `WorkGroupUniformLoadResult`, `Subgroup*`, `RayQuery*`, `Cooperative*`).
//!    * Compacts the function expression arena in strictly order-preserving topological order so
//!      no dead expressions or dangling `LocalVariable` handles survive into validation or WGSL.
//! 7. **Read-only `var<private>` promotion (`promote_ro_private`, `#2419`):**
//!    * Detects constant-initialized `AddressSpace::Private` globals (e.g. `pg6_rodata_*`) that
//!      are never written to or escaped by pointer, folding constant-indexed reads directly to
//!      constant values and promoting dynamic-indexed/composite reads to immutable module-scope
//!      `const` declarations.
//! 8. **Dead module-scope item pruning (`dead_module_items`, `#2419`):**
//!    * Performs transitive reachability from all `entry_points` and removes unreachable
//!      `WorkGroup` / `Private` globals and unreachable helper functions while preserving all
//!      `@group/@binding` and non-{`WorkGroup`, `Private`} globals.

mod algebraic;
mod bool_bitwise;
mod bounds_guard_opt;
mod cfg_coalesce;
mod coalesce_locals;
mod compact;
mod cse;
mod dead_branch;
mod dead_locals;
mod dead_module_items;
mod dead_stores;
mod dispatch_cfg;
mod dispatch_loops;
mod expr_canon;
mod expr_depth;
mod hoist;
mod hoist_ro_loads;
mod if_convert;
mod ir_helpers;
mod known_bits;
mod licm;
mod local_forward;
mod math_casts;
mod oneshot_loop_opt;
mod post_bounds_cleanup;
mod promote_ro_private;
mod retype_locals;
mod retype_u32_to_f32;
mod scoped_single_def;
mod simplify;
mod ssa_promote;
mod tint_robust_clamps;
mod type_infer;
mod wgsl_safety;

#[cfg(test)]
mod tests_bisect_config;
#[cfg(test)]
mod tests_bool_bitwise;
#[cfg(test)]
mod tests_compute_perf;
#[cfg(test)]
mod tests_dispatch_loops_coalesce;
#[cfg(test)]
mod tests_bounds_guard_opt;
#[cfg(test)]
mod tests_expr_canon;
#[cfg(test)]
mod tests_if_convert;
#[cfg(test)]
mod tests_oneshot_loop_opt;
#[cfg(test)]
mod tests_post_bounds_cleanup;
#[cfg(test)]
mod tests_scoped_single_def;
#[cfg(test)]
mod tests_ssa_promote;

pub use self::bool_bitwise::{
    lower_function_logical_ops_to_bitwise, lower_module_logical_ops_to_bitwise,
};
pub use self::cfg_coalesce::CfgCoalesceStats;
pub use self::coalesce_locals::{
    CoalesceLocalsStats, coalesce_function_locals, coalesce_module_locals,
};
pub use self::dead_module_items::{DeadModuleItemsStats, prune_dead_module_items};
pub use self::expr_depth::{
    MAX_WGSL_NESTING_BUDGET, flatten_function_deep_expressions, flatten_module_deep_expressions,
    wgsl_max_nesting_depth,
};
pub use self::licm::{LicmStats, hoist_function_loop_invariants, hoist_module_loop_invariants};
pub use self::promote_ro_private::{PromoteRoPrivateStats, promote_readonly_private_globals};
pub use self::tint_robust_clamps::drop_tint_redundant_index_clamps;
pub use self::wgsl_safety::{
    sanitize_module_float_literals_and_const_bitcasts, validate_function_expression_scopes,
    validate_module_expression_scopes,
};

use naga::{
    Arena, ArraySize, Block, Constant, Expression, Function, GlobalVariable, Handle, LocalVariable,
    Module, Override, Scalar, Span, Statement, Type, TypeInner, UniqueArena,
};

use self::cfg_coalesce::coalesce_cfg_non_interfering_locals;
use self::coalesce_locals::{coalesce_non_interfering_locals, promote_single_def_locals};
use self::compact::compact_live_expressions_and_emits;
use self::cse::eliminate_common_subexpressions;
use self::dead_branch::fold_dead_branches_and_trim_unreachable;
use self::dead_locals::prune_dead_locals;
use self::dead_stores::eliminate_dead_stores;
use self::dispatch_cfg::{
    compute_func_barrier_or_uniform_flags, structure_dispatch_switches,
};
use self::hoist::{
    convert_diamond_ifs_to_select, deduplicate_pure_const_helper_calls,
    hoist_dispatch_invariant_array_lengths,
};
use self::hoist_ro_loads::hoist_dispatch_invariant_ro_loads;
use self::ir_helpers::compute_local_ptr_origins;
use self::licm::hoist_loop_invariant_code_with_ctx;
use self::local_forward::forward_local_loads;
use self::retype_locals::retype_f32_locals_to_u32;
use self::retype_u32_to_f32::retype_u32_locals_to_f32;
use self::scoped_single_def::promote_scoped_single_def_locals;
use self::simplify::{collapse_single_use_chained_bitcasts, simplify_expressions};

/// Maximum fixed-point optimization iterations per function.
const MAX_OPT_PASSES: usize = 12;

/// Minimum surviving `LocalVariable` count before running full structured-CFG interference-graph
/// coloring (`cfg_coalesce`). Functions with fewer than 6 locals have zero GPU VGPR spill
/// pressure, so skipping coloring avoids unnecessary WAR/WAW serialization on tiny kernels.
const CFG_COALESCE_MIN_LOCALS: usize = 6;

/// Sanitized counters summarizing Naga IR optimizations applied to a shader module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IrOptStats {
    /// Identity (`bitcast<T>(x) -> x`) and round-trip (`bitcast<T>(bitcast<U>(x)) -> x`) casts cancelled.
    pub bitcasts_cancelled: usize,
    /// Redundant identity numeric casts (`T(x) -> x`) and bit-exact literal/splat `As` conversions folded.
    pub casts_folded: usize,
    /// Pure constant expressions folded (`Binary`, `Unary`, `Select`, bitcast `As`).
    pub constants_folded: usize,
    /// Bit-exact `Expression::Math` literal constant folds and algebraic/idempotent identities folded.
    pub math_ops_folded: usize,
    /// Safe integer/boolean algebraic identities simplified (`x + 0`, `x * 1`, `x * 0`, `x / 1`, `x % 1`, `x & 0`, `x | 0`, `x | ~0`, `x ^ 0`, `x & ~0`, `x << 0`, `x >> 0`, `x ^ x`, `x - x`, `x & x`, `x | x`, `select(a, a, c)`, `select(r, a, !c)`, `!!b`, `~~x`, `--x`, `!(a == b)`, nested shifts).
    pub identities_simplified: usize,
    /// Unsigned integer power-of-two strength reductions (`x / 2^k -> x >> k`, `x % 2^k -> x & (2^k - 1)`, `x * 2^k -> x << k`).
    pub strength_reductions: usize,
    /// Constant-index vector/aggregate extractions folded through `Splat`, `Compose`, and `Swizzle`.
    pub vector_extracts_folded: usize,
    /// Constant-condition `If` branches folded, empty pure `If`s pruned, and unreachable tails trimmed after `Return`/`Break`/`Continue`/`Kill`.
    pub dead_branches_folded: usize,
    /// Local variable `Load` expressions forwarded directly from dominating intra-block stores or initializers.
    pub locals_forwarded: usize,
    /// Duplicate pure expressions deduplicated by intra-block Common Subexpression Elimination (CSE).
    pub cse_eliminated: usize,
    /// Duplicate immutable `Load` expressions from read-only `@group/@binding` globals (`Uniform` / `Storage(LOAD)`) deduplicated by intra-block CSE.
    pub readonly_loads_cse: usize,
    /// Dead `LocalVariable` declarations removed along with their pure stores.
    pub dead_locals_removed: usize,
    /// Overwritten, unreachable-exit, or provably redundant `Statement::Store` writes to non-escaped locals eliminated.
    pub dead_stores_eliminated: usize,
    /// Unreferenced pure expressions pruned from `Statement::Emit` ranges.
    pub dead_emits_trimmed: usize,
}

impl IrOptStats {
    /// Total optimization actions applied across all categories.
    pub const fn total_changes(&self) -> usize {
        self.bitcasts_cancelled
            + self.casts_folded
            + self.constants_folded
            + self.math_ops_folded
            + self.identities_simplified
            + self.strength_reductions
            + self.vector_extracts_folded
            + self.dead_branches_folded
            + self.locals_forwarded
            + self.cse_eliminated
            + self.readonly_loads_cse
            + self.dead_locals_removed
            + self.dead_stores_eliminated
            + self.dead_emits_trimmed
    }

    /// `true` when no optimization fired.
    pub const fn is_zero(&self) -> bool {
        self.bitcasts_cancelled == 0
            && self.casts_folded == 0
            && self.constants_folded == 0
            && self.math_ops_folded == 0
            && self.identities_simplified == 0
            && self.strength_reductions == 0
            && self.vector_extracts_folded == 0
            && self.dead_branches_folded == 0
            && self.locals_forwarded == 0
            && self.cse_eliminated == 0
            && self.readonly_loads_cse == 0
            && self.dead_locals_removed == 0
            && self.dead_stores_eliminated == 0
            && self.dead_emits_trimmed == 0
    }

    /// Accumulate counters from `other` into `self`.
    pub fn merge_from(&mut self, other: Self) {
        self.bitcasts_cancelled += other.bitcasts_cancelled;
        self.casts_folded += other.casts_folded;
        self.constants_folded += other.constants_folded;
        self.math_ops_folded += other.math_ops_folded;
        self.identities_simplified += other.identities_simplified;
        self.strength_reductions += other.strength_reductions;
        self.vector_extracts_folded += other.vector_extracts_folded;
        self.dead_branches_folded += other.dead_branches_folded;
        self.locals_forwarded += other.locals_forwarded;
        self.cse_eliminated += other.cse_eliminated;
        self.readonly_loads_cse += other.readonly_loads_cse;
        self.dead_locals_removed += other.dead_locals_removed;
        self.dead_stores_eliminated += other.dead_stores_eliminated;
        self.dead_emits_trimmed += other.dead_emits_trimmed;
    }
}

/// Read-only module-level tables needed to infer types and pure helpers inside any [Function].
pub(super) struct ModuleContext<'a> {
    pub(super) types: &'a UniqueArena<Type>,
    pub(super) constants: &'a Arena<Constant>,
    pub(super) overrides: &'a Arena<Override>,
    pub(super) global_variables: &'a Arena<GlobalVariable>,
    pub(super) func_ret_types: &'a [Option<Handle<Type>>],
    pub(super) pure_const_helpers: &'a [bool],
    pub(super) func_has_barrier_or_uniform_op: &'a [bool],
    pub(super) u32_ty: Option<Handle<Type>>,
    pub(super) f32_ty: Option<Handle<Type>>,
}

/// Returns `true` for Naga-validation placeholder stubs whose bodies are stripped and replaced
/// with side-effecting / global-memory runtime prelude implementations after WGSL emission
/// (e.g. `pg6_load32_stub` / `pg6_bvh_intersect` in `rdna2_to_wgsl/wgsl_emit.rs`).
///
/// The read-only dynamic descriptor heap stubs (`pg6_dyn_word_stub`, `pg6_dyn_resolve_stub`,
/// `pg6_dyn_load32_stub`) read strictly immutable dispatch-wide bindings (`pg6_dyn_meta`,
/// `pg6_dyn_arena`, `pg6_dyn_ctx`) and have multi-arg / vector signatures (never speculatively
/// hoisted by `hoist`), so they are safe for dominated CSE (`ir_opt::cse`).
fn is_external_prelude_stub_name(name: Option<&str>) -> bool {
    if matches!(
        name,
        Some("pg6_dyn_word_stub" | "pg6_dyn_resolve_stub" | "pg6_dyn_load32_stub")
    ) {
        return false;
    }
    matches!(
        name,
        Some("pg6_load32_stub" | "pg6_bvh_intersect" | "pg6_load32")
    ) || name.is_some_and(|n| n.ends_with("_stub"))
}

/// Returns `true` iff `ty` is a pure value type (scalar, vector, matrix, fixed-size array of pure
/// value types, or non-I/O struct of pure value types — never pointers, handles, textures,
/// samplers, atomics, ray queries, acceleration structures, or runtime-sized arrays).
fn is_pure_value_type(types: &UniqueArena<Type>, ty: Handle<Type>, depth: usize) -> bool {
    if depth >= 16 {
        return false;
    }
    match &types[ty].inner {
        TypeInner::Scalar(_) | TypeInner::Vector { .. } | TypeInner::Matrix { .. } => true,
        TypeInner::Array {
            base,
            size: ArraySize::Constant(_),
            ..
        } => is_pure_value_type(types, *base, depth + 1),
        TypeInner::Struct { members, .. } => members
            .iter()
            .all(|m| m.binding.is_none() && is_pure_value_type(types, m.ty, depth + 1)),
        _ => false,
    }
}

/// Returns `true` iff `func` could be speculatively hoisted to function entry by
/// `hoist::deduplicate_pure_const_helper_calls` (1 scalar `u32`/`i32`/`f32` argument).
/// Such helpers must also be transitively loop-free to guarantee termination under speculative
/// hoisting; multi-argument or vector-argument helpers (such as `pg6_byte_perm`, `pg6_perm_b32`,
/// `pg6_pack_half_pair`) are only deduplicated at strictly dominated call sites by `cse`.
fn is_speculatively_hoistable_signature(types: &UniqueArena<Type>, func: &Function) -> bool {
    func.arguments.len() == 1
        && matches!(
            types[func.arguments[0].ty].inner,
            TypeInner::Scalar(Scalar::U32 | Scalar::I32 | Scalar::F32)
        )
}

fn check_helper_body_purity(
    block: &Block,
    func_handle: Handle<Function>,
    local_origins: &[Option<Handle<LocalVariable>>],
    pure_callees: &[bool],
    loop_free_callees: &[bool],
) -> (bool, bool) {
    let mut loop_free = true;
    let mut stack: Vec<&Block> = vec![block];
    while let Some(cur) = stack.pop() {
        for stmt in cur.iter() {
            match stmt {
                Statement::Emit(_)
                | Statement::Break
                | Statement::Continue
                | Statement::Return { .. } => {}
                Statement::Block(inner) => stack.push(inner),
                Statement::If { accept, reject, .. } => {
                    stack.push(accept);
                    stack.push(reject);
                }
                Statement::Switch { cases, .. } => {
                    for case in cases {
                        stack.push(&case.body);
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    loop_free = false;
                    stack.push(body);
                    stack.push(continuing);
                }
                Statement::Store { pointer, .. } => {
                    if local_origins
                        .get(pointer.index())
                        .copied()
                        .flatten()
                        .is_none()
                    {
                        return (false, false);
                    }
                }
                Statement::Call {
                    function,
                    arguments,
                    ..
                } => {
                    if *function == func_handle
                        || !pure_callees.get(function.index()).copied().unwrap_or(false)
                    {
                        return (false, false);
                    }
                    if arguments.iter().any(|arg| {
                        local_origins
                            .get(arg.index())
                            .copied()
                            .flatten()
                            .is_some()
                    }) {
                        return (false, false);
                    }
                    if !loop_free_callees
                        .get(function.index())
                        .copied()
                        .unwrap_or(false)
                    {
                        loop_free = false;
                    }
                }
                // Forbids Kill, ControlBarrier, MemoryBarrier, ImageStore, ImageAtomic,
                // Atomic, WorkGroupUniformLoad, RayQuery, Subgroup*, CooperativeStore,
                // RayPipelineFunction.
                _ => return (false, false),
            }
        }
    }
    (true, loop_free)
}

fn check_helper_exprs_purity(
    func: &Function,
    func_handle: Handle<Function>,
    local_origins: &[Option<Handle<LocalVariable>>],
    pure_callees: &[bool],
) -> bool {
    for (_, expr) in func.expressions.iter() {
        let ok = match expr {
            Expression::Literal(_)
            | Expression::Constant(_)
            | Expression::ZeroValue(_)
            | Expression::FunctionArgument(_)
            | Expression::LocalVariable(_)
            | Expression::Access { .. }
            | Expression::AccessIndex { .. }
            | Expression::Splat { .. }
            | Expression::Swizzle { .. }
            | Expression::Compose { .. }
            | Expression::Unary { .. }
            | Expression::Binary { .. }
            | Expression::Select { .. }
            | Expression::Relational { .. }
            | Expression::Math { .. }
            | Expression::As { .. } => true,
            Expression::Load { pointer } => local_origins
                .get(pointer.index())
                .copied()
                .flatten()
                .is_some(),
            Expression::CallResult(callee) => {
                *callee != func_handle
                    && pure_callees.get(callee.index()).copied().unwrap_or(false)
            }
            // Forbids GlobalVariable, Override, ImageSample, ImageLoad, ImageQuery,
            // Derivative, ArrayLength, AtomicResult, WorkGroupUniformLoadResult,
            // Subgroup*, RayQuery*, Cooperative*.
            _ => false,
        };
        if !ok {
            return false;
        }
    }
    true
}

/// Dynamically analyze every helper function in `module.functions` to identify 100% pure,
/// side-effect-free, deterministic value helpers safe for CSE (`ir_opt::cse`) and constant-arg
/// deduplication (`ir_opt::hoist`).
///
/// A helper is pure iff:
/// - It is not an external/post-emission-replaced RT prelude stub (`pg6_load32_stub`,
///   `pg6_bvh_intersect`, `pg6_load32`, `*_stub`).
/// - It returns a non-binding pure value type (`f.result.is_some()`) and takes only non-binding
///   pure value arguments (never pointers, handles, textures, samplers, atomics, or ray queries),
///   and all local variables have pure value types.
/// - Its expressions and statements perform zero global reads/writes (`GlobalVariable`,
///   `ArrayLength`, `Override`), zero barriers (`ControlBarrier`, `MemoryBarrier`,
///   `WorkGroupUniformLoad`), zero atomics, zero subgroup/derivative/texture/ray-query/cooperative
///   ops, zero `Kill`/`discard`, and all `Load`/`Store` ops target strictly function-local
///   variables.
/// - Any nested `Statement::Call` targets another verified pure helper (propagated bottom-up to
///   a bounded fixpoint, rejecting recursion).
/// - 1-argument scalar-hoistable helpers (`u32`/`i32`/`f32`) are additionally required to be
///   transitively loop-free so `hoist::deduplicate_pure_const_helper_calls` never speculatively
///   hoists a loop to function entry.
///
/// This automatically recognizes all emitted pure runtime helpers — including
/// `pg6_u32_bits_to_float`, `pg6_unpack_half_pair`, `pg6_pack_half_pair`, `pg6_byte_perm`,
/// `pg6_perm_b32`, `pg6_runtime_*`, `pg6_unpack_half_lo/hi`, `pg6_f32_to_f16`, `pg6_f16_to_f32`,
/// and `pg6_bitfield_extract*` — while staying strictly bit-exact for `NaN`, `-0.0`, and `INT_MIN`.
fn compute_pure_const_helpers(module: &Module) -> Vec<bool> {
    let n = module.functions.len();
    if n == 0 {
        return Vec::new();
    }

    let mut eligible = vec![false; n];
    let mut hoistable_sig = vec![false; n];
    let mut all_local_origins: Vec<Vec<Option<Handle<LocalVariable>>>> = Vec::with_capacity(n);

    for (fh, f) in module.functions.iter() {
        let idx = fh.index();
        let sig_ok = !is_external_prelude_stub_name(f.name.as_deref())
            && !f.body.is_empty()
            && f.result
                .as_ref()
                .is_some_and(|r| r.binding.is_none() && is_pure_value_type(&module.types, r.ty, 0))
            && f.arguments
                .iter()
                .all(|a| a.binding.is_none() && is_pure_value_type(&module.types, a.ty, 0))
            && f.local_variables
                .iter()
                .all(|(_, lv)| is_pure_value_type(&module.types, lv.ty, 0));
        eligible[idx] = sig_ok;
        hoistable_sig[idx] = sig_ok && is_speculatively_hoistable_signature(&module.types, f);
        all_local_origins.push(if sig_ok {
            compute_local_ptr_origins(f)
        } else {
            Vec::new()
        });
    }

    // Bottom-up fixpoint: start conservative (`false`) and mark pure only once every callee is
    // already proven pure (automatically rejects recursion / cycles).
    let mut pure = vec![false; n];
    let mut loop_free = vec![false; n];
    for _ in 0..n.min(32) {
        let mut changed = false;
        for (fh, f) in module.functions.iter() {
            let idx = fh.index();
            if !eligible[idx] || pure[idx] {
                continue;
            }
            let local_origins = &all_local_origins[idx];
            if !check_helper_exprs_purity(f, fh, local_origins, &pure) {
                continue;
            }
            let (body_pure, body_loop_free) =
                check_helper_body_purity(&f.body, fh, local_origins, &pure, &loop_free);
            if body_pure && (!hoistable_sig[idx] || body_loop_free) {
                pure[idx] = true;
                loop_free[idx] = body_loop_free;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    pure
}

/// Canonical pass names recognized by `--ir-opt-disable=<comma-list>` (#3378).
pub const KNOWN_IR_OPT_PASSES: &[&str] = &[
    "simplify",
    "expr_canon",
    "dead_branch",
    "oneshot_loop",
    "diamond_if_select",
    "dispatch_switch",
    "local_forward",
    "ssa_promote",
    "single_def",
    "scoped_single_def",
    "hoist_array_length",
    "hoist_ro_loads",
    "licm",
    "cse",
    "chained_bitcast",
    "dead_stores",
    "dead_locals",
    "retype_locals",
    "if_convert",
    "bounds_guard",
    "post_bounds_cleanup",
    "coalesce_locals",
    "cfg_coalesce",
    "dedup_const_helpers",
    "dead_module_items",
    "promote_ro_private",
    // Post-`binding_pack` `pg6_ro_pack` passes (`binding_pack_ro_hoist.rs`, `binding_pack_ro_opt.rs`).
    "ro_hoist",
    "ro_opt",
];

/// Resolve a `--ir-opt-disable` name to its [`KNOWN_IR_OPT_PASSES`] entry, also accepting the
/// pass's module name (`oneshot_loop_opt`, `bounds_guard_opt`, `binding_pack_ro_hoist`, ...).
pub fn canonical_ir_opt_pass_name(name: &str) -> Option<&'static str> {
    let base = name.strip_prefix("binding_pack_").unwrap_or(name);
    [name, base, base.strip_suffix("_opt").unwrap_or(base)]
        .into_iter()
        .find_map(|n| KNOWN_IR_OPT_PASSES.iter().copied().find(|k| *k == n))
}

/// Fine-grained `ir_opt` bisect configuration (`--no-ir-opt` and `--ir-opt-disable=...`, #3378).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct IrOptConfig {
    pub disable_all: bool,
    pub disabled_passes: std::collections::BTreeSet<String>,
}

impl IrOptConfig {
    #[inline]
    pub fn is_enabled(&self, pass: &str) -> bool {
        !self.disable_all && !self.disabled_passes.contains(pass)
    }

    pub fn parse_disable_list(csv: &str) -> Result<std::collections::BTreeSet<String>, String> {
        let mut out = std::collections::BTreeSet::new();
        for raw in csv.split(',') {
            let name = raw.trim().to_ascii_lowercase();
            if name.is_empty() {
                continue;
            }
            let Some(known) = canonical_ir_opt_pass_name(&name) else {
                return Err(format!(
                    "unknown ir_opt pass '{name}' for --ir-opt-disable (valid passes: {})",
                    KNOWN_IR_OPT_PASSES.join(", ")
                ));
            };
            out.insert(known.to_string());
        }
        if out.is_empty() {
            return Err("--ir-opt-disable requires at least one pass name".to_string());
        }
        Ok(out)
    }
}

/// Shader bisect flags shared between `pack-rdna2`, `translate-rdna2`, and `Rdna2TranslateOptions` (#3378).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ShaderBisectOptions {
    pub ir_opt: IrOptConfig,
    pub no_wgsl_minify: bool,
}

impl ShaderBisectOptions {
    /// Try parsing a bisect CLI flag at `args[*idx]`; returns `Ok(true)` if consumed.
    pub fn try_parse_cli_arg(&mut self, args: &[String], idx: &mut usize) -> Result<bool, String> {
        let arg = args[*idx].as_str();
        if arg == "--no-ir-opt" {
            self.ir_opt.disable_all = true;
            return Ok(true);
        }
        if arg == "--no-wgsl-minify" {
            self.no_wgsl_minify = true;
            return Ok(true);
        }
        if let Some(val) = arg.strip_prefix("--ir-opt-disable=") {
            self.ir_opt.disabled_passes.extend(IrOptConfig::parse_disable_list(val)?);
            return Ok(true);
        }
        if arg == "--ir-opt-disable" {
            *idx += 1;
            let val = args
                .get(*idx)
                .ok_or_else(|| "missing value for --ir-opt-disable".to_string())?;
            self.ir_opt.disabled_passes.extend(IrOptConfig::parse_disable_list(val)?);
            return Ok(true);
        }
        Ok(false)
    }
}

/// Optimize every entry point and helper function in `module` in place.
///
/// Never alters `@group/@binding` global declarations, entry point signatures/workgroup sizes,
/// or reflection metadata.
pub fn optimize_module(module: &mut Module) -> IrOptStats {
    optimize_module_with_config(module, &IrOptConfig::default())
}

/// Optimize `module` in place honoring [`IrOptConfig`] bisect switches (`--no-ir-opt`,
/// `--ir-opt-disable=...`, #3378). Always runs float-literal / const-bitcast safety sanitization.
pub fn optimize_module_with_config(module: &mut Module, config: &IrOptConfig) -> IrOptStats {
    if config.disable_all {
        sanitize_module_float_literals_and_const_bitcasts(module);
        return IrOptStats::default();
    }
    let has_f32_local = module
        .entry_points
        .iter()
        .map(|ep| &ep.function)
        .chain(module.functions.iter().map(|(_, f)| f))
        .any(|f| {
            f.local_variables
                .iter()
                .any(|(_, lv)| module.types[lv.ty].inner == TypeInner::Scalar(Scalar::F32))
        });
    let existing_u32_ty = module
        .types
        .iter()
        .find(|(_, t)| t.inner == TypeInner::Scalar(Scalar::U32))
        .map(|(h, _)| h);
    let u32_ty = existing_u32_ty.or_else(|| {
        has_f32_local.then(|| {
            module.types.insert(
                Type {
                    name: None,
                    inner: TypeInner::Scalar(Scalar::U32),
                },
                Span::UNDEFINED,
            )
        })
    });
    let has_u32_local = module
        .entry_points
        .iter()
        .map(|ep| &ep.function)
        .chain(module.functions.iter().map(|(_, f)| f))
        .any(|f| {
            f.local_variables
                .iter()
                .any(|(_, lv)| module.types[lv.ty].inner == TypeInner::Scalar(Scalar::U32))
        });
    let existing_f32_ty = module
        .types
        .iter()
        .find(|(_, t)| t.inner == TypeInner::Scalar(Scalar::F32))
        .map(|(h, _)| h);
    let f32_ty = existing_f32_ty.or_else(|| {
        has_u32_local.then(|| {
            module.types.insert(
                Type {
                    name: None,
                    inner: TypeInner::Scalar(Scalar::F32),
                },
                Span::UNDEFINED,
            )
        })
    });

    let mut total = IrOptStats::default();

    let run_all_functions = |module: &mut Module, total: &mut IrOptStats| {
        let func_ret_types: Vec<Option<Handle<Type>>> = module
            .functions
            .iter()
            .map(|(_, f)| f.result.as_ref().map(|r| r.ty))
            .collect();
        let pure_const_helpers = compute_pure_const_helpers(module);
        let func_has_barrier_or_uniform_op = compute_func_barrier_or_uniform_flags(module);

        for ep in &mut module.entry_points {
            let ctx = ModuleContext {
                types: &module.types,
                constants: &module.constants,
                overrides: &module.overrides,
                global_variables: &module.global_variables,
                func_ret_types: &func_ret_types,
                pure_const_helpers: &pure_const_helpers,
                func_has_barrier_or_uniform_op: &func_has_barrier_or_uniform_op,
                u32_ty,
                f32_ty,
            };
            total.merge_from(optimize_function_with_ctx_and_config(&ctx, &mut ep.function, config));
        }

        let fn_handles: Vec<Handle<Function>> = module.functions.iter().map(|(h, _)| h).collect();
        for fh in fn_handles {
            let ctx = ModuleContext {
                types: &module.types,
                constants: &module.constants,
                overrides: &module.overrides,
                global_variables: &module.global_variables,
                func_ret_types: &func_ret_types,
                pure_const_helpers: &pure_const_helpers,
                func_has_barrier_or_uniform_op: &func_has_barrier_or_uniform_op,
                u32_ty,
                f32_ty,
            };
            let func = &mut module.functions[fh];
            total.merge_from(optimize_function_with_ctx_and_config(&ctx, func, config));
        }
    };

    run_all_functions(module, &mut total);

    // Prune unreachable WorkGroup/Private globals and unreachable helper functions first so
    // dead helper writes cannot block read-only `var<private>` promotion.
    if config.is_enabled("dead_module_items") {
        let _ = prune_dead_module_items(module);
    }

    // Promote read-only constant-initialized `var<private>` globals (e.g. `pg6_rodata_*`) to
    // constant-folded reads / immutable module-scope `const` expressions.
    if config.is_enabled("promote_ro_private") {
        let promo = promote_readonly_private_globals(module, &mut total);
        if promo.const_reads_folded > 0 {
            run_all_functions(module, &mut total);
        }
    }

    // Final module-scope dead-item cleanup: removes newly-unreferenced promoted `var<private>`
    // globals and any helper functions / workgroup globals that became dead after folding.
    if config.is_enabled("dead_module_items") {
        let _ = prune_dead_module_items(module);
    }

    // Ensure post-optimization folding/forwarding never leaves an unsafe `f32` literal or
    // Tint-rejected const-eval `bitcast<f32>(...)` / `unpack2x16float(...)` in the module.
    sanitize_module_float_literals_and_const_bitcasts(module);

    total
}

/// Optimize a single [`Function`] against module-level type/global/function tables.
pub fn optimize_function(module: &Module, func: &mut Function) -> IrOptStats {
    let func_ret_types: Vec<Option<Handle<Type>>> = module
        .functions
        .iter()
        .map(|(_, f)| f.result.as_ref().map(|r| r.ty))
        .collect();
    let pure_const_helpers = compute_pure_const_helpers(module);
    let func_has_barrier_or_uniform_op = compute_func_barrier_or_uniform_flags(module);
    let u32_ty = module
        .types
        .iter()
        .find(|(_, t)| t.inner == TypeInner::Scalar(Scalar::U32))
        .map(|(h, _)| h);
    let f32_ty = module
        .types
        .iter()
        .find(|(_, t)| t.inner == TypeInner::Scalar(Scalar::F32))
        .map(|(h, _)| h);
    let ctx = ModuleContext {
        types: &module.types,
        constants: &module.constants,
        overrides: &module.overrides,
        global_variables: &module.global_variables,
        func_ret_types: &func_ret_types,
        pure_const_helpers: &pure_const_helpers,
        func_has_barrier_or_uniform_op: &func_has_barrier_or_uniform_op,
        u32_ty,
        f32_ty,
    };
    optimize_function_with_ctx(&ctx, func)
}

fn optimize_function_with_ctx(ctx: &ModuleContext<'_>, func: &mut Function) -> IrOptStats {
    optimize_function_with_ctx_and_config(ctx, func, &IrOptConfig::default())
}

fn optimize_function_with_ctx_and_config(
    ctx: &ModuleContext<'_>,
    func: &mut Function,
    config: &IrOptConfig,
) -> IrOptStats {
    if config.disable_all {
        return IrOptStats::default();
    }
    let mut total = IrOptStats::default();

    for _ in 0..MAX_OPT_PASSES {
        let mut pass = IrOptStats::default();

        // 1. Algebraic simplification, known-zero-bits masking, bitcast cancellation, and
        //    constant folding.
        if config.is_enabled("simplify") {
            simplify_expressions(ctx, func, &mut pass);
        }

        // 1b. Exact IEEE-754 f32 literal comparisons, nested select/v_bfi recombination,
        //     integer min/max/clamp normalization, and cast-in-equality elimination.
        if config.is_enabled("expr_canon") {
            let _ = expr_canon::canonicalize_expressions(ctx, func, &mut pass);
        }

        // 2. Path-sensitive & constant-condition dead-branch folding, constant `Switch` folding,
        //    single-iteration `Loop` unwrapping & unreachable statement trimming (#2178, #663).
        if config.is_enabled("dead_branch") {
            fold_dead_branches_and_trim_unreachable(ctx, func, &mut pass);
        }

        // 2b. Unwrap barrier-free one-shot `Statement::Loop`s (1..=3 early breaks) into `If`/`Else`.
        if config.is_enabled("oneshot_loop") {
            pass.dead_branches_folded += oneshot_loop_opt::unwrap_one_shot_loops(ctx, func);
        }

        // 3. Branch-free diamond `If/Else -> Select` if-conversion for same-local single-store
        //    diamonds (e.g. dispatcher `_pg6_pc` transfers).
        if config.is_enabled("diamond_if_select") {
            convert_diamond_ifs_to_select(ctx, func, &mut pass);
        }

        // 3b. Acyclic `Switch`-dispatcher CFG structuring & unreachable-case pruning.
        if config.is_enabled("dispatch_switch") {
            structure_dispatch_switches(ctx, func, &mut pass);
        }

        // 4. Cross-block, branch-condition, switch-case & loop-invariant Store-to-Load local
        //    forwarding (including self-updating `lv = f(old_lv)` stores) (#2164), plus
        //    multi-def reaching-definitions & baked-SSA leaf promotion.
        if config.is_enabled("local_forward") {
            forward_local_loads(ctx, func, &mut pass);
        }
        if config.is_enabled("ssa_promote") {
            pass.locals_forwarded += ssa_promote::promote_reaching_local_defs(ctx, func);
        }

        // 4b. Write-once / single-dominating-def local SSA promotion (#2419).
        if config.is_enabled("single_def") {
            let single_def_promoted = promote_single_def_locals(ctx.global_variables, func);
            pass.locals_forwarded += single_def_promoted;
        }

        // 4c. Scoped single-def `var` -> `let`: one store in any block preceding every load in
        //     that same block (#2419).
        if config.is_enabled("scoped_single_def") {
            pass.locals_forwarded += promote_scoped_single_def_locals(func);
        }

        // 5. Dispatch-invariant `arrayLength` / clamp hoisting.
        if config.is_enabled("hoist_array_length") {
            hoist_dispatch_invariant_array_lengths(ctx, func, &mut pass);
        }

        // 5b. Dispatch-invariant constant-index read-only Uniform & clamped Storage(LOAD) hoisting.
        if config.is_enabled("hoist_ro_loads") {
            hoist_dispatch_invariant_ro_loads(ctx, func, &mut pass);
        }

        // 5c. Loop-Invariant Code Motion (LICM) for pure ALU, bitcasts & safe Uniform loads (#2419).
        let extra_changed = if config.is_enabled("licm") {
            !hoist_loop_invariant_code_with_ctx(ctx, func).is_zero()
        } else {
            false
        };

        // 6. Scoped Common Subexpression Elimination (CSE) for pure expressions, `arrayLength`,
        //    immutable read-only global loads, and path-sensitive `Select` folding (#2164, #2178).
        if config.is_enabled("cse") {
            eliminate_common_subexpressions(ctx, func, &mut pass);
        }

        // 7. Post-CSE transitive bitcast bypass (`bitcast<T>(bitcast<U>(x))` -> `bitcast<T>(x)`).
        if config.is_enabled("chained_bitcast") {
            collapse_single_use_chained_bitcasts(ctx, func, &mut pass);
        }

        // Trim newly-unreferenced pure expressions and dead local `Load`s BEFORE DSE so
        // `eliminate_dead_stores` immediately observes exact liveness in the same iteration.
        if !pass.is_zero() || extra_changed {
            compact_live_expressions_and_emits(func, &mut pass);
        }

        // 8. Structured-CFG Dead Store Elimination (DSE) for non-escaped locals.
        if config.is_enabled("dead_stores") {
            eliminate_dead_stores(func, &mut pass);
        }

        // 9. Dead local-variable pruning (locals never loaded or escaped by pointer, whose
        //    stores have transitively pure values and indices).
        if config.is_enabled("dead_locals") {
            prune_dead_locals(func, &mut pass);
        }

        // 10. Bitcast-free scalar `f32 -> u32` local variable retyping for integer-heavy VGPRs,
        //     and pure-float `u32 -> f32` retyping for float-only SGPRs.
        if config.is_enabled("retype_locals") {
            if let Some(u32_ty) = ctx.u32_ty {
                retype_f32_locals_to_u32(ctx, func, u32_ty, &mut pass);
            }
            if let Some(f32_ty) = ctx.f32_ty {
                retype_u32_locals_to_f32(ctx, func, f32_ty, &mut pass);
            }
        }

        // 10b. Generalized branchless if-conversion for f32/vecN, 1-sided predicated `If`s, and
        //      small pure-ALU diamonds (after `retype_*` so bitcast-free u32 locals stay u32).
        if config.is_enabled("if_convert") {
            pass.dead_branches_folded += if_convert::convert_small_pure_ifs_to_select(ctx, func);
        }

        // 11. Dead pure-expression & dead local-load Emit trimming and order-preserving
        //     expression arena compaction.
        compact_live_expressions_and_emits(func, &mut pass);

        total.merge_from(pass);
        if pass.is_zero() && !extra_changed {
            break;
        }
    }
    if config.is_enabled("bounds_guard") {
        bounds_guard_opt::optimize_function_bounds_guards(ctx, func, &mut total);
    }
    if config.is_enabled("post_bounds_cleanup") {
        let _ = post_bounds_cleanup::run_post_bounds_cleanup(ctx, func, &mut total);
    }

    // Post-fixpoint pass: coalesce trivial copy pairs and non-interfering same-type locals AFTER
    // all forwarding, DSE, and scalar retyping have converged (#2419).
    let coalesce_changed = if config.is_enabled("coalesce_locals") {
        !coalesce_non_interfering_locals(func).is_zero()
    } else {
        false
    };
    let cfg_coalesce_changed =
        if config.is_enabled("cfg_coalesce") && func.local_variables.len() >= CFG_COALESCE_MIN_LOCALS
        {
            !coalesce_cfg_non_interfering_locals(ctx.types, func).is_zero()
        } else {
            false
        };
    if coalesce_changed || cfg_coalesce_changed {
        let mut coalesce_cleanup = IrOptStats::default();
        compact_live_expressions_and_emits(func, &mut coalesce_cleanup);
        total.merge_from(coalesce_cleanup);
    }

    // Final post-fixpoint pass: deduplicate repeated (`count >= 2`) pure constant-arg helper
    // calls (`pg6_u32_bits_to_float(const)` etc.) AFTER all dead branches and unreachable loops
    // have been pruned so no dead hoisted calls are ever introduced at function entry.
    if config.is_enabled("dedup_const_helpers") {
        let mut dedup_pass = IrOptStats::default();
        deduplicate_pure_const_helper_calls(ctx, func, &mut dedup_pass);
        if !dedup_pass.is_zero() {
            compact_live_expressions_and_emits(func, &mut dedup_pass);
            total.merge_from(dedup_pass);
        }
    }

    total
}
