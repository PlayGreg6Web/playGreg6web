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
mod coalesce_locals;
mod compact;
mod cse;
mod dead_branch;
mod dead_locals;
mod dead_module_items;
mod dead_stores;
mod dispatch_cfg;
mod expr_depth;
mod hoist;
mod hoist_ro_loads;
mod ir_helpers;
mod known_bits;
mod licm;
mod local_forward;
mod math_casts;
mod promote_ro_private;
mod retype_locals;
mod retype_u32_to_f32;
mod simplify;
mod type_infer;
mod wgsl_safety;

#[cfg(test)]
mod tests_compute_perf;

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
pub use self::wgsl_safety::{
    sanitize_module_float_literals_and_const_bitcasts, validate_function_expression_scopes,
    validate_module_expression_scopes,
};

use naga::{
    Arena, Constant, Function, GlobalVariable, Handle, Module, Override, Scalar, Span, Type,
    TypeInner, UniqueArena,
};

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
use self::licm::hoist_loop_invariant_code_with_ctx;
use self::local_forward::forward_local_loads;
use self::retype_locals::retype_f32_locals_to_u32;
use self::retype_u32_to_f32::retype_u32_locals_to_f32;
use self::simplify::{collapse_single_use_chained_bitcasts, simplify_expressions};

/// Maximum fixed-point optimization iterations per function.
const MAX_OPT_PASSES: usize = 12;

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

fn compute_pure_const_helpers(module: &Module) -> Vec<bool> {
    module
        .functions
        .iter()
        .map(|(_, f)| {
            f.arguments.len() == 1
                && f.result.is_some()
                && matches!(
                    f.name.as_deref(),
                    Some(
                        "pg6_u32_bits_to_float"
                            | "pg6_unpack_half_pair"
                            | "pg6_runtime_float"
                            | "pg6_runtime_uint"
                            | "pg6_runtime_sint"
                            | "pg6_runtime_vec2u"
                            | "pg6_runtime_vec3u"
                            | "pg6_runtime_vec4u"
                            | "pg6_runtime_vec2i"
                            | "pg6_runtime_vec3i"
                            | "pg6_runtime_vec4i"
                    )
                )
        })
        .collect()
}

/// Optimize every entry point and helper function in `module` in place.
///
/// Never alters `@group/@binding` global declarations, entry point signatures/workgroup sizes,
/// or reflection metadata.
pub fn optimize_module(module: &mut Module) -> IrOptStats {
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
            total.merge_from(optimize_function_with_ctx(&ctx, &mut ep.function));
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
            total.merge_from(optimize_function_with_ctx(&ctx, func));
        }
    };

    run_all_functions(module, &mut total);

    // Prune unreachable WorkGroup/Private globals and unreachable helper functions first so
    // dead helper writes cannot block read-only `var<private>` promotion.
    let _ = prune_dead_module_items(module);

    // Promote read-only constant-initialized `var<private>` globals (e.g. `pg6_rodata_*`) to
    // constant-folded reads / immutable module-scope `const` expressions.
    let promo = promote_readonly_private_globals(module, &mut total);
    if promo.const_reads_folded > 0 {
        run_all_functions(module, &mut total);
    }

    // Final module-scope dead-item cleanup: removes newly-unreferenced promoted `var<private>`
    // globals and any helper functions / workgroup globals that became dead after folding.
    let _ = prune_dead_module_items(module);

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
    let mut total = IrOptStats::default();

    for _ in 0..MAX_OPT_PASSES {
        let mut pass = IrOptStats::default();

        // 1. Algebraic simplification, known-zero-bits masking, bitcast cancellation, and
        //    constant folding.
        simplify_expressions(ctx, func, &mut pass);

        // 2. Path-sensitive & constant-condition dead-branch folding, constant `Switch` folding,
        //    single-iteration `Loop` unwrapping & unreachable statement trimming (#2178, #663).
        fold_dead_branches_and_trim_unreachable(ctx, func, &mut pass);

        // 3. Branch-free diamond `If/Else -> Select` if-conversion for same-local single-store
        //    diamonds (e.g. dispatcher `_pg6_pc` transfers).
        convert_diamond_ifs_to_select(ctx, func, &mut pass);

        // 3b. Acyclic `Switch`-dispatcher CFG structuring & unreachable-case pruning.
        structure_dispatch_switches(ctx, func, &mut pass);

        // 4. Cross-block, branch-condition, switch-case & loop-invariant Store-to-Load local
        //    forwarding (including self-updating `lv = f(old_lv)` stores) (#2164).
        forward_local_loads(ctx, func, &mut pass);

        // 4b. Write-once / single-dominating-def local SSA promotion (#2419).
        let single_def_promoted = promote_single_def_locals(ctx.global_variables, func);
        pass.locals_forwarded += single_def_promoted;

        // 5. Dispatch-invariant `arrayLength` / clamp hoisting.
        hoist_dispatch_invariant_array_lengths(ctx, func, &mut pass);

        // 5b. Dispatch-invariant constant-index read-only Uniform & clamped Storage(LOAD) hoisting.
        hoist_dispatch_invariant_ro_loads(ctx, func, &mut pass);

        // 5c. Loop-Invariant Code Motion (LICM) for pure ALU, bitcasts & safe Uniform loads (#2419).
        let licm_stats = hoist_loop_invariant_code_with_ctx(ctx, func);
        let extra_changed = !licm_stats.is_zero();

        // 6. Scoped Common Subexpression Elimination (CSE) for pure expressions, `arrayLength`,
        //    immutable read-only global loads, and path-sensitive `Select` folding (#2164, #2178).
        eliminate_common_subexpressions(ctx, func, &mut pass);

        // 7. Post-CSE transitive bitcast bypass (`bitcast<T>(bitcast<U>(x))` -> `bitcast<T>(x)`).
        collapse_single_use_chained_bitcasts(ctx, func, &mut pass);

        // Trim newly-unreferenced pure expressions and dead local `Load`s BEFORE DSE so
        // `eliminate_dead_stores` immediately observes exact liveness in the same iteration.
        if !pass.is_zero() || extra_changed {
            compact_live_expressions_and_emits(func, &mut pass);
        }

        // 8. Structured-CFG Dead Store Elimination (DSE) for non-escaped locals.
        eliminate_dead_stores(func, &mut pass);

        // 9. Dead local-variable pruning (locals never loaded or escaped by pointer, whose
        //    stores have transitively pure values and indices).
        prune_dead_locals(func, &mut pass);

        // 10. Bitcast-free scalar `f32 -> u32` local variable retyping for integer-heavy VGPRs,
        //     and pure-float `u32 -> f32` retyping for float-only SGPRs.
        if let Some(u32_ty) = ctx.u32_ty {
            retype_f32_locals_to_u32(ctx, func, u32_ty, &mut pass);
        }
        if let Some(f32_ty) = ctx.f32_ty {
            retype_u32_locals_to_f32(ctx, func, f32_ty, &mut pass);
        }

        // 11. Dead pure-expression & dead local-load Emit trimming and order-preserving
        //     expression arena compaction.
        compact_live_expressions_and_emits(func, &mut pass);

        total.merge_from(pass);
        if pass.is_zero() && !extra_changed {
            break;
        }
    }

    // Post-fixpoint pass: coalesce trivial copy pairs and non-interfering same-type locals AFTER
    // all forwarding, DSE, and scalar retyping have converged (#2419).
    let coalesce_stats = coalesce_non_interfering_locals(func);
    if !coalesce_stats.is_zero() {
        let mut coalesce_cleanup = IrOptStats::default();
        compact_live_expressions_and_emits(func, &mut coalesce_cleanup);
        total.merge_from(coalesce_cleanup);
    }

    // Final post-fixpoint pass: deduplicate repeated (`count >= 2`) pure constant-arg helper
    // calls (`pg6_u32_bits_to_float(const)` etc.) AFTER all dead branches and unreachable loops
    // have been pruned so no dead hoisted calls are ever introduced at function entry.
    let mut dedup_pass = IrOptStats::default();
    deduplicate_pure_const_helper_calls(ctx, func, &mut dedup_pass);
    if !dedup_pass.is_zero() {
        compact_live_expressions_and_emits(func, &mut dedup_pass);
        total.merge_from(dedup_pass);
    }

    total
}
