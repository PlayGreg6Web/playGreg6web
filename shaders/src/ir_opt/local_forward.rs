//! Pass 3: Intra-block Store-to-Load local variable forwarding (`#2164`).

use std::collections::{HashMap, HashSet};

use naga::{
    ArraySize, BinaryOperator, Block, Expression, Function, Handle, Literal, LocalVariable,
    MathFunction, Scalar, ScalarKind, Statement, TypeInner, UnaryOperator,
};

use super::dead_branch::block_always_terminates;
use super::ir_helpers::{
    compute_escaped_locals, compute_local_ptr_origins, compute_uniform_ptr_origins,
    is_emittable_expr, is_safe_wgsl_f32_literal, remap_block_exprs, remap_expr_children,
    resolve_remap, visit_expr_children,
};
use super::known_bits::{KnownZeroBits, compute_known_zero_bits_with_types};
use super::type_infer::{infer_all_expr_types, scalar_of_type_inner};
use super::{IrOptStats, ModuleContext};

/// Maximum distinct non-escaped locals tracked precisely per expression before falling back to
/// the conservative `reads_any_local` flag (keeps per-expression dependency propagation O(1)).
const MAX_TRACKED_LOCALS: usize = 16;

/// Transitive memory & uniformity dependency summary for a single SSA expression handle.
#[derive(Debug, Clone, Default)]
struct ExprDeps {
    /// Sorted, deduplicated non-escaped locals loaded transitively (when `!reads_any_local`).
    locals: Vec<Handle<LocalVariable>>,
    /// Conservative overflow flag when > `MAX_TRACKED_LOCALS` distinct locals are read.
    reads_any_local: bool,
    /// Reads mutable non-local memory (storage/workgroup/private/escaped-local `Load`,
    /// `ImageLoad`, `CooperativeLoad`, `WorkGroupUniformLoadResult`, ray query results).
    reads_mutable_mem: bool,
    /// Contains a uniformity- or control-flow-sensitive op (`Derivative`, `ImageSample`,
    /// `Subgroup*`, `CallResult`, `AtomicResult`, etc.).
    has_cf_sensitive_op: bool,
    /// WGSL const-expression (pure tree composed solely of `Literal`/`Constant`/`ZeroValue`).
    is_const_expr: bool,
}

impl ExprDeps {
    fn add_local(&mut self, lv: Handle<LocalVariable>) {
        if self.reads_any_local {
            return;
        }
        if let Err(pos) = self.locals.binary_search(&lv) {
            if self.locals.len() >= MAX_TRACKED_LOCALS {
                self.reads_any_local = true;
                self.locals.clear();
            } else {
                self.locals.insert(pos, lv);
            }
        }
    }

    fn merge_child(&mut self, child: &ExprDeps) {
        self.reads_mutable_mem |= child.reads_mutable_mem;
        self.has_cf_sensitive_op |= child.has_cf_sensitive_op;
        self.is_const_expr &= child.is_const_expr;
        if child.reads_any_local {
            self.reads_any_local = true;
            self.locals.clear();
        } else if !self.reads_any_local {
            for &lv in &child.locals {
                self.add_local(lv);
            }
        }
    }

    #[inline]
    fn reads_any_in(&self, locals: &HashSet<Handle<LocalVariable>>) -> bool {
        if locals.is_empty() {
            return false;
        }
        self.reads_any_local || self.locals.iter().any(|lv| locals.contains(lv))
    }
}

fn compute_single_expr_deps(
    expr: &Expression,
    deps: &[ExprDeps],
    remap: &[Handle<Expression>],
    local_origins: &[Option<Handle<LocalVariable>>],
    escaped_locals: &HashSet<Handle<LocalVariable>>,
    uniform_ptr_origins: &[bool],
) -> ExprDeps {
    match expr {
        Expression::Literal(_) | Expression::Constant(_) | Expression::ZeroValue(_) => ExprDeps {
            is_const_expr: true,
            ..Default::default()
        },
        Expression::Override(_)
        | Expression::FunctionArgument(_)
        | Expression::GlobalVariable(_)
        | Expression::LocalVariable(_) => ExprDeps::default(),
        Expression::Load { pointer } => {
            let ptr = resolve_remap(remap, *pointer);
            let mut out = ExprDeps::default();
            out.merge_child(&deps[ptr.index()]);
            out.is_const_expr = false;
            match local_origins[ptr.index()] {
                Some(lv) if !escaped_locals.contains(&lv) => out.add_local(lv),
                Some(_) => out.reads_mutable_mem = true,
                None => {
                    if !uniform_ptr_origins[ptr.index()] {
                        out.reads_mutable_mem = true;
                    }
                }
            }
            out
        }
        Expression::ImageLoad { .. }
        | Expression::CooperativeLoad { .. }
        | Expression::WorkGroupUniformLoadResult { .. }
        | Expression::RayQueryGetIntersection { .. }
        | Expression::RayQueryVertexPositions { .. }
        | Expression::RayQueryProceedResult => {
            let mut out = ExprDeps::default();
            visit_expr_children(expr, |c| {
                let rc = resolve_remap(remap, c);
                out.merge_child(&deps[rc.index()]);
            });
            out.is_const_expr = false;
            out.reads_mutable_mem = true;
            out.has_cf_sensitive_op = true;
            out
        }
        Expression::Derivative { .. }
        | Expression::ImageSample { .. }
        | Expression::SubgroupBallotResult
        | Expression::SubgroupOperationResult { .. }
        | Expression::CallResult(_)
        | Expression::AtomicResult { .. } => {
            let mut out = ExprDeps::default();
            visit_expr_children(expr, |c| {
                let rc = resolve_remap(remap, c);
                out.merge_child(&deps[rc.index()]);
            });
            out.is_const_expr = false;
            out.has_cf_sensitive_op = true;
            out
        }
        Expression::ImageQuery { .. }
        | Expression::CooperativeMultiplyAdd { .. }
        | Expression::ArrayLength(_) => {
            let mut out = ExprDeps::default();
            visit_expr_children(expr, |c| {
                let rc = resolve_remap(remap, c);
                out.merge_child(&deps[rc.index()]);
            });
            out.is_const_expr = false;
            out
        }
        // Pure value/pointer constructors and arithmetic expressions.
        Expression::Access { .. }
        | Expression::AccessIndex { .. }
        | Expression::Splat { .. }
        | Expression::Swizzle { .. }
        | Expression::Compose { .. }
        | Expression::Unary { .. }
        | Expression::Binary { .. }
        | Expression::Select { .. }
        | Expression::Relational { .. }
        | Expression::Math { .. }
        | Expression::As { .. } => {
            let mut out = ExprDeps {
                is_const_expr: true,
                ..Default::default()
            };
            visit_expr_children(expr, |c| {
                let rc = resolve_remap(remap, c);
                out.merge_child(&deps[rc.index()]);
            });
            out
        }
    }
}

/// Conservative WGSL/Tint const-eval guards for forwarding constant expressions into `Load` sites:
/// * `used_by_float_bitcast`: feeds `bitcast<f32>(...)` (must reject NaN/Inf/subnormal/-0.0).
/// * `used_as_u32_divisor`: feeds `u32` `Divide`/`Modulo` RHS (allows nonzero `Literal::U32`, unlocking
///   power-of-two strength reduction `x / 2^k -> x >> k`, `x % 2^k -> x & (2^k - 1)`).
/// * `used_as_u32_shift_amount`: feeds `ShiftLeft`/`ShiftRight` RHS (allows `Literal::U32(k < 32)`).
/// * `used_as_dynamic_access_index`: feeds runtime-sized storage array `Access.index` (allows any
///   `Literal::U32` or non-negative `Literal::I32`).
/// * `unsafe_for_const_target`: feeds any other op where substituting a constant could trigger a
///   WGSL/Tint const-eval rejection (fixed-size `Access.index`, signed/float arithmetic, domain-
///   restricted `Math`, `Relational`, numeric `As { convert: Some(_) }`, or `Unary::Negate`).
struct ConstTargetGuards {
    used_by_float_bitcast: Vec<bool>,
    used_as_u32_divisor: Vec<bool>,
    used_as_u32_shift_amount: Vec<bool>,
    used_as_dynamic_access_index: Vec<bool>,
    unsafe_for_const_target: Vec<bool>,
}

fn compute_const_target_guards(
    ctx: &ModuleContext<'_>,
    func: &Function,
    resolved: &[Option<TypeInner>],
    local_origins: &[Option<Handle<LocalVariable>>],
    escaped_locals: &HashSet<Handle<LocalVariable>>,
) -> ConstTargetGuards {
    let n = func.expressions.len();
    let mut used_by_float_bitcast = vec![false; n];
    let mut used_as_u32_divisor = vec![false; n];
    let mut used_as_u32_shift_amount = vec![false; n];
    let mut used_as_dynamic_access_index = vec![false; n];
    let mut unsafe_for_const_target = vec![false; n];

    // Identify expressions that are guaranteed runtime-only (can never become a WGSL const-expr
    // through local constant forwarding).
    let mut definitely_runtime = vec![false; n];
    for (h, expr) in func.expressions.iter() {
        definitely_runtime[h.index()] = match expr {
            Expression::FunctionArgument(_)
            | Expression::ArrayLength(_)
            | Expression::CallResult(_)
            | Expression::AtomicResult { .. }
            | Expression::WorkGroupUniformLoadResult { .. }
            | Expression::SubgroupBallotResult
            | Expression::SubgroupOperationResult { .. }
            | Expression::RayQueryProceedResult
            | Expression::ImageSample { .. }
            | Expression::ImageLoad { .. }
            | Expression::ImageQuery { .. }
            | Expression::Derivative { .. }
            | Expression::CooperativeLoad { .. }
            | Expression::CooperativeMultiplyAdd { .. }
            | Expression::RayQueryGetIntersection { .. }
            | Expression::RayQueryVertexPositions { .. } => true,
            Expression::Load { pointer } => local_origins[pointer.index()]
                .is_none_or(|lv| escaped_locals.contains(&lv)),
            Expression::Binary {
                op: BinaryOperator::Add | BinaryOperator::Subtract | BinaryOperator::ExclusiveOr,
                left,
                right,
            } => definitely_runtime[left.index()] || definitely_runtime[right.index()],
            Expression::Unary { expr: c, .. }
            | Expression::As { expr: c, .. }
            | Expression::Swizzle { vector: c, .. }
            | Expression::Splat { value: c, .. }
            | Expression::AccessIndex { base: c, .. } => definitely_runtime[c.index()],
            _ => false,
        };
    }

    for (h, expr) in func.expressions.iter() {
        match expr {
            Expression::Access { base, index } => {
                let is_dynamic_array = match resolved[base.index()].as_ref() {
                    Some(TypeInner::Array {
                        size: ArraySize::Dynamic,
                        ..
                    }) => true,
                    Some(TypeInner::Pointer { base: elem_ty, .. }) => matches!(
                        ctx.types[*elem_ty].inner,
                        TypeInner::Array {
                            size: ArraySize::Dynamic,
                            ..
                        }
                    ),
                    _ => false,
                };
                if is_dynamic_array {
                    if matches!(func.expressions[*index], Expression::Load { .. })
                        || resolved[index.index()].as_ref() == Some(&TypeInner::Scalar(Scalar::U32))
                    {
                        used_as_dynamic_access_index[index.index()] = true;
                    } else {
                        unsafe_for_const_target[index.index()] = true;
                    }
                } else {
                    unsafe_for_const_target[index.index()] = true;
                }
            }
            Expression::As {
                expr: inner,
                kind,
                convert,
            } => {
                if convert.is_some() {
                    unsafe_for_const_target[inner.index()] = true;
                } else if *kind == ScalarKind::Float {
                    used_by_float_bitcast[inner.index()] = true;
                }
            }
            Expression::Binary { op, left, right } => {
                let scalar_kind = resolved[h.index()]
                    .as_ref()
                    .and_then(scalar_of_type_inner)
                    .map(|s| s.kind);
                match op {
                    BinaryOperator::Divide | BinaryOperator::Modulo => {
                        if scalar_kind == Some(ScalarKind::Uint) {
                            if matches!(
                                func.expressions[*right],
                                Expression::Literal(Literal::U32(k)) if k != 0
                            ) {
                                // `u32 / k` and `u32 % k` with nonzero literal `k` are total in WGSL.
                            } else if matches!(func.expressions[*right], Expression::Load { .. }) {
                                used_as_u32_divisor[right.index()] = true;
                                unsafe_for_const_target[left.index()] = true;
                            } else {
                                unsafe_for_const_target[left.index()] = true;
                                unsafe_for_const_target[right.index()] = true;
                            }
                        } else {
                            unsafe_for_const_target[left.index()] = true;
                            unsafe_for_const_target[right.index()] = true;
                        }
                    }
                    BinaryOperator::ShiftRight => {
                        if matches!(
                            func.expressions[*right],
                            Expression::Literal(Literal::U32(k)) if k < 32
                        ) {
                            // `u32 >> k` and `i32 >> k` with literal `k < 32` are total in WGSL.
                        } else if matches!(func.expressions[*right], Expression::Load { .. }) {
                            used_as_u32_shift_amount[right.index()] = true;
                            unsafe_for_const_target[left.index()] = true;
                        } else {
                            unsafe_for_const_target[left.index()] = true;
                            unsafe_for_const_target[right.index()] = true;
                        }
                    }
                    BinaryOperator::ShiftLeft => {
                        if matches!(
                            func.expressions[*right],
                            Expression::Literal(Literal::U32(0))
                        ) || (scalar_kind == Some(ScalarKind::Uint)
                            && matches!(
                                func.expressions[*right],
                                Expression::Literal(Literal::U32(k)) if k < 32
                            ))
                        {
                            // `x << 0u` is total in WGSL; for `u32 << k` (`k < 32`), allow
                            // forwarding into `left` so `simplify` folds constants (and
                            // `wgsl_safety` wraps `right` if an overflowing const shift survives).
                        } else if matches!(
                            func.expressions[*right],
                            Expression::Literal(Literal::U32(k)) if k < 32
                        ) {
                            // Signed `const_left << k` (`1 <= k < 32`) overflows WGSL const-eval
                            // when shifting out sign-changing bits.
                            unsafe_for_const_target[left.index()] = true;
                        } else if matches!(func.expressions[*right], Expression::Load { .. })
                            && !matches!(
                                func.expressions[*left],
                                Expression::Literal(_)
                                    | Expression::Constant(_)
                                    | Expression::ZeroValue(_)
                            )
                        {
                            used_as_u32_shift_amount[right.index()] = true;
                            unsafe_for_const_target[left.index()] = true;
                        } else {
                            unsafe_for_const_target[left.index()] = true;
                            unsafe_for_const_target[right.index()] = true;
                        }
                    }
                    BinaryOperator::Add | BinaryOperator::Subtract | BinaryOperator::Multiply => {
                        if !matches!(scalar_kind, Some(ScalarKind::Uint)) {
                            unsafe_for_const_target[left.index()] = true;
                            unsafe_for_const_target[right.index()] = true;
                        }
                    }
                    _ => {}
                }
            }
            Expression::Unary {
                op: UnaryOperator::Negate,
                expr: inner,
            } => {
                unsafe_for_const_target[inner.index()] = true;
            }
            Expression::Math { fun, .. } => {
                let res_scalar = resolved[h.index()].as_ref().and_then(scalar_of_type_inner);
                let is_total_int_math = matches!(res_scalar, Some(Scalar::U32 | Scalar::I32))
                    && matches!(
                        fun,
                        MathFunction::Abs | MathFunction::Min | MathFunction::Max
                    );
                if !is_total_int_math {
                    visit_expr_children(expr, |c| {
                        unsafe_for_const_target[c.index()] = true;
                    });
                }
            }
            Expression::Relational { .. } => {
                visit_expr_children(expr, |c| {
                    unsafe_for_const_target[c.index()] = true;
                });
            }
            _ => {}
        }
    }

    // Propagate `unsafe_for_const_target` backward through pure value-producing expressions so a
    // constant forwarded into e.g. `vec2(x, 1.0)` feeding `sqrt(...)`, `v_sh + 16u` feeding `<<`,
    // or `abs(-v_big)` feeding `3.3e38 + ...` never turns a runtime sub-expression into a rejected
    // WGSL const-expression. Non-absorbing `Add`/`Subtract`/`ExclusiveOr` with a definitely-runtime
    // operand can never fold into a WGSL const-expression, so skip over-propagating through them.
    let handles: Vec<Handle<Expression>> = func.expressions.iter().map(|(h, _)| h).collect();
    for h in handles.into_iter().rev() {
        if !unsafe_for_const_target[h.index()] {
            continue;
        }
        match &func.expressions[h] {
            Expression::Binary {
                op: BinaryOperator::Add | BinaryOperator::Subtract | BinaryOperator::ExclusiveOr,
                left,
                right,
            } if definitely_runtime[left.index()] || definitely_runtime[right.index()] => {}
            Expression::Compose { .. }
            | Expression::Splat { .. }
            | Expression::Swizzle { .. }
            | Expression::AccessIndex { .. }
            | Expression::Select { .. }
            | Expression::As { .. }
            | Expression::Binary { .. }
            | Expression::Unary { .. }
            | Expression::Math { .. }
            | Expression::Relational { .. } => {
                visit_expr_children(&func.expressions[h], |c| {
                    unsafe_for_const_target[c.index()] = true;
                });
            }
            _ => {}
        }
    }

    ConstTargetGuards {
        used_by_float_bitcast,
        used_as_u32_divisor,
        used_as_u32_shift_amount,
        used_as_dynamic_access_index,
        unsafe_for_const_target,
    }
}

#[inline]
fn can_forward_to_load(
    h_load: Handle<Expression>,
    target: Handle<Expression>,
    func: &Function,
    deps: &[ExprDeps],
    guards: &ConstTargetGuards,
) -> bool {
    if !deps[target.index()].is_const_expr {
        return true;
    }
    let idx = h_load.index();
    if guards.unsafe_for_const_target[idx] {
        return false;
    }
    if guards.used_by_float_bitcast[idx] {
        let ok = match func.expressions[target] {
            Expression::Literal(Literal::U32(u)) => is_safe_wgsl_f32_literal(f32::from_bits(u)),
            Expression::Literal(Literal::I32(i)) => {
                is_safe_wgsl_f32_literal(f32::from_bits(i as u32))
            }
            _ => false,
        };
        if !ok {
            return false;
        }
    }
    if guards.used_as_u32_divisor[idx]
        && !matches!(
            func.expressions[target],
            Expression::Literal(Literal::U32(k)) if k != 0
        )
    {
        return false;
    }
    if guards.used_as_u32_shift_amount[idx]
        && !matches!(
            func.expressions[target],
            Expression::Literal(Literal::U32(k)) if k < 32
        )
    {
        return false;
    }
    if guards.used_as_dynamic_access_index[idx]
        && !matches!(
            func.expressions[target],
            Expression::Literal(Literal::U32(_)) | Expression::Literal(Literal::I32(0..))
        )
    {
        return false;
    }
    true
}

/// Summary of writes and side effects inside a nested control-flow block (`Block`/`If`/`Loop`/`Switch`).
#[derive(Debug, Default)]
struct BlockEffects {
    written_locals: HashSet<Handle<LocalVariable>>,
    mutates_mem: bool,
    has_control_barrier: bool,
}

fn collect_block_effects(
    block: &Block,
    local_origins: &[Option<Handle<LocalVariable>>],
    escaped_locals: &HashSet<Handle<LocalVariable>>,
    out: &mut BlockEffects,
) {
    for stmt in block.iter() {
        match stmt {
            Statement::Emit(_)
            | Statement::Break
            | Statement::Continue
            | Statement::Return { .. }
            | Statement::Kill
            | Statement::SubgroupBallot { .. }
            | Statement::SubgroupCollectiveOperation { .. }
            | Statement::SubgroupGather { .. } => {}
            Statement::Block(inner) => {
                collect_block_effects(inner, local_origins, escaped_locals, out);
            }
            Statement::If { accept, reject, .. } => {
                collect_block_effects(accept, local_origins, escaped_locals, out);
                collect_block_effects(reject, local_origins, escaped_locals, out);
            }
            Statement::Switch { cases, .. } => {
                for case in cases {
                    collect_block_effects(&case.body, local_origins, escaped_locals, out);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                collect_block_effects(body, local_origins, escaped_locals, out);
                collect_block_effects(continuing, local_origins, escaped_locals, out);
            }
            Statement::Store { pointer, .. } => match local_origins[pointer.index()] {
                Some(lv) if !escaped_locals.contains(&lv) => {
                    out.written_locals.insert(lv);
                }
                _ => {
                    out.mutates_mem = true;
                }
            },
            Statement::ControlBarrier(_) => {
                out.mutates_mem = true;
                out.has_control_barrier = true;
            }
            Statement::ImageStore { .. }
            | Statement::ImageAtomic { .. }
            | Statement::Atomic { .. }
            | Statement::WorkGroupUniformLoad { .. }
            | Statement::Call { .. }
            | Statement::RayQuery { .. }
            | Statement::RayPipelineFunction(_)
            | Statement::CooperativeStore { .. }
            | Statement::MemoryBarrier(_) => {
                out.mutates_mem = true;
            }
        }
    }
}

fn invalidate_known_for_effects(
    known_local: &mut HashMap<Handle<LocalVariable>, Handle<Expression>>,
    effects: &BlockEffects,
    remap: &[Handle<Expression>],
    deps: &[ExprDeps],
) {
    known_local.retain(|&lv, &mut val| {
        if effects.written_locals.contains(&lv) {
            return false;
        }
        let d = &deps[resolve_remap(remap, val).index()];
        if d.has_cf_sensitive_op {
            return false;
        }
        if effects.mutates_mem && d.reads_mutable_mem {
            return false;
        }
        if d.reads_any_in(&effects.written_locals) {
            return false;
        }
        true
    });
}

/// Clone `known_local` for propagation into a nested structured branch (`If`/`Switch`/`Block`),
/// excluding any expression that carries a control-flow/uniformity-sensitive operation.
fn clone_known_for_child_branch(
    known_local: &HashMap<Handle<LocalVariable>, Handle<Expression>>,
    remap: &[Handle<Expression>],
    deps: &[ExprDeps],
) -> HashMap<Handle<LocalVariable>, Handle<Expression>> {
    known_local
        .iter()
        .filter(|&(_, &val)| !deps[resolve_remap(remap, val).index()].has_cf_sensitive_op)
        .map(|(&k, &v)| (k, v))
        .collect()
}

/// Returns `true` iff `a` and `b` represent the exact same runtime SSA value or bit-identical
/// scalar literal, so storing `b` into a local that already holds `a` is a provable no-op.
#[inline]
fn is_identical_known_value(
    func: &Function,
    a: Handle<Expression>,
    b: Handle<Expression>,
) -> bool {
    if a == b {
        return true;
    }
    match (&func.expressions[a], &func.expressions[b]) {
        (Expression::Literal(Literal::U32(x)), Expression::Literal(Literal::U32(y))) => x == y,
        (Expression::Literal(Literal::I32(x)), Expression::Literal(Literal::I32(y))) => x == y,
        (Expression::Literal(Literal::Bool(x)), Expression::Literal(Literal::Bool(y))) => x == y,
        (Expression::Literal(Literal::F32(x)), Expression::Literal(Literal::F32(y))) => {
            x.to_bits() == y.to_bits()
        }
        _ => false,
    }
}

struct ForwardContext<'a> {
    ctx: &'a ModuleContext<'a>,
    func: &'a Function,
    local_origins: &'a [Option<Handle<LocalVariable>>],
    escaped_locals: &'a HashSet<Handle<LocalVariable>>,
    uniform_ptr_origins: &'a [bool],
    guards: &'a ConstTargetGuards,
    known_bits: &'a KnownZeroBits,
    bool_true_lit: Option<Handle<Expression>>,
    bool_false_lit: Option<Handle<Expression>>,
    u32_one_lit: Option<Handle<Expression>>,
    u32_lits: HashMap<u32, Handle<Expression>>,
    i32_lits: HashMap<i32, Handle<Expression>>,
    deps: Vec<ExprDeps>,
    expr_depth: Vec<usize>,
    remap: Vec<Handle<Expression>>,
    forwarded_loads: Vec<Handle<Expression>>,
}

/// Returns `true` iff `val` can safely be used in lexical scope at `cf_depth` after a child
/// branch exits (respecting `#2578` `split_paired_branch_barriers` when `cf_depth > 0`).
#[inline]
fn is_outer_scope_value(
    val: Handle<Expression>,
    cf_depth: usize,
    branch_has_barrier: bool,
    fctx: &ForwardContext<'_>,
) -> bool {
    if !is_emittable_expr(&fctx.func.expressions[val]) {
        return true;
    }
    if fctx.deps[val.index()].has_cf_sensitive_op {
        return false;
    }
    if cf_depth > 0 && branch_has_barrier {
        fctx.expr_depth[val.index()] < cf_depth
    } else {
        fctx.expr_depth[val.index()] <= cf_depth
    }
}

/// Propagate pre-emitted literal knowledge implied by an `If` branch condition (`cond_h == branch_val`)
/// into `known_local` (e.g., inside `if (scc)`, `scc` is `true`; inside `if (exec_mask == 0u)`,
/// `exec_mask` is `0u`; inside `else` of `if (exec_mask != 0u)`, `exec_mask` is `0u`).
fn apply_if_condition_facts(
    cond_h: Handle<Expression>,
    branch_val: bool,
    known_local: &mut HashMap<Handle<LocalVariable>, Handle<Expression>>,
    fctx: &ForwardContext<'_>,
    depth: usize,
) {
    if depth >= 4 {
        return;
    }
    let bool_lit = if branch_val {
        fctx.bool_true_lit
    } else {
        fctx.bool_false_lit
    };

    // Any non-escaped `bool` local already known to hold `cond_h` now holds `branch_val`!
    if let Some(lit_h) = bool_lit {
        for (&lv, val) in known_local.iter_mut() {
            if fctx.ctx.types[fctx.func.local_variables[lv].ty].inner
                == TypeInner::Scalar(Scalar::BOOL)
                && resolve_remap(&fctx.remap, *val) == cond_h
            {
                *val = lit_h;
            }
        }
    }

    match fctx.func.expressions[cond_h] {
        Expression::Load { .. } => {
            // Note: the `for (&lv, val) in known_local.iter_mut()` loop above already updated
            // every non-escaped `bool` local whose current live value is `cond_h` (so stale loads
            // of a local overwritten before the `If` are NEVER mis-refined).
        }
        Expression::Unary {
            op: UnaryOperator::LogicalNot,
            expr,
        } => {
            let inner = resolve_remap(&fctx.remap, expr);
            apply_if_condition_facts(inner, !branch_val, known_local, fctx, depth + 1);
        }
        Expression::Binary {
            op: BinaryOperator::LogicalAnd,
            left,
            right,
        } if branch_val => {
            let rl = resolve_remap(&fctx.remap, left);
            let rr = resolve_remap(&fctx.remap, right);
            apply_if_condition_facts(rl, true, known_local, fctx, depth + 1);
            apply_if_condition_facts(rr, true, known_local, fctx, depth + 1);
        }
        Expression::Binary {
            op: BinaryOperator::LogicalOr,
            left,
            right,
        } if !branch_val => {
            let rl = resolve_remap(&fctx.remap, left);
            let rr = resolve_remap(&fctx.remap, right);
            apply_if_condition_facts(rl, false, known_local, fctx, depth + 1);
            apply_if_condition_facts(rr, false, known_local, fctx, depth + 1);
        }
        Expression::Binary {
            op: op @ (BinaryOperator::Equal | BinaryOperator::NotEqual),
            left,
            right,
        } if (op == BinaryOperator::Equal && branch_val)
            || (op == BinaryOperator::NotEqual && !branch_val) =>
        {
            let rl = resolve_remap(&fctx.remap, left);
            let rr = resolve_remap(&fctx.remap, right);
            for (val_h, lit_h) in [(rl, rr), (rr, rl)] {
                let lit_scalar = match fctx.func.expressions[lit_h] {
                    Expression::Literal(Literal::U32(_)) => Some(Scalar::U32),
                    Expression::Literal(Literal::I32(_)) => Some(Scalar::I32),
                    Expression::Literal(Literal::Bool(_)) => Some(Scalar::BOOL),
                    _ => None,
                };
                if let Some(expected_s) = lit_scalar {
                    // Only refine locals whose *current* tracked value is still `val_h` (sound
                    // against stale loads where `lv` was overwritten before the `If`!).
                    for (&lv, cur_val) in known_local.iter_mut() {
                        if !fctx.escaped_locals.contains(&lv)
                            && fctx.ctx.types[fctx.func.local_variables[lv].ty].inner
                                == TypeInner::Scalar(expected_s)
                            && resolve_remap(&fctx.remap, *cur_val) == val_h
                        {
                            *cur_val = lit_h;
                        }
                    }
                }
            }
        }
        // For boolean-valued `u32` locals (`known_zero >= 0xFFFF_FFFE`, e.g. `exec_mask`),
        // `lv != 0u` implies `lv == 1u` (only when `lv` still holds `val_h`!).
        Expression::Binary {
            op: op @ (BinaryOperator::Equal | BinaryOperator::NotEqual),
            left,
            right,
        } if ((op == BinaryOperator::NotEqual && branch_val)
            || (op == BinaryOperator::Equal && !branch_val))
            && fctx.u32_one_lit.is_some() =>
        {
            let one_h = fctx.u32_one_lit.unwrap();
            let rl = resolve_remap(&fctx.remap, left);
            let rr = resolve_remap(&fctx.remap, right);
            let is_zero_u32 = |h: Handle<Expression>| match fctx.func.expressions[h] {
                Expression::Literal(Literal::U32(0)) => true,
                Expression::ZeroValue(ty) => {
                    fctx.ctx.types[ty].inner == TypeInner::Scalar(Scalar::U32)
                }
                _ => false,
            };
            for (val_h, zero_h) in [(rl, rr), (rr, rl)] {
                if is_zero_u32(zero_h) {
                    for (&lv, val) in known_local.iter_mut() {
                        if !fctx.escaped_locals.contains(&lv)
                            && fctx.known_bits.is_bool_u32_local(lv)
                            && resolve_remap(&fctx.remap, *val) == val_h
                        {
                            *val = one_h;
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

fn record_stmt_result_depth(stmt: &Statement, cf_depth: usize, expr_depth: &mut [usize]) {
    match stmt {
        Statement::Call {
            result: Some(r), ..
        }
        | Statement::Atomic {
            result: Some(r), ..
        }
        | Statement::WorkGroupUniformLoad { result: r, .. }
        | Statement::RayQuery {
            fun: naga::RayQueryFunction::Proceed { result: r },
            ..
        }
        | Statement::SubgroupBallot { result: r, .. }
        | Statement::SubgroupCollectiveOperation { result: r, .. }
        | Statement::SubgroupGather { result: r, .. } => {
            expr_depth[r.index()] = cf_depth;
        }
        _ => {}
    }
}

fn walk_forward_block(
    block: &mut Block,
    known_local: &mut HashMap<Handle<LocalVariable>, Handle<Expression>>,
    fctx: &mut ForwardContext<'_>,
    cf_depth: usize,
    stats: &mut IrOptStats,
) {
    let old_block = std::mem::replace(block, Block::new());
    let mut new_block = Block::with_capacity(old_block.len());

    for (stmt, span) in old_block.span_into_iter() {
        match stmt {
            Statement::Emit(range) => {
                for h in range.clone() {
                    fctx.expr_depth[h.index()] = cf_depth;
                    let expr = &fctx.func.expressions[h];
                    // Dynamically recompute deps using already-forwarded children.
                    let updated_deps = compute_single_expr_deps(
                        expr,
                        &fctx.deps,
                        &fctx.remap,
                        fctx.local_origins,
                        fctx.escaped_locals,
                        fctx.uniform_ptr_origins,
                    );
                    fctx.deps[h.index()] = updated_deps;

                    if let Expression::Load { pointer } = *expr {
                        let ptr = resolve_remap(&fctx.remap, pointer);
                        if let Expression::LocalVariable(lv) = fctx.func.expressions[ptr]
                            && !fctx.escaped_locals.contains(&lv)
                        {
                            if let Some(&candidate) = known_local.get(&lv) {
                                let target = resolve_remap(&fctx.remap, candidate);
                                if target != h
                                    && target.index() < h.index()
                                    && can_forward_to_load(
                                        h,
                                        target,
                                        fctx.func,
                                        &fctx.deps,
                                        fctx.guards,
                                    )
                                {
                                    fctx.remap[h.index()] = target;
                                    fctx.deps[h.index()] = fctx.deps[target.index()].clone();
                                    fctx.forwarded_loads.push(h);
                                    stats.locals_forwarded += 1;
                                }
                            } else {
                                // Record this load for straight-line load-to-load reuse until `lv` is written.
                                known_local.insert(lv, h);
                            }
                        }
                    }
                }
                new_block.push(Statement::Emit(range), span);
            }
            Statement::Store { pointer, value } => {
                let ptr = resolve_remap(&fctx.remap, pointer);
                let val = resolve_remap(&fctx.remap, value);
                match fctx.local_origins[ptr.index()] {
                    Some(lv) if !fctx.escaped_locals.contains(&lv) => {
                        let is_whole_local =
                            matches!(fctx.func.expressions[ptr], Expression::LocalVariable(_));
                        // Redundant identical store (`v = v` or writing the exact bit-identical
                        // value `v` already holds): drop the no-op store and leave `known_local`
                        // intact.
                        if is_whole_local
                            && let Some(&prev) = known_local.get(&lv)
                            && is_identical_known_value(
                                fctx.func,
                                resolve_remap(&fctx.remap, prev),
                                val,
                            )
                        {
                            stats.dead_stores_eliminated += 1;
                            continue;
                        }
                        // Invalidate `lv`. Other locals whose tracked SSA value was emitted before
                        // this store remain valid because every `Expression::Load` leaf is
                        // unconditionally baked (`bake_ref_count() == 1`) at its `Statement::Emit`
                        // before this `Store` (guarded against CF-sensitive ops).
                        known_local.retain(|&k, &mut v| {
                            let rv = resolve_remap(&fctx.remap, v);
                            k != lv && !fctx.deps[rv.index()].has_cf_sensitive_op
                        });
                        // Record whole-local stores (including self-updating `lv = f(old_lv)`)
                        // whenever `val` has no CF-sensitive op: `old_lv` was already baked into
                        // an immutable `let` before this `Store`.
                        if is_whole_local && !fctx.deps[val.index()].has_cf_sensitive_op {
                            known_local.insert(lv, val);
                        }
                    }
                    _ => {
                        // Non-local or escaped-local store: invalidate all mutable-memory-dependent entries.
                        known_local.retain(|_, &mut v| {
                            !fctx.deps[resolve_remap(&fctx.remap, v).index()].reads_mutable_mem
                        });
                    }
                }
                new_block.push(Statement::Store { pointer, value }, span);
            }
            stmt @ (Statement::Call { .. }
            | Statement::Atomic { .. }
            | Statement::ImageStore { .. }
            | Statement::ImageAtomic { .. }
            | Statement::RayQuery { .. }
            | Statement::RayPipelineFunction(_)
            | Statement::CooperativeStore { .. }) => {
                record_stmt_result_depth(&stmt, cf_depth, &mut fctx.expr_depth);
                known_local.retain(|_, &mut v| {
                    !fctx.deps[resolve_remap(&fctx.remap, v).index()].reads_mutable_mem
                });
                new_block.push(stmt, span);
            }
            stmt @ (Statement::ControlBarrier(_)
            | Statement::MemoryBarrier(_)
            | Statement::WorkGroupUniformLoad { .. }) => {
                record_stmt_result_depth(&stmt, cf_depth, &mut fctx.expr_depth);
                let split_barrier_boundary =
                    cf_depth > 0 && matches!(stmt, Statement::ControlBarrier(_));
                known_local.retain(|_, &mut v| {
                    let rv = resolve_remap(&fctx.remap, v);
                    let d = &fctx.deps[rv.index()];
                    !d.reads_mutable_mem
                        && !d.has_cf_sensitive_op
                        && (!split_barrier_boundary || fctx.expr_depth[rv.index()] < cf_depth)
                });
                new_block.push(stmt, span);
            }
            Statement::Kill => {
                known_local.retain(|_, &mut v| {
                    !fctx.deps[resolve_remap(&fctx.remap, v).index()].has_cf_sensitive_op
                });
                new_block.push(Statement::Kill, span);
            }
            stmt @ (Statement::Break | Statement::Continue | Statement::Return { .. }) => {
                known_local.clear();
                new_block.push(stmt, span);
            }
            Statement::Block(mut inner) => {
                let mut inner_known =
                    clone_known_for_child_branch(known_local, &fctx.remap, &fctx.deps);
                walk_forward_block(&mut inner, &mut inner_known, fctx, cf_depth + 1, stats);
                if block_always_terminates(&inner) {
                    known_local.clear();
                } else {
                    let mut effects = BlockEffects::default();
                    collect_block_effects(
                        &inner,
                        fctx.local_origins,
                        fctx.escaped_locals,
                        &mut effects,
                    );
                    invalidate_known_for_effects(known_local, &effects, &fctx.remap, &fctx.deps);
                    for (&lv, &val) in &inner_known {
                        let rv = resolve_remap(&fctx.remap, val);
                        let d = &fctx.deps[rv.index()];
                        if is_outer_scope_value(rv, cf_depth, effects.has_control_barrier, fctx)
                            && !d.reads_any_in(&effects.written_locals)
                            && !(effects.mutates_mem && d.reads_mutable_mem)
                        {
                            known_local.insert(lv, rv);
                        }
                    }
                }
                new_block.push(Statement::Block(inner), span);
            }
            Statement::If {
                condition,
                mut accept,
                mut reject,
            } => {
                let cond_h = resolve_remap(&fctx.remap, condition);
                let mut accept_known =
                    clone_known_for_child_branch(known_local, &fctx.remap, &fctx.deps);
                apply_if_condition_facts(cond_h, true, &mut accept_known, fctx, 0);
                walk_forward_block(&mut accept, &mut accept_known, fctx, cf_depth + 1, stats);

                let mut reject_known =
                    clone_known_for_child_branch(known_local, &fctx.remap, &fctx.deps);
                apply_if_condition_facts(cond_h, false, &mut reject_known, fctx, 0);
                walk_forward_block(&mut reject, &mut reject_known, fctx, cf_depth + 1, stats);

                let acc_term = block_always_terminates(&accept);
                let rej_term = block_always_terminates(&reject);
                match (acc_term, rej_term) {
                    (true, true) => {
                        known_local.clear();
                    }
                    (true, false) => {
                        // Only `reject` can fall through to statements after this `If`.
                        let mut effects = BlockEffects::default();
                        collect_block_effects(
                            &reject,
                            fctx.local_origins,
                            fctx.escaped_locals,
                            &mut effects,
                        );
                        let mut acc_effects = BlockEffects::default();
                        collect_block_effects(
                            &accept,
                            fctx.local_origins,
                            fctx.escaped_locals,
                            &mut acc_effects,
                        );
                        let any_barrier =
                            effects.has_control_barrier || acc_effects.has_control_barrier;
                        invalidate_known_for_effects(known_local, &effects, &fctx.remap, &fctx.deps);
                        for (&lv, &val) in &reject_known {
                            let rv = resolve_remap(&fctx.remap, val);
                            let d = &fctx.deps[rv.index()];
                            if is_outer_scope_value(rv, cf_depth, any_barrier, fctx)
                                && !d.reads_any_in(&effects.written_locals)
                                && !(effects.mutates_mem && d.reads_mutable_mem)
                            {
                                known_local.insert(lv, rv);
                            }
                        }
                    }
                    (false, true) => {
                        // Only `accept` can fall through to statements after this `If`.
                        let mut effects = BlockEffects::default();
                        collect_block_effects(
                            &accept,
                            fctx.local_origins,
                            fctx.escaped_locals,
                            &mut effects,
                        );
                        let mut rej_effects = BlockEffects::default();
                        collect_block_effects(
                            &reject,
                            fctx.local_origins,
                            fctx.escaped_locals,
                            &mut rej_effects,
                        );
                        let any_barrier =
                            effects.has_control_barrier || rej_effects.has_control_barrier;
                        invalidate_known_for_effects(known_local, &effects, &fctx.remap, &fctx.deps);
                        for (&lv, &val) in &accept_known {
                            let rv = resolve_remap(&fctx.remap, val);
                            let d = &fctx.deps[rv.index()];
                            if is_outer_scope_value(rv, cf_depth, any_barrier, fctx)
                                && !d.reads_any_in(&effects.written_locals)
                                && !(effects.mutates_mem && d.reads_mutable_mem)
                            {
                                known_local.insert(lv, rv);
                            }
                        }
                    }
                    (false, false) => {
                        let mut effects = BlockEffects::default();
                        collect_block_effects(
                            &accept,
                            fctx.local_origins,
                            fctx.escaped_locals,
                            &mut effects,
                        );
                        collect_block_effects(
                            &reject,
                            fctx.local_origins,
                            fctx.escaped_locals,
                            &mut effects,
                        );
                        invalidate_known_for_effects(known_local, &effects, &fctx.remap, &fctx.deps);
                        // Preserve any local where both branches converge on the exact same
                        // outer-scope value or bit-identical scalar literal.
                        for (&lv, &va) in &accept_known {
                            if !known_local.contains_key(&lv)
                                && let Some(&vb) = reject_known.get(&lv)
                            {
                                let rva = resolve_remap(&fctx.remap, va);
                                let rvb = resolve_remap(&fctx.remap, vb);
                                if is_identical_known_value(fctx.func, rva, rvb) {
                                    let chosen = if rva.index() <= rvb.index() { rva } else { rvb };
                                    let d = &fctx.deps[chosen.index()];
                                    if is_outer_scope_value(
                                        chosen,
                                        cf_depth,
                                        effects.has_control_barrier,
                                        fctx,
                                    ) && !d.reads_any_in(&effects.written_locals)
                                        && !(effects.mutates_mem && d.reads_mutable_mem)
                                    {
                                        known_local.insert(lv, chosen);
                                    }
                                }
                            }
                        }
                    }
                }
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
                let sel_h = resolve_remap(&fctx.remap, selector);
                let mut effects = BlockEffects::default();
                let mut prev_fallthrough = false;
                for case in &mut cases {
                    // A case reachable via `fall_through` from a predecessor case may observe
                    // mutations made by that predecessor, so only non-fallthrough cases inherit
                    // the pre-switch `known_local` state.
                    let mut case_known = if prev_fallthrough {
                        HashMap::new()
                    } else {
                        let mut ck =
                            clone_known_for_child_branch(known_local, &fctx.remap, &fctx.deps);
                        // Refine any non-escaped local whose *current* live value equals `sel_h`
                        // to this case's scalar literal (sound against stale loads where the local
                        // was overwritten between the load and `switch`).
                        let case_lit = match case.value {
                            naga::SwitchValue::U32(k) => {
                                fctx.u32_lits.get(&k).copied().map(|h| (h, Scalar::U32))
                            }
                            naga::SwitchValue::I32(k) => {
                                fctx.i32_lits.get(&k).copied().map(|h| (h, Scalar::I32))
                            }
                            naga::SwitchValue::Default => None,
                        };
                        if let Some((lit_h, expected_s)) = case_lit {
                            for (&lv, cur_val) in ck.iter_mut() {
                                if !fctx.escaped_locals.contains(&lv)
                                    && fctx.ctx.types[fctx.func.local_variables[lv].ty].inner
                                        == TypeInner::Scalar(expected_s)
                                    && resolve_remap(&fctx.remap, *cur_val) == sel_h
                                {
                                    *cur_val = lit_h;
                                }
                            }
                        }
                        ck
                    };
                    walk_forward_block(&mut case.body, &mut case_known, fctx, cf_depth + 1, stats);
                    collect_block_effects(
                        &case.body,
                        fctx.local_origins,
                        fctx.escaped_locals,
                        &mut effects,
                    );
                    prev_fallthrough = case.fall_through;
                }
                invalidate_known_for_effects(known_local, &effects, &fctx.remap, &fctx.deps);
                new_block.push(Statement::Switch { selector, cases }, span);
            }
            Statement::Loop {
                mut body,
                mut continuing,
                break_if,
            } => {
                // Pre-collect loop effects so loop-invariant entries in `known_local` (locals not
                // written anywhere in the loop and whose values do not depend on loop-mutated state)
                // can be forwarded safely into `body` and `continuing`.
                let mut pre_effects = BlockEffects::default();
                collect_block_effects(
                    &body,
                    fctx.local_origins,
                    fctx.escaped_locals,
                    &mut pre_effects,
                );
                collect_block_effects(
                    &continuing,
                    fctx.local_origins,
                    fctx.escaped_locals,
                    &mut pre_effects,
                );
                let mut loop_invariant = known_local.clone();
                invalidate_known_for_effects(
                    &mut loop_invariant,
                    &pre_effects,
                    &fctx.remap,
                    &fctx.deps,
                );

                let mut body_known = loop_invariant.clone();
                walk_forward_block(&mut body, &mut body_known, fctx, cf_depth + 1, stats);
                let mut cont_known = loop_invariant;
                walk_forward_block(&mut continuing, &mut cont_known, fctx, cf_depth + 1, stats);

                let mut effects = BlockEffects::default();
                collect_block_effects(
                    &body,
                    fctx.local_origins,
                    fctx.escaped_locals,
                    &mut effects,
                );
                collect_block_effects(
                    &continuing,
                    fctx.local_origins,
                    fctx.escaped_locals,
                    &mut effects,
                );
                invalidate_known_for_effects(known_local, &effects, &fctx.remap, &fctx.deps);
                new_block.push(
                    Statement::Loop {
                        body,
                        continuing,
                        break_if,
                    },
                    span,
                );
            }
            stmt @ (Statement::SubgroupBallot { .. }
            | Statement::SubgroupCollectiveOperation { .. }
            | Statement::SubgroupGather { .. }) => {
                record_stmt_result_depth(&stmt, cf_depth, &mut fctx.expr_depth);
                new_block.push(stmt, span);
            }
        }
    }

    *block = new_block;
}

pub(super) fn forward_local_loads(ctx: &ModuleContext<'_>, func: &mut Function, stats: &mut IrOptStats) {
    let n = func.expressions.len();
    if n == 0 || func.local_variables.is_empty() {
        return;
    }

    let local_origins = compute_local_ptr_origins(func);
    let escaped_locals = compute_escaped_locals(func, &local_origins);
    let uniform_ptr_origins = compute_uniform_ptr_origins(ctx, func);
    let resolved = infer_all_expr_types(ctx, func);
    let known_bits = compute_known_zero_bits_with_types(ctx, func, &resolved);
    let guards =
        compute_const_target_guards(ctx, func, &resolved, &local_origins, &escaped_locals);

    // Find lowest-index pre-emitted literal handles for branch-condition and switch-case
    // forwarding without mutating expression handle indices.
    let mut bool_true_lit: Option<Handle<Expression>> = None;
    let mut bool_false_lit: Option<Handle<Expression>> = None;
    let mut u32_one_lit: Option<Handle<Expression>> = None;
    let mut u32_lits: HashMap<u32, Handle<Expression>> = HashMap::new();
    let mut i32_lits: HashMap<i32, Handle<Expression>> = HashMap::new();
    for (h, expr) in func.expressions.iter() {
        match *expr {
            Expression::Literal(Literal::Bool(true)) if bool_true_lit.is_none() => {
                bool_true_lit = Some(h);
            }
            Expression::Literal(Literal::Bool(false)) if bool_false_lit.is_none() => {
                bool_false_lit = Some(h);
            }
            Expression::Literal(Literal::U32(k)) => {
                if k == 1 && u32_one_lit.is_none() {
                    u32_one_lit = Some(h);
                }
                u32_lits.entry(k).or_insert(h);
            }
            Expression::Literal(Literal::I32(k)) => {
                i32_lits.entry(k).or_insert(h);
            }
            _ => {}
        }
    }

    let handles: Vec<Handle<Expression>> = func.expressions.iter().map(|(h, _)| h).collect();
    let remap_init = handles.clone();
    let mut deps: Vec<ExprDeps> = vec![ExprDeps::default(); n];
    for (h, expr) in func.expressions.iter() {
        deps[h.index()] = compute_single_expr_deps(
            expr,
            &deps,
            &remap_init,
            &local_origins,
            &escaped_locals,
            &uniform_ptr_origins,
        );
    }

    // Seed known values from non-escaped `LocalVariable.init` (strictly pre-emitted handles so
    // forwarding never references an unemitted expression).
    let mut known_local: HashMap<Handle<LocalVariable>, Handle<Expression>> = HashMap::new();
    for (lv, local) in func.local_variables.iter() {
        if !escaped_locals.contains(&lv)
            && let Some(init_h) = local.init
            && !is_emittable_expr(&func.expressions[init_h])
        {
            known_local.insert(lv, init_h);
        }
    }

    let mut body = std::mem::replace(&mut func.body, Block::new());
    let (remap, forwarded_loads) = {
        let mut fctx = ForwardContext {
            ctx,
            func,
            local_origins: &local_origins,
            escaped_locals: &escaped_locals,
            uniform_ptr_origins: &uniform_ptr_origins,
            guards: &guards,
            known_bits: &known_bits,
            bool_true_lit,
            bool_false_lit,
            u32_one_lit,
            u32_lits,
            i32_lits,
            deps,
            expr_depth: vec![0; n],
            remap: remap_init,
            forwarded_loads: Vec::new(),
        };
        walk_forward_block(&mut body, &mut known_local, &mut fctx, 0, stats);
        (fctx.remap, fctx.forwarded_loads)
    };
    func.body = body;

    if forwarded_loads.is_empty() {
        return;
    }

    // Flatten remap chains to their final root handles.
    let flat_remap: Vec<Handle<Expression>> = handles
        .iter()
        .map(|&h| resolve_remap(&remap, h))
        .collect();

    for (_, expr) in func.expressions.iter_mut() {
        remap_expr_children(expr, |c| flat_remap[c.index()]);
    }
    remap_block_exprs(&mut func.body, false, &|h| flat_remap[h.index()]);
    for (_, local) in func.local_variables.iter_mut() {
        if let Some(ref mut init_h) = local.init {
            *init_h = flat_remap[init_h.index()];
        }
    }

    // Neutralize forwarded `Load` handles so `prune_dead_locals` and
    // `compact_live_expressions_and_emits` no longer see them as live loads.
    for h in forwarded_loads {
        func.expressions[h] = Expression::Literal(Literal::Bool(false));
        func.named_expressions.shift_remove(&h);
    }
}
