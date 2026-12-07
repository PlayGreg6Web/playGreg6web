#![forbid(unsafe_code)]

//! Multi-def reaching-definitions SSA promotion & baked-SSA forwarding (`var` -> `let`).
//!
//! Complements `local_forward` (which rejects `ImageSample`, `ImageLoad`, `Derivative`,
//! `CallResult`, `AtomicResult`, `WorkGroupUniformLoadResult`, `Subgroup*`, `ArrayLength` via
//! `has_cf_sensitive_op` and pre-flushes one-shot breakable loops) and `scoped_single_def`
//! (which only promotes locals with a single function-wide store).
//!
//! For every non-escaped, whole-accessed `LocalVariable`:
//! * Tracks the unique dominating SSA `Handle<Expression>` across structured control flow
//!   (`Block`, `If`, `Switch` with `fall_through`, one-shot breakable `Loop`, and real `Loop`).
//! * Propagates dominating bindings into `If` / `Switch` arms and into one-shot breakable `Loop`s
//!   (`continuing.is_empty() && break_if.is_none() && !has_direct_continue &&
//!   ends_in_break_or_return`) without pre-flushing entry values, invalidating locals written
//!   inside the body on exit.
//! * For real loops, pre-invalidates locals written anywhere in `body` / `continuing` while still
//!   forwarding loop-invariant bindings across the loop and straight-line defs within each
//!   iteration.
//! * Allows baked Naga SSA leaves (`Load`, `ImageSample`, `ImageLoad`, `Derivative`, `CallResult`,
//!   `AtomicResult`, `WorkGroupUniformLoadResult`, `Subgroup*`, `RayQueryProceedResult`, plus
//!   dispatch-invariant `ArrayLength` / `ImageQuery` and explicitly named `let` expressions) to be
//!   forwarded across intervening stores, calls, and uniform barriers without re-evaluating or
//!   moving side effects.
//!
//! Soundness invariants:
//! * Never tracks escaped locals or locals with pointer `Access` / `AccessIndex` sub-accesses.
//! * Enforces strict expression arena topological order (`target.index() < load.index()`).
//! * Enforces strict WGSL lexical-scope dominance matching
//!   `wgsl_safety::validate_function_expression_scopes`, plus the `#2578` nested `ControlBarrier`
//!   split guard (`cf_depth > 0` invalidates bindings with `!pre_emitted && expr_depth >= cf_depth`).
//! * Invalidates any binding depending on unbaked mutable memory (`RayQueryGetIntersection`,
//!   `RayQueryVertexPositions`, `CooperativeLoad`, `CooperativeMultiplyAdd`) across mutating
//!   statements or barriers.
//! * Enforces WGSL/Tint const-eval safety guards before substituting a constant expression into a
//!   `Load` site.
//! * Rewrites `Statement::Emit` ranges via `rewrite_block_after_hoist` and neutralizes forwarded
//!   `Load` handles so the function validates and round-trips through WGSL immediately upon return.

use std::collections::HashSet;

use naga::{
    ArraySize, BinaryOperator, Block, Expression, Function, Handle, Literal, LocalVariable,
    MathFunction, RayQueryFunction, Scalar, ScalarKind, Statement, TypeInner, UnaryOperator,
};

use super::ModuleContext;
use super::dead_branch::block_always_terminates;
use super::hoist::rewrite_block_after_hoist;
use super::ir_helpers::{
    compute_escaped_locals, compute_local_ptr_origins, exprs_same_or_bit_equal_literal,
    is_safe_wgsl_f32_literal, remap_expr_children, resolve_remap, visit_expr_children,
};
use super::type_infer::{infer_all_expr_types, scalar_of_type_inner};

/// Compact bitset over `Function::local_variables` indices (`0..num_locals`).
#[derive(Debug, Clone, Default)]
struct LocalBits {
    words: Vec<u64>,
}

impl LocalBits {
    fn new(num_locals: usize) -> Self {
        Self {
            words: vec![0u64; num_locals.div_ceil(64)],
        }
    }

    #[inline]
    fn insert(&mut self, lv: Handle<LocalVariable>) {
        let idx = lv.index();
        self.words[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline]
    fn contains(&self, lv_idx: usize) -> bool {
        (self.words[lv_idx >> 6] & (1u64 << (lv_idx & 63))) != 0
    }
}

/// Summary of mutations and barriers inside a structured child statement (`Block`/`If`/`Switch`/`Loop`).
struct BlockEffects {
    written_locals: LocalBits,
    mutates_mem: bool,
    has_control_barrier: bool,
}

impl BlockEffects {
    fn new(num_locals: usize) -> Self {
        Self {
            written_locals: LocalBits::new(num_locals),
            mutates_mem: false,
            has_control_barrier: false,
        }
    }
}

/// Per-expression summary tracked dynamically during the structured walk.
#[derive(Debug, Clone, Copy, Default)]
struct ExprInfo {
    /// `true` iff this expression is a WGSL const-expression (pure tree over
    /// `Literal`/`Constant`/`ZeroValue`).
    is_const_expr: bool,
    /// `true` iff evaluating this expression may read mutable state through an expression node
    /// that Naga's WGSL backend is not guaranteed to bake at ref-count 1.
    reads_unbaked_mutable_mem: bool,
}

/// Returns `true` iff `expr` is pre-emitted in Naga IR (valid in WGSL function-wide lexical scope
/// without a `Statement::Emit` or producing statement).
#[inline]
fn is_pre_emitted_expr(expr: &Expression) -> bool {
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

/// Returns `true` iff Naga's WGSL backend unconditionally bakes `h` into an immutable `let` at its
/// `Statement::Emit` or producing statement, even when referenced only once.
#[inline]
fn is_always_baked_node(func: &Function, h: Handle<Expression>) -> bool {
    if func.named_expressions.contains_key(&h) {
        return true;
    }
    matches!(
        func.expressions[h],
        Expression::Load { .. }
            | Expression::ImageSample { .. }
            | Expression::ImageLoad { .. }
            | Expression::Derivative { .. }
            | Expression::CallResult(_)
            | Expression::AtomicResult { .. }
            | Expression::WorkGroupUniformLoadResult { .. }
            | Expression::SubgroupBallotResult
            | Expression::SubgroupOperationResult { .. }
            | Expression::RayQueryProceedResult
    )
}

fn compute_single_expr_info(
    func: &Function,
    h: Handle<Expression>,
    info: &[ExprInfo],
    remap: &[Handle<Expression>],
) -> ExprInfo {
    let expr = &func.expressions[h];
    match expr {
        Expression::Literal(_) | Expression::Constant(_) | Expression::ZeroValue(_) => {
            return ExprInfo {
                is_const_expr: true,
                reads_unbaked_mutable_mem: false,
            };
        }
        Expression::Override(_)
        | Expression::FunctionArgument(_)
        | Expression::GlobalVariable(_)
        | Expression::LocalVariable(_) => {
            return ExprInfo {
                is_const_expr: false,
                reads_unbaked_mutable_mem: false,
            };
        }
        _ => {}
    }
    if is_always_baked_node(func, h) {
        return ExprInfo {
            is_const_expr: false,
            reads_unbaked_mutable_mem: false,
        };
    }
    match expr {
        Expression::RayQueryGetIntersection { .. }
        | Expression::RayQueryVertexPositions { .. }
        | Expression::CooperativeLoad { .. }
        | Expression::CooperativeMultiplyAdd { .. } => ExprInfo {
            is_const_expr: false,
            reads_unbaked_mutable_mem: true,
        },
        Expression::ImageQuery { .. } | Expression::ArrayLength(_) => {
            let mut unbaked = false;
            visit_expr_children(expr, |c| {
                let rc = resolve_remap(remap, c);
                unbaked |= info[rc.index()].reads_unbaked_mutable_mem;
            });
            ExprInfo {
                is_const_expr: false,
                reads_unbaked_mutable_mem: unbaked,
            }
        }
        _ => {
            let mut is_const = true;
            let mut unbaked = false;
            visit_expr_children(expr, |c| {
                let rc = resolve_remap(remap, c);
                let ci = info[rc.index()];
                is_const &= ci.is_const_expr;
                unbaked |= ci.reads_unbaked_mutable_mem;
            });
            ExprInfo {
                is_const_expr: is_const,
                reads_unbaked_mutable_mem: unbaked,
            }
        }
    }
}

/// WGSL/Tint const-eval safety guards for forwarding constant expressions into `Load` sites.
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
    eligible_local: &[bool],
) -> ConstTargetGuards {
    let n = func.expressions.len();
    let mut used_by_float_bitcast = vec![false; n];
    let mut used_as_u32_divisor = vec![false; n];
    let mut used_as_u32_shift_amount = vec![false; n];
    let mut used_as_dynamic_access_index = vec![false; n];
    let mut unsafe_for_const_target = vec![false; n];

    // Expressions guaranteed to stay runtime-only (can never turn into a WGSL const-expr via
    // local forwarding).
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
            Expression::Load { pointer } => {
                local_origins[pointer.index()].is_none_or(|lv| !eligible_local[lv.index()])
            }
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
                                // `u32 / k` and `u32 % k` with nonzero literal `k` are total.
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
                            // `u32 >> k` and `i32 >> k` with literal `k < 32` are total.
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
                        ) {
                            // `x << 0u` is total in WGSL const-eval for all scalar kinds.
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

    // Backward-propagate `unsafe_for_const_target` through pure value expressions so forwarding a
    // literal into an intermediate expression never turns a parent into a rejected WGSL const-expr.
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
fn can_forward_const_safe(
    h_load: Handle<Expression>,
    target: Handle<Expression>,
    func: &Function,
    expr_info: &[ExprInfo],
    guards: &ConstTargetGuards,
) -> bool {
    if !expr_info[target.index()].is_const_expr {
        return true;
    }
    if matches!(
        func.expressions[target],
        Expression::Literal(Literal::F32(f)) if !is_safe_wgsl_f32_literal(f)
    ) {
        return false;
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

/// Returns `true` iff `block` contains a `Statement::Continue` targeting the immediately enclosing
/// `Loop` (recursing into `Block`/`If`/`Switch`, stopping at nested `Loop`).
fn block_has_direct_continue(block: &Block) -> bool {
    for stmt in block.iter() {
        match stmt {
            Statement::Continue => return true,
            Statement::Block(inner) => {
                if block_has_direct_continue(inner) {
                    return true;
                }
            }
            Statement::If { accept, reject, .. } => {
                if block_has_direct_continue(accept) || block_has_direct_continue(reject) {
                    return true;
                }
            }
            Statement::Switch { cases, .. } => {
                if cases.iter().any(|c| block_has_direct_continue(&c.body)) {
                    return true;
                }
            }
            Statement::Loop { .. } => {}
            _ => {}
        }
    }
    false
}

/// Returns `true` iff execution can never fall off the end of a `Loop`'s body block (every path
/// unconditionally exits via `Break` or `Return`, strictly excluding `Kill` which is
/// non-terminating in WGSL, and conservatively returning `false` for `Switch`/`Loop`).
fn block_ends_in_break_or_return(block: &Block) -> bool {
    block.iter().any(|stmt| match stmt {
        Statement::Break | Statement::Return { .. } => true,
        Statement::Block(inner) => block_ends_in_break_or_return(inner),
        Statement::If { accept, reject, .. } => {
            block_ends_in_break_or_return(accept) && block_ends_in_break_or_return(reject)
        }
        _ => false,
    })
}

/// Returns `true` iff a `Statement::Loop` has no back edge and therefore executes its `body` at
/// most once (`continuing` is empty, no `break_if`, no direct `Continue`, and `body` cannot fall
/// through to the loop header).
#[inline]
fn is_oneshot_breakable_loop(
    body: &Block,
    continuing: &Block,
    break_if: Option<Handle<Expression>>,
) -> bool {
    continuing.is_empty()
        && break_if.is_none()
        && !block_has_direct_continue(body)
        && block_ends_in_break_or_return(body)
}

struct PromoteContext<'a> {
    func: &'a Function,
    local_origins: &'a [Option<Handle<LocalVariable>>],
    escaped_locals: &'a HashSet<Handle<LocalVariable>>,
    eligible_local: &'a [bool],
    guards: &'a ConstTargetGuards,
    num_locals: usize,
    pre_emitted: Vec<bool>,
    in_scope: Vec<bool>,
    scope_stack: Vec<Handle<Expression>>,
    expr_depth: Vec<usize>,
    expr_info: Vec<ExprInfo>,
    remap: Vec<Handle<Expression>>,
    dropped_emits: Vec<bool>,
    forwarded_count: usize,
}

impl PromoteContext<'_> {
    #[inline]
    fn pop_scope(&mut self, base: usize) {
        while self.scope_stack.len() > base {
            if let Some(h) = self.scope_stack.pop() {
                self.in_scope[h.index()] = false;
            }
        }
    }

    #[inline]
    fn bind_stmt_result(&mut self, r: Handle<Expression>, cf_depth: usize) {
        self.expr_depth[r.index()] = cf_depth;
        self.expr_info[r.index()] = ExprInfo {
            is_const_expr: false,
            reads_unbaked_mutable_mem: false,
        };
        self.in_scope[r.index()] = true;
        self.scope_stack.push(r);
    }

    /// Returns `true` iff `val` remains valid in lexical scope at `cf_depth` after a statement or
    /// child block with `mutates_mem` and `has_control_barrier`.
    #[inline]
    fn val_survives_after(
        &self,
        val: Handle<Expression>,
        cf_depth: usize,
        mutates_mem: bool,
        has_control_barrier: bool,
    ) -> bool {
        let rv = resolve_remap(&self.remap, val);
        let idx = rv.index();
        if !self.in_scope[idx] {
            return false;
        }
        if mutates_mem && self.expr_info[idx].reads_unbaked_mutable_mem {
            return false;
        }
        if cf_depth > 0
            && has_control_barrier
            && !self.pre_emitted[idx]
            && self.expr_depth[idx] >= cf_depth
        {
            return false;
        }
        true
    }

    fn invalidate_unbaked_mem(&self, env: &mut [Option<Handle<Expression>>]) {
        for slot in env.iter_mut() {
            if let Some(val) = *slot {
                let rv = resolve_remap(&self.remap, val);
                if self.expr_info[rv.index()].reads_unbaked_mutable_mem {
                    *slot = None;
                }
            }
        }
    }

    fn invalidate_for_effects(
        &self,
        env: &mut [Option<Handle<Expression>>],
        effects: &BlockEffects,
        cf_depth: usize,
    ) {
        for (lv_idx, slot) in env.iter_mut().enumerate() {
            let Some(val) = *slot else {
                continue;
            };
            if effects.written_locals.contains(lv_idx)
                || !self.val_survives_after(
                    val,
                    cf_depth,
                    effects.mutates_mem,
                    effects.has_control_barrier,
                )
            {
                *slot = None;
            }
        }
    }

    fn join_two_envs(
        &self,
        a: &[Option<Handle<Expression>>],
        b: &[Option<Handle<Expression>>],
        cf_depth: usize,
        mutates_mem: bool,
        has_control_barrier: bool,
    ) -> Vec<Option<Handle<Expression>>> {
        let mut out = vec![None; self.num_locals];
        for i in 0..self.num_locals {
            if let (Some(va), Some(vb)) = (a[i], b[i]) {
                let rva = resolve_remap(&self.remap, va);
                let rvb = resolve_remap(&self.remap, vb);
                if exprs_same_or_bit_equal_literal(&self.func.expressions, rva, rvb) {
                    let chosen = if rva.index() <= rvb.index() { rva } else { rvb };
                    if self.val_survives_after(chosen, cf_depth, mutates_mem, has_control_barrier) {
                        out[i] = Some(chosen);
                    }
                }
            }
        }
        out
    }

    fn walk_block(
        &mut self,
        block: &Block,
        env: &mut [Option<Handle<Expression>>],
        cf_depth: usize,
    ) {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        let idx = h.index();
                        self.expr_depth[idx] = cf_depth;
                        self.expr_info[idx] =
                            compute_single_expr_info(self.func, h, &self.expr_info, &self.remap);

                        if let Expression::Load { pointer } = self.func.expressions[h] {
                            let ptr = resolve_remap(&self.remap, pointer);
                            if let Expression::LocalVariable(lv) = self.func.expressions[ptr]
                                && self.eligible_local[lv.index()]
                            {
                                if let Some(candidate) = env[lv.index()] {
                                    let target = resolve_remap(&self.remap, candidate);
                                    if target != h
                                        && target.index() < idx
                                        && self.in_scope[target.index()]
                                        && can_forward_const_safe(
                                            h,
                                            target,
                                            self.func,
                                            &self.expr_info,
                                            self.guards,
                                        )
                                    {
                                        self.remap[idx] = target;
                                        self.expr_info[idx] = self.expr_info[target.index()];
                                        self.dropped_emits[idx] = true;
                                        self.forwarded_count += 1;
                                        continue;
                                    }
                                } else {
                                    // Straight-line load-to-load reuse: `h` is a baked Load(lv).
                                    self.in_scope[idx] = true;
                                    self.scope_stack.push(h);
                                    env[lv.index()] = Some(h);
                                    continue;
                                }
                            }
                        }

                        self.in_scope[idx] = true;
                        self.scope_stack.push(h);
                    }
                }
                Statement::Store { pointer, value } => {
                    let ptr = resolve_remap(&self.remap, *pointer);
                    let val = resolve_remap(&self.remap, *value);
                    match self.local_origins[ptr.index()] {
                        Some(lv) if self.eligible_local[lv.index()] => {
                            let is_whole = matches!(
                                self.func.expressions[ptr],
                                Expression::LocalVariable(h) if h == lv
                            );
                            env[lv.index()] = None;
                            if is_whole && self.in_scope[val.index()] {
                                env[lv.index()] = Some(val);
                            }
                        }
                        _ => {
                            // Store to global, escaped local, or sub-accessed local: invalidate
                            // only unbaked mutable-memory expressions (baked SSA leaves survive).
                            self.invalidate_unbaked_mem(env);
                        }
                    }
                }
                Statement::Call { result, .. } | Statement::Atomic { result, .. } => {
                    self.invalidate_unbaked_mem(env);
                    if let Some(r) = *result {
                        self.bind_stmt_result(r, cf_depth);
                    }
                }
                Statement::WorkGroupUniformLoad { result, .. } => {
                    self.invalidate_unbaked_mem(env);
                    self.bind_stmt_result(*result, cf_depth);
                }
                Statement::RayQuery { fun, .. } => {
                    self.invalidate_unbaked_mem(env);
                    if let RayQueryFunction::Proceed { result } = *fun {
                        self.bind_stmt_result(result, cf_depth);
                    }
                }
                Statement::SubgroupBallot { result, .. }
                | Statement::SubgroupCollectiveOperation { result, .. }
                | Statement::SubgroupGather { result, .. } => {
                    self.bind_stmt_result(*result, cf_depth);
                }
                Statement::ImageStore { .. }
                | Statement::ImageAtomic { .. }
                | Statement::RayPipelineFunction(_)
                | Statement::CooperativeStore { .. }
                | Statement::MemoryBarrier(_) => {
                    self.invalidate_unbaked_mem(env);
                }
                Statement::ControlBarrier(_) => {
                    for slot in env.iter_mut() {
                        if let Some(val) = *slot
                            && !self.val_survives_after(val, cf_depth, true, true)
                        {
                            *slot = None;
                        }
                    }
                }
                Statement::Kill => {}
                Statement::Break | Statement::Continue | Statement::Return { .. } => {
                    env.fill(None);
                }
                Statement::Block(inner) => {
                    let base = self.scope_stack.len();
                    let mut inner_env = env.to_vec();
                    self.walk_block(inner, &mut inner_env, cf_depth + 1);
                    self.pop_scope(base);

                    if block_always_terminates(inner) {
                        env.fill(None);
                    } else {
                        let mut effects = BlockEffects::new(self.num_locals);
                        collect_block_effects(
                            inner,
                            self.local_origins,
                            self.escaped_locals,
                            &mut effects,
                        );
                        self.invalidate_for_effects(env, &effects, cf_depth);
                        for (lv_idx, &maybe_val) in inner_env.iter().enumerate() {
                            if let Some(val) = maybe_val {
                                let rv = resolve_remap(&self.remap, val);
                                if self.val_survives_after(
                                    rv,
                                    cf_depth,
                                    effects.mutates_mem,
                                    effects.has_control_barrier,
                                ) {
                                    env[lv_idx] = Some(rv);
                                }
                            }
                        }
                    }
                }
                Statement::If { accept, reject, .. } => {
                    let base = self.scope_stack.len();
                    let mut accept_env = env.to_vec();
                    self.walk_block(accept, &mut accept_env, cf_depth + 1);
                    self.pop_scope(base);

                    let mut reject_env = env.to_vec();
                    self.walk_block(reject, &mut reject_env, cf_depth + 1);
                    self.pop_scope(base);

                    let acc_term = block_always_terminates(accept);
                    let rej_term = block_always_terminates(reject);
                    match (acc_term, rej_term) {
                        (true, true) => {
                            env.fill(None);
                        }
                        (true, false) => {
                            let mut effects = BlockEffects::new(self.num_locals);
                            collect_block_effects(
                                reject,
                                self.local_origins,
                                self.escaped_locals,
                                &mut effects,
                            );
                            let mut acc_effects = BlockEffects::new(self.num_locals);
                            collect_block_effects(
                                accept,
                                self.local_origins,
                                self.escaped_locals,
                                &mut acc_effects,
                            );
                            let any_barrier =
                                effects.has_control_barrier || acc_effects.has_control_barrier;
                            let post_effects = BlockEffects {
                                written_locals: effects.written_locals,
                                mutates_mem: effects.mutates_mem,
                                has_control_barrier: any_barrier,
                            };
                            self.invalidate_for_effects(env, &post_effects, cf_depth);
                            for (lv_idx, &maybe_val) in reject_env.iter().enumerate() {
                                if let Some(val) = maybe_val {
                                    let rv = resolve_remap(&self.remap, val);
                                    if self.val_survives_after(
                                        rv,
                                        cf_depth,
                                        post_effects.mutates_mem,
                                        any_barrier,
                                    ) {
                                        env[lv_idx] = Some(rv);
                                    }
                                }
                            }
                        }
                        (false, true) => {
                            let mut effects = BlockEffects::new(self.num_locals);
                            collect_block_effects(
                                accept,
                                self.local_origins,
                                self.escaped_locals,
                                &mut effects,
                            );
                            let mut rej_effects = BlockEffects::new(self.num_locals);
                            collect_block_effects(
                                reject,
                                self.local_origins,
                                self.escaped_locals,
                                &mut rej_effects,
                            );
                            let any_barrier =
                                effects.has_control_barrier || rej_effects.has_control_barrier;
                            let post_effects = BlockEffects {
                                written_locals: effects.written_locals,
                                mutates_mem: effects.mutates_mem,
                                has_control_barrier: any_barrier,
                            };
                            self.invalidate_for_effects(env, &post_effects, cf_depth);
                            for (lv_idx, &maybe_val) in accept_env.iter().enumerate() {
                                if let Some(val) = maybe_val {
                                    let rv = resolve_remap(&self.remap, val);
                                    if self.val_survives_after(
                                        rv,
                                        cf_depth,
                                        post_effects.mutates_mem,
                                        any_barrier,
                                    ) {
                                        env[lv_idx] = Some(rv);
                                    }
                                }
                            }
                        }
                        (false, false) => {
                            let mut effects = BlockEffects::new(self.num_locals);
                            collect_block_effects(
                                accept,
                                self.local_origins,
                                self.escaped_locals,
                                &mut effects,
                            );
                            collect_block_effects(
                                reject,
                                self.local_origins,
                                self.escaped_locals,
                                &mut effects,
                            );
                            self.invalidate_for_effects(env, &effects, cf_depth);
                            let joined = self.join_two_envs(
                                &accept_env,
                                &reject_env,
                                cf_depth,
                                effects.mutates_mem,
                                effects.has_control_barrier,
                            );
                            for (lv_idx, val) in joined.into_iter().enumerate() {
                                if env[lv_idx].is_none() && val.is_some() {
                                    env[lv_idx] = val;
                                }
                            }
                        }
                    }
                }
                Statement::Switch { cases, .. } => {
                    let mut effects = BlockEffects::new(self.num_locals);
                    let mut fallthrough_env: Option<(Vec<Option<Handle<Expression>>>, bool, bool)> =
                        None;
                    for case in cases {
                        let base = self.scope_stack.len();
                        let mut case_env = match fallthrough_env.take() {
                            None => env.to_vec(),
                            Some((ft, ft_mutates, ft_barrier)) => {
                                self.join_two_envs(env, &ft, cf_depth, ft_mutates, ft_barrier)
                            }
                        };
                        self.walk_block(&case.body, &mut case_env, cf_depth + 1);
                        self.pop_scope(base);
                        let mut case_effects = BlockEffects::new(self.num_locals);
                        collect_block_effects(
                            &case.body,
                            self.local_origins,
                            self.escaped_locals,
                            &mut case_effects,
                        );
                        collect_block_effects(
                            &case.body,
                            self.local_origins,
                            self.escaped_locals,
                            &mut effects,
                        );
                        if case.fall_through && !block_always_terminates(&case.body) {
                            for slot in case_env.iter_mut() {
                                if let Some(v) = *slot {
                                    let rv = resolve_remap(&self.remap, v);
                                    if !self.val_survives_after(
                                        rv,
                                        cf_depth,
                                        case_effects.mutates_mem,
                                        case_effects.has_control_barrier,
                                    ) {
                                        *slot = None;
                                    } else {
                                        *slot = Some(rv);
                                    }
                                }
                            }
                            fallthrough_env = Some((
                                case_env,
                                case_effects.mutates_mem,
                                case_effects.has_control_barrier,
                            ));
                        }
                    }
                    self.invalidate_for_effects(env, &effects, cf_depth);
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    let mut effects = BlockEffects::new(self.num_locals);
                    collect_block_effects(
                        body,
                        self.local_origins,
                        self.escaped_locals,
                        &mut effects,
                    );
                    collect_block_effects(
                        continuing,
                        self.local_origins,
                        self.escaped_locals,
                        &mut effects,
                    );

                    if is_oneshot_breakable_loop(body, continuing, *break_if) {
                        // One-shot breakable loop has no back edge: enter `body` WITHOUT
                        // pre-flushing entry values, then invalidate body writes upon exit.
                        let base = self.scope_stack.len();
                        let mut body_env = env.to_vec();
                        self.walk_block(body, &mut body_env, cf_depth + 1);
                        self.pop_scope(base);
                        self.invalidate_for_effects(env, &effects, cf_depth);
                    } else {
                        // Real loop: pre-invalidate locals written anywhere in the loop while
                        // preserving loop-invariant bindings into `body` and `continuing`.
                        let mut loop_invariant = env.to_vec();
                        for (lv_idx, slot) in loop_invariant.iter_mut().enumerate() {
                            if let Some(val) = *slot {
                                let rv = resolve_remap(&self.remap, val);
                                if effects.written_locals.contains(lv_idx)
                                    || (effects.mutates_mem
                                        && self.expr_info[rv.index()].reads_unbaked_mutable_mem)
                                {
                                    *slot = None;
                                }
                            }
                        }

                        let base = self.scope_stack.len();
                        let mut body_env = loop_invariant.clone();
                        self.walk_block(body, &mut body_env, cf_depth + 1);
                        let mut cont_env = loop_invariant;
                        self.walk_block(continuing, &mut cont_env, cf_depth + 1);
                        self.pop_scope(base);

                        self.invalidate_for_effects(env, &effects, cf_depth);
                    }
                }
            }
        }
    }
}

/// Promotes reaching local-variable definitions to SSA values across structured control flow,
/// including multi-def locals, one-shot breakable loops, and baked Naga SSA leaves.
///
/// Returns the number of local `Expression::Load` handles forwarded to a dominating SSA value.
pub(super) fn promote_reaching_local_defs(
    ctx: &ModuleContext<'_>,
    func: &mut Function,
) -> usize {
    let n_exprs = func.expressions.len();
    let n_locals = func.local_variables.len();
    if n_exprs == 0 || n_locals == 0 || func.body.is_empty() {
        return 0;
    }

    let local_origins = compute_local_ptr_origins(func);
    let escaped_locals = compute_escaped_locals(func, &local_origins);

    let mut has_sub_access = vec![false; n_locals];
    for (h, expr) in func.expressions.iter() {
        if matches!(
            expr,
            Expression::Access { .. } | Expression::AccessIndex { .. }
        ) && let Some(lv) = local_origins[h.index()]
        {
            has_sub_access[lv.index()] = true;
        }
    }

    let mut eligible_local = vec![false; n_locals];
    let mut any_eligible = false;
    for (lv, _) in func.local_variables.iter() {
        let idx = lv.index();
        if !escaped_locals.contains(&lv) && !has_sub_access[idx] {
            eligible_local[idx] = true;
            any_eligible = true;
        }
    }
    if !any_eligible {
        return 0;
    }

    let resolved = infer_all_expr_types(ctx, func);
    let guards =
        compute_const_target_guards(ctx, func, &resolved, &local_origins, &eligible_local);

    let handles: Vec<Handle<Expression>> = func.expressions.iter().map(|(h, _)| h).collect();
    let mut pre_emitted = vec![false; n_exprs];
    let mut in_scope = vec![false; n_exprs];
    let mut expr_info = vec![ExprInfo::default(); n_exprs];
    for (h, expr) in func.expressions.iter() {
        let idx = h.index();
        if is_pre_emitted_expr(expr) {
            pre_emitted[idx] = true;
            in_scope[idx] = true;
        }
        expr_info[idx] = compute_single_expr_info(func, h, &expr_info, &handles);
    }

    // Seed entry environment with pre-emitted `LocalVariable.init` handles.
    let mut env: Vec<Option<Handle<Expression>>> = vec![None; n_locals];
    for (lv, local) in func.local_variables.iter() {
        let idx = lv.index();
        if eligible_local[idx]
            && let Some(init_h) = local.init
            && pre_emitted[init_h.index()]
        {
            env[idx] = Some(init_h);
        }
    }

    let (remap, dropped_emits, forwarded_count) = {
        let mut pctx = PromoteContext {
            func,
            local_origins: &local_origins,
            escaped_locals: &escaped_locals,
            eligible_local: &eligible_local,
            guards: &guards,
            num_locals: n_locals,
            pre_emitted,
            in_scope,
            scope_stack: Vec::new(),
            expr_depth: vec![0; n_exprs],
            expr_info,
            remap: handles.clone(),
            dropped_emits: vec![false; n_exprs],
            forwarded_count: 0,
        };
        pctx.walk_block(&func.body, &mut env, 0);
        (pctx.remap, pctx.dropped_emits, pctx.forwarded_count)
    };

    if forwarded_count == 0 {
        return 0;
    }

    let flat_remap: Vec<Handle<Expression>> = handles
        .iter()
        .map(|&h| resolve_remap(&remap, h))
        .collect();

    for (_, expr) in func.expressions.iter_mut() {
        remap_expr_children(expr, |c| flat_remap[c.index()]);
    }
    rewrite_block_after_hoist(
        &mut func.body,
        &flat_remap,
        &dropped_emits,
        None,
        &func.expressions,
    );
    for (h, expr) in func.expressions.iter_mut() {
        if dropped_emits[h.index()] {
            *expr = Expression::Literal(Literal::Bool(false));
            func.named_expressions.shift_remove(&h);
        }
    }

    forwarded_count
}
