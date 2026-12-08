#![forbid(unsafe_code)]

//! Generalized branchless if-conversion for small pure-ALU diamonds and 1-sided predicated `If`s.
//!
//! Complements `hoist::convert_diamond_ifs_to_select` by converting:
//! - All pure value scalar & vector local types: `u32`, `i32`, `f32`, `bool`, and
//!   `vec2/3/4<f32|u32|i32|bool>` (WGSL `select(reject, accept, cond)` is 100% IEEE-754
//!   bit-exact for `f32`, preserving `NaN`, `-0.0`, `±Inf`, and subnormals).
//! - 1-sided predicated `If`s (`if (c) { <pure emits>; lv = a; }` and `if (c) {} else { ... }`).
//! - 2-sided diamonds (`if (c) { ... } else { ... }`) updating up to `<= 2` distinct non-escaped
//!   whole-accessed `LocalVariable`s (including asymmetric arms where one arm writes `lv` and the
//!   other leaves `lv` unchanged, preserving pre-`If` state via `Load(lv)` before any `Store`).
//! - Small pure-ALU arm bodies containing up to `<= 4` strictly pure, total, non-trapping
//!   expressions per arm (plus pre-`If` loads of non-escaped locals).
//!
//! Strictly forbids hoisting `Divide`/`Modulo`/`ShiftLeft`/`ShiftRight`, unsafe const-eval
//! `bitcast<f32>` / float conversions / `Clamp`, `Load` of any `GlobalVariable` (`Storage`,
//! `Uniform`, `WorkGroup`, `Private`), dynamic `Access`, `Image*`, `Call`, `Atomic`, barriers,
//! `Subgroup*`, `Derivative`, `Kill`/`Return`/`Break`/`Continue`, escaped locals, partial stores,
//! duplicate stores to the same local in one arm, or reading a local after storing to it in the
//! same arm.

use std::collections::HashSet;

use naga::{
    BinaryOperator, Block, Expression, Function, Handle, Literal, LocalVariable, MathFunction,
    Range, Scalar, ScalarKind, Span, Statement, TypeInner, UnaryOperator, VectorSize,
};

use super::ModuleContext;
use super::ir_helpers::{
    compute_escaped_locals, compute_local_ptr_origins, exprs_same_or_bit_equal_literal,
    is_emittable_expr, is_safe_wgsl_f32_literal, visit_expr_children,
};
use super::type_infer::infer_all_expr_types;

/// Maximum number of emitted expressions allowed in each individual arm (`accept` / `reject`).
const MAX_ARM_EMIT_EXPRS: usize = 4;

/// Maximum number of distinct non-escaped whole-accessed `LocalVariable`s updated by one `If`.
const MAX_TARGET_LOCALS: usize = 2;

/// Convert small pure-ALU `Statement::If` nodes (1-sided predicated `If`s and 2-sided diamonds
/// updating `<= 2` non-escaped whole-accessed scalar/vector locals with `<= 4` pure emits per arm)
/// into branchless `Expression::Select` + `Statement::Store` sequences.
///
/// Returns the number of `Statement::If` nodes converted.
#[allow(dead_code)]
pub(super) fn convert_small_pure_ifs_to_select(
    ctx: &ModuleContext<'_>,
    func: &mut Function,
) -> usize {
    let n = func.expressions.len();
    if n == 0 || func.body.is_empty() || func.local_variables.is_empty() {
        return 0;
    }

    let mut resolved = infer_all_expr_types(ctx, func);
    let local_origins = compute_local_ptr_origins(func);
    let escaped_locals = compute_escaped_locals(func, &local_origins);
    let mut is_const = compute_wgsl_const_exprs(func);

    let mut state = IfConvertState {
        ctx,
        resolved: &mut resolved,
        is_const: &mut is_const,
        escaped_locals: &escaped_locals,
        converted: 0,
    };

    let mut body = std::mem::take(&mut func.body);
    walk_block(&mut body, func, &mut state);
    func.body = body;
    if state.converted > 0 {
        let _ = super::post_bounds_cleanup::rebuild_expressions_in_emit_order(func);
    }
    state.converted
}

pub(super) struct IfConvertState<'a> {
    pub(super) ctx: &'a ModuleContext<'a>,
    pub(super) resolved: &'a mut Vec<Option<TypeInner>>,
    pub(super) is_const: &'a mut Vec<bool>,
    pub(super) escaped_locals: &'a HashSet<Handle<LocalVariable>>,
    pub(super) converted: usize,
}

#[derive(Clone, Copy)]
struct ArmStore {
    lv: Handle<LocalVariable>,
    ptr: Handle<Expression>,
    value: Handle<Expression>,
}

struct ArmSummary {
    emits: Vec<(Range<Expression>, Span)>,
    stores: Vec<ArmStore>,
}

struct TargetLocal {
    lv: Handle<LocalVariable>,
    ptr: Handle<Expression>,
    ty: TypeInner,
    accept_val: Option<Handle<Expression>>,
    reject_val: Option<Handle<Expression>>,
}

/// Compute WGSL const-expression status for every existing handle in `func.expressions`.
pub(super) fn compute_wgsl_const_exprs(func: &Function) -> Vec<bool> {
    let mut is_const = vec![false; func.expressions.len()];
    for (h, expr) in func.expressions.iter() {
        is_const[h.index()] = match expr {
            Expression::Literal(_) | Expression::Constant(_) | Expression::ZeroValue(_) => true,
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
                let mut all_const = true;
                visit_expr_children(expr, |c| {
                    if !is_const[c.index()] {
                        all_const = false;
                    }
                });
                all_const
            }
            _ => false,
        };
    }
    is_const
}

/// Returns `true` iff `ty` is an eligible WGSL `select(reject, accept, cond)` scalar or vector
/// value type: `u32`, `i32`, `f32`, `bool`, or `vec2/3/4<f32|u32|i32|bool>`.
#[inline]
pub(super) fn is_select_local_type(ty: &TypeInner) -> bool {
    matches!(
        ty,
        TypeInner::Scalar(Scalar::U32 | Scalar::I32 | Scalar::F32 | Scalar::BOOL)
            | TypeInner::Vector {
                size: VectorSize::Bi | VectorSize::Tri | VectorSize::Quad,
                scalar: Scalar::U32 | Scalar::I32 | Scalar::F32 | Scalar::BOOL,
            }
    )
}

/// Returns `true` iff `bitcast<f32>(inner)` could trigger a Tint const-eval rejection.
#[inline]
fn is_unsafe_const_float_bitcast_arg(
    func: &Function,
    inner: Handle<Expression>,
    is_const: &[bool],
) -> bool {
    if !is_const.get(inner.index()).copied().unwrap_or(false) {
        return false;
    }
    match func.expressions[inner] {
        Expression::Literal(Literal::U32(u)) => !is_safe_wgsl_f32_literal(f32::from_bits(u)),
        Expression::Literal(Literal::I32(i)) => !is_safe_wgsl_f32_literal(f32::from_bits(i as u32)),
        _ => true,
    }
}

/// If `pointer` is a direct `LocalVariable` or static `AccessIndex` chain rooted at a non-escaped
/// `LocalVariable`, returns that local handle. Rejects `GlobalVariable`, dynamic `Access`, and
/// escaped locals.
fn non_escaped_local_ptr_root(
    func: &Function,
    pointer: Handle<Expression>,
    escaped_locals: &HashSet<Handle<LocalVariable>>,
) -> Option<Handle<LocalVariable>> {
    let mut cur = pointer;
    for _ in 0..8 {
        match func.expressions[cur] {
            Expression::LocalVariable(lv) => {
                return (!escaped_locals.contains(&lv)).then_some(lv);
            }
            Expression::AccessIndex { base, .. } => {
                cur = base;
            }
            _ => return None,
        }
    }
    None
}

/// Conservative set of strictly total, cheap, pure `MathFunction` operations that never have
/// domain traps at runtime (or in Tint const-eval when non-const).
#[inline]
fn is_safe_total_math_fn(fun: MathFunction, is_expr_const: bool) -> bool {
    use MathFunction as M;
    match fun {
        M::Abs
        | M::Min
        | M::Max
        | M::Saturate
        | M::Sign
        | M::Floor
        | M::Ceil
        | M::Round
        | M::Trunc
        | M::Fract
        | M::Fma
        | M::Mix
        | M::Step
        | M::Dot
        | M::CountTrailingZeros
        | M::CountLeadingZeros
        | M::CountOneBits
        | M::ReverseBits
        | M::FirstTrailingBit
        | M::FirstLeadingBit => true,
        // `clamp(x, low, high)` rejects `low > high` in WGSL const-eval; safe at runtime.
        M::Clamp => !is_expr_const,
        _ => false,
    }
}

/// Returns `true` iff emitted expression `h` is strictly pure, total, non-memory (except pre-`If`
/// loads of non-escaped locals not yet written in this arm), and free of Tint const-eval traps.
pub(super) fn is_safe_arm_emitted_expr(
    func: &Function,
    h: Handle<Expression>,
    written_in_arm: &[Handle<LocalVariable>],
    state: &IfConvertState<'_>,
) -> bool {
    let expr = &func.expressions[h];
    if !is_emittable_expr(expr) {
        return false;
    }
    let expr_is_const = state.is_const.get(h.index()).copied().unwrap_or(false);

    match expr {
        Expression::Load { pointer } => {
            let Some(src_lv) =
                non_escaped_local_ptr_root(func, *pointer, state.escaped_locals)
            else {
                return false;
            };
            !written_in_arm.contains(&src_lv)
        }
        Expression::Binary { op, .. } => matches!(
            op,
            BinaryOperator::Add
                | BinaryOperator::Subtract
                | BinaryOperator::Multiply
                | BinaryOperator::And
                | BinaryOperator::ExclusiveOr
                | BinaryOperator::InclusiveOr
                | BinaryOperator::Equal
                | BinaryOperator::NotEqual
                | BinaryOperator::Less
                | BinaryOperator::LessEqual
                | BinaryOperator::Greater
                | BinaryOperator::GreaterEqual
                | BinaryOperator::LogicalAnd
                | BinaryOperator::LogicalOr
        ),
        Expression::Unary { op, expr: inner } => match op {
            UnaryOperator::LogicalNot | UnaryOperator::BitwiseNot => true,
            UnaryOperator::Negate => {
                // Guard against Tint const-eval negation of `i32::MIN`.
                !(state.is_const.get(inner.index()).copied().unwrap_or(false)
                    && matches!(
                        func.expressions[*inner],
                        Expression::Literal(Literal::I32(i32::MIN))
                    ))
            }
        },
        Expression::Select { .. }
        | Expression::Swizzle { .. }
        | Expression::Splat { .. }
        | Expression::Compose { .. }
        | Expression::Relational { .. } => true,
        Expression::AccessIndex { base, .. } => match state.resolved.get(base.index()) {
            Some(Some(TypeInner::Pointer { .. } | TypeInner::ValuePointer { .. })) => {
                non_escaped_local_ptr_root(func, *base, state.escaped_locals)
                    .is_some_and(|src_lv| !written_in_arm.contains(&src_lv))
            }
            Some(Some(_)) => true,
            _ => false,
        },
        Expression::As {
            expr: inner,
            kind,
            convert,
        } => {
            if convert.is_none() {
                // Bitcast: guard against Tint const-eval rejection on `bitcast<f32>(const)`.
                !(*kind == ScalarKind::Float
                    && is_unsafe_const_float_bitcast_arg(func, *inner, state.is_const))
            } else {
                // Numeric conversion: runtime conversions never trap; for const-eval, skip
                // conversions involving float (out-of-range f32->int or float overflow).
                let inner_is_const = state.is_const.get(inner.index()).copied().unwrap_or(false);
                if !inner_is_const {
                    true
                } else {
                    let src_is_float = matches!(
                        state.resolved.get(inner.index()).and_then(|t| t.as_ref()),
                        Some(
                            TypeInner::Scalar(Scalar {
                                kind: ScalarKind::Float,
                                ..
                            }) | TypeInner::Vector {
                                scalar: Scalar {
                                    kind: ScalarKind::Float,
                                    ..
                                },
                                ..
                            }
                        )
                    );
                    !src_is_float && *kind != ScalarKind::Float
                }
            }
        }
        Expression::Math { fun, .. } => is_safe_total_math_fn(*fun, expr_is_const),
        // Explicitly reject Access (dynamic index), ImageSample, ImageLoad, ImageQuery,
        // Derivative, ArrayLength, CallResult, AtomicResult, WorkGroupUniformLoadResult,
        // Subgroup*, RayQuery*, Cooperative*, and any pre-emitted nodes.
        _ => false,
    }
}

/// Validate a single `If` arm (`accept` or `reject`), collecting its `Statement::Emit` ranges and
/// whole-local `Statement::Store` operations if the arm is small, pure, total, and free of
/// read-after-write or duplicate-write hazards.
fn analyze_arm(
    arm: &Block,
    func: &Function,
    state: &IfConvertState<'_>,
) -> Option<ArmSummary> {
    let mut emits: Vec<(Range<Expression>, Span)> = Vec::new();
    let mut stores: Vec<ArmStore> = Vec::new();
    let mut written_locals: Vec<Handle<LocalVariable>> = Vec::new();
    let mut emitted_expr_count = 0usize;

    for (stmt, span) in arm.span_iter() {
        match stmt {
            Statement::Emit(range) => {
                let mut has_any = false;
                for h in range.clone() {
                    has_any = true;
                    emitted_expr_count += 1;
                    if emitted_expr_count > MAX_ARM_EMIT_EXPRS {
                        return None;
                    }
                    if !is_safe_arm_emitted_expr(func, h, &written_locals, state) {
                        return None;
                    }
                }
                if has_any {
                    emits.push((range.clone(), *span));
                }
            }
            Statement::Store { pointer, value } => {
                let Expression::LocalVariable(lv) = func.expressions[*pointer] else {
                    return None;
                };
                if state.escaped_locals.contains(&lv) {
                    return None;
                }
                // Disallow duplicate stores to the same local within one arm (and keep within
                // target local budget).
                if written_locals.contains(&lv) || written_locals.len() >= MAX_TARGET_LOCALS {
                    return None;
                }
                let lv_ty = &state.ctx.types[func.local_variables[lv].ty].inner;
                if !is_select_local_type(lv_ty) {
                    return None;
                }
                let val_ty = state.resolved.get(value.index()).and_then(|t| t.as_ref())?;
                if val_ty != lv_ty {
                    return None;
                }
                written_locals.push(lv);
                stores.push(ArmStore {
                    lv,
                    ptr: *pointer,
                    value: *value,
                });
            }
            // Reject any control flow, barriers, calls, atomics, texture stores, etc.
            _ => return None,
        }
    }

    Some(ArmSummary { emits, stores })
}

/// Merge `accept` and `reject` stores into at most `MAX_TARGET_LOCALS` distinct target locals.
/// Returns `None` if neither arm stores anything or if the union exceeds `MAX_TARGET_LOCALS`.
fn collect_targets(
    accept: &ArmSummary,
    reject: &ArmSummary,
    func: &Function,
    ctx: &ModuleContext<'_>,
) -> Option<Vec<TargetLocal>> {
    if accept.stores.is_empty() && reject.stores.is_empty() {
        return None;
    }

    let mut targets: Vec<TargetLocal> = Vec::with_capacity(MAX_TARGET_LOCALS);
    for st in &accept.stores {
        targets.push(TargetLocal {
            lv: st.lv,
            ptr: st.ptr,
            ty: ctx.types[func.local_variables[st.lv].ty].inner.clone(),
            accept_val: Some(st.value),
            reject_val: None,
        });
    }
    for st in &reject.stores {
        if let Some(existing) = targets.iter_mut().find(|t| t.lv == st.lv) {
            existing.reject_val = Some(st.value);
        } else {
            if targets.len() >= MAX_TARGET_LOCALS {
                return None;
            }
            targets.push(TargetLocal {
                lv: st.lv,
                ptr: st.ptr,
                ty: ctx.types[func.local_variables[st.lv].ty].inner.clone(),
                accept_val: None,
                reject_val: Some(st.value),
            });
        }
    }

    Some(targets)
}

fn try_convert_if(
    condition: Handle<Expression>,
    accept: &Block,
    reject: &Block,
    span: Span,
    func: &mut Function,
    state: &mut IfConvertState<'_>,
    out: &mut Block,
) -> bool {
    // Never synthesize a const-eval `select` if `condition` is a WGSL const-expression;
    // `dead_branch` handles constant conditions directly.
    if state.is_const.get(condition.index()).copied().unwrap_or(true) {
        return false;
    }
    if state.resolved.get(condition.index()).and_then(|t| t.as_ref())
        != Some(&TypeInner::Scalar(Scalar::BOOL))
    {
        return false;
    }

    let Some(accept_arm) = analyze_arm(accept, func, state) else {
        return false;
    };
    let Some(reject_arm) = analyze_arm(reject, func, state) else {
        return false;
    };
    let Some(mut targets) = collect_targets(&accept_arm, &reject_arm, func, state.ctx) else {
        return false;
    };

    // 1. Hoist all pure `Emit` statements from both arms BEFORE any `Store` executes.
    //    All local `Load`s inside either arm were verified to read pre-`If` state.
    for (range, emit_span) in accept_arm.emits {
        out.push(Statement::Emit(range), emit_span);
    }
    for (range, emit_span) in reject_arm.emits {
        out.push(Statement::Emit(range), emit_span);
    }

    // 2. For any target local written by only one arm, emit a pre-`If` `Load(lv)` (still before
    //    any `Store` executes) to supply the unchanged arm's value.
    for target in &mut targets {
        if target.accept_val.is_none() || target.reject_val.is_none() {
            let load_h = func
                .expressions
                .append(Expression::Load { pointer: target.ptr }, span);
            state.resolved.push(Some(target.ty.clone()));
            state.is_const.push(false);
            out.push(
                Statement::Emit(Range::new_from_bounds(load_h, load_h)),
                span,
            );
            if target.accept_val.is_none() {
                target.accept_val = Some(load_h);
            } else {
                target.reject_val = Some(load_h);
            }
        }
    }

    // 3. Emit `Select { condition, accept, reject }` for each target local (skipping `Select`
    //    when both sides are identical / bit-equal literals).
    let mut final_stores: Vec<(Handle<Expression>, Handle<Expression>)> =
        Vec::with_capacity(targets.len());
    for target in targets {
        let val_a = target.accept_val.expect("accept value populated");
        let val_b = target.reject_val.expect("reject value populated");
        let chosen = if exprs_same_or_bit_equal_literal(&func.expressions, val_a, val_b) {
            val_a
        } else {
            let sel_h = func.expressions.append(
                Expression::Select {
                    condition,
                    accept: val_a,
                    reject: val_b,
                },
                span,
            );
            state.resolved.push(Some(target.ty));
            state.is_const.push(false);
            out.push(
                Statement::Emit(Range::new_from_bounds(sel_h, sel_h)),
                span,
            );
            sel_h
        };
        final_stores.push((target.ptr, chosen));
    }

    // 4. Commit all target local stores after every hoisted emit, pre-load, and select.
    for (ptr, value) in final_stores {
        out.push(Statement::Store { pointer: ptr, value }, span);
    }

    state.converted += 1;
    true
}

fn walk_block(block: &mut Block, func: &mut Function, state: &mut IfConvertState<'_>) {
    let old_block = std::mem::replace(block, Block::new());
    let mut new_block = Block::with_capacity(old_block.len());

    for (stmt, span) in old_block.span_into_iter() {
        match stmt {
            Statement::If {
                condition,
                mut accept,
                mut reject,
            } => {
                // Convert nested `If`s bottom-up first so small nested pure diamonds can also
                // collapse cleanly into their enclosing `If`.
                walk_block(&mut accept, func, state);
                walk_block(&mut reject, func, state);

                if !try_convert_if(
                    condition,
                    &accept,
                    &reject,
                    span,
                    func,
                    state,
                    &mut new_block,
                ) {
                    new_block.push(
                        Statement::If {
                            condition,
                            accept,
                            reject,
                        },
                        span,
                    );
                }
            }
            Statement::Block(mut inner) => {
                walk_block(&mut inner, func, state);
                new_block.push(Statement::Block(inner), span);
            }
            Statement::Switch {
                selector,
                mut cases,
            } => {
                for case in &mut cases {
                    walk_block(&mut case.body, func, state);
                }
                new_block.push(Statement::Switch { selector, cases }, span);
            }
            Statement::Loop {
                mut body,
                mut continuing,
                break_if,
            } => {
                walk_block(&mut body, func, state);
                walk_block(&mut continuing, func, state);
                new_block.push(
                    Statement::Loop {
                        body,
                        continuing,
                        break_if,
                    },
                    span,
                );
            }
            other => new_block.push(other, span),
        }
    }

    *block = new_block;
}
