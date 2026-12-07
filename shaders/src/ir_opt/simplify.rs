//! Pass 1: Expression simplification (bitcast cancellation, constant folding, algebraic
//! identities, strength reduction, vector extraction, and math/cast simplification).

use naga::{
    Arena, ArraySize, BinaryOperator, Block, Expression, Function, Handle, Literal, MathFunction,
    Range, Scalar, ScalarKind, Statement, SwitchCase, SwizzleComponent, Type, TypeInner,
    UnaryOperator, VectorSize,
};

use super::algebraic::{
    IntIdentity, fold_literal_binary, fold_literal_pair, simplify_integer_binary_identity,
    try_strength_reduce_unsigned_pow2,
};
use super::ir_helpers::{
    expr_is_transitively_pure, is_emittable_expr, is_safe_wgsl_f32_literal, remap_block_exprs,
    remap_expr_children, resolve_remap, visit_expr_children,
};
use super::known_bits::compute_known_zero_bits_with_types;
use super::math_casts::{fold_literal_as_convert, fold_literal_bitcast, simplify_math_expr};
use super::type_infer::{infer_all_expr_types, infer_single_expr_type, value_shape};
use super::{IrOptStats, ModuleContext};

/// Returns `true` iff `expr` is a WGSL const-expression given `is_const` for all lower handles.
fn expr_is_wgsl_const(expr: &Expression, is_const: &[bool]) -> bool {
    match expr {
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
    }
}

pub(super) fn simplify_expressions(ctx: &ModuleContext<'_>, func: &mut Function, stats: &mut IrOptStats) {
    let n = func.expressions.len();
    if n == 0 {
        return;
    }

    // Track handles directly consumed by `As { kind: Float, convert: None }`, numeric int casts,
    // float `Binary` ops, `Divide`/`Modulo` operands, `ShiftLeft`/`ShiftRight` shift amounts,
    // dynamic `Access` indices, or domain-restricted `Math` ops so folding an expression to a bare
    // `Literal` never creates a Naga-invalid or Tint-rejected const-eval expression (e.g.,
    // `bitcast<f32>(0x7f800000u)`, `bitcast<f32>(0x7fc00000u | 1u)`, `1e38f * 100f`, `-16f / 0f`,
    // `10u / 0u`, `i32::MIN / -1i`, `x << 32u`, `u32(-1.0)`, `sqrt(-1.0)`, `unpack2x16float(0x7e00u)`,
    // `extractBits(x, 20u, 20u)`, `arr[5u]`).
    let mut pre_const = vec![false; n];
    for (h, expr) in func.expressions.iter() {
        pre_const[h.index()] = expr_is_wgsl_const(expr, &pre_const);
    }
    let pre_resolved = infer_all_expr_types(ctx, func);
    let known_bits = compute_known_zero_bits_with_types(ctx, func, &pre_resolved);

    let mut used_by_float_bitcast = vec![false; n];
    let mut used_inside_float_bitcast = vec![false; n];
    let mut used_by_float_binary = vec![false; n];
    let mut used_as_divisor = vec![false; n];
    let mut used_as_div_dividend = vec![false; n];
    let mut used_as_shift_amount = vec![false; n];
    let mut used_as_fixed_access_index = vec![false; n];
    let mut used_as_dynamic_access_index = vec![false; n];
    let mut used_by_uint_convert = vec![false; n];
    let mut used_by_sint_convert = vec![false; n];
    let mut used_by_unsafe_math = vec![false; n];
    let mut used_by_int_domain_math = vec![false; n];
    for (_, expr) in func.expressions.iter() {
        match expr {
            Expression::Access { base, index } => {
                let is_dynamic_array = match pre_resolved[base.index()].as_ref() {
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
                    used_as_dynamic_access_index[index.index()] = true;
                } else {
                    used_as_fixed_access_index[index.index()] = true;
                }
            }
            Expression::As {
                expr: inner,
                kind,
                convert,
            } => match (kind, convert) {
                (ScalarKind::Float, None) => {
                    used_by_float_bitcast[inner.index()] = true;
                    if pre_const[inner.index()] {
                        match &func.expressions[*inner] {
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
                                visit_expr_children(&func.expressions[*inner], |c| {
                                    used_inside_float_bitcast[c.index()] = true;
                                });
                            }
                            _ => {}
                        }
                    }
                }
                (ScalarKind::Uint, Some(4)) => {
                    used_by_uint_convert[inner.index()] = true;
                }
                (ScalarKind::Sint, Some(4)) => {
                    used_by_sint_convert[inner.index()] = true;
                }
                _ => {}
            },
            Expression::Binary {
                op:
                    op @ (BinaryOperator::Add
                    | BinaryOperator::Subtract
                    | BinaryOperator::Multiply
                    | BinaryOperator::Divide
                    | BinaryOperator::Modulo),
                left,
                right,
            } => {
                used_by_float_binary[left.index()] = true;
                used_by_float_binary[right.index()] = true;
                if matches!(op, BinaryOperator::Divide | BinaryOperator::Modulo) {
                    used_as_div_dividend[left.index()] = true;
                    used_as_divisor[right.index()] = true;
                }
            }
            Expression::Binary {
                op: BinaryOperator::ShiftLeft | BinaryOperator::ShiftRight,
                right,
                ..
            } => {
                used_as_shift_amount[right.index()] = true;
            }
            Expression::Math { fun, arg1, arg2, arg3, .. } => {
                if matches!(fun, MathFunction::ExtractBits | MathFunction::InsertBits) {
                    // `offset` / `count` operands must not fold to literals violating `offset + count <= 32`.
                    if let Some(a1) = arg1 && matches!(fun, MathFunction::ExtractBits) {
                        used_by_int_domain_math[a1.index()] = true;
                    }
                    if let Some(a2) = arg2 {
                        used_by_int_domain_math[a2.index()] = true;
                    }
                    if let Some(a3) = arg3 {
                        used_by_int_domain_math[a3.index()] = true;
                    }
                }
                if !matches!(
                    fun,
                    MathFunction::Abs
                        | MathFunction::Floor
                        | MathFunction::Ceil
                        | MathFunction::Trunc
                        | MathFunction::Saturate
                        | MathFunction::Min
                        | MathFunction::Max
                        | MathFunction::Clamp
                        | MathFunction::Fma
                        | MathFunction::CountOneBits
                        | MathFunction::CountLeadingZeros
                        | MathFunction::CountTrailingZeros
                        | MathFunction::FirstLeadingBit
                        | MathFunction::FirstTrailingBit
                        | MathFunction::ReverseBits
                ) {
                    visit_expr_children(expr, |c| {
                        used_by_unsafe_math[c.index()] = true;
                    });
                }
            }
            _ => {}
        }
    }

    // Propagate float-binary, shift-amount, unsafe-math, and inside-float-bitcast guards backward
    // so folding a scalar inside `vec4(ceil(-16f)) / vec4(0f)`, `v << vec4(16u + 16u)`,
    // `bitcast<f32>(select(4294967295u, 0u, cond))`, or `unpack2x16float(a | b)` is equally guarded.
    let pre_handles: Vec<Handle<Expression>> = func.expressions.iter().map(|(h, _)| h).collect();
    for h in pre_handles.into_iter().rev() {
        let idx = h.index();
        let prop_fb = used_by_float_binary[idx];
        let prop_sh = used_as_shift_amount[idx];
        let prop_bc = used_inside_float_bitcast[idx];
        let prop_um = used_by_unsafe_math[idx];
        if !prop_fb && !prop_sh && !prop_bc && !prop_um {
            continue;
        }
        match &func.expressions[h] {
            Expression::Splat { .. } | Expression::Compose { .. } | Expression::Swizzle { .. } => {
                visit_expr_children(&func.expressions[h], |c| {
                    if prop_fb {
                        used_by_float_binary[c.index()] = true;
                    }
                    if prop_sh {
                        used_as_shift_amount[c.index()] = true;
                    }
                    if prop_bc {
                        used_inside_float_bitcast[c.index()] = true;
                    }
                    if prop_um {
                        used_by_unsafe_math[c.index()] = true;
                    }
                });
            }
            Expression::AccessIndex { .. }
            | Expression::Select { .. }
            | Expression::As { .. }
            | Expression::Binary { .. }
            | Expression::Unary { .. }
            | Expression::Math { .. }
            | Expression::Relational { .. }
                if prop_bc || prop_um =>
            {
                visit_expr_children(&func.expressions[h], |c| {
                    if prop_bc {
                        used_inside_float_bitcast[c.index()] = true;
                    }
                    if prop_um {
                        used_by_unsafe_math[c.index()] = true;
                    }
                });
            }
            _ => {}
        }
    }

    let handles: Vec<Handle<Expression>> = func.expressions.iter().map(|(h, _)| h).collect();
    let mut remap: Vec<Handle<Expression>> = handles.clone();
    let mut resolved: Vec<Option<TypeInner>> = vec![None; n];
    let mut pure: Vec<bool> = vec![false; n];
    let mut is_const: Vec<bool> = vec![false; n];
    let mut inserted_before: Vec<Vec<Handle<Expression>>> = vec![Vec::new(); n];
    let mut any_remapped = false;
    let mut any_inserted = false;

    for &h in &handles {
        let idx = h.index();

        // Rewrite all child handles to their already-simplified canonical handles.
        {
            let expr = &mut func.expressions[h];
            remap_expr_children(expr, |c| remap[c.index()]);
        }

        // Infer type, transitive purity, and WGSL const-expr status from canonicalized operands.
        let cur_ty = infer_single_expr_type(ctx, func, &resolved, &func.expressions[h]);
        resolved[idx] = cur_ty.clone();
        pure[idx] = expr_is_transitively_pure(&func.expressions[h], &pure);
        is_const[idx] = expr_is_wgsl_const(&func.expressions[h], &is_const);

        // Guard helper: check whether replacing `h` with a bare `Literal` could trigger a
        // Naga validation error or unsafe WGSL/Tint const-eval in a direct consumer.
        let safe_to_become_literal = |lit: Literal| -> bool {
            if used_inside_float_bitcast[idx] {
                return false;
            }
            if used_by_float_bitcast[idx] {
                let bits = match lit {
                    Literal::U32(u) => Some(u),
                    Literal::I32(i) => Some(i as u32),
                    _ => None,
                };
                if let Some(b) = bits
                    && !is_safe_wgsl_f32_literal(f32::from_bits(b))
                {
                    return false;
                }
            }
            if used_by_float_binary[idx] && matches!(lit, Literal::F32(_)) {
                // Avoid turning a runtime float binary op (e.g. `ceil(-16f) / 0f`,
                // `1e38f * f32(100u)`, `3.3e38f + abs(-3.3e38f)`) into an unchecked two-literal
                // WGSL const-eval that overflows to `±Inf`/`NaN` in Naga/Tint.
                return false;
            }
            if used_as_divisor[idx]
                && (matches!(lit, Literal::U32(0) | Literal::I32(0 | -1))
                    || matches!(lit, Literal::F32(f) if f == 0.0))
            {
                return false;
            }
            if used_as_div_dividend[idx] && matches!(lit, Literal::I32(i32::MIN)) {
                return false;
            }
            if used_as_shift_amount[idx] && matches!(lit, Literal::U32(k) if k >= 32) {
                return false;
            }
            if used_as_fixed_access_index[idx] && matches!(lit, Literal::U32(_) | Literal::I32(_)) {
                return false;
            }
            if used_as_dynamic_access_index[idx] && matches!(lit, Literal::I32(i) if i < 0) {
                return false;
            }
            if used_by_uint_convert[idx]
                && let Literal::F32(f) = lit
                && !(f.is_finite() && (0.0_f32..=4294967040.0_f32).contains(&f))
            {
                return false;
            }
            if used_by_sint_convert[idx]
                && let Literal::F32(f) = lit
                && !(f.is_finite() && (-2147483648.0_f32..=2147483520.0_f32).contains(&f))
            {
                return false;
            }
            if used_by_unsafe_math[idx]
                && matches!(lit, Literal::F32(_) | Literal::U32(_) | Literal::I32(_))
            {
                return false;
            }
            if used_by_int_domain_math[idx] && matches!(lit, Literal::U32(_)) {
                return false;
            }
            true
        };

        let has_const_eval_guard = used_by_float_bitcast[idx]
            || used_inside_float_bitcast[idx]
            || used_by_float_binary[idx]
            || used_as_divisor[idx]
            || used_as_div_dividend[idx]
            || used_as_shift_amount[idx]
            || used_as_fixed_access_index[idx]
            || used_as_dynamic_access_index[idx]
            || used_by_uint_convert[idx]
            || used_by_sint_convert[idx]
            || used_by_unsafe_math[idx]
            || used_by_int_domain_math[idx];

        // Guard helper: check whether redirecting `h` to `target` (an existing handle) is safe
        // against turning a float bitcast, float binary op, shift, or division into an invalid
        // Naga expression or unsafe WGSL/Tint const-eval.
        let safe_to_redirect_to = |target: Handle<Expression>| -> bool {
            match func.expressions[target] {
                Expression::Literal(lit) => safe_to_become_literal(lit),
                Expression::Splat { value, .. } => {
                    if let Expression::Literal(lit) = func.expressions[value] {
                        safe_to_become_literal(lit)
                    } else {
                        !has_const_eval_guard || !is_const[target.index()]
                    }
                }
                _ => !has_const_eval_guard || !is_const[target.index()],
            }
        };

        let rewrite = match &func.expressions[h] {
            // 1. Identity & round-trip `As` / bitcast cancellation + bit-exact literal/splat `As` folding.
            Expression::As {
                expr: inner,
                kind,
                convert,
            } => {
                let inner = *inner;
                let kind = *kind;
                let convert = *convert;
                let inner_shape = resolved[inner.index()].as_ref().and_then(value_shape);

                match (inner_shape, convert) {
                    // (a) Identity bitcast (`bitcast<T>(x)` where `x: T`).
                    (Some((_, s)), None) if s.kind == kind => safe_to_redirect_to(inner)
                        .then_some(Rewrite::Redirect(inner, RewriteKind::Bitcast)),
                    // (b) Redundant identity numeric conversion (`T(x)` where `x` already has
                    //     exact matching scalar or vector `(kind, width)`).
                    (Some((_, s)), Some(w))
                        if s.kind == kind
                            && s.width == w
                            && cur_ty.is_some()
                            && cur_ty.as_ref() == resolved[inner.index()].as_ref() =>
                    {
                        safe_to_redirect_to(inner)
                            .then_some(Rewrite::Redirect(inner, RewriteKind::CastFold))
                    }
                    // (c) Bitcast round-trip cancellation, bitcast-through-`Select`/`Splat`
                    //     cancellation, and literal bitcast folding (`convert: None`).
                    (_, None) => {
                        if let Expression::As {
                            expr: orig,
                            kind: mid_kind,
                            convert: mid_convert,
                        } = func.expressions[inner]
                        {
                            // Exact round-trip: `bitcast<T>(bitcast<U>(x)) -> x`, plus
                            // bit-preserving 32-bit `u32 <-> i32` numeric conversions:
                            // `bitcast<u32>(i32(x_u32)) -> x_u32` and `bitcast<i32>(u32(x_i32)) -> x_i32`.
                            let is_bit_preserving_mid = mid_convert.is_none()
                                || (mid_convert == Some(4)
                                    && matches!(mid_kind, ScalarKind::Uint | ScalarKind::Sint)
                                    && matches!(kind, ScalarKind::Uint | ScalarKind::Sint));
                            let orig_shape = resolved[orig.index()].as_ref().and_then(value_shape);
                            match (orig_shape, inner_shape) {
                                (Some((orig_vec, orig_s)), Some((mid_vec, mid_s)))
                                    if is_bit_preserving_mid
                                        && orig_vec == mid_vec
                                        && orig_s.kind == kind
                                        && orig_s.width == mid_s.width
                                        && (mid_convert.is_none() || orig_s.width == 4)
                                        && safe_to_redirect_to(orig) =>
                                {
                                    Some(Rewrite::Redirect(orig, RewriteKind::Bitcast))
                                }
                                _ => None,
                            }
                        } else if let Expression::Splat { size, value } = func.expressions[inner]
                            && let Expression::As {
                                expr: orig,
                                convert: None,
                                ..
                            } = func.expressions[value]
                            && let Some((Some(mid_vec), mid_s)) = inner_shape
                            && mid_vec == size
                            && resolved[orig.index()].as_ref().and_then(value_shape)
                                == Some((
                                    None,
                                    Scalar {
                                        kind,
                                        width: mid_s.width,
                                    },
                                ))
                            && (!is_const[orig.index()] || !has_const_eval_guard)
                        {
                            Some(Rewrite::ReplaceExpr(
                                Expression::Splat { size, value: orig },
                                RewriteKind::Bitcast,
                            ))
                        } else if let Expression::Compose {
                            ty: compose_ty,
                            components,
                        } = &func.expressions[inner]
                            && !components.is_empty()
                            && let Some((Some(mid_vec), mid_s)) = inner_shape
                            && ctx.types[*compose_ty].inner
                                == (TypeInner::Vector {
                                    size: mid_vec,
                                    scalar: mid_s,
                                })
                            && let Some(target_vec_ty) = ctx.types.iter().find_map(|(th, t)| {
                                (t.inner
                                    == TypeInner::Vector {
                                        size: mid_vec,
                                        scalar: Scalar {
                                            kind,
                                            width: mid_s.width,
                                        },
                                    })
                                .then_some(th)
                            })
                        {
                            let mut orig_components = Vec::with_capacity(components.len());
                            let mut all_const = true;
                            let mut all_matched = true;
                            for &comp in components {
                                if let Expression::As {
                                    expr: orig,
                                    convert: None,
                                    ..
                                } = func.expressions[comp]
                                    && let (Some((c_vec, c_s)), Some((o_vec, o_s))) = (
                                        resolved[comp.index()].as_ref().and_then(value_shape),
                                        resolved[orig.index()].as_ref().and_then(value_shape),
                                    )
                                    && c_s == mid_s
                                    && o_vec == c_vec
                                    && o_s.kind == kind
                                    && o_s.width == mid_s.width
                                {
                                    all_const &= is_const[orig.index()];
                                    orig_components.push(orig);
                                } else {
                                    all_matched = false;
                                    break;
                                }
                            }
                            if all_matched && (!all_const || !has_const_eval_guard) {
                                Some(Rewrite::ReplaceExpr(
                                    Expression::Compose {
                                        ty: target_vec_ty,
                                        components: orig_components,
                                    },
                                    RewriteKind::Bitcast,
                                ))
                            } else {
                                None
                            }
                        } else if let Expression::Select {
                            condition,
                            accept,
                            reject,
                        } = func.expressions[inner]
                            && let Some((mid_vec, mid_s)) = inner_shape
                        {
                            let target_shape = (
                                mid_vec,
                                Scalar {
                                    kind,
                                    width: mid_s.width,
                                },
                            );
                            let unwrap_arm = |arm: Handle<Expression>| -> Option<(SelectArm, bool)> {
                                match func.expressions[arm] {
                                    Expression::As {
                                        expr: orig,
                                        convert: None,
                                        ..
                                    } if resolved[orig.index()]
                                        .as_ref()
                                        .and_then(value_shape)
                                        == Some(target_shape) =>
                                    {
                                        Some((SelectArm::Existing(orig), true))
                                    }
                                    Expression::Literal(lit) if mid_vec.is_none() => {
                                        fold_literal_bitcast(lit, kind)
                                            .map(|l| (SelectArm::NewLiteral(l), false))
                                    }
                                    _ => None,
                                }
                            };
                            if let (Some((acc_arm, acc_was_bc)), Some((rej_arm, rej_was_bc))) =
                                (unwrap_arm(accept), unwrap_arm(reject))
                                && (acc_was_bc || rej_was_bc)
                            {
                                Some(Rewrite::SelectArms {
                                    condition,
                                    accept: acc_arm,
                                    reject: rej_arm,
                                    kind: RewriteKind::Bitcast,
                                })
                            } else {
                                None
                            }
                        } else if let Expression::Literal(lit) = func.expressions[inner] {
                            fold_literal_bitcast(lit, kind)
                                .filter(|&out_lit| safe_to_become_literal(out_lit))
                                .map(|out_lit| Rewrite::Literal(out_lit, RewriteKind::ConstFold))
                        } else {
                            None
                        }
                    }
                    // (d) Bit-preserving 32-bit `u32 <-> i32` round-trip cancellation and
                    //     bit-exact literal / constant `Splat(Literal)` numeric conversion folding.
                    (_, Some(width)) => match func.expressions[inner] {
                        Expression::As {
                            expr: orig,
                            kind: mid_kind,
                            convert: mid_convert,
                        } if width == 4
                            && matches!(kind, ScalarKind::Uint | ScalarKind::Sint)
                            && matches!(mid_kind, ScalarKind::Uint | ScalarKind::Sint)
                            && matches!(mid_convert, None | Some(4)) =>
                        {
                            let orig_shape = resolved[orig.index()].as_ref().and_then(value_shape);
                            match (orig_shape, inner_shape) {
                                (Some((orig_vec, orig_s)), Some((mid_vec, mid_s)))
                                    if orig_vec == mid_vec
                                        && orig_s.kind == kind
                                        && orig_s.width == 4
                                        && mid_s.width == 4
                                        && safe_to_redirect_to(orig) =>
                                {
                                    Some(Rewrite::Redirect(orig, RewriteKind::CastFold))
                                }
                                _ => None,
                            }
                        }
                        Expression::Literal(lit) => fold_literal_as_convert(lit, kind, width)
                            .filter(|&out_lit| safe_to_become_literal(out_lit))
                            .map(|out_lit| Rewrite::Literal(out_lit, RewriteKind::CastFold)),
                        Expression::Splat { size, value } => {
                            if let Expression::Literal(lit) = func.expressions[value] {
                                fold_literal_as_convert(lit, kind, width)
                                    .filter(|&out_lit| safe_to_become_literal(out_lit))
                                    .map(|out_lit| Rewrite::SplatLiteral {
                                        size,
                                        lit: out_lit,
                                        kind: RewriteKind::CastFold,
                                    })
                            } else {
                                None
                            }
                        }
                        _ => None,
                    },
                }
            }

            // 2. Unary constant folding, double-negation identities (`!!b`, `~~x`, `--x`),
            //    and integer/boolean negated comparisons.
            Expression::Unary { op, expr: inner } => {
                let op = *op;
                let inner = *inner;
                match (op, &func.expressions[inner]) {
                    (UnaryOperator::LogicalNot, Expression::Literal(Literal::Bool(b))) => {
                        Some(Rewrite::Literal(Literal::Bool(!*b), RewriteKind::ConstFold))
                    }
                    (UnaryOperator::BitwiseNot, Expression::Literal(Literal::U32(v))) => {
                        let out = Literal::U32(!*v);
                        safe_to_become_literal(out)
                            .then_some(Rewrite::Literal(out, RewriteKind::ConstFold))
                    }
                    (UnaryOperator::BitwiseNot, Expression::Literal(Literal::I32(v))) => {
                        let out = Literal::I32(!*v);
                        safe_to_become_literal(out)
                            .then_some(Rewrite::Literal(out, RewriteKind::ConstFold))
                    }
                    (UnaryOperator::Negate, Expression::Literal(Literal::I32(v))) => {
                        let out = Literal::I32((*v).wrapping_neg());
                        safe_to_become_literal(out)
                            .then_some(Rewrite::Literal(out, RewriteKind::ConstFold))
                    }
                    // Double logical negation `!!b -> b` (scalar or vector Bool).
                    (
                        UnaryOperator::LogicalNot,
                        Expression::Unary {
                            op: UnaryOperator::LogicalNot,
                            expr: orig,
                        },
                    ) if resolved[orig.index()]
                        .as_ref()
                        .and_then(value_shape)
                        .is_some_and(|(_, s)| s.kind == ScalarKind::Bool)
                        && safe_to_redirect_to(*orig) =>
                    {
                        Some(Rewrite::Redirect(*orig, RewriteKind::Identity))
                    }
                    // Double bitwise negation `~~x -> x` (integer scalar or vector).
                    (
                        UnaryOperator::BitwiseNot,
                        Expression::Unary {
                            op: UnaryOperator::BitwiseNot,
                            expr: orig,
                        },
                    ) if resolved[orig.index()]
                        .as_ref()
                        .and_then(value_shape)
                        .is_some_and(|(_, s)| matches!(s.kind, ScalarKind::Uint | ScalarKind::Sint))
                        && safe_to_redirect_to(*orig) =>
                    {
                        Some(Rewrite::Redirect(*orig, RewriteKind::Identity))
                    }
                    // Double arithmetic negation `--x -> x` (strictly signed integer `Sint`, NEVER float!).
                    (
                        UnaryOperator::Negate,
                        Expression::Unary {
                            op: UnaryOperator::Negate,
                            expr: orig,
                        },
                    ) if resolved[orig.index()]
                        .as_ref()
                        .and_then(value_shape)
                        .is_some_and(|(_, s)| s.kind == ScalarKind::Sint)
                        && safe_to_redirect_to(*orig) =>
                    {
                        Some(Rewrite::Redirect(*orig, RewriteKind::Identity))
                    }
                    // Negated comparison identities strictly on integer/boolean operands (NEVER
                    // floats, where `!(NaN < b)` != `NaN >= b`).
                    (
                        UnaryOperator::LogicalNot,
                        Expression::Binary {
                            op: cmp_op,
                            left,
                            right,
                        },
                    ) => {
                        let cmp_op = *cmp_op;
                        let left = *left;
                        let right = *right;
                        let l_kind = resolved[left.index()]
                            .as_ref()
                            .and_then(value_shape)
                            .map(|(_, s)| s.kind);
                        let r_kind = resolved[right.index()]
                            .as_ref()
                            .and_then(value_shape)
                            .map(|(_, s)| s.kind);
                        let inverted = match (cmp_op, l_kind, r_kind) {
                            (
                                BinaryOperator::Equal,
                                Some(ScalarKind::Uint | ScalarKind::Sint | ScalarKind::Bool),
                                Some(ScalarKind::Uint | ScalarKind::Sint | ScalarKind::Bool),
                            ) if l_kind == r_kind => Some(BinaryOperator::NotEqual),
                            (
                                BinaryOperator::NotEqual,
                                Some(ScalarKind::Uint | ScalarKind::Sint | ScalarKind::Bool),
                                Some(ScalarKind::Uint | ScalarKind::Sint | ScalarKind::Bool),
                            ) if l_kind == r_kind => Some(BinaryOperator::Equal),
                            (
                                BinaryOperator::Less,
                                Some(ScalarKind::Uint | ScalarKind::Sint),
                                Some(ScalarKind::Uint | ScalarKind::Sint),
                            ) if l_kind == r_kind => Some(BinaryOperator::GreaterEqual),
                            (
                                BinaryOperator::LessEqual,
                                Some(ScalarKind::Uint | ScalarKind::Sint),
                                Some(ScalarKind::Uint | ScalarKind::Sint),
                            ) if l_kind == r_kind => Some(BinaryOperator::Greater),
                            (
                                BinaryOperator::Greater,
                                Some(ScalarKind::Uint | ScalarKind::Sint),
                                Some(ScalarKind::Uint | ScalarKind::Sint),
                            ) if l_kind == r_kind => Some(BinaryOperator::LessEqual),
                            (
                                BinaryOperator::GreaterEqual,
                                Some(ScalarKind::Uint | ScalarKind::Sint),
                                Some(ScalarKind::Uint | ScalarKind::Sint),
                            ) if l_kind == r_kind => Some(BinaryOperator::Less),
                            _ => None,
                        };
                        inverted.map(|inv_op| {
                            Rewrite::ReplaceExpr(
                                Expression::Binary {
                                    op: inv_op,
                                    left,
                                    right,
                                },
                                RewriteKind::Identity,
                            )
                        })
                    }
                    _ => None,
                }
            }

            // 3. Binary constant folding, safe integer/boolean algebraic identities, and
            //    unsigned power-of-two strength reduction.
            Expression::Binary { op, left, right } => {
                let op = *op;
                let left = *left;
                let right = *right;

                // (a) Constant folding on literal scalar or uniform `Splat(Literal)` operands (`u32`, `i32`, `bool`).
                if let Some(folded) =
                    fold_literal_binary(ctx, op, &func.expressions[left], &func.expressions[right])
                {
                    safe_to_become_literal(folded)
                        .then_some(Rewrite::Literal(folded, RewriteKind::ConstFold))
                } else if let (
                    Expression::Splat {
                        size: l_size,
                        value: l_val,
                    },
                    Expression::Splat {
                        size: r_size,
                        value: r_val,
                    },
                ) = (&func.expressions[left], &func.expressions[right])
                    && l_size == r_size
                    && let (&Expression::Literal(ll), &Expression::Literal(rl)) =
                        (&func.expressions[*l_val], &func.expressions[*r_val])
                    && let Some(folded) = fold_literal_pair(op, ll, rl)
                    && safe_to_become_literal(folded)
                {
                    Some(Rewrite::SplatLiteral {
                        size: *l_size,
                        lit: folded,
                        kind: RewriteKind::ConstFold,
                    })
                } else if let Some(id_rew) = simplify_integer_binary_identity(
                    ctx,
                    op,
                    left,
                    right,
                    cur_ty.as_ref(),
                    &resolved,
                    &pure,
                    &known_bits.expr_zero,
                    used_as_divisor[idx],
                    func,
                )
                .and_then(|res| match res {
                    IntIdentity::Redirect(target) if safe_to_redirect_to(target) => {
                        Some(Rewrite::Redirect(target, RewriteKind::Identity))
                    }
                    IntIdentity::Literal(lit) if safe_to_become_literal(lit) => {
                        Some(Rewrite::Literal(lit, RewriteKind::Identity))
                    }
                    IntIdentity::ReplaceExpr(expr) => {
                        let becomes_const = expr_is_wgsl_const(&expr, &is_const);
                        (!becomes_const || !has_const_eval_guard)
                            .then_some(Rewrite::ReplaceExpr(expr, RewriteKind::Identity))
                    }
                    IntIdentity::SplatLiteral { size, lit } if safe_to_become_literal(lit) => {
                        Some(Rewrite::SplatLiteral {
                            size,
                            lit,
                            kind: RewriteKind::Identity,
                        })
                    }
                    IntIdentity::BinaryWithLiteral { op, left, rhs }
                        if (!is_const[left.index()] || !has_const_eval_guard)
                            && (op != BinaryOperator::ShiftLeft
                                || !is_const[left.index()]
                                || rhs == Literal::U32(0)) =>
                    {
                        Some(Rewrite::BinaryWithLiteral {
                            op,
                            left,
                            rhs,
                            vec_size: None,
                            kind: RewriteKind::Identity,
                        })
                    }
                    _ => None,
                }) {
                    Some(id_rew)
                } else {
                    // (c) Unsigned power-of-two strength reduction (`u32` / `vecN<u32>` ONLY!).
                    try_strength_reduce_unsigned_pow2(
                        ctx,
                        op,
                        left,
                        right,
                        cur_ty.as_ref(),
                        &resolved,
                        &is_const,
                        func,
                    )
                }
            }

            // 4. Select constant folding (guarding purity of discarded arm!), `select(a, a, c) -> a`
            //    (guarding purity of `c`), nested same-condition `select`, and
            //    `select(reject, accept, !c) -> select(accept, reject, c)`.
            Expression::Select {
                condition,
                accept,
                reject,
            } => {
                let condition = *condition;
                let accept = *accept;
                let reject = *reject;
                if let Some(b) = const_uniform_bool(ctx, &func.expressions, condition) {
                    let (target, discarded) = if b { (accept, reject) } else { (reject, accept) };
                    (pure[discarded.index()] && safe_to_redirect_to(target))
                        .then_some(Rewrite::Redirect(target, RewriteKind::ConstFold))
                } else if accept == reject && pure[condition.index()] && safe_to_redirect_to(accept)
                {
                    Some(Rewrite::Redirect(accept, RewriteKind::Identity))
                } else if resolved[condition.index()].as_ref()
                    == Some(&TypeInner::Scalar(Scalar::BOOL))
                    && ((matches!(
                        (&func.expressions[accept], &func.expressions[reject]),
                        (
                            Expression::Literal(Literal::Bool(true)),
                            Expression::Literal(Literal::Bool(false)),
                        )
                    )) || (accept == condition
                        && matches!(
                            func.expressions[reject],
                            Expression::Literal(Literal::Bool(false))
                        ))
                        || (reject == condition
                            && matches!(
                                func.expressions[accept],
                                Expression::Literal(Literal::Bool(true))
                            )))
                    && safe_to_redirect_to(condition)
                {
                    Some(Rewrite::Redirect(condition, RewriteKind::Identity))
                } else if matches!(
                    (
                        &func.expressions[accept],
                        &func.expressions[reject],
                        resolved[condition.index()].as_ref(),
                    ),
                    (
                        Expression::Literal(Literal::Bool(false)),
                        Expression::Literal(Literal::Bool(true)),
                        Some(TypeInner::Scalar(Scalar::BOOL)),
                    )
                ) {
                    Some(Rewrite::ReplaceExpr(
                        Expression::Unary {
                            op: UnaryOperator::LogicalNot,
                            expr: condition,
                        },
                        RewriteKind::Identity,
                    ))
                } else if let Expression::Select {
                    condition: inner_cond,
                    accept: inner_acc,
                    reject: inner_rej,
                } = func.expressions[accept]
                    && inner_cond == condition
                    && pure[inner_rej.index()]
                    && !(has_const_eval_guard
                        && is_const[condition.index()]
                        && is_const[inner_acc.index()]
                        && is_const[reject.index()])
                {
                    Some(Rewrite::ReplaceExpr(
                        Expression::Select {
                            condition,
                            accept: inner_acc,
                            reject,
                        },
                        RewriteKind::Identity,
                    ))
                } else if let Expression::Select {
                    condition: inner_cond,
                    accept: inner_acc,
                    reject: inner_rej,
                } = func.expressions[reject]
                    && inner_cond == condition
                    && pure[inner_acc.index()]
                    && !(has_const_eval_guard
                        && is_const[condition.index()]
                        && is_const[accept.index()]
                        && is_const[inner_rej.index()])
                {
                    Some(Rewrite::ReplaceExpr(
                        Expression::Select {
                            condition,
                            accept,
                            reject: inner_rej,
                        },
                        RewriteKind::Identity,
                    ))
                } else if let Expression::Unary {
                    op: UnaryOperator::LogicalNot,
                    expr: inner,
                } = func.expressions[condition]
                    && resolved[inner.index()]
                        .as_ref()
                        .and_then(value_shape)
                        .is_some_and(|(_, s)| s.kind == ScalarKind::Bool)
                {
                    Some(Rewrite::ReplaceExpr(
                        Expression::Select {
                            condition: inner,
                            accept: reject,
                            reject: accept,
                        },
                        RewriteKind::Identity,
                    ))
                } else {
                    None
                }
            }

            // 5. `AccessIndex` folding through `Splat`, 1-to-1 `Compose`, and `Swizzle`.
            Expression::AccessIndex { base, index } => {
                let base = *base;
                let index = *index;
                match &func.expressions[base] {
                    Expression::Splat { size, value } => {
                        let target = *value;
                        if (index as usize) < (*size as usize)
                            && cur_ty.is_some()
                            && resolved[target.index()].as_ref() == cur_ty.as_ref()
                            && safe_to_redirect_to(target)
                        {
                            Some(Rewrite::Redirect(target, RewriteKind::VectorExtract))
                        } else {
                            None
                        }
                    }
                    Expression::Compose { ty, components } => {
                        let ty = *ty;
                        let is_one_to_one = match &ctx.types[ty].inner {
                            TypeInner::Vector { size, .. } => components.len() == *size as usize,
                            TypeInner::Matrix { columns, .. } => {
                                components.len() == *columns as usize
                            }
                            TypeInner::Struct { members, .. } => components.len() == members.len(),
                            TypeInner::Array {
                                size: ArraySize::Constant(len),
                                ..
                            } => components.len() == len.get() as usize,
                            _ => false,
                        };
                        if is_one_to_one
                            && cur_ty.is_some()
                            && let Some(&target) = components.get(index as usize)
                            && resolved[target.index()].as_ref() == cur_ty.as_ref()
                            && safe_to_redirect_to(target)
                        {
                            Some(Rewrite::Redirect(target, RewriteKind::VectorExtract))
                        } else {
                            None
                        }
                    }
                    Expression::Swizzle {
                        size,
                        vector,
                        pattern,
                    } => {
                        let vector = *vector;
                        if (index as usize) < (*size as usize)
                            && let Some(TypeInner::Vector { size: src_size, .. }) =
                                resolved[vector.index()].as_ref()
                        {
                            let lane = swizzle_component_index(pattern[index as usize]);
                            if lane < (*src_size as u32) {
                                Some(Rewrite::ReplaceExpr(
                                    Expression::AccessIndex {
                                        base: vector,
                                        index: lane,
                                    },
                                    RewriteKind::VectorExtract,
                                ))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            }

            // 6. `Swizzle` folding through `Splat`, chained `Swizzle` composition, and identity
            //    swizzle elimination (`.xy`/`.xyz`/`.xyzw`).
            Expression::Swizzle {
                size,
                vector,
                pattern,
            } => {
                let size = *size;
                let vector = *vector;
                let pattern = *pattern;
                let count = size as usize;
                match func.expressions[vector] {
                    Expression::Splat {
                        size: splat_size,
                        value,
                    } if pattern[..count]
                        .iter()
                        .all(|&c| swizzle_component_index(c) < splat_size as u32) =>
                    {
                        Some(Rewrite::ReplaceExpr(
                            Expression::Splat { size, value },
                            RewriteKind::VectorExtract,
                        ))
                    }
                    Expression::Swizzle {
                        size: inner_size,
                        vector: orig,
                        pattern: inner_pat,
                    } if pattern[..count]
                        .iter()
                        .all(|&c| swizzle_component_index(c) < inner_size as u32) =>
                    {
                        let mut composed = [SwizzleComponent::X; 4];
                        for i in 0..count {
                            composed[i] = inner_pat[swizzle_component_index(pattern[i]) as usize];
                        }
                        Some(Rewrite::ReplaceExpr(
                            Expression::Swizzle {
                                size,
                                vector: orig,
                                pattern: composed,
                            },
                            RewriteKind::VectorExtract,
                        ))
                    }
                    _ => {
                        let is_identity = matches!(
                            resolved[vector.index()].as_ref(),
                            Some(TypeInner::Vector { size: src_size, .. }) if *src_size == size
                        ) && (0..count)
                            .all(|i| swizzle_component_index(pattern[i]) == i as u32);
                        if is_identity && safe_to_redirect_to(vector) {
                            Some(Rewrite::Redirect(vector, RewriteKind::VectorExtract))
                        } else {
                            None
                        }
                    }
                }
            }

            // 7. Bit-exact `Expression::Math` constant folding and algebraic/idempotent identities.
            Expression::Math {
                fun,
                arg,
                arg1,
                arg2,
                arg3,
            } => simplify_math_expr(
                ctx,
                *fun,
                *arg,
                *arg1,
                *arg2,
                *arg3,
                cur_ty.as_ref(),
                &resolved,
                &pure,
                &known_bits.expr_zero,
                func,
                &safe_to_become_literal,
                &safe_to_redirect_to,
            ),

            _ => None,
        };

        if let Some(rew) = rewrite {
            let record_stat = |kind: RewriteKind, stats: &mut IrOptStats| match kind {
                RewriteKind::Bitcast => stats.bitcasts_cancelled += 1,
                RewriteKind::CastFold => stats.casts_folded += 1,
                RewriteKind::ConstFold => stats.constants_folded += 1,
                RewriteKind::MathFold => stats.math_ops_folded += 1,
                RewriteKind::Identity => stats.identities_simplified += 1,
                RewriteKind::StrengthReduce => stats.strength_reductions += 1,
                RewriteKind::VectorExtract => stats.vector_extracts_folded += 1,
            };

            match rew {
                Rewrite::Redirect(target, kind) => {
                    remap[idx] = target;
                    resolved[idx] = resolved[target.index()].clone();
                    pure[idx] = pure[target.index()];
                    is_const[idx] = is_const[target.index()];
                    any_remapped = true;
                    record_stat(kind, stats);
                }
                Rewrite::Literal(lit, kind) => {
                    func.expressions[h] = Expression::Literal(lit);
                    resolved[idx] =
                        infer_single_expr_type(ctx, func, &resolved, &func.expressions[h]);
                    pure[idx] = true;
                    is_const[idx] = true;
                    func.named_expressions.shift_remove(&h);
                    record_stat(kind, stats);
                }
                Rewrite::ReplaceExpr(new_expr, kind) => {
                    func.expressions[h] = new_expr;
                    resolved[idx] =
                        infer_single_expr_type(ctx, func, &resolved, &func.expressions[h]);
                    pure[idx] = expr_is_transitively_pure(&func.expressions[h], &pure);
                    is_const[idx] = expr_is_wgsl_const(&func.expressions[h], &is_const);
                    func.named_expressions.shift_remove(&h);
                    record_stat(kind, stats);
                }
                Rewrite::BinaryWithU32Const {
                    op,
                    left,
                    rhs_u32,
                    vec_size,
                    kind,
                } => {
                    let span = func.expressions.get_span(h);
                    let lit_h = func
                        .expressions
                        .append(Expression::Literal(Literal::U32(rhs_u32)), span);
                    remap.push(lit_h);
                    resolved.push(Some(TypeInner::Scalar(Scalar::U32)));
                    pure.push(true);
                    is_const.push(true);
                    inserted_before[idx].push(lit_h);

                    let rhs_h = if let Some(size) = vec_size {
                        let splat_h = func
                            .expressions
                            .append(Expression::Splat { size, value: lit_h }, span);
                        remap.push(splat_h);
                        resolved.push(Some(TypeInner::Vector {
                            size,
                            scalar: Scalar::U32,
                        }));
                        pure.push(true);
                        is_const.push(true);
                        inserted_before[idx].push(splat_h);
                        splat_h
                    } else {
                        lit_h
                    };

                    any_inserted = true;
                    func.expressions[h] = Expression::Binary {
                        op,
                        left,
                        right: rhs_h,
                    };
                    resolved[idx] =
                        infer_single_expr_type(ctx, func, &resolved, &func.expressions[h]);
                    pure[idx] = pure[left.index()];
                    is_const[idx] = is_const[left.index()];
                    func.named_expressions.shift_remove(&h);
                    record_stat(kind, stats);
                }
                Rewrite::BinaryWithLiteral {
                    op,
                    left,
                    rhs,
                    vec_size,
                    kind,
                } => {
                    let span = func.expressions.get_span(h);
                    let lit_h = func.expressions.append(Expression::Literal(rhs), span);
                    remap.push(lit_h);
                    let lit_ty =
                        infer_single_expr_type(ctx, func, &resolved, &func.expressions[lit_h]);
                    resolved.push(lit_ty.clone());
                    pure.push(true);
                    is_const.push(true);
                    inserted_before[idx].push(lit_h);

                    let rhs_h = if let Some(size) = vec_size {
                        let splat_h = func
                            .expressions
                            .append(Expression::Splat { size, value: lit_h }, span);
                        remap.push(splat_h);
                        let splat_ty = infer_single_expr_type(
                            ctx,
                            func,
                            &resolved,
                            &func.expressions[splat_h],
                        );
                        resolved.push(splat_ty);
                        pure.push(true);
                        is_const.push(true);
                        inserted_before[idx].push(splat_h);
                        splat_h
                    } else {
                        lit_h
                    };

                    any_inserted = true;
                    func.expressions[h] = Expression::Binary {
                        op,
                        left,
                        right: rhs_h,
                    };
                    resolved[idx] =
                        infer_single_expr_type(ctx, func, &resolved, &func.expressions[h]);
                    pure[idx] = pure[left.index()];
                    is_const[idx] = is_const[left.index()];
                    func.named_expressions.shift_remove(&h);
                    record_stat(kind, stats);
                }
                Rewrite::SelectArms {
                    condition,
                    accept,
                    reject,
                    kind,
                } => {
                    let span = func.expressions.get_span(h);
                    let mut materialize = |arm: SelectArm| -> Handle<Expression> {
                        match arm {
                            SelectArm::Existing(eh) => eh,
                            SelectArm::NewLiteral(lit) => {
                                let lit_h =
                                    func.expressions.append(Expression::Literal(lit), span);
                                remap.push(lit_h);
                                let lit_ty = infer_single_expr_type(
                                    ctx,
                                    func,
                                    &resolved,
                                    &func.expressions[lit_h],
                                );
                                resolved.push(lit_ty);
                                pure.push(true);
                                is_const.push(true);
                                inserted_before[idx].push(lit_h);
                                any_inserted = true;
                                lit_h
                            }
                        }
                    };
                    let acc_h = materialize(accept);
                    let rej_h = materialize(reject);
                    func.expressions[h] = Expression::Select {
                        condition,
                        accept: acc_h,
                        reject: rej_h,
                    };
                    resolved[idx] =
                        infer_single_expr_type(ctx, func, &resolved, &func.expressions[h]);
                    pure[idx] = pure[condition.index()] && pure[acc_h.index()] && pure[rej_h.index()];
                    is_const[idx] =
                        is_const[condition.index()] && is_const[acc_h.index()] && is_const[rej_h.index()];
                    func.named_expressions.shift_remove(&h);
                    record_stat(kind, stats);
                }
                Rewrite::SplatLiteral { size, lit, kind } => {
                    let span = func.expressions.get_span(h);
                    let lit_h = func.expressions.append(Expression::Literal(lit), span);
                    remap.push(lit_h);
                    let lit_ty =
                        infer_single_expr_type(ctx, func, &resolved, &func.expressions[lit_h]);
                    resolved.push(lit_ty);
                    pure.push(true);
                    is_const.push(true);
                    inserted_before[idx].push(lit_h);

                    any_inserted = true;
                    func.expressions[h] = Expression::Splat { size, value: lit_h };
                    resolved[idx] =
                        infer_single_expr_type(ctx, func, &resolved, &func.expressions[h]);
                    pure[idx] = true;
                    is_const[idx] = true;
                    func.named_expressions.shift_remove(&h);
                    record_stat(kind, stats);
                }
                Rewrite::ComposeLiterals { ty, lits, kind } => {
                    let span = func.expressions.get_span(h);
                    let mut components = Vec::with_capacity(lits.len());
                    for lit in lits {
                        let lit_h = func.expressions.append(Expression::Literal(lit), span);
                        remap.push(lit_h);
                        let lit_ty =
                            infer_single_expr_type(ctx, func, &resolved, &func.expressions[lit_h]);
                        resolved.push(lit_ty);
                        pure.push(true);
                        is_const.push(true);
                        inserted_before[idx].push(lit_h);
                        components.push(lit_h);
                    }
                    any_inserted = true;
                    func.expressions[h] = Expression::Compose { ty, components };
                    resolved[idx] =
                        infer_single_expr_type(ctx, func, &resolved, &func.expressions[h]);
                    pure[idx] = true;
                    is_const[idx] = true;
                    func.named_expressions.shift_remove(&h);
                    record_stat(kind, stats);
                }
            }
        }
    }

    if any_inserted {
        // Splice synthesized helper expressions immediately before their parent expression in
        // strictly topological arena order and splice any emittable helpers (e.g. `Splat`) into
        // the exact `Statement::Emit` point of their parent.
        let total_len = func.expressions.len();
        let mut new_exprs: Arena<Expression> = Arena::new();
        let mut old_to_new: Vec<Option<Handle<Expression>>> = vec![None; total_len];
        let mut emitted_helpers_before: Vec<Vec<Handle<Expression>>> = vec![Vec::new(); n];

        for old_idx in 0..n {
            let old_h = handles[old_idx];
            for &hh in &inserted_before[old_idx] {
                let mut cloned = func.expressions[hh].clone();
                remap_expr_children(&mut cloned, |c| {
                    let rc = resolve_remap(&remap, c);
                    old_to_new[rc.index()]
                        .expect("helper operand must already be mapped in topological order")
                });
                let span = func.expressions.get_span(hh);
                let new_hh = new_exprs.append(cloned, span);
                old_to_new[hh.index()] = Some(new_hh);
                if is_emittable_expr(&new_exprs[new_hh]) {
                    emitted_helpers_before[old_idx].push(new_hh);
                }
            }

            let mut cloned = func.expressions[old_h].clone();
            remap_expr_children(&mut cloned, |c| {
                let rc = resolve_remap(&remap, c);
                old_to_new[rc.index()]
                    .expect("expression operand must already be mapped in topological order")
            });
            let span = func.expressions.get_span(old_h);
            let new_h = new_exprs.append(cloned, span);
            old_to_new[old_idx] = Some(new_h);
        }

        let final_map = |h: Handle<Expression>| -> Handle<Expression> {
            let rc = resolve_remap(&remap, h);
            old_to_new[rc.index()].expect("live handle must exist in rebuilt arena")
        };

        splice_block_emits_and_remap(
            &mut func.body,
            &old_to_new,
            &emitted_helpers_before,
            &new_exprs,
            &final_map,
            &mut stats.dead_emits_trimmed,
        );

        for (_, local) in func.local_variables.iter_mut() {
            if let Some(ref mut init_h) = local.init {
                *init_h = final_map(*init_h);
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
    } else if any_remapped {
        remap_block_exprs(&mut func.body, false, &|h| resolve_remap(&remap, h));
        for (_, local) in func.local_variables.iter_mut() {
            if let Some(ref mut init_h) = local.init {
                *init_h = resolve_remap(&remap, *init_h);
            }
        }
    }
}

pub(super) enum RewriteKind {
    Bitcast,
    CastFold,
    ConstFold,
    MathFold,
    Identity,
    StrengthReduce,
    VectorExtract,
}

pub(super) enum SelectArm {
    Existing(Handle<Expression>),
    NewLiteral(Literal),
}

pub(super) enum Rewrite {
    Redirect(Handle<Expression>, RewriteKind),
    Literal(Literal, RewriteKind),
    ReplaceExpr(Expression, RewriteKind),
    BinaryWithU32Const {
        op: BinaryOperator,
        left: Handle<Expression>,
        rhs_u32: u32,
        vec_size: Option<VectorSize>,
        kind: RewriteKind,
    },
    BinaryWithLiteral {
        op: BinaryOperator,
        left: Handle<Expression>,
        rhs: Literal,
        vec_size: Option<VectorSize>,
        kind: RewriteKind,
    },
    SelectArms {
        condition: Handle<Expression>,
        accept: SelectArm,
        reject: SelectArm,
        kind: RewriteKind,
    },
    SplatLiteral {
        size: VectorSize,
        lit: Literal,
        kind: RewriteKind,
    },
    ComposeLiterals {
        ty: Handle<Type>,
        lits: [Literal; 2],
        kind: RewriteKind,
    },
}

/// Post-CSE single-use transitive bitcast collapse:
/// `bitcast<T>(bitcast<U>(x))` -> `bitcast<T>(x)` strictly when the intermediate `bitcast<U>(x)`
/// has `use_count == 1`, `x` and `U` share the same vector shape and scalar bitwidth, and the
/// resulting `bitcast<T>(x)` cannot trigger an unsafe WGSL/Tint float const-eval.
///
/// Running after CSE guarantees shared intermediate bitcasts (used by multiple consumers) remain
/// deduplicated, while collapsing single-use chains like `bitcast<i32>(bitcast<u32>(f32_x))`.
pub(super) fn collapse_single_use_chained_bitcasts(
    ctx: &ModuleContext<'_>,
    func: &mut Function,
    stats: &mut IrOptStats,
) {
    let n = func.expressions.len();
    if n == 0 {
        return;
    }

    let mut use_counts = vec![0u32; n];
    for (_, expr) in func.expressions.iter() {
        visit_expr_children(expr, |c| {
            use_counts[c.index()] = use_counts[c.index()].saturating_add(1);
        });
    }
    count_block_expr_uses(&func.body, &mut use_counts);
    for (_, local) in func.local_variables.iter() {
        if let Some(init_h) = local.init {
            use_counts[init_h.index()] = use_counts[init_h.index()].saturating_add(1);
        }
    }

    let resolved = infer_all_expr_types(ctx, func);
    let mut is_const = vec![false; n];
    for (h, expr) in func.expressions.iter() {
        is_const[h.index()] = expr_is_wgsl_const(expr, &is_const);
    }
    let handles: Vec<Handle<Expression>> = func.expressions.iter().map(|(h, _)| h).collect();

    for h in handles {
        let Expression::As {
            expr: mid,
            kind: outer_kind,
            convert: None,
        } = func.expressions[h]
        else {
            continue;
        };
        let Expression::As {
            expr: orig,
            kind: _mid_kind,
            convert: None,
        } = func.expressions[mid]
        else {
            continue;
        };
        let (Some((orig_vec, orig_s)), Some((mid_vec, mid_s))) = (
            resolved[orig.index()].as_ref().and_then(value_shape),
            resolved[mid.index()].as_ref().and_then(value_shape),
        ) else {
            continue;
        };
        if orig_vec != mid_vec || orig_s.width != mid_s.width || orig_s.kind == outer_kind {
            continue;
        }
        // Guard against producing `bitcast<f32>(const_expr)` which Tint const-eval may reject on
        // NaN/Inf/subnormal/-0.0 bit patterns (including compound const-expressions such as
        // `0x7fc00000u | 1u`, `~0u`, `select(...)`, or constant vectors).
        if outer_kind == ScalarKind::Float {
            let safe_float_src = match func.expressions[orig] {
                Expression::Literal(Literal::U32(u)) => is_safe_wgsl_f32_literal(f32::from_bits(u)),
                Expression::Literal(Literal::I32(i)) => {
                    is_safe_wgsl_f32_literal(f32::from_bits(i as u32))
                }
                _ => !is_const[orig.index()],
            };
            if !safe_float_src {
                continue;
            }
        }
        func.expressions[h] = Expression::As {
            expr: orig,
            kind: outer_kind,
            convert: None,
        };
        func.named_expressions.shift_remove(&h);
        use_counts[mid.index()] = use_counts[mid.index()].saturating_sub(1);
        use_counts[orig.index()] = use_counts[orig.index()].saturating_add(1);
        stats.bitcasts_cancelled += 1;
    }
}

fn count_block_expr_uses(block: &Block, counts: &mut [u32]) {
    #[inline]
    fn bump(counts: &mut [u32], h: Handle<Expression>) {
        counts[h.index()] = counts[h.index()].saturating_add(1);
    }
    for stmt in block.iter() {
        match stmt {
            Statement::Emit(_)
            | Statement::Break
            | Statement::Continue
            | Statement::Kill
            | Statement::ControlBarrier(_)
            | Statement::MemoryBarrier(_) => {}
            Statement::Block(inner) => count_block_expr_uses(inner, counts),
            Statement::If {
                condition,
                accept,
                reject,
            } => {
                bump(counts, *condition);
                count_block_expr_uses(accept, counts);
                count_block_expr_uses(reject, counts);
            }
            Statement::Switch { selector, cases } => {
                bump(counts, *selector);
                for c in cases {
                    count_block_expr_uses(&c.body, counts);
                }
            }
            Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                count_block_expr_uses(body, counts);
                count_block_expr_uses(continuing, counts);
                if let Some(cond) = break_if {
                    bump(counts, *cond);
                }
            }
            Statement::Return { value } => {
                if let Some(v) = value {
                    bump(counts, *v);
                }
            }
            Statement::Store { pointer, value } => {
                bump(counts, *pointer);
                bump(counts, *value);
            }
            Statement::ImageStore {
                image,
                coordinate,
                array_index,
                value,
            } => {
                bump(counts, *image);
                bump(counts, *coordinate);
                if let Some(a) = array_index {
                    bump(counts, *a);
                }
                bump(counts, *value);
            }
            Statement::ImageAtomic {
                image,
                coordinate,
                array_index,
                value,
                ..
            } => {
                bump(counts, *image);
                bump(counts, *coordinate);
                if let Some(a) = array_index {
                    bump(counts, *a);
                }
                bump(counts, *value);
            }
            Statement::Atomic {
                pointer,
                fun,
                value,
                ..
            } => {
                bump(counts, *pointer);
                if let naga::AtomicFunction::Exchange {
                    compare: Some(cmp),
                } = fun
                {
                    bump(counts, *cmp);
                }
                bump(counts, *value);
            }
            Statement::WorkGroupUniformLoad { pointer, .. } => bump(counts, *pointer),
            Statement::Call { arguments, .. } => {
                for arg in arguments {
                    bump(counts, *arg);
                }
            }
            Statement::RayQuery { query, fun } => {
                bump(counts, *query);
                match fun {
                    naga::RayQueryFunction::Initialize {
                        acceleration_structure,
                        descriptor,
                    } => {
                        bump(counts, *acceleration_structure);
                        bump(counts, *descriptor);
                    }
                    naga::RayQueryFunction::GenerateIntersection { hit_t } => bump(counts, *hit_t),
                    naga::RayQueryFunction::Proceed { .. }
                    | naga::RayQueryFunction::ConfirmIntersection
                    | naga::RayQueryFunction::Terminate => {}
                }
            }
            Statement::SubgroupBallot { predicate, .. } => {
                if let Some(p) = predicate {
                    bump(counts, *p);
                }
            }
            Statement::SubgroupCollectiveOperation { argument, .. } => bump(counts, *argument),
            Statement::SubgroupGather { mode, argument, .. } => {
                bump(counts, *argument);
                match mode {
                    naga::GatherMode::Broadcast(idx)
                    | naga::GatherMode::Shuffle(idx)
                    | naga::GatherMode::ShuffleDown(idx)
                    | naga::GatherMode::ShuffleUp(idx)
                    | naga::GatherMode::ShuffleXor(idx)
                    | naga::GatherMode::QuadBroadcast(idx) => bump(counts, *idx),
                    naga::GatherMode::BroadcastFirst | naga::GatherMode::QuadSwap(_) => {}
                }
            }
            Statement::CooperativeStore { target, data } => {
                bump(counts, *target);
                bump(counts, data.pointer);
                bump(counts, data.stride);
            }
            Statement::RayPipelineFunction(naga::RayPipelineFunction::TraceRay {
                acceleration_structure,
                descriptor,
                payload,
            }) => {
                bump(counts, *acceleration_structure);
                bump(counts, *descriptor);
                bump(counts, *payload);
            }
        }
    }
}

#[inline]
fn swizzle_component_index(c: SwizzleComponent) -> u32 {
    match c {
        SwizzleComponent::X => 0,
        SwizzleComponent::Y => 1,
        SwizzleComponent::Z => 2,
        SwizzleComponent::W => 3,
    }
}

#[inline]
fn const_uniform_bool(
    ctx: &ModuleContext<'_>,
    exprs: &Arena<Expression>,
    h: Handle<Expression>,
) -> Option<bool> {
    match exprs[h] {
        Expression::Literal(Literal::Bool(b)) => Some(b),
        Expression::ZeroValue(ty) if ctx.types[ty].inner == TypeInner::Scalar(Scalar::BOOL) => {
            Some(false)
        }
        Expression::Splat { value, .. } => match exprs[value] {
            Expression::Literal(Literal::Bool(b)) => Some(b),
            _ => None,
        },
        _ => None,
    }
}

fn splice_block_emits_and_remap(
    block: &mut Block,
    old_to_new: &[Option<Handle<Expression>>],
    emitted_helpers_before: &[Vec<Handle<Expression>>],
    new_exprs: &Arena<Expression>,
    final_map: &impl Fn(Handle<Expression>) -> Handle<Expression>,
    dead_emits_trimmed: &mut usize,
) {
    let old_block = std::mem::replace(block, Block::new());
    let mut new_block = Block::with_capacity(old_block.len());

    for (stmt, span) in old_block.span_into_iter() {
        match stmt {
            Statement::Emit(range) => {
                let mut surviving: Vec<Handle<Expression>> = Vec::new();
                for old_h in range {
                    if let Some(helpers) = emitted_helpers_before.get(old_h.index()) {
                        surviving.extend(helpers.iter().copied());
                    }
                    if let Some(new_h) = old_to_new[old_h.index()] {
                        if is_emittable_expr(&new_exprs[new_h]) {
                            surviving.push(new_h);
                        } else {
                            *dead_emits_trimmed += 1;
                        }
                    }
                }
                let mut i = 0;
                while i < surviving.len() {
                    let first = surviving[i];
                    let mut last = first;
                    i += 1;
                    while i < surviving.len() && surviving[i].index() == last.index() + 1 {
                        last = surviving[i];
                        i += 1;
                    }
                    new_block.push(Statement::Emit(Range::new_from_bounds(first, last)), span);
                }
            }
            Statement::Block(mut inner) => {
                splice_block_emits_and_remap(
                    &mut inner,
                    old_to_new,
                    emitted_helpers_before,
                    new_exprs,
                    final_map,
                    dead_emits_trimmed,
                );
                new_block.push(Statement::Block(inner), span);
            }
            Statement::If {
                condition,
                mut accept,
                mut reject,
            } => {
                splice_block_emits_and_remap(
                    &mut accept,
                    old_to_new,
                    emitted_helpers_before,
                    new_exprs,
                    final_map,
                    dead_emits_trimmed,
                );
                splice_block_emits_and_remap(
                    &mut reject,
                    old_to_new,
                    emitted_helpers_before,
                    new_exprs,
                    final_map,
                    dead_emits_trimmed,
                );
                new_block.push(
                    Statement::If {
                        condition: final_map(condition),
                        accept,
                        reject,
                    },
                    span,
                );
            }
            Statement::Switch { selector, cases } => {
                let new_cases: Vec<SwitchCase> = cases
                    .into_iter()
                    .map(|mut c| {
                        splice_block_emits_and_remap(
                            &mut c.body,
                            old_to_new,
                            emitted_helpers_before,
                            new_exprs,
                            final_map,
                            dead_emits_trimmed,
                        );
                        c
                    })
                    .collect();
                new_block.push(
                    Statement::Switch {
                        selector: final_map(selector),
                        cases: new_cases,
                    },
                    span,
                );
            }
            Statement::Loop {
                mut body,
                mut continuing,
                break_if,
            } => {
                splice_block_emits_and_remap(
                    &mut body,
                    old_to_new,
                    emitted_helpers_before,
                    new_exprs,
                    final_map,
                    dead_emits_trimmed,
                );
                splice_block_emits_and_remap(
                    &mut continuing,
                    old_to_new,
                    emitted_helpers_before,
                    new_exprs,
                    final_map,
                    dead_emits_trimmed,
                );
                new_block.push(
                    Statement::Loop {
                        body,
                        continuing,
                        break_if: break_if.map(final_map),
                    },
                    span,
                );
            }
            other => {
                let mut tmp = Block::with_capacity(1);
                tmp.push(other, span);
                remap_block_exprs(&mut tmp, true, final_map);
                if let Some((remapped, remapped_span)) = tmp.span_into_iter().next() {
                    new_block.push(remapped, remapped_span);
                }
            }
        }
    }

    *block = new_block;
}
