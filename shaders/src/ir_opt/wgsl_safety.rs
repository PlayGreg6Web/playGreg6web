//! Post-optimization WGSL/Tint safety verification and sanitization passes:
//! 1. [`validate_module_expression_scopes`]: verifies strict WGSL lexical-scope dominance for
//!    every operand of every emitted expression and statement (closing Naga 30's gap where
//!    `Validator::emit_expression` does not check expression operands against `valid_expression_set`
//!    and `naga::back::wgsl::Writer` never pops `named_expressions` on block exit).
//! 2. [`sanitize_module_float_literals_and_const_bitcasts`]: guarantees zero non-finite/unsafe
//!    `f32` literals (`NaN`, `±Inf`, `-0.0`, subnormals, `|f| >= 3.4e38`) and zero Tint-rejected
//!    const-eval `bitcast<f32>(...)` / `unpack2x16float(...)` expressions reach WGSL emission,
//!    preserving exact IEEE-754 bit patterns (including NaN payloads and `-0.0`).

use naga::{
    Arena, AtomicFunction, BinaryOperator, Block, Expression, Function, FunctionArgument,
    FunctionResult, GatherMode, Handle, Literal, LocalVariable, MathFunction, Module, Range,
    RayPipelineFunction, RayQueryFunction, Scalar, ScalarKind, Span, Statement, SwitchCase, Type,
    TypeInner, VectorSize,
};

use super::ir_helpers::{
    is_emittable_expr, is_safe_wgsl_f32_literal, remap_block_exprs, remap_expr_children,
    visit_expr_children,
};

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

/// Verify that every expression handle referenced by every emitted expression and statement in
/// `func` is lexically in scope at the point of emission/use, and that no emittable expression
/// is emitted more than once across blocks.
pub fn validate_function_expression_scopes(func: &Function) -> Result<(), String> {
    let n = func.expressions.len();
    let mut in_scope = vec![false; n];
    let mut ever_emitted = vec![false; n];
    let mut scope_stack: Vec<Handle<Expression>> = Vec::new();

    for (h, expr) in func.expressions.iter() {
        if is_pre_emitted_expr(expr) {
            in_scope[h.index()] = true;
            ever_emitted[h.index()] = true;
        }
    }
    for (_, local) in func.local_variables.iter() {
        if let Some(init_h) = local.init
            && !in_scope.get(init_h.index()).copied().unwrap_or(false)
        {
            return Err(format!(
                "local variable initializer expression {:?} is not pre-emitted",
                init_h
            ));
        }
    }

    fn check_in_scope(
        h: Handle<Expression>,
        in_scope: &[bool],
        context: &str,
    ) -> Result<(), String> {
        if !in_scope.get(h.index()).copied().unwrap_or(false) {
            return Err(format!(
                "expression {:?} referenced in {context} is not in lexical scope",
                h
            ));
        }
        Ok(())
    }

    fn bind_result(
        r: Handle<Expression>,
        in_scope: &mut [bool],
        ever_emitted: &mut [bool],
        scope_stack: &mut Vec<Handle<Expression>>,
        context: &str,
    ) -> Result<(), String> {
        if ever_emitted.get(r.index()).copied().unwrap_or(true) {
            return Err(format!(
                "result expression {:?} produced more than once ({context})",
                r
            ));
        }
        in_scope[r.index()] = true;
        ever_emitted[r.index()] = true;
        scope_stack.push(r);
        Ok(())
    }

    fn pop_scope(
        base: usize,
        in_scope: &mut [bool],
        scope_stack: &mut Vec<Handle<Expression>>,
    ) {
        while scope_stack.len() > base {
            if let Some(h) = scope_stack.pop() {
                in_scope[h.index()] = false;
            }
        }
    }

    fn walk_block(
        block: &Block,
        func: &Function,
        in_scope: &mut [bool],
        ever_emitted: &mut [bool],
        scope_stack: &mut Vec<Handle<Expression>>,
        mut continue_mark: Option<&mut Option<usize>>,
    ) -> Result<(), String> {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        let expr = func
                            .expressions
                            .try_get(h)
                            .map_err(|_| format!("invalid expression handle {:?} in Emit", h))?;
                        if !is_emittable_expr(expr) {
                            return Err(format!(
                                "non-emittable expression {:?} appears in Statement::Emit",
                                h
                            ));
                        }
                        if ever_emitted[h.index()] {
                            return Err(format!(
                                "expression {:?} emitted more than once across blocks",
                                h
                            ));
                        }
                        let mut missing: Option<Handle<Expression>> = None;
                        visit_expr_children(expr, |c| {
                            if missing.is_none()
                                && !in_scope.get(c.index()).copied().unwrap_or(false)
                            {
                                missing = Some(c);
                            }
                        });
                        if let Some(bad) = missing {
                            return Err(format!(
                                "emitted expression {:?} references out-of-scope operand {:?}",
                                h, bad
                            ));
                        }
                        in_scope[h.index()] = true;
                        ever_emitted[h.index()] = true;
                        scope_stack.push(h);
                    }
                }
                Statement::Block(inner) => {
                    let base = scope_stack.len();
                    walk_block(
                        inner,
                        func,
                        in_scope,
                        ever_emitted,
                        scope_stack,
                        continue_mark.as_deref_mut(),
                    )?;
                    pop_scope(base, in_scope, scope_stack);
                }
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    check_in_scope(*condition, in_scope, "If.condition")?;
                    let base = scope_stack.len();
                    walk_block(
                        accept,
                        func,
                        in_scope,
                        ever_emitted,
                        scope_stack,
                        continue_mark.as_deref_mut(),
                    )?;
                    pop_scope(base, in_scope, scope_stack);
                    walk_block(
                        reject,
                        func,
                        in_scope,
                        ever_emitted,
                        scope_stack,
                        continue_mark.as_deref_mut(),
                    )?;
                    pop_scope(base, in_scope, scope_stack);
                }
                Statement::Switch { selector, cases } => {
                    check_in_scope(*selector, in_scope, "Switch.selector")?;
                    for case in cases {
                        let base = scope_stack.len();
                        walk_block(
                            &case.body,
                            func,
                            in_scope,
                            ever_emitted,
                            scope_stack,
                            continue_mark.as_deref_mut(),
                        )?;
                        pop_scope(base, in_scope, scope_stack);
                    }
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    let base = scope_stack.len();
                    let mut first_continue_len: Option<usize> = None;
                    walk_block(
                        body,
                        func,
                        in_scope,
                        ever_emitted,
                        scope_stack,
                        Some(&mut first_continue_len),
                    )?;
                    // In WGSL, `continuing` cannot reference `let` declarations after `continue`.
                    if let Some(mark) = first_continue_len {
                        pop_scope(mark, in_scope, scope_stack);
                    }
                    walk_block(continuing, func, in_scope, ever_emitted, scope_stack, None)?;
                    if let Some(cond) = break_if {
                        check_in_scope(*cond, in_scope, "Loop.break_if")?;
                    }
                    pop_scope(base, in_scope, scope_stack);
                }
                Statement::Continue => {
                    if let Some(ref mut mark) = continue_mark
                        && mark.is_none()
                    {
                        **mark = Some(scope_stack.len());
                    }
                }
                Statement::Return { value } => {
                    if let Some(v) = value {
                        check_in_scope(*v, in_scope, "Return.value")?;
                    }
                }
                Statement::Store { pointer, value } => {
                    check_in_scope(*pointer, in_scope, "Store.pointer")?;
                    check_in_scope(*value, in_scope, "Store.value")?;
                }
                Statement::ImageStore {
                    image,
                    coordinate,
                    array_index,
                    value,
                } => {
                    check_in_scope(*image, in_scope, "ImageStore.image")?;
                    check_in_scope(*coordinate, in_scope, "ImageStore.coordinate")?;
                    if let Some(a) = array_index {
                        check_in_scope(*a, in_scope, "ImageStore.array_index")?;
                    }
                    check_in_scope(*value, in_scope, "ImageStore.value")?;
                }
                Statement::ImageAtomic {
                    image,
                    coordinate,
                    array_index,
                    value,
                    ..
                } => {
                    check_in_scope(*image, in_scope, "ImageAtomic.image")?;
                    check_in_scope(*coordinate, in_scope, "ImageAtomic.coordinate")?;
                    if let Some(a) = array_index {
                        check_in_scope(*a, in_scope, "ImageAtomic.array_index")?;
                    }
                    check_in_scope(*value, in_scope, "ImageAtomic.value")?;
                }
                Statement::Atomic {
                    pointer,
                    fun,
                    value,
                    result,
                } => {
                    check_in_scope(*pointer, in_scope, "Atomic.pointer")?;
                    if let AtomicFunction::Exchange {
                        compare: Some(cmp),
                    } = fun
                    {
                        check_in_scope(*cmp, in_scope, "Atomic.compare")?;
                    }
                    check_in_scope(*value, in_scope, "Atomic.value")?;
                    if let Some(r) = result {
                        bind_result(*r, in_scope, ever_emitted, scope_stack, "Atomic")?;
                    }
                }
                Statement::WorkGroupUniformLoad { pointer, result } => {
                    check_in_scope(*pointer, in_scope, "WorkGroupUniformLoad.pointer")?;
                    bind_result(
                        *result,
                        in_scope,
                        ever_emitted,
                        scope_stack,
                        "WorkGroupUniformLoad",
                    )?;
                }
                Statement::Call {
                    arguments, result, ..
                } => {
                    for &arg in arguments {
                        check_in_scope(arg, in_scope, "Call.argument")?;
                    }
                    if let Some(r) = result {
                        bind_result(*r, in_scope, ever_emitted, scope_stack, "Call")?;
                    }
                }
                Statement::RayQuery { query, fun } => {
                    check_in_scope(*query, in_scope, "RayQuery.query")?;
                    match fun {
                        RayQueryFunction::Initialize {
                            acceleration_structure,
                            descriptor,
                        } => {
                            check_in_scope(
                                *acceleration_structure,
                                in_scope,
                                "RayQuery.acceleration_structure",
                            )?;
                            check_in_scope(*descriptor, in_scope, "RayQuery.descriptor")?;
                        }
                        RayQueryFunction::Proceed { result } => {
                            bind_result(
                                *result,
                                in_scope,
                                ever_emitted,
                                scope_stack,
                                "RayQuery.Proceed",
                            )?;
                        }
                        RayQueryFunction::GenerateIntersection { hit_t } => {
                            check_in_scope(*hit_t, in_scope, "RayQuery.hit_t")?;
                        }
                        RayQueryFunction::ConfirmIntersection | RayQueryFunction::Terminate => {}
                    }
                }
                Statement::SubgroupBallot { result, predicate } => {
                    if let Some(p) = predicate {
                        check_in_scope(*p, in_scope, "SubgroupBallot.predicate")?;
                    }
                    bind_result(*result, in_scope, ever_emitted, scope_stack, "SubgroupBallot")?;
                }
                Statement::SubgroupCollectiveOperation {
                    argument, result, ..
                } => {
                    check_in_scope(*argument, in_scope, "SubgroupCollectiveOperation.argument")?;
                    bind_result(
                        *result,
                        in_scope,
                        ever_emitted,
                        scope_stack,
                        "SubgroupCollectiveOperation",
                    )?;
                }
                Statement::SubgroupGather {
                    mode,
                    argument,
                    result,
                } => {
                    check_in_scope(*argument, in_scope, "SubgroupGather.argument")?;
                    match mode {
                        GatherMode::Broadcast(idx)
                        | GatherMode::Shuffle(idx)
                        | GatherMode::ShuffleDown(idx)
                        | GatherMode::ShuffleUp(idx)
                        | GatherMode::ShuffleXor(idx)
                        | GatherMode::QuadBroadcast(idx) => {
                            check_in_scope(*idx, in_scope, "SubgroupGather.index")?;
                        }
                        GatherMode::BroadcastFirst | GatherMode::QuadSwap(_) => {}
                    }
                    bind_result(*result, in_scope, ever_emitted, scope_stack, "SubgroupGather")?;
                }
                Statement::CooperativeStore { target, data } => {
                    check_in_scope(*target, in_scope, "CooperativeStore.target")?;
                    check_in_scope(data.pointer, in_scope, "CooperativeStore.pointer")?;
                    check_in_scope(data.stride, in_scope, "CooperativeStore.stride")?;
                }
                Statement::RayPipelineFunction(RayPipelineFunction::TraceRay {
                    acceleration_structure,
                    descriptor,
                    payload,
                }) => {
                    check_in_scope(
                        *acceleration_structure,
                        in_scope,
                        "TraceRay.acceleration_structure",
                    )?;
                    check_in_scope(*descriptor, in_scope, "TraceRay.descriptor")?;
                    check_in_scope(*payload, in_scope, "TraceRay.payload")?;
                }
                Statement::Break
                | Statement::Kill
                | Statement::ControlBarrier(_)
                | Statement::MemoryBarrier(_) => {}
            }
        }
        Ok(())
    }

    walk_block(
        &func.body,
        func,
        &mut in_scope,
        &mut ever_emitted,
        &mut scope_stack,
        None,
    )
}

/// Validate WGSL lexical-scope expression dominance across every function and entry point in `module`.
pub fn validate_module_expression_scopes(module: &Module) -> Result<(), String> {
    for (_, func) in module.functions.iter() {
        validate_function_expression_scopes(func)?;
    }
    for ep in &module.entry_points {
        validate_function_expression_scopes(&ep.function)?;
    }
    Ok(())
}

fn compute_wgsl_const_exprs(func: &Function) -> Vec<bool> {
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

fn infer_const_inner_type(
    module: &Module,
    func: &Function,
    mut h: Handle<Expression>,
) -> Option<TypeInner> {
    for _ in 0..64 {
        match func.expressions[h] {
            Expression::Literal(Literal::U32(_)) => return Some(TypeInner::Scalar(Scalar::U32)),
            Expression::Literal(Literal::I32(_)) => return Some(TypeInner::Scalar(Scalar::I32)),
            Expression::Literal(Literal::F32(_)) => return Some(TypeInner::Scalar(Scalar::F32)),
            Expression::Literal(Literal::Bool(_)) => return Some(TypeInner::Scalar(Scalar::BOOL)),
            Expression::Constant(c) => {
                return Some(module.types[module.constants[c].ty].inner.clone());
            }
            Expression::ZeroValue(ty) | Expression::Compose { ty, .. } => {
                return Some(module.types[ty].inner.clone());
            }
            Expression::Splat { size, value } => {
                if let TypeInner::Scalar(scalar) = infer_const_inner_type(module, func, value)? {
                    return Some(TypeInner::Vector { size, scalar });
                }
                return None;
            }
            Expression::Swizzle { size, vector, .. } => {
                if let TypeInner::Vector { scalar, .. } =
                    infer_const_inner_type(module, func, vector)?
                {
                    return Some(TypeInner::Vector { size, scalar });
                }
                return None;
            }
            Expression::AccessIndex { base, index } => {
                return match infer_const_inner_type(module, func, base)? {
                    TypeInner::Vector { scalar, .. } => Some(TypeInner::Scalar(scalar)),
                    TypeInner::Array { base: elem_ty, .. } => {
                        Some(module.types[elem_ty].inner.clone())
                    }
                    TypeInner::Struct { members, .. } => members
                        .get(index as usize)
                        .map(|m| module.types[m.ty].inner.clone()),
                    _ => None,
                };
            }
            Expression::As {
                expr,
                kind,
                convert,
            } => {
                let inner = infer_const_inner_type(module, func, expr)?;
                let width = convert.unwrap_or(4);
                return match inner {
                    TypeInner::Scalar(_) => Some(TypeInner::Scalar(Scalar { kind, width })),
                    TypeInner::Vector { size, .. } => Some(TypeInner::Vector {
                        size,
                        scalar: Scalar { kind, width },
                    }),
                    _ => None,
                };
            }
            Expression::Unary { expr, .. } => h = expr,
            Expression::Binary { left, .. } => h = left,
            Expression::Select { accept, .. } => h = accept,
            Expression::Math { fun, arg, .. } => match fun {
                MathFunction::Unpack2x16float => {
                    return Some(TypeInner::Vector {
                        size: VectorSize::Bi,
                        scalar: Scalar::F32,
                    });
                }
                MathFunction::Pack2x16float => return Some(TypeInner::Scalar(Scalar::U32)),
                _ => h = arg,
            },
            _ => return None,
        }
    }
    None
}

fn ensure_module_type(module: &mut Module, inner: TypeInner) -> Handle<Type> {
    module
        .types
        .insert(Type { name: None, inner }, Span::UNDEFINED)
}

fn ensure_u32_bits_to_float_helper(module: &mut Module) -> Handle<Function> {
    if let Some((h, _)) = module
        .functions
        .iter()
        .find(|(_, f)| f.name.as_deref() == Some("pg6_u32_bits_to_float"))
    {
        return h;
    }
    let u32_ty = ensure_module_type(module, TypeInner::Scalar(Scalar::U32));
    let f32_ty = ensure_module_type(module, TypeInner::Scalar(Scalar::F32));
    let mut f = Function {
        name: Some("pg6_u32_bits_to_float".to_string()),
        arguments: vec![FunctionArgument {
            name: Some("x".to_string()),
            ty: u32_ty,
            binding: None,
        }],
        result: Some(FunctionResult {
            ty: f32_ty,
            binding: None,
        }),
        ..Function::default()
    };
    let arg = f
        .expressions
        .append(Expression::FunctionArgument(0), Span::UNDEFINED);
    let cast = f.expressions.append(
        Expression::As {
            expr: arg,
            kind: ScalarKind::Float,
            convert: None,
        },
        Span::UNDEFINED,
    );
    f.body.push(
        Statement::Emit(Range::new_from_bounds(cast, cast)),
        Span::UNDEFINED,
    );
    f.body
        .push(Statement::Return { value: Some(cast) }, Span::UNDEFINED);
    module.functions.append(f, Span::UNDEFINED)
}

fn ensure_runtime_identity_helper(
    module: &mut Module,
    ty_inner: TypeInner,
) -> Option<Handle<Function>> {
    let name: &'static str = match ty_inner {
        TypeInner::Scalar(Scalar::U32) => "pg6_runtime_uint",
        TypeInner::Scalar(Scalar::I32) => "pg6_runtime_sint",
        TypeInner::Vector {
            size: VectorSize::Bi,
            scalar: Scalar::U32,
        } => "pg6_runtime_vec2u",
        TypeInner::Vector {
            size: VectorSize::Tri,
            scalar: Scalar::U32,
        } => "pg6_runtime_vec3u",
        TypeInner::Vector {
            size: VectorSize::Quad,
            scalar: Scalar::U32,
        } => "pg6_runtime_vec4u",
        TypeInner::Vector {
            size: VectorSize::Bi,
            scalar: Scalar::I32,
        } => "pg6_runtime_vec2i",
        TypeInner::Vector {
            size: VectorSize::Tri,
            scalar: Scalar::I32,
        } => "pg6_runtime_vec3i",
        TypeInner::Vector {
            size: VectorSize::Quad,
            scalar: Scalar::I32,
        } => "pg6_runtime_vec4i",
        _ => return None,
    };
    if let Some((h, _)) = module
        .functions
        .iter()
        .find(|(_, f)| f.name.as_deref() == Some(name))
    {
        return Some(h);
    }
    let ty = ensure_module_type(module, ty_inner);
    let mut f = Function {
        name: Some(name.to_string()),
        arguments: vec![FunctionArgument {
            name: Some("x".to_string()),
            ty,
            binding: None,
        }],
        result: Some(FunctionResult { ty, binding: None }),
        ..Function::default()
    };
    let arg = f
        .expressions
        .append(Expression::FunctionArgument(0), Span::UNDEFINED);
    f.body
        .push(Statement::Return { value: Some(arg) }, Span::UNDEFINED);
    Some(module.functions.append(f, Span::UNDEFINED))
}

fn is_unsafe_const_float_bitcast_arg(
    func: &Function,
    inner: Handle<Expression>,
    is_const: &[bool],
) -> bool {
    if !is_const[inner.index()] {
        return false;
    }
    match func.expressions[inner] {
        Expression::Literal(Literal::U32(u)) => !is_safe_wgsl_f32_literal(f32::from_bits(u)),
        Expression::Literal(Literal::I32(i)) => !is_safe_wgsl_f32_literal(f32::from_bits(i as u32)),
        _ => true,
    }
}

fn is_unsafe_const_unpack2x16_arg(
    func: &Function,
    arg: Handle<Expression>,
    is_const: &[bool],
) -> bool {
    if !is_const[arg.index()] {
        return false;
    }
    match func.expressions[arg] {
        Expression::Literal(Literal::U32(bits)) => {
            (bits & 0x7C00) == 0x7C00 || ((bits >> 16) & 0x7C00) == 0x7C00
        }
        _ => true,
    }
}

fn is_int_type_inner(ty: &TypeInner) -> bool {
    matches!(
        ty,
        TypeInner::Scalar(Scalar::U32 | Scalar::I32)
            | TypeInner::Vector {
                scalar: Scalar::U32 | Scalar::I32,
                ..
            }
    )
}

fn is_safe_const_shift_rhs(func: &Function, r: Handle<Expression>) -> bool {
    match &func.expressions[r] {
        Expression::Literal(Literal::U32(k)) => *k < 32,
        Expression::ZeroValue(_) => true,
        Expression::Splat { value, .. } => is_safe_const_shift_rhs(func, *value),
        Expression::Compose { components, .. } => {
            !components.is_empty()
                && components
                    .iter()
                    .all(|&c| is_safe_const_shift_rhs(func, c))
        }
        _ => false,
    }
}

fn is_provably_safe_const_shift_left(
    func: &Function,
    l: Handle<Expression>,
    r: Handle<Expression>,
) -> bool {
    match (&func.expressions[l], &func.expressions[r]) {
        (Expression::Literal(Literal::U32(a)), Expression::Literal(Literal::U32(b))) => {
            *b < 32 && (*b == 0 || a.leading_zeros() >= *b)
        }
        (Expression::Literal(Literal::I32(a)), Expression::Literal(Literal::U32(b))) => {
            *b < 32 && (if *a < 0 { !*a } else { *a }).leading_zeros() > *b
        }
        (Expression::ZeroValue(_), _) => is_safe_const_shift_rhs(func, r),
        (_, Expression::ZeroValue(_)) => true,
        (
            Expression::Splat {
                size: ls,
                value: lv,
            },
            Expression::Splat {
                size: rs,
                value: rv,
            },
        ) if ls == rs => is_provably_safe_const_shift_left(func, *lv, *rv),
        (
            Expression::Compose { components: lc, .. },
            Expression::Compose { components: rc, .. },
        ) if !lc.is_empty() && lc.len() == rc.len() => lc
            .iter()
            .zip(rc.iter())
            .all(|(&l_c, &r_c)| is_provably_safe_const_shift_left(func, l_c, r_c)),
        (Expression::Compose { components: lc, .. }, Expression::Splat { value: rv, .. })
            if !lc.is_empty() =>
        {
            lc.iter()
                .all(|&l_c| is_provably_safe_const_shift_left(func, l_c, *rv))
        }
        (Expression::Splat { value: lv, .. }, Expression::Compose { components: rc, .. })
            if !rc.is_empty() =>
        {
            rc.iter()
                .all(|&r_c| is_provably_safe_const_shift_left(func, *lv, r_c))
        }
        _ => false,
    }
}

fn is_const_i32_free_of_min(func: &Function, h: Handle<Expression>) -> bool {
    match &func.expressions[h] {
        Expression::Literal(Literal::I32(a)) => *a != i32::MIN,
        Expression::ZeroValue(_) => true,
        Expression::Splat { value, .. } => is_const_i32_free_of_min(func, *value),
        Expression::Compose { components, .. } => {
            !components.is_empty()
                && components
                    .iter()
                    .all(|&c| is_const_i32_free_of_min(func, c))
        }
        _ => false,
    }
}

fn is_safe_const_int_divisor(
    func: &Function,
    left: Handle<Expression>,
    right: Handle<Expression>,
    is_const: &[bool],
) -> bool {
    fn check_rhs(func: &Function, rhs: Handle<Expression>, allow_neg_one: bool) -> bool {
        match &func.expressions[rhs] {
            Expression::Literal(Literal::U32(d)) => *d != 0,
            Expression::Literal(Literal::I32(d)) => *d != 0 && (*d != -1 || allow_neg_one),
            Expression::Splat { value, .. } => check_rhs(func, *value, allow_neg_one),
            Expression::Compose { components, .. } => {
                !components.is_empty()
                    && components
                        .iter()
                        .all(|&c| check_rhs(func, c, allow_neg_one))
            }
            _ => false,
        }
    }
    let allow_neg_one = !is_const[left.index()] || is_const_i32_free_of_min(func, left);
    check_rhs(func, right, allow_neg_one)
}

fn collect_emitted_exprs(block: &Block, emitted: &mut [bool]) {
    for stmt in block.iter() {
        match stmt {
            Statement::Emit(range) => {
                for h in range.clone() {
                    if let Some(slot) = emitted.get_mut(h.index()) {
                        *slot = true;
                    }
                }
            }
            Statement::Block(inner) => collect_emitted_exprs(inner, emitted),
            Statement::If { accept, reject, .. } => {
                collect_emitted_exprs(accept, emitted);
                collect_emitted_exprs(reject, emitted);
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    collect_emitted_exprs(&c.body, emitted);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                collect_emitted_exprs(body, emitted);
                collect_emitted_exprs(continuing, emitted);
            }
            _ => {}
        }
    }
}

/// Final bit-exact safety net before Naga validation & WGSL emission:
/// * Rewrites any `Expression::Literal(Literal::F32(f))` with `!is_safe_wgsl_f32_literal(f)`
///   (`NaN`, `±Inf`, `-0.0`, subnormals, `|f| >= 3.4e38`) to a runtime `pg6_u32_bits_to_float(bits)`
///   call (or local-var bitcast inside helper functions when callee ordering forbids adding a new
///   helper), preserving the exact 32-bit IEEE-754 payload.
/// * Wraps any emitted const-expression operand of `bitcast<f32>(...)` (scalar or vector),
///   `unpack2x16float(...)`, `<<` / `>>` (shift count `>= 32` or const `<<` overflow), or
///   integer `/` / `%` (zero divisor or `i32::MIN / -1`) that could trigger a Tint/WGSL
///   const-eval error through a runtime identity helper (or local-var spill inside helper
///   functions) immediately before the expression's `Statement::Emit`.
pub fn sanitize_module_float_literals_and_const_bitcasts(module: &mut Module) {
    let fn_handles: Vec<Handle<Function>> = module.functions.iter().map(|(h, _)| h).collect();
    for fh in fn_handles {
        let skip = matches!(
            module.functions[fh].name.as_deref(),
            Some(
                "pg6_u32_bits_to_float"
                    | "pg6_unpack_half_pair"
                    | "pg6_runtime_uint"
                    | "pg6_runtime_sint"
                    | "pg6_runtime_vec2u"
                    | "pg6_runtime_vec3u"
                    | "pg6_runtime_vec4u"
                    | "pg6_runtime_vec2i"
                    | "pg6_runtime_vec3i"
                    | "pg6_runtime_vec4i"
            )
        );
        if skip {
            continue;
        }
        let mut func = std::mem::take(&mut module.functions[fh]);
        sanitize_function_floats_and_bitcasts(module, &mut func, Some(fh.index()));
        module.functions[fh] = func;
    }

    let ep_count = module.entry_points.len();
    for idx in 0..ep_count {
        let mut func = std::mem::take(&mut module.entry_points[idx].function);
        sanitize_function_floats_and_bitcasts(module, &mut func, None);
        module.entry_points[idx].function = func;
    }
}

enum RuntimeWrapKind {
    HelperCall(Handle<Function>),
    LocalSpill(Handle<LocalVariable>),
}

#[derive(Clone, Copy)]
enum WrapSlot {
    AsInner,
    MathArg,
    BinaryRight,
}

fn sanitize_function_floats_and_bitcasts(
    module: &mut Module,
    func: &mut Function,
    caller_fn_idx: Option<usize>,
) {
    let n = func.expressions.len();
    if n == 0 {
        return;
    }
    let is_const = compute_wgsl_const_exprs(func);
    let mut emitted = vec![false; n];
    collect_emitted_exprs(&func.body, &mut emitted);

    let mut unsafe_f32_lits: Vec<(Handle<Expression>, u32)> = Vec::new();
    let mut unsafe_wraps: Vec<(Handle<Expression>, WrapSlot, Handle<Expression>, TypeInner)> =
        Vec::new();

    for (h, expr) in func.expressions.iter() {
        match *expr {
            Expression::Literal(Literal::F32(f)) if !is_safe_wgsl_f32_literal(f) => {
                unsafe_f32_lits.push((h, f.to_bits()));
            }
            Expression::As {
                expr: inner,
                kind: ScalarKind::Float,
                convert: None,
            } if emitted[h.index()] && is_unsafe_const_float_bitcast_arg(func, inner, &is_const) =>
            {
                if let Some(ty) = infer_const_inner_type(module, func, inner) {
                    unsafe_wraps.push((h, WrapSlot::AsInner, inner, ty));
                }
            }
            Expression::Math {
                fun: MathFunction::Unpack2x16float,
                arg,
                ..
            } if emitted[h.index()] && is_unsafe_const_unpack2x16_arg(func, arg, &is_const) => {
                unsafe_wraps.push((h, WrapSlot::MathArg, arg, TypeInner::Scalar(Scalar::U32)));
            }
            Expression::Binary { op, left, right }
                if emitted[h.index()] && is_const[right.index()] =>
            {
                let needs_wrap = match op {
                    BinaryOperator::ShiftLeft => {
                        !is_safe_const_shift_rhs(func, right)
                            || (is_const[left.index()]
                                && !is_provably_safe_const_shift_left(func, left, right))
                    }
                    BinaryOperator::ShiftRight => !is_safe_const_shift_rhs(func, right),
                    BinaryOperator::Divide | BinaryOperator::Modulo => {
                        !is_safe_const_int_divisor(func, left, right, &is_const)
                    }
                    _ => false,
                };
                if needs_wrap
                    && let Some(ty) = infer_const_inner_type(module, func, right)
                    && is_int_type_inner(&ty)
                {
                    unsafe_wraps.push((h, WrapSlot::BinaryRight, right, ty));
                }
            }
            _ => {}
        }
    }

    if unsafe_f32_lits.is_empty() && unsafe_wraps.is_empty() {
        return;
    }

    // Inside a helper function, Naga requires callees to have strictly lower function indices than
    // callers; use a function-scope local-variable spill fallback whenever appending a new helper
    // would violate callee ordering.
    let can_call_helper = |h: Handle<Function>| caller_fn_idx.is_none_or(|c| h.index() < c);

    let bits_to_f32_wrap = if unsafe_f32_lits.is_empty() {
        None
    } else if caller_fn_idx.is_none() {
        Some(RuntimeWrapKind::HelperCall(ensure_u32_bits_to_float_helper(
            module,
        )))
    } else if let Some((existing, _)) = module
        .functions
        .iter()
        .find(|(h, f)| f.name.as_deref() == Some("pg6_u32_bits_to_float") && can_call_helper(*h))
    {
        Some(RuntimeWrapKind::HelperCall(existing))
    } else {
        let u32_ty = ensure_module_type(module, TypeInner::Scalar(Scalar::U32));
        let spill = func.local_variables.append(
            LocalVariable {
                name: Some("_pg6_f32_bits_spill".to_string()),
                ty: u32_ty,
                init: None,
            },
            Span::UNDEFINED,
        );
        Some(RuntimeWrapKind::LocalSpill(spill))
    };

    let mut spill_counter = 0usize;
    let mut make_wrap = |module: &mut Module, func: &mut Function, ty: TypeInner| -> Option<RuntimeWrapKind> {
        if caller_fn_idx.is_none()
            && let Some(helper) = ensure_runtime_identity_helper(module, ty.clone())
        {
            return Some(RuntimeWrapKind::HelperCall(helper));
        }
        let ty_h = ensure_module_type(module, ty);
        let name = format!("_pg6_rt_spill_{spill_counter}");
        spill_counter += 1;
        let spill = func.local_variables.append(
            LocalVariable {
                name: Some(name),
                ty: ty_h,
                init: None,
            },
            Span::UNDEFINED,
        );
        Some(RuntimeWrapKind::LocalSpill(spill))
    };

    let mut wrap_before_emit: Vec<Option<(RuntimeWrapKind, WrapSlot, Handle<Expression>)>> =
        (0..n).map(|_| None).collect();
    for (h, slot, arg, ty) in unsafe_wraps {
        if let Some(kind) = make_wrap(module, func, ty) {
            wrap_before_emit[h.index()] = Some((kind, slot, arg));
        }
    }

    let mut unsafe_lit_bits: Vec<Option<u32>> = vec![None; n];
    for (h, bits) in unsafe_f32_lits {
        unsafe_lit_bits[h.index()] = Some(bits);
    }

    let mut touches_unsafe_lit = vec![false; n];
    for (h, expr) in func.expressions.iter() {
        let mut touches = unsafe_lit_bits[h.index()].is_some();
        if !touches {
            visit_expr_children(expr, |c| {
                if touches_unsafe_lit[c.index()] {
                    touches = true;
                }
            });
        }
        touches_unsafe_lit[h.index()] = touches;
    }

    let mut new_exprs: Arena<Expression> = Arena::new();
    let mut old_to_new: Vec<Handle<Expression>> = Vec::with_capacity(n);
    let mut entry_stmts: Vec<Statement> = Vec::new();
    let mut pre_emit_stmts: Vec<Vec<Statement>> = vec![Vec::new(); n];
    let mut dedup_f32_bits: std::collections::HashMap<u32, Handle<Expression>> =
        std::collections::HashMap::new();

    let mut deferred_local_inits: Vec<(Handle<LocalVariable>, Handle<Expression>)> = Vec::new();
    for (lv, local) in func.local_variables.iter_mut() {
        if let Some(init_h) = local.init
            && touches_unsafe_lit[init_h.index()]
        {
            deferred_local_inits.push((lv, init_h));
            local.init = None;
        }
    }

    for (old_h, expr) in func.expressions.iter() {
        let span = func.expressions.get_span(old_h);
        if let Some(bits) = unsafe_lit_bits[old_h.index()] {
            if let Some(&existing) = dedup_f32_bits.get(&bits) {
                old_to_new.push(existing);
                continue;
            }
            let u_lit = new_exprs.append(Expression::Literal(Literal::U32(bits)), span);
            let res_h = match bits_to_f32_wrap
                .as_ref()
                .expect("wrapper must exist for unsafe f32 literals")
            {
                RuntimeWrapKind::HelperCall(helper) => {
                    let call_res = new_exprs.append(Expression::CallResult(*helper), span);
                    entry_stmts.push(Statement::Call {
                        function: *helper,
                        arguments: vec![u_lit],
                        result: Some(call_res),
                    });
                    call_res
                }
                RuntimeWrapKind::LocalSpill(spill) => {
                    let ptr = new_exprs.append(Expression::LocalVariable(*spill), span);
                    let loaded = new_exprs.append(Expression::Load { pointer: ptr }, span);
                    let cast = new_exprs.append(
                        Expression::As {
                            expr: loaded,
                            kind: ScalarKind::Float,
                            convert: None,
                        },
                        span,
                    );
                    entry_stmts.push(Statement::Store {
                        pointer: ptr,
                        value: u_lit,
                    });
                    entry_stmts.push(Statement::Emit(Range::new_from_bounds(loaded, cast)));
                    cast
                }
            };
            dedup_f32_bits.insert(bits, res_h);
            old_to_new.push(res_h);
            continue;
        }

        if let Some((wrap_kind, slot, orig_arg)) = wrap_before_emit[old_h.index()].take() {
            let mapped_arg = old_to_new[orig_arg.index()];
            let rt_res = match wrap_kind {
                RuntimeWrapKind::HelperCall(helper) => {
                    let res = new_exprs.append(Expression::CallResult(helper), span);
                    pre_emit_stmts[old_h.index()].push(Statement::Call {
                        function: helper,
                        arguments: vec![mapped_arg],
                        result: Some(res),
                    });
                    res
                }
                RuntimeWrapKind::LocalSpill(spill) => {
                    let ptr = new_exprs.append(Expression::LocalVariable(spill), span);
                    let loaded = new_exprs.append(Expression::Load { pointer: ptr }, span);
                    pre_emit_stmts[old_h.index()].push(Statement::Store {
                        pointer: ptr,
                        value: mapped_arg,
                    });
                    pre_emit_stmts[old_h.index()]
                        .push(Statement::Emit(Range::new_from_bounds(loaded, loaded)));
                    loaded
                }
            };
            let mut cloned = expr.clone();
            remap_expr_children(&mut cloned, |c| old_to_new[c.index()]);
            match (slot, &mut cloned) {
                (WrapSlot::AsInner, Expression::As { expr: inner, .. }) => *inner = rt_res,
                (WrapSlot::MathArg, Expression::Math { arg, .. }) => *arg = rt_res,
                (WrapSlot::BinaryRight, Expression::Binary { right, .. }) => *right = rt_res,
                _ => {}
            }
            let new_h = new_exprs.append(cloned, span);
            old_to_new.push(new_h);
            continue;
        }

        let mut cloned = expr.clone();
        remap_expr_children(&mut cloned, |c| old_to_new[c.index()]);
        let new_h = new_exprs.append(cloned, span);
        old_to_new.push(new_h);
    }

    if !deferred_local_inits.is_empty() {
        let mut needed_for_inits = vec![false; n];
        for &(_, old_init_h) in &deferred_local_inits {
            needed_for_inits[old_init_h.index()] = true;
        }
        let handles: Vec<Handle<Expression>> = func.expressions.iter().map(|(h, _)| h).collect();
        for old_h in handles.into_iter().rev() {
            if needed_for_inits[old_h.index()] {
                visit_expr_children(&func.expressions[old_h], |c| {
                    needed_for_inits[c.index()] = true;
                });
            }
        }
        for (old_h, _) in func.expressions.iter() {
            if needed_for_inits[old_h.index()] && !emitted[old_h.index()] {
                let new_h = old_to_new[old_h.index()];
                if is_emittable_expr(&new_exprs[new_h]) {
                    entry_stmts.push(Statement::Emit(Range::new_from_bounds(new_h, new_h)));
                }
            }
        }
        for (lv, old_init_h) in deferred_local_inits {
            let ptr = new_exprs.append(Expression::LocalVariable(lv), Span::UNDEFINED);
            let val = old_to_new[old_init_h.index()];
            entry_stmts.push(Statement::Store {
                pointer: ptr,
                value: val,
            });
        }
    }

    let map_h = |h: Handle<Expression>| old_to_new[h.index()];

    fn rewrite_block(
        block: &mut Block,
        old_to_new: &[Handle<Expression>],
        pre_emit_stmts: &[Vec<Statement>],
        new_exprs: &Arena<Expression>,
        map_h: &impl Fn(Handle<Expression>) -> Handle<Expression>,
    ) {
        let old_block = std::mem::replace(block, Block::new());
        let mut new_block = Block::with_capacity(old_block.len());
        for (stmt, span) in old_block.span_into_iter() {
            match stmt {
                Statement::Emit(range) => {
                    let mut run_start: Option<Handle<Expression>> = None;
                    let mut run_end: Option<Handle<Expression>> = None;
                    let flush_run = |out: &mut Block,
                                     start: &mut Option<Handle<Expression>>,
                                     end: &mut Option<Handle<Expression>>| {
                        if let (Some(first), Some(last)) = (start.take(), end.take()) {
                            out.push(Statement::Emit(Range::new_from_bounds(first, last)), span);
                        }
                    };
                    for old_h in range {
                        if !pre_emit_stmts[old_h.index()].is_empty() {
                            flush_run(&mut new_block, &mut run_start, &mut run_end);
                            for pre in &pre_emit_stmts[old_h.index()] {
                                new_block.push(pre.clone(), span);
                            }
                        }
                        let new_h = old_to_new[old_h.index()];
                        if !is_emittable_expr(&new_exprs[new_h]) {
                            flush_run(&mut new_block, &mut run_start, &mut run_end);
                            continue;
                        }
                        if let Some(last) = run_end
                            && new_h.index() == last.index() + 1
                        {
                            run_end = Some(new_h);
                        } else {
                            flush_run(&mut new_block, &mut run_start, &mut run_end);
                            run_start = Some(new_h);
                            run_end = Some(new_h);
                        }
                    }
                    flush_run(&mut new_block, &mut run_start, &mut run_end);
                }
                Statement::Block(mut inner) => {
                    rewrite_block(&mut inner, old_to_new, pre_emit_stmts, new_exprs, map_h);
                    new_block.push(Statement::Block(inner), span);
                }
                Statement::If {
                    condition,
                    mut accept,
                    mut reject,
                } => {
                    rewrite_block(&mut accept, old_to_new, pre_emit_stmts, new_exprs, map_h);
                    rewrite_block(&mut reject, old_to_new, pre_emit_stmts, new_exprs, map_h);
                    new_block.push(
                        Statement::If {
                            condition: map_h(condition),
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
                            rewrite_block(
                                &mut c.body,
                                old_to_new,
                                pre_emit_stmts,
                                new_exprs,
                                map_h,
                            );
                            c
                        })
                        .collect();
                    new_block.push(
                        Statement::Switch {
                            selector: map_h(selector),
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
                    rewrite_block(&mut body, old_to_new, pre_emit_stmts, new_exprs, map_h);
                    rewrite_block(&mut continuing, old_to_new, pre_emit_stmts, new_exprs, map_h);
                    new_block.push(
                        Statement::Loop {
                            body,
                            continuing,
                            break_if: break_if.map(map_h),
                        },
                        span,
                    );
                }
                other => {
                    let mut tmp = Block::with_capacity(1);
                    tmp.push(other, span);
                    remap_block_exprs(&mut tmp, true, map_h);
                    if let Some((remapped, remapped_span)) = tmp.span_into_iter().next() {
                        new_block.push(remapped, remapped_span);
                    }
                }
            }
        }
        *block = new_block;
    }

    rewrite_block(
        &mut func.body,
        &old_to_new,
        &pre_emit_stmts,
        &new_exprs,
        &map_h,
    );

    if !entry_stmts.is_empty() {
        let old_body = std::mem::take(&mut func.body);
        let mut combined = Block::with_capacity(entry_stmts.len() + old_body.len());
        for stmt in entry_stmts {
            combined.push(stmt, Span::UNDEFINED);
        }
        for (stmt, span) in old_body.span_into_iter() {
            combined.push(stmt, span);
        }
        func.body = combined;
    }

    for (_, local) in func.local_variables.iter_mut() {
        if let Some(ref mut init_h) = local.init {
            *init_h = map_h(*init_h);
        }
    }

    let old_named = std::mem::take(&mut func.named_expressions);
    for (old_h, name) in old_named {
        let new_h = old_to_new[old_h.index()];
        if is_emittable_expr(&new_exprs[new_h]) {
            func.named_expressions.insert(new_h, name);
        }
    }

    func.expressions = new_exprs;
}
