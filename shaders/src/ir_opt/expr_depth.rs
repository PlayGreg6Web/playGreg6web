//! WGSL / Tint expression nesting-depth flattener (`#663`, `#2419`, `#2591`).
//!
//! Dawn's Tint WGSL parser enforces a hard recursion limit of 128 open brackets
//! (`(`, `[`, `{`), and Naga's own WGSL frontend can fail with an internal error
//! past ~200 levels. Post-lowering local-variable forwarding (`local_forward`) can
//! fold long straight-line RDNA2 chains (such as repeated `v_min3`/`v_max3` or
//! arithmetic/bitwise reductions) into single-use Naga expression trees hundreds
//! of levels deep, which Naga's WGSL writer inlines into a single nested expression.
//!
//! [`flatten_module_deep_expressions`] walks every function's statement blocks,
//! tracks the enclosing `{` block depth and conservative inline bracket depth of
//! every emitted expression, and registers a name in `Function::named_expressions`
//! whenever a pure value expression reaches the safe budget (`MAX_WGSL_NESTING_BUDGET`).
//! Naming an emitted expression forces Naga's WGSL writer to bind it to a local
//! `let` temporary at its existing `Statement::Emit` point, resetting inline depth
//! to zero without altering evaluation order, lexical scoping, or IEEE-754 bit
//! semantics (`NaN`, `-0.0`, `INT_MIN`).

use naga::{Block, Expression, Function, Handle, Module, Statement};

use super::ir_helpers::visit_expr_children;

/// Target maximum open `(`, `[`, `{` nesting depth across emitted WGSL (well below
/// Dawn Tint's hard 128-bracket parser recursion limit).
pub const MAX_WGSL_NESTING_BUDGET: usize = 48;

/// Minimum inline expression depth before spilling to a `let` temporary even inside
/// deeply nested control-flow blocks.
const MIN_EXPR_INLINE_DEPTH: usize = 6;

/// Returns `true` for Naga value expressions (never pointers) that can be safely
/// materialized into a `let` binding by inserting into `Function::named_expressions`.
#[inline]
fn is_spillable_value_expr(expr: &Expression) -> bool {
    matches!(
        expr,
        Expression::Binary { .. }
            | Expression::Unary { .. }
            | Expression::As { .. }
            | Expression::Math { .. }
            | Expression::Select { .. }
            | Expression::Relational { .. }
            | Expression::Compose { .. }
            | Expression::Splat { .. }
            | Expression::Swizzle { .. }
    )
}

/// Returns `true` for expressions that Naga's WGSL backend always bakes into a
/// `let` binding on emission (regardless of `named_expressions`), resetting inline
/// nesting depth for parent expressions to zero.
#[inline]
fn is_always_baked_by_naga_wgsl(expr: &Expression) -> bool {
    matches!(
        expr,
        Expression::Load { .. }
            | Expression::ImageSample { .. }
            | Expression::ImageLoad { .. }
            | Expression::ImageQuery { .. }
            | Expression::Derivative { .. }
            | Expression::ArrayLength(_)
            | Expression::CallResult(_)
            | Expression::AtomicResult { .. }
            | Expression::WorkGroupUniformLoadResult { .. }
            | Expression::SubgroupBallotResult
            | Expression::SubgroupOperationResult { .. }
            | Expression::RayQueryProceedResult
            | Expression::RayQueryGetIntersection { .. }
            | Expression::RayQueryVertexPositions { .. }
    )
}

/// Conservative bracket-nesting increment added by inlining `expr` in WGSL syntax.
#[inline]
fn expr_inline_bracket_cost(expr: &Expression) -> usize {
    match expr {
        Expression::Binary { .. }
        | Expression::Unary { .. }
        | Expression::As { .. }
        | Expression::Math { .. }
        | Expression::Select { .. }
        | Expression::Relational { .. }
        | Expression::Compose { .. }
        | Expression::Splat { .. }
        | Expression::Swizzle { .. }
        | Expression::Access { .. }
        | Expression::AccessIndex { .. }
        | Expression::ZeroValue(_) => 1,
        _ => 0,
    }
}

/// Flatten deep inline expression trees in a single [`Function`] by naming
/// intermediate value expressions in `func.named_expressions` once their
/// conservative WGSL bracket depth reaches the budget.
///
/// Returns the number of expressions newly named to force `let` spilling.
pub fn flatten_function_deep_expressions(func: &mut Function) -> usize {
    let n = func.expressions.len();
    if n == 0 {
        return 0;
    }

    let mut expr_depth = vec![0usize; n];
    for (h, expr) in func.expressions.iter() {
        if matches!(expr, Expression::ZeroValue(_)) {
            expr_depth[h.index()] = 1;
        }
    }

    struct Ctx<'a> {
        func: &'a mut Function,
        expr_depth: &'a mut [usize],
        spilled: usize,
    }

    fn walk_block(block: &Block, brace_depth: usize, ctx: &mut Ctx<'_>) {
        let budget = MAX_WGSL_NESTING_BUDGET
            .saturating_sub(brace_depth)
            .max(MIN_EXPR_INLINE_DEPTH);
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        let idx = h.index();
                        let Ok(expr) = ctx.func.expressions.try_get(h) else {
                            continue;
                        };
                        if ctx.func.named_expressions.contains_key(&h)
                            || is_always_baked_by_naga_wgsl(expr)
                        {
                            ctx.expr_depth[idx] = 0;
                            continue;
                        }
                        let mut max_child = 0usize;
                        visit_expr_children(expr, |c: Handle<Expression>| {
                            if let Some(&d) = ctx.expr_depth.get(c.index()) {
                                max_child = max_child.max(d);
                            }
                        });
                        let depth = max_child + expr_inline_bracket_cost(expr);
                        if depth >= budget && is_spillable_value_expr(expr) {
                            // Use Naga's `_e<index>` convention so post-emit
                            // `compact_wgsl_temp_names` compacts these temporaries cleanly.
                            ctx.func.named_expressions.insert(h, format!("_e{idx}"));
                            ctx.expr_depth[idx] = 0;
                            ctx.spilled += 1;
                        } else {
                            ctx.expr_depth[idx] = depth;
                        }
                    }
                }
                Statement::Block(inner) => walk_block(inner, brace_depth + 1, ctx),
                Statement::If { accept, reject, .. } => {
                    walk_block(accept, brace_depth + 1, ctx);
                    walk_block(reject, brace_depth + 1, ctx);
                }
                Statement::Switch { cases, .. } => {
                    // `switch (...) { case X: { ... } }` opens two brace levels.
                    for case in cases {
                        walk_block(&case.body, brace_depth + 2, ctx);
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    walk_block(body, brace_depth + 1, ctx);
                    walk_block(continuing, brace_depth + 2, ctx);
                }
                _ => {}
            }
        }
    }

    // Detach `func.body` briefly so we can mutate `func.named_expressions` while walking it.
    let body = std::mem::take(&mut func.body);
    let mut ctx = Ctx {
        func,
        expr_depth: &mut expr_depth,
        spilled: 0,
    };
    // Function body opens 1 brace (`fn name(...) { ... }`).
    walk_block(&body, 1, &mut ctx);
    let spilled = ctx.spilled;
    func.body = body;
    spilled
}

/// Flatten deep inline expression trees across every helper function and entry point
/// in `module` so emitted WGSL stays well below Dawn Tint's 128-bracket nesting limit.
///
/// Returns the total number of expressions spilled to `let` temporaries.
pub fn flatten_module_deep_expressions(module: &mut Module) -> usize {
    let mut total = 0usize;
    let fn_handles: Vec<Handle<Function>> = module.functions.iter().map(|(h, _)| h).collect();
    for fh in fn_handles {
        total += flatten_function_deep_expressions(&mut module.functions[fh]);
    }
    for ep in &mut module.entry_points {
        total += flatten_function_deep_expressions(&mut ep.function);
    }
    total
}

/// Measure the deepest simultaneous open `(`, `[`, `{` nesting depth in WGSL text,
/// ignoring `//` line comments and nested `/* ... */` block comments (matching
/// `check_wgsl_pack.rs::nesting_depth` and Tint's 128-bracket recursion limit).
pub fn wgsl_max_nesting_depth(wgsl: &str) -> usize {
    let bytes = wgsl.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut depth = 0usize;
    let mut deepest = 0usize;
    let mut block_comment = 0usize;

    while i < len {
        let b = bytes[i];
        if block_comment > 0 {
            if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
                block_comment += 1;
                i += 2;
            } else if b == b'*' && i + 1 < len && bytes[i + 1] == b'/' {
                block_comment -= 1;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            block_comment = 1;
            i += 2;
            continue;
        }
        match b {
            b'(' | b'[' | b'{' => {
                depth += 1;
                if depth > deepest {
                    deepest = depth;
                }
            }
            b')' | b']' | b'}' => {
                depth = depth.saturating_sub(1);
            }
            _ => {}
        }
        i += 1;
    }
    deepest
}

#[cfg(test)]
mod tests {
    use super::*;
    use naga::{
        AddressSpace, BinaryOperator, GlobalVariable, Literal, MathFunction, Range,
        ResourceBinding, Scalar, ShaderStage, Span, StorageAccess, Type, TypeInner,
    };

    #[test]
    fn flattens_450_deep_min_max_chain_below_tint_limit_and_validates() {
        let mut module = Module::default();
        let f32_ty = module.types.insert(
            Type {
                name: None,
                inner: TypeInner::Scalar(Scalar::F32),
            },
            Span::UNDEFINED,
        );
        let arr_ty = module.types.insert(
            Type {
                name: None,
                inner: TypeInner::Array {
                    base: f32_ty,
                    size: naga::ArraySize::Dynamic,
                    stride: 4,
                },
            },
            Span::UNDEFINED,
        );
        let buf = module.global_variables.append(
            GlobalVariable {
                name: Some("buf".into()),
                space: AddressSpace::Storage {
                    access: StorageAccess::LOAD | StorageAccess::STORE,
                },
                binding: Some(ResourceBinding {
                    group: 0,
                    binding: 0,
                }),
                ty: arr_ty,
                init: None,
                memory_decorations: naga::MemoryDecorations::empty(),
            },
            Span::UNDEFINED,
        );

        let mut f = Function {
            name: Some("main".into()),
            ..Function::default()
        };
        let ptr = f
            .expressions
            .append(Expression::GlobalVariable(buf), Span::UNDEFINED);
        let p0 = f.expressions.append(
            Expression::AccessIndex {
                base: ptr,
                index: 0,
            },
            Span::UNDEFINED,
        );
        let p1 = f.expressions.append(
            Expression::AccessIndex {
                base: ptr,
                index: 1,
            },
            Span::UNDEFINED,
        );
        let v0 = f
            .expressions
            .append(Expression::Load { pointer: p0 }, Span::UNDEFINED);
        let v1 = f
            .expressions
            .append(Expression::Load { pointer: p1 }, Span::UNDEFINED);
        f.body.push(
            Statement::Emit(Range::new_from_bounds(p0, v1)),
            Span::UNDEFINED,
        );

        let mut cur = v0;
        let first_math = f.expressions.len();
        for i in 0..450u32 {
            let fun = if i % 2 == 0 {
                MathFunction::Min
            } else {
                MathFunction::Max
            };
            let rhs = if i % 3 == 0 {
                v1
            } else {
                f.expressions
                    .append(Expression::Literal(Literal::F32(i as f32)), Span::UNDEFINED)
            };
            let next = f.expressions.append(
                Expression::Math {
                    fun,
                    arg: cur,
                    arg1: Some(rhs),
                    arg2: None,
                    arg3: None,
                },
                Span::UNDEFINED,
            );
            f.body.push(
                Statement::Emit(Range::new_from_bounds(next, next)),
                Span::UNDEFINED,
            );
            cur = next;
        }
        assert!(f.expressions.len() > first_math);
        f.body.push(
            Statement::Store {
                pointer: p0,
                value: cur,
            },
            Span::UNDEFINED,
        );

        module.entry_points.push(naga::EntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            early_depth_test: None,
            workgroup_size: [1, 1, 1],
            workgroup_size_overrides: None,
            function: f,
            mesh_info: None,
            task_payload: None,
            incoming_ray_payload: None,
        });

        let spilled = flatten_module_deep_expressions(&mut module);
        assert!(spilled >= 8, "expected multiple spills, got {spilled}");

        crate::ir_opt::validate_module_expression_scopes(&module)
            .expect("flattened scopes must remain valid");
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .expect("Naga validator must accept flattened module");
        let wgsl = naga::back::wgsl::write_string(
            &module,
            &info,
            naga::back::wgsl::WriterFlags::empty(),
        )
        .expect("WGSL backend must emit flattened module");
        let depth = wgsl_max_nesting_depth(&wgsl);
        assert!(
            depth <= 64,
            "expected max bracket depth <= 64 (Tint limit 128), got {depth}\n{wgsl}"
        );
        let reparsed = naga::front::wgsl::parse_str(&wgsl)
            .expect("Naga WGSL frontend must reparse flattened 450-deep chain");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&reparsed)
        .expect("reparsed WGSL must validate");
    }

    #[test]
    fn flattens_deep_binary_chain_inside_nested_control_flow() {
        let mut module = Module::default();
        let u32_ty = module.types.insert(
            Type {
                name: None,
                inner: TypeInner::Scalar(Scalar::U32),
            },
            Span::UNDEFINED,
        );
        let bool_ty = module.types.insert(
            Type {
                name: None,
                inner: TypeInner::Scalar(Scalar::BOOL),
            },
            Span::UNDEFINED,
        );
        let buf = module.global_variables.append(
            GlobalVariable {
                name: Some("out_u".into()),
                space: AddressSpace::Storage {
                    access: StorageAccess::LOAD | StorageAccess::STORE,
                },
                binding: Some(ResourceBinding {
                    group: 0,
                    binding: 0,
                }),
                ty: u32_ty,
                init: None,
                memory_decorations: naga::MemoryDecorations::empty(),
            },
            Span::UNDEFINED,
        );

        let mut f = Function {
            name: Some("main".into()),
            ..Function::default()
        };
        let ptr = f
            .expressions
            .append(Expression::GlobalVariable(buf), Span::UNDEFINED);
        let loaded = f
            .expressions
            .append(Expression::Load { pointer: ptr }, Span::UNDEFINED);
        let c1 = f
            .expressions
            .append(Expression::Literal(Literal::U32(1)), Span::UNDEFINED);
        let cond = f.expressions.append(
            Expression::Literal(Literal::Bool(true)),
            Span::UNDEFINED,
        );
        let _ = bool_ty;
        f.body.push(
            Statement::Emit(Range::new_from_bounds(loaded, loaded)),
            Span::UNDEFINED,
        );

        let mut inner = Block::new();
        let mut cur = loaded;
        for _ in 0..220 {
            let next = f.expressions.append(
                Expression::Binary {
                    op: BinaryOperator::Add,
                    left: cur,
                    right: c1,
                },
                Span::UNDEFINED,
            );
            inner.push(
                Statement::Emit(Range::new_from_bounds(next, next)),
                Span::UNDEFINED,
            );
            cur = next;
        }
        inner.push(
            Statement::Store {
                pointer: ptr,
                value: cur,
            },
            Span::UNDEFINED,
        );

        // Nest inside 12 `if` blocks so brace depth is accounted for.
        let mut wrapped = inner;
        for _ in 0..12 {
            let mut b = Block::new();
            b.push(
                Statement::If {
                    condition: cond,
                    accept: wrapped,
                    reject: Block::new(),
                },
                Span::UNDEFINED,
            );
            wrapped = b;
        }
        f.body.push(Statement::Block(wrapped), Span::UNDEFINED);

        module.entry_points.push(naga::EntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            early_depth_test: None,
            workgroup_size: [1, 1, 1],
            workgroup_size_overrides: None,
            function: f,
            mesh_info: None,
            task_payload: None,
            incoming_ray_payload: None,
        });

        let spilled = flatten_module_deep_expressions(&mut module);
        assert!(spilled >= 5, "expected spills inside nested if, got {spilled}");
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .expect("Naga validator must accept nested flattened module");
        let wgsl = naga::back::wgsl::write_string(
            &module,
            &info,
            naga::back::wgsl::WriterFlags::empty(),
        )
        .expect("WGSL emit must succeed");
        let depth = wgsl_max_nesting_depth(&wgsl);
        assert!(
            depth <= 64,
            "expected max bracket depth <= 64, got {depth}"
        );
        naga::front::wgsl::parse_str(&wgsl).expect("WGSL frontend must reparse");
    }
}
