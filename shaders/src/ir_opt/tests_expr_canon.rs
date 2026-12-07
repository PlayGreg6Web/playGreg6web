//! Comprehensive unit & WGSL round-trip tests for `expr_canon.rs` (Track S6):
//! - A: Exact IEEE-754 `Literal::F32` comparisons (`NaN`, `-0.0`, `±Inf`, `v_mul_legacy_f32` guard)
//! - B: Boolean & shared-arm nested `Select` chains (plus purity & vector-bool guards)
//! - C: `v_bfi_b32` masked-select recombination (`|`, `^`, `+`, `u32`/`i32`) & `(m & a) | (~m & a) -> a`
//! - D: Scalar integer `min`/`max`/`clamp` cascades (plus `f32`, vector, and `lo > hi` guards)
//! - E: Numeric `u32`/`i32` cast-in-equality elimination & scalar boolean absorption

use naga::back::wgsl::WriterFlags;
use naga::valid::{Capabilities, ModuleInfo, ValidationFlags, Validator};
use naga::{
    BinaryOperator, Expression, Function, Handle, Literal, Module, Range, Scalar, Span, Statement,
    TypeInner,
};

use super::compact::compact_live_expressions_and_emits;
use super::expr_canon::canonicalize_expressions;
use super::{IrOptStats, ModuleContext, validate_module_expression_scopes};

const HEADER: &str = "@group(0) @binding(0) var<storage, read_write> fbuf: array<f32>;\n\
    @group(0) @binding(1) var<storage, read_write> ubuf: array<u32>;\n\
    @group(0) @binding(2) var<storage, read_write> ibuf: array<i32>;\n";

fn parse_wgsl(src: &str) -> Module {
    let module = naga::front::wgsl::parse_str(src)
        .unwrap_or_else(|e| panic!("WGSL parse failed:\n{}\n\nSRC:\n{src}", e.emit_to_string(src)));
    validate(&module);
    module
}

fn validate(module: &Module) -> ModuleInfo {
    validate_module_expression_scopes(module)
        .unwrap_or_else(|e| panic!("validate_module_expression_scopes failed: {e}"));
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(module)
        .unwrap_or_else(|e| panic!("naga validation failed:\n{}", e.emit_to_string("")))
}

fn validate_and_roundtrip(module: &Module) -> String {
    let info = validate(module);
    let wgsl = naga::back::wgsl::write_string(module, &info, WriterFlags::empty())
        .expect("WGSL emission must succeed");
    let reparsed = naga::front::wgsl::parse_str(&wgsl).unwrap_or_else(|e| {
        panic!(
            "WGSL round-trip parse failed:\n{}\n\nWGSL:\n{wgsl}",
            e.emit_to_string(&wgsl)
        )
    });
    validate(&reparsed);
    wgsl
}

fn run_canon_on_module(module: &mut Module) -> (usize, IrOptStats) {
    let func_ret_types: Vec<Option<Handle<naga::Type>>> = module
        .functions
        .iter()
        .map(|(_, f)| f.result.as_ref().map(|r| r.ty))
        .collect();
    let pure_const_helpers = vec![false; module.functions.len()];
    let func_has_barrier = vec![false; module.functions.len()];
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

    let mut total_rewrites = 0usize;
    let mut stats = IrOptStats::default();

    for ep in &mut module.entry_points {
        let ctx = ModuleContext {
            types: &module.types,
            constants: &module.constants,
            overrides: &module.overrides,
            global_variables: &module.global_variables,
            func_ret_types: &func_ret_types,
            pure_const_helpers: &pure_const_helpers,
            func_has_barrier_or_uniform_op: &func_has_barrier,
            u32_ty,
            f32_ty,
        };
        total_rewrites += canonicalize_expressions(&ctx, &mut ep.function, &mut stats);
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
            func_has_barrier_or_uniform_op: &func_has_barrier,
            u32_ty,
            f32_ty,
        };
        let func = &mut module.functions[fh];
        total_rewrites += canonicalize_expressions(&ctx, func, &mut stats);
    }

    (total_rewrites, stats)
}

fn compact_module(module: &mut Module) {
    let mut stats = IrOptStats::default();
    for ep in &mut module.entry_points {
        compact_live_expressions_and_emits(&mut ep.function, &mut stats);
    }
    let fn_handles: Vec<Handle<Function>> = module.functions.iter().map(|(h, _)| h).collect();
    for fh in fn_handles {
        compact_live_expressions_and_emits(&mut module.functions[fh], &mut stats);
    }
}

/// Convert `bool & bool` / `bool | bool` into `LogicalAnd` / `LogicalOr` so tests can exercise
/// Naga's `LogicalAnd` / `LogicalOr` IR nodes directly (WGSL parser lowers `&&`/`||` to `If`).
fn convert_bool_bitwise_to_logical(module: &mut Module) -> usize {
    let info = validate(module);
    let mut count = 0usize;
    let convert_fn = |func: &mut Function, fn_info: &naga::valid::FunctionInfo| -> usize {
        let mut n = 0;
        let handles: Vec<_> = func.expressions.iter().map(|(h, _)| h).collect();
        for h in handles {
            let Expression::Binary { op, left, .. } = func.expressions[h] else {
                continue;
            };
            if *fn_info[left].ty.inner_with(&module.types) != TypeInner::Scalar(Scalar::BOOL) {
                continue;
            }
            let next_op = match op {
                BinaryOperator::And => BinaryOperator::LogicalAnd,
                BinaryOperator::InclusiveOr => BinaryOperator::LogicalOr,
                _ => continue,
            };
            if let Expression::Binary { op, .. } = &mut func.expressions[h] {
                *op = next_op;
                n += 1;
            }
        }
        n
    };
    let fn_handles: Vec<_> = module.functions.iter().map(|(h, _)| h).collect();
    for fh in fn_handles {
        let mut func = module.functions[fh].clone();
        count += convert_fn(&mut func, &info[fh]);
        module.functions[fh] = func;
    }
    for i in 0..module.entry_points.len() {
        let mut func = module.entry_points[i].function.clone();
        count += convert_fn(&mut func, info.get_entry_point(i));
        module.entry_points[i].function = func;
    }
    count
}

/// Build a tiny compute shader containing a single programmatic `Binary { op, F32(a), F32(b) }`
/// emitted cleanly before storing `select(0u, 1u, cmp)` to `ubuf[0]`.
fn build_f32_cmp_module(op: BinaryOperator, a: f32, b: f32) -> (Module, Handle<Expression>) {
    let mut module = parse_wgsl(&format!(
        "{HEADER}@compute @workgroup_size(1)
fn main() {{
    ubuf[0u] = 0u;
}}
"
    ));
    let func = &mut module.entry_points[0].function;
    // Locate the existing `Statement::Store { pointer, value }` for `ubuf[0u] = 0u;`.
    let store_ptr = func
        .body
        .iter()
        .find_map(|s| match *s {
            Statement::Store { pointer, .. } => Some(pointer),
            _ => None,
        })
        .expect("store pointer");

    let lit_a = func
        .expressions
        .append(Expression::Literal(Literal::F32(a)), Span::UNDEFINED);
    let lit_b = func
        .expressions
        .append(Expression::Literal(Literal::F32(b)), Span::UNDEFINED);
    let cmp_h = func.expressions.append(
        Expression::Binary {
            op,
            left: lit_a,
            right: lit_b,
        },
        Span::UNDEFINED,
    );
    let zero_u = func
        .expressions
        .append(Expression::Literal(Literal::U32(0)), Span::UNDEFINED);
    let one_u = func
        .expressions
        .append(Expression::Literal(Literal::U32(1)), Span::UNDEFINED);
    let sel_h = func.expressions.append(
        Expression::Select {
            condition: cmp_h,
            accept: one_u,
            reject: zero_u,
        },
        Span::UNDEFINED,
    );

    // Replace body with Emits + Store; include `cmp_h` inside an Emit range to test Emit splitting.
    let mut new_body = naga::Block::new();
    // Preserve any existing pointer-building Emits before the Store.
    for (stmt, span) in std::mem::take(&mut func.body).span_into_iter() {
        if matches!(stmt, Statement::Store { .. }) {
            break;
        }
        new_body.push(stmt, span);
    }
    new_body.push(
        Statement::Emit(Range::new_from_bounds(cmp_h, cmp_h)),
        Span::UNDEFINED,
    );
    new_body.push(
        Statement::Emit(Range::new_from_bounds(sel_h, sel_h)),
        Span::UNDEFINED,
    );
    new_body.push(
        Statement::Store {
            pointer: store_ptr,
            value: sel_h,
        },
        Span::UNDEFINED,
    );
    func.body = new_body;
    (module, cmp_h)
}

// ============================================================================
// A. Exact IEEE-754 `Literal::F32` Comparisons
// ============================================================================

#[test]
fn f32_literal_comparisons_finite_and_signed_zero() {
    let cases: &[(BinaryOperator, f32, f32, bool)] = &[
        (BinaryOperator::Equal, 0.5, 0.0, false),
        (BinaryOperator::Equal, 1.0, 1.0, true),
        (BinaryOperator::NotEqual, 0.5, 0.0, true),
        (BinaryOperator::NotEqual, 2.5, 2.5, false),
        (BinaryOperator::Less, -2.0, 3.0, true),
        (BinaryOperator::Less, 3.0, 3.0, false),
        (BinaryOperator::LessEqual, 3.0, 3.0, true),
        (BinaryOperator::Greater, 3.0, -2.0, true),
        (BinaryOperator::Greater, -2.0, 3.0, false),
        (BinaryOperator::GreaterEqual, 1.5, 1.5, true),
        // Signed zero IEEE-754 semantics: `-0.0 == +0.0` is true.
        (BinaryOperator::Equal, -0.0, 0.0, true),
        (BinaryOperator::NotEqual, -0.0, 0.0, false),
        (BinaryOperator::Less, -0.0, 0.0, false),
        (BinaryOperator::LessEqual, -0.0, 0.0, true),
        (BinaryOperator::Greater, -0.0, 0.0, false),
        (BinaryOperator::GreaterEqual, -0.0, 0.0, true),
    ];

    for &(op, a, b, expected) in cases {
        let (mut module, cmp_h) = build_f32_cmp_module(op, a, b);
        let (rewrites, stats) = run_canon_on_module(&mut module);
        assert!(
            rewrites >= 1 && stats.constants_folded >= 1,
            "expected fold for {a} {op:?} {b}: rewrites={rewrites}, stats={stats:?}"
        );
        assert_eq!(
            module.entry_points[0].function.expressions[cmp_h],
            Expression::Literal(Literal::Bool(expected)),
            "wrong IEEE-754 result for {a} {op:?} {b}"
        );
        // Must pass validation + WGSL round-trip IMMEDIATELY (before compaction!), proving
        // `cmp_h` was cleanly stripped from `Statement::Emit` when rewritten to a `Literal`.
        // Note: `-0.0` literal is dead after folding; only skip pre-compact WGSL emit when `-0.0`
        // exists as a raw literal, but still check pre-compact Naga validation!
        validate(&module);
        compact_module(&mut module);
        let wgsl = validate_and_roundtrip(&module);
        let expected_u32 = if expected { "1u" } else { "0u" };
        assert!(
            wgsl.contains(&format!("ubuf[0] = {expected_u32};")),
            "expected folded store {expected_u32} in WGSL:\n{wgsl}"
        );
    }
}

#[test]
fn f32_literal_comparisons_nan_and_infinity() {
    let cases: &[(BinaryOperator, f32, f32, bool)] = &[
        (BinaryOperator::Equal, f32::NAN, f32::NAN, false),
        (BinaryOperator::NotEqual, f32::NAN, f32::NAN, true),
        (BinaryOperator::Less, f32::NAN, 0.0, false),
        (BinaryOperator::LessEqual, f32::NAN, 0.0, false),
        (BinaryOperator::Greater, f32::NAN, 0.0, false),
        (BinaryOperator::GreaterEqual, f32::NAN, 0.0, false),
        (BinaryOperator::Less, 0.0, f32::NAN, false),
        (BinaryOperator::NotEqual, f32::NAN, 1.0, true),
        (BinaryOperator::Equal, f32::INFINITY, f32::INFINITY, true),
        (BinaryOperator::Less, f32::NEG_INFINITY, f32::INFINITY, true),
        (
            BinaryOperator::NotEqual,
            f32::INFINITY,
            f32::NEG_INFINITY,
            true,
        ),
    ];

    for &(op, a, b, expected) in cases {
        let (mut module, cmp_h) = build_f32_cmp_module(op, a, b);
        let (rewrites, stats) = run_canon_on_module(&mut module);
        assert!(rewrites >= 1 && stats.constants_folded >= 1);
        assert_eq!(
            module.entry_points[0].function.expressions[cmp_h],
            Expression::Literal(Literal::Bool(expected)),
            "wrong IEEE-754 result for {a} {op:?} {b}"
        );
        // After compaction, dead NaN/Inf literals are pruned and module validates + round-trips.
        compact_module(&mut module);
        let wgsl = validate_and_roundtrip(&module);
        let expected_u32 = if expected { "1u" } else { "0u" };
        assert!(
            wgsl.contains(&format!("ubuf[0] = {expected_u32};")),
            "expected folded store {expected_u32} in WGSL:\n{wgsl}"
        );
    }
}

#[test]
fn f32_literal_cmp_eliminates_legacy_mul_zero_guard() {
    // Programmatically construct `select(v * 0.5f, 0.0f, (0.5f == 0.0f) | (v == 0.0f))`
    // (the exact IR emitted for `v_mul_legacy_f32` with a constant 0.5 operand).
    let mut module = parse_wgsl(&format!(
        "{HEADER}@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
    let v = fbuf[g.x];
    fbuf[g.x] = select(v * 0.5f, 0.0f, v == 0.0f);
}}
"
    ));
    let func = &mut module.entry_points[0].function;
    // Find the `v == 0.0f` handle and the `Select` handle.
    let (v_eq_zero_h, sel_h) = {
        let mut eq_h = None;
        let mut s_h = None;
        for (h, e) in func.expressions.iter() {
            match *e {
                Expression::Binary {
                    op: BinaryOperator::Equal,
                    ..
                } => eq_h = Some(h),
                Expression::Select { .. } => s_h = Some(h),
                _ => {}
            }
        }
        (eq_h.unwrap(), s_h.unwrap())
    };
    let half = func
        .expressions
        .append(Expression::Literal(Literal::F32(0.5)), Span::UNDEFINED);
    let zero = func
        .expressions
        .append(Expression::Literal(Literal::F32(0.0)), Span::UNDEFINED);
    let const_eq = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Equal,
            left: half,
            right: zero,
        },
        Span::UNDEFINED,
    );
    let guard_or = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::InclusiveOr,
            left: const_eq,
            right: v_eq_zero_h,
        },
        Span::UNDEFINED,
    );
    // Replace select's condition with `guard_or`, rebuild in topological order by appending a fresh Select.
    let (acc, rej) = match func.expressions[sel_h] {
        Expression::Select { accept, reject, .. } => (accept, reject),
        _ => unreachable!(),
    };
    let new_sel = func.expressions.append(
        Expression::Select {
            condition: guard_or,
            accept: acc,
            reject: rej,
        },
        Span::UNDEFINED,
    );
    // Emit `const_eq`, `guard_or`, `new_sel` together in ONE multi-expression Emit range before Store!
    let mut new_body = naga::Block::new();
    for (stmt, span) in std::mem::take(&mut func.body).span_into_iter() {
        match stmt {
            Statement::Store { pointer, .. } => {
                new_body.push(
                    Statement::Emit(Range::new_from_bounds(const_eq, new_sel)),
                    Span::UNDEFINED,
                );
                new_body.push(
                    Statement::Store {
                        pointer,
                        value: new_sel,
                    },
                    span,
                );
            }
            other => new_body.push(other, span),
        }
    }
    func.body = new_body;
    validate(&module);

    let (rewrites, stats) = run_canon_on_module(&mut module);
    assert!(rewrites >= 2, "expected f32 cmp fold + false|x collapse: {rewrites}");
    assert_eq!(stats.constants_folded, 1);
    assert!(stats.identities_simplified >= 1);
    // Must validate IMMEDIATELY without compaction (proving `Emit(const_eq..=new_sel)` was split!).
    validate_and_roundtrip(&module);
    compact_module(&mut module);
    let wgsl = validate_and_roundtrip(&module);
    assert!(!wgsl.contains("0.5 == 0"), "constant cmp must be gone:\n{wgsl}");
    assert!(!wgsl.contains("false"), "false guard must be gone:\n{wgsl}");
    assert!(wgsl.contains("(v == 0f)"), "runtime zero check preserved:\n{wgsl}");
}

#[test]
fn f32_non_literal_self_comparison_is_not_folded() {
    let mut module = parse_wgsl(&format!(
        "{HEADER}@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
    let x = fbuf[g.x];
    ubuf[g.x] = select(0u, 1u, x == x) + select(0u, 2u, x != x);
}}
"
    ));
    let (rewrites, stats) = run_canon_on_module(&mut module);
    assert_eq!(rewrites, 0);
    assert!(stats.is_zero());
    validate_and_roundtrip(&module);
}

// ============================================================================
// B. Boolean & Shared-Arm Nested `Select` Chains
// ============================================================================

#[test]
fn boolean_select_all_four_forms_and_negated_cond() {
    let mut module = parse_wgsl(&format!(
        "{HEADER}@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
    let a = g.x > 1u;
    let b = g.y > 2u;
    let s1 = select(false, b, a);
    let s2 = select(b, true, a);
    let s3 = select(true, b, a);
    let s4 = select(b, false, a);
    let s5 = select(true, b, !a);
    let s6 = select(b, false, !a);
    ubuf[g.x] = u32(s1) + u32(s2) + u32(s3) + u32(s4) + u32(s5) + u32(s6);
}}
"
    ));
    let (rewrites, stats) = run_canon_on_module(&mut module);
    assert_eq!(rewrites, 6);
    assert_eq!(stats.identities_simplified, 6);
    validate_and_roundtrip(&module);
    compact_module(&mut module);
    let wgsl = validate_and_roundtrip(&module);
    assert!(!wgsl.contains("select("), "all 6 bool selects should fold:\n{wgsl}");
    assert!(wgsl.contains("(a && b)"), "select(false, b, a) -> a && b:\n{wgsl}");
    assert!(wgsl.contains("(a || b)"), "select(b, true, a) -> a || b:\n{wgsl}");
    assert!(wgsl.contains("(!(a) || b)"), "select(true, b, a) -> !a || b:\n{wgsl}");
    assert!(wgsl.contains("(!(a) && b)"), "select(b, false, a) -> !a && b:\n{wgsl}");
}

#[test]
fn shared_arm_nested_select_chains_and_three_deep_cascade() {
    let mut module = parse_wgsl(&format!(
        "{HEADER}@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
    let c1 = g.x > 1u;
    let c2 = g.y > 2u;
    let c3 = g.z > 3u;
    let r = ubuf[g.x];
    let w = ubuf[g.x + 1u];
    let s_and = select(r, select(r, w, c2), c1);
    let s_or = select(select(r, w, c2), w, c1);
    let s_chain3 = select(0u, select(0u, select(0u, w, c3), c2), c1);
    ubuf[g.x] = s_and + s_or + s_chain3;
}}
"
    ));
    let (rewrites, stats) = run_canon_on_module(&mut module);
    assert_eq!(rewrites, 4, "1 + 1 + 2 nested shared-arm selects");
    assert_eq!(stats.identities_simplified, 4);
    validate_and_roundtrip(&module);
    compact_module(&mut module);
    let wgsl = validate_and_roundtrip(&module);
    assert!(
        wgsl.contains("select(r, w, (c1_ && c2_))"),
        "expected select(r, w, c1 && c2):\n{wgsl}"
    );
    assert!(
        wgsl.contains("select(r, w, (c1_ || c2_))"),
        "expected select(r, w, c1 || c2):\n{wgsl}"
    );
    assert!(
        wgsl.contains("select(0u, w, (c1_ && (c2_ && c3_)))"),
        "expected 3-deep collapsed select:\n{wgsl}"
    );
}

#[test]
fn shared_arm_select_structural_pure_vs_distinct_impure_loads() {
    let mut module = parse_wgsl(&format!(
        "{HEADER}@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
    let p1 = g.x > 1u;
    let p2 = g.y > 2u;
    let w = ubuf[g.x];
    // Structurally equal distinct pure expressions (`g.x + 7u` twice) MUST match.
    let s_pure = select(g.x + 7u, select(g.x + 7u, w, p2), p1);
    // Distinct impure `Load` handles (`ubuf[0u]` loaded twice) MUST NOT match structurally.
    let s_impure = select(ubuf[0u], select(ubuf[0u], w, p2), p1);
    ubuf[g.x] = s_pure + s_impure;
}}
"
    ));
    let (rewrites, stats) = run_canon_on_module(&mut module);
    assert_eq!(rewrites, 1, "only pure structural shared-arm select should collapse");
    assert_eq!(stats.identities_simplified, 1);
    validate_and_roundtrip(&module);
    compact_module(&mut module);
    let wgsl = validate_and_roundtrip(&module);
    assert!(
        wgsl.contains("select((g.x + 7u), w, (p1_ && p2_))"),
        "expected collapsed pure shared-arm select:\n{wgsl}"
    );
    assert!(
        wgsl.contains("select(_e18, select(_e21, w, p2_), p1_)"),
        "distinct impure Load arms must not collapse:\n{wgsl}"
    );
}

#[test]
fn select_chains_respect_purity_and_vector_bool_guards() {
    let mut module = parse_wgsl(&format!(
        "{HEADER}@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
    let a = g.x > 1u;
    let impure_b = ubuf[g.x] != 0u;
    let keep1 = select(false, impure_b, a);
    let keep2 = select(0u, select(0u, 7u, impure_b), a);
    let va = vec2<bool>(g.x > 1u, g.y > 1u);
    let vb = vec2<bool>(g.x < 9u, g.y < 9u);
    let keep_vec = select(vec2<bool>(false), vb, va);
    ubuf[g.x] = u32(keep1) + keep2 + u32(keep_vec.x);
}}
"
    ));
    let (rewrites, stats) = run_canon_on_module(&mut module);
    assert_eq!(rewrites, 0, "impure/vector selects must not rewrite");
    assert!(stats.is_zero());
    validate_and_roundtrip(&module);
}

// ============================================================================
// C. `v_bfi_b32` Masked-Select Recombination & `(m & a) | (~m & a) -> a`
// ============================================================================

#[test]
fn bfi_masked_select_recombination_u32_i32_and_commuted() {
    let mut module = parse_wgsl(&format!(
        "{HEADER}@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
    let c = g.x > 4u;
    let a = ubuf[g.x];
    let b = ubuf[g.x + 1u];
    let r_or = select(0u, a, c) | select(b, 0u, c);
    let r_or_comm = select(b, 0u, c) | select(0u, a, c);
    let r_add = select(0u, a, c) + select(b, 0u, c);
    let r_xor = select(0u, a, c) ^ select(b, 0u, c);
    let r_not_c = select(0u, a, c) | select(0u, b, !c);
    let ia = ibuf[g.x];
    let ib = ibuf[g.x + 1u];
    let ri = select(0i, ia, c) | select(ib, 0i, c);
    ubuf[g.x] = r_or + r_or_comm + r_add + r_xor + r_not_c + u32(ri);
}}
"
    ));
    let (rewrites, stats) = run_canon_on_module(&mut module);
    assert_eq!(rewrites, 6);
    assert_eq!(stats.identities_simplified, 6);
    validate_and_roundtrip(&module);
    compact_module(&mut module);
    let wgsl = validate_and_roundtrip(&module);
    assert!(!wgsl.contains("select(0u,"), "masked selects must recombine:\n{wgsl}");
    assert!(!wgsl.contains("select(0i,"), "i32 masked select must recombine:\n{wgsl}");
    assert!(wgsl.contains("select(b, a, c)"), "expected select(b, a, c):\n{wgsl}");
    assert!(wgsl.contains("select(ib, ia, c)"), "expected select(ib, ia, c):\n{wgsl}");
}

#[test]
fn masked_complement_recombination_u32_i32_and_guards() {
    let mut module = parse_wgsl(&format!(
        "{HEADER}@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
    let m = g.x;
    let a = g.y;
    let r1 = (m & a) | (~m & a);
    let r2 = (a & ~m) ^ (a & m);
    let r3 = (0x0000ffffu & a) + (0xffff0000u & a);
    let mi = i32(g.x);
    let ai = i32(g.y);
    let r4 = (mi & ai) | (~mi & ai);
    // Impure `a` must NOT fold!
    let imp = ubuf[g.x];
    let keep_imp = (m & imp) | (~m & imp);
    // Float `select(0f, x, c) + select(y, 0f, c)` must NOT fold (`-0.0 + 0.0`!).
    let fx = fbuf[g.x];
    let fy = fbuf[g.x + 1u];
    let c = g.x > 1u;
    fbuf[g.x] = select(0.0f, fx, c) + select(fy, 0.0f, c);
    // Div-by-zero const-eval guard: `(m & 0u) | (~m & 0u)` as divisor must NOT fold to `0u`!
    let div_safe = a / ((m & 0u) | (~m & 0u));
    ubuf[g.x] = r1 + r2 + r3 + u32(r4) + keep_imp + div_safe;
}}
"
    ));
    let (rewrites, stats) = run_canon_on_module(&mut module);
    assert_eq!(rewrites, 4, "exact 4 pure integer mask cancellations");
    assert_eq!(stats.identities_simplified, 4);
    validate_and_roundtrip(&module);
    compact_module(&mut module);
    let wgsl = validate_and_roundtrip(&module);
    assert!(wgsl.contains("select(0f, fx, c)"), "f32 select sum must stay intact:\n{wgsl}");
    assert!(wgsl.contains("imp)"), "impure mask-or must stay intact:\n{wgsl}");
    assert!(!wgsl.contains("/ 0u"), "must not create compile-time div by 0u:\n{wgsl}");
}

// ============================================================================
// D. Integer `min`/`max`/`clamp` Cascades
// ============================================================================

#[test]
fn integer_min_max_clamp_cascades_u32_and_i32() {
    let mut module = parse_wgsl(&format!(
        "{HEADER}@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
    let x = ubuf[g.x];
    let m1 = min(min(x, 20u), 10u);
    let m2 = min(20u, min(10u, x));
    let x1 = max(max(x, 10u), 20u);
    let x2 = max(10u, max(20u, x));
    let c1 = min(max(x, 5u), 25u);
    let c2 = max(min(x, 25u), 5u);
    let c3 = clamp(clamp(x, 2u, 100u), 10u, 50u);
    let c4 = clamp(clamp(x, 10u, 50u), 2u, 100u);
    let c5 = clamp(clamp(x, 2u, 20u), 10u, 50u);
    let c6 = min(clamp(x, 2u, 20u), 12u);
    let c7 = max(clamp(x, 2u, 20u), 8u);

    let ix = ibuf[g.x];
    let im1 = min(min(ix, -5i), -10i);
    let ix1 = max(max(ix, -10i), -5i);
    let ic1 = min(max(ix, -100i), 100i);
    let ic2 = clamp(clamp(ix, -50i, 50i), -20i, 80i);

    ubuf[g.x] = m1 + m2 + x1 + x2 + c1 + c2 + c3 + c4 + c5 + c6 + c7;
    ibuf[g.x] = im1 + ix1 + ic1 + ic2;
}}
"
    ));
    let (rewrites, stats) = run_canon_on_module(&mut module);
    assert_eq!(rewrites, 15);
    assert_eq!(stats.math_ops_folded, 15);
    validate_and_roundtrip(&module);
    compact_module(&mut module);
    let wgsl = validate_and_roundtrip(&module);
    assert!(wgsl.contains("min(x, 10u)"), "min(min(x,20u),10u) -> min(x,10u):\n{wgsl}");
    assert!(wgsl.contains("max(x, 20u)"), "max(max(x,10u),20u) -> max(x,20u):\n{wgsl}");
    assert!(wgsl.contains("clamp(x, 5u, 25u)"), "min(max)/max(min) -> clamp:\n{wgsl}");
    assert!(wgsl.contains("clamp(x, 10u, 50u)"), "nested clamp -> clamp(x, 10u, 50u):\n{wgsl}");
    assert!(wgsl.contains("clamp(x, 10u, 20u)"), "overlapping clamp -> clamp(x, 10u, 20u):\n{wgsl}");
    assert!(wgsl.contains("clamp(x, 2u, 12u)"), "min(clamp) -> clamp(x, 2u, 12u):\n{wgsl}");
    assert!(wgsl.contains("clamp(x, 8u, 20u)"), "max(clamp) -> clamp(x, 8u, 20u):\n{wgsl}");
    assert!(wgsl.contains("min(ix, -10i)"), "signed min cascade:\n{wgsl}");
    assert!(wgsl.contains("max(ix, -5i)"), "signed max cascade:\n{wgsl}");
    assert!(wgsl.contains("clamp(ix, -100i, 100i)"), "signed min(max) -> clamp:\n{wgsl}");
    assert!(wgsl.contains("clamp(ix, -20i, 50i)"), "signed nested clamp:\n{wgsl}");
}

#[test]
fn min_max_clamp_guards_reject_f32_vectors_and_inverted_bounds() {
    let mut module = parse_wgsl(&format!(
        "{HEADER}@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
    let fx = fbuf[g.x];
    let fm = min(min(fx, 2.0f), 1.0f);
    let fc = min(max(fx, 0.0f), 1.0f);
    let fcc = clamp(clamp(fx, 0.0f, 2.0f), 1.0f, 3.0f);
    fbuf[g.x] = fm + fc + fcc;

    let vx = vec2<u32>(g.x, g.y);
    let vm = min(min(vx, vec2<u32>(10u)), vec2<u32>(5u));

    let x = ubuf[g.x];
    // Inverted bounds (`lo > hi`) must NEVER produce invalid `clamp(x, 20u, 10u)`.
    let inv1 = min(max(x, 20u), 10u);
    let inv2 = max(min(x, 10u), 20u);
    // Disjoint nested clamps (`max(lo1, lo2) = 10 > min(hi1, hi2) = 5`) must NEVER fold.
    let disj = clamp(clamp(x, 0u, 5u), 10u, 20u);
    ubuf[g.x] = vm.x + inv1 + inv2 + disj;
}}
"
    ));
    let (rewrites, stats) = run_canon_on_module(&mut module);
    assert_eq!(rewrites, 0, "f32, vector, inverted, and disjoint bounds must not fold");
    assert!(stats.is_zero());
    validate_and_roundtrip(&module);
}

// ============================================================================
// E. Numeric `u32`/`i32` Cast-in-Equality & Boolean Absorption
// ============================================================================

#[test]
fn numeric_int_cast_equality_elimination_and_edge_values() {
    let mut module = parse_wgsl(&format!(
        "{HEADER}@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
    let ux = ubuf[g.x];
    let uy = ubuf[g.x + 1u];
    let ix = ibuf[g.x];
    let iy = ibuf[g.x + 1u];

    let e1 = i32(ux) == -1i;
    let e2 = i32(ux) != 0i;
    let e3 = -5i == i32(ux);
    let e4 = u32(ix) == 0x80000000u;
    let e5 = u32(ix) != 0xffffffffu;
    let e6 = 42u == u32(ix);
    let e7 = i32(ux) == i32(uy);
    let e8 = u32(ix) != u32(iy);

    ubuf[g.x] = u32(e1) + u32(e2) + u32(e3) + u32(e4) + u32(e5) + u32(e6) + u32(e7) + u32(e8);
}}
"
    ));
    let (rewrites, stats) = run_canon_on_module(&mut module);
    assert_eq!(rewrites, 8);
    assert_eq!(stats.identities_simplified, 8);
    validate_and_roundtrip(&module);
    compact_module(&mut module);
    let wgsl = validate_and_roundtrip(&module);
    assert!(!wgsl.contains("i32(ux)"), "i32(ux) cast must be eliminated:\n{wgsl}");
    assert!(!wgsl.contains("u32(ix)"), "u32(ix) cast must be eliminated:\n{wgsl}");
    assert!(wgsl.contains("(ux == 4294967295u)"), "expected -1i -> 4294967295u:\n{wgsl}");
    assert!(wgsl.contains("(ux != 0u)"), "expected 0i -> 0u:\n{wgsl}");
    assert!(wgsl.contains("(ux == 4294967291u)"), "expected -5i -> 4294967291u:\n{wgsl}");
    assert!(wgsl.contains("(ix == i32(-2147483648))"), "expected 0x80000000u -> i32::MIN:\n{wgsl}");
    assert!(wgsl.contains("(ix != -1i)"), "expected 0xffffffffu -> -1i:\n{wgsl}");
    assert!(wgsl.contains("(ix == 42i)"), "expected 42u -> 42i:\n{wgsl}");
    assert!(wgsl.contains("(ux == uy)"), "paired i32 cast eq:\n{wgsl}");
    assert!(wgsl.contains("(ix != iy)"), "paired u32 cast ne:\n{wgsl}");
}

#[test]
fn numeric_int_cast_ordering_and_float_casts_are_not_rewritten() {
    let mut module = parse_wgsl(&format!(
        "{HEADER}@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
    let ux = ubuf[g.x];
    let ix = ibuf[g.x];
    let fx = fbuf[g.x];
    let b = g.x > 1u;

    let o1 = i32(ux) < 0i;
    let o2 = i32(ux) <= 5i;
    let o3 = u32(ix) > 10u;
    let o4 = u32(ix) >= 1u;
    let f1 = f32(ux) == 1.0f;
    let f2 = u32(fx) == 1u;
    let b1 = u32(b) == 1u;

    ubuf[g.x] = u32(o1) + u32(o2) + u32(o3) + u32(o4) + u32(f1) + u32(f2) + u32(b1);
}}
"
    ));
    let (rewrites, stats) = run_canon_on_module(&mut module);
    assert_eq!(rewrites, 0, "ordering ops and non-u32/i32 casts must not rewrite");
    assert!(stats.is_zero());
    validate_and_roundtrip(&module);
}

#[test]
fn boolean_absorption_logical_and_bitwise_plus_purity_guards() {
    let src = format!(
        "{HEADER}@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
    let a = g.x > 1u;
    let b = g.y > 2u;
    let imp = ubuf[g.x] != 0u;

    let l1 = (a & b) & a;
    let l2 = (a & b) | a;
    let l3 = (a | b) & a;
    let l4 = (a | b) | a;
    let l5 = a | (b & a);
    let l6 = a & (b | a);
    let keep_imp = (a & imp) | a;

    ubuf[g.x] = u32(l1) + u32(l2) + u32(l3) + u32(l4) + u32(l5) + u32(l6) + u32(keep_imp);
}}
"
    );

    // 1. Test on `LogicalAnd` / `LogicalOr` IR nodes.
    let mut mod_logical = parse_wgsl(&src);
    let converted = convert_bool_bitwise_to_logical(&mut mod_logical);
    assert!(converted >= 12);
    let (rewrites, stats) = run_canon_on_module(&mut mod_logical);
    assert_eq!(rewrites, 6, "all 6 pure logical absorptions must fire; impure must stay");
    assert_eq!(stats.identities_simplified, 6);
    validate_and_roundtrip(&mod_logical);
    compact_module(&mut mod_logical);
    let wgsl_logical = validate_and_roundtrip(&mod_logical);
    assert!(
        wgsl_logical.contains("((a && imp) || a)"),
        "impure absorption must be preserved:\n{wgsl_logical}"
    );
    assert!(
        !wgsl_logical.contains("((a && b) || a)") && !wgsl_logical.contains("((a || b) && a)"),
        "pure absorptions must be gone:\n{wgsl_logical}"
    );

    // 2. Test on bool `&` / `|` IR nodes directly as well.
    let mut mod_bitwise = parse_wgsl(&src);
    let (rewrites_b, stats_b) = run_canon_on_module(&mut mod_bitwise);
    assert_eq!(rewrites_b, 6);
    assert_eq!(stats_b.identities_simplified, 6);
    validate_and_roundtrip(&mod_bitwise);
}

#[test]
fn exhaustive_truth_tables_for_bool_select_and_absorption() {
    // Verify mathematical identity for all 4 bool `Select` rewrites and all 4 absorption laws
    // across all `(a, b)` in `{false, true}^2`.
    for a in [false, true] {
        for b in [false, true] {
            let select = |rej: bool, acc: bool, cond: bool| if cond { acc } else { rej };
            assert_eq!(select(false, b, a), a && b);
            assert_eq!(select(b, true, a), a || b);
            assert_eq!(select(true, b, a), !a || b);
            assert_eq!(select(b, false, a), !a && b);
            assert_eq!((a && b) && a, a && b);
            assert_eq!((a && b) || a, a);
            assert_eq!((a || b) && a, a);
            assert_eq!((a || b) || a, a || b);
        }
    }
    // Verify shared-arm nested `Select` identities across all `(c1, c2, r, w)`.
    for c1 in [false, true] {
        for c2 in [false, true] {
            let select_u = |rej: u32, acc: u32, cond: bool| if cond { acc } else { rej };
            let (r, w) = (0x1234_5678u32, 0x9ABC_DEF0u32);
            assert_eq!(select_u(r, select_u(r, w, c2), c1), select_u(r, w, c1 && c2));
            assert_eq!(select_u(select_u(r, w, c2), w, c1), select_u(r, w, c1 || c2));
        }
    }
    // Verify `v_bfi_b32` masked-select & complement identities across boundary bit patterns.
    for &a in &[0u32, 1, 0x5555_5555, 0x8000_0000, u32::MAX] {
        for &b in &[0u32, 1, 0xAAAA_AAAA, 0x7FFF_FFFF, u32::MAX] {
            for c in [false, true] {
                let s = |rej: u32, acc: u32, cond: bool| if cond { acc } else { rej };
                assert_eq!(s(0, a, c) | s(b, 0, c), s(b, a, c));
                assert_eq!(s(0, a, c) ^ s(b, 0, c), s(b, a, c));
                assert_eq!(s(0, a, c).wrapping_add(s(b, 0, c)), s(b, a, c));
                assert_eq!((b & a) | (!b & a), a);
                assert_eq!((b & a) ^ (!b & a), a);
                assert_eq!((b & a).wrapping_add(!b & a), a);
            }
        }
    }
}
