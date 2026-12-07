//! Unit tests for generalized branchless if-conversion (`if_convert`).
//!
//! Every test validates strict WGSL lexical-scope dominance, full `naga::valid::Validator`
//! validation, WGSL emission, and WGSL re-parse + re-validation round-trip.

use naga::back::wgsl::WriterFlags;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{
    Block, Expression, Function, Handle, Literal, LocalVariable, Module, Range, Scalar, ScalarKind,
    Span, Statement, Type, TypeInner,
};

use super::if_convert::convert_small_pure_ifs_to_select;
use super::{
    ModuleContext, compute_func_barrier_or_uniform_flags, compute_pure_const_helpers,
    validate_module_expression_scopes,
};

fn validate_and_emit(module: &Module) -> String {
    validate_module_expression_scopes(module).expect("lexical scope dominance must hold");
    let info = Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(module)
        .unwrap_or_else(|e| panic!("naga validation failed: {e:?}"));
    let wgsl =
        naga::back::wgsl::write_string(module, &info, WriterFlags::empty()).expect("WGSL emit");
    let reparsed = naga::front::wgsl::parse_str(&wgsl)
        .unwrap_or_else(|e| panic!("re-parse failed:\n{}\n{wgsl}", e.emit_to_string(&wgsl)));
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&reparsed)
        .unwrap_or_else(|e| panic!("re-validation failed: {e:?}\n{wgsl}"));
    wgsl
}

fn run_on_entry_point_module(module: &mut Module) -> (usize, String) {
    validate_and_emit(module);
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

    let converted = {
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
        convert_small_pure_ifs_to_select(&ctx, &mut module.entry_points[0].function)
    };
    let wgsl = validate_and_emit(module);
    (converted, wgsl)
}

fn run_wgsl(src: &str) -> (usize, Module, String) {
    let mut module = naga::front::wgsl::parse_str(src)
        .unwrap_or_else(|e| panic!("parse failed:\n{}", e.emit_to_string(src)));
    let (converted, wgsl) = run_on_entry_point_module(&mut module);
    (converted, module, wgsl)
}

fn count_ifs_in_block(block: &Block) -> usize {
    let mut count = 0;
    for stmt in block.iter() {
        match stmt {
            Statement::If { accept, reject, .. } => {
                count += 1 + count_ifs_in_block(accept) + count_ifs_in_block(reject);
            }
            Statement::Block(inner) => count += count_ifs_in_block(inner),
            Statement::Switch { cases, .. } => {
                for c in cases {
                    count += count_ifs_in_block(&c.body);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                count += count_ifs_in_block(body) + count_ifs_in_block(continuing);
            }
            _ => {}
        }
    }
    count
}

fn count_selects_in_func(func: &Function) -> usize {
    func.expressions
        .iter()
        .filter(|(_, e)| matches!(e, Expression::Select { .. }))
        .count()
}

// ============================================================================
// Positive Conversion Tests
// ============================================================================

#[test]
fn f32_diamond_preserves_nan_and_neg_zero() {
    // Runtime bitcasts can carry NaN payloads and -0.0; WGSL `select(reject, accept, cond)`
    // is 100% IEEE-754 bit-exact without canonicalizing floats.
    let src = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<u32, 8>;

@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) lid: u32) {
    let nan_or_val: f32 = bitcast<f32>(buf[0]);
    let neg_zero_or_val: f32 = bitcast<f32>(buf[1]);
    var out_f: f32 = 0.0;
    if (lid == 0u) {
        out_f = nan_or_val;
    } else {
        out_f = neg_zero_or_val;
    }
    buf[2] = bitcast<u32>(out_f);
}
"#;
    let (converted, module, wgsl) = run_wgsl(src);
    assert_eq!(converted, 1);
    assert_eq!(count_ifs_in_block(&module.entry_points[0].function.body), 0);
    assert_eq!(count_selects_in_func(&module.entry_points[0].function), 1);
    assert!(wgsl.contains("select("), "expected select in WGSL:\n{wgsl}");
    assert!(!wgsl.contains("if ("), "expected no if in WGSL:\n{wgsl}");
}

#[test]
fn f32_pure_alu_diamond_converted() {
    let src = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<f32, 8>;

@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) lid: u32) {
    let a = buf[0];
    let b = buf[1];
    var res: f32 = 0.0;
    if (lid > 0u) {
        res = a * 2.0 + 1.0;
    } else {
        res = b - 3.0;
    }
    buf[2] = res;
}
"#;
    let (converted, module, wgsl) = run_wgsl(src);
    assert_eq!(converted, 1);
    assert_eq!(count_ifs_in_block(&module.entry_points[0].function.body), 0);
    assert_eq!(count_selects_in_func(&module.entry_points[0].function), 1);
    assert!(wgsl.contains("select("), "{wgsl}");
}

#[test]
fn vec4_f32_and_other_vector_scalar_types_converted() {
    let src = r#"
@group(0) @binding(0) var<storage, read_write> fbuf: array<vec4<f32>, 4>;
@group(0) @binding(1) var<storage, read_write> ubuf: array<vec2<u32>, 4>;
@group(0) @binding(2) var<storage, read_write> ibuf: array<vec3<i32>, 4>;

@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) lid: u32) {
    let fa = fbuf[0];
    let fb = fbuf[1];
    var fv: vec4<f32>;
    if (lid == 0u) {
        fv = fa * 2.0 + vec4<f32>(1.0);
    } else {
        fv = fb.wzyx;
    }
    fbuf[2] = fv;

    let ua = ubuf[0];
    let ub = ubuf[1];
    var uv: vec2<u32>;
    if (lid == 1u) {
        uv = ua + vec2<u32>(1u, 2u);
    } else {
        uv = ub ^ vec2<u32>(3u, 4u);
    }
    ubuf[2] = uv;

    let ia = ibuf[0];
    let ib = ibuf[1];
    var iv: vec3<i32>;
    if (lid == 2u) {
        iv = -ia;
    } else {
        iv = ib + vec3<i32>(1, 2, 3);
    }
    ibuf[2] = iv;

    var bv: vec2<bool>;
    if (lid == 3u) {
        bv = vec2<bool>(true, false);
    } else {
        bv = vec2<bool>(false, true);
    }
    if (all(bv)) {
        uv = vec2<u32>(9u, 9u);
    }
    ubuf[3] = uv;
}
"#;
    let (converted, module, wgsl) = run_wgsl(src);
    assert_eq!(converted, 5);
    assert_eq!(count_ifs_in_block(&module.entry_points[0].function.body), 0);
    assert_eq!(count_selects_in_func(&module.entry_points[0].function), 5);
    assert!(!wgsl.contains("if ("), "{wgsl}");
}

#[test]
fn one_sided_predicated_if_with_pure_alu_converted() {
    let src = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<u32, 8>;

@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) lid: u32) {
    let a = buf[0];
    var lv: u32 = buf[1];
    if (lid > 0u) {
        lv = a + 1u;
    }
    // Self-updating 1-sided predicated If (reads pre-If lv before storing).
    if (lid > 2u) {
        lv = lv + 5u;
    }
    // Else-only 1-sided predicated If.
    if (lid > 4u) {
    } else {
        lv = lv ^ 7u;
    }
    buf[2] = lv;
}
"#;
    let (converted, module, wgsl) = run_wgsl(src);
    assert_eq!(converted, 3);
    assert_eq!(count_ifs_in_block(&module.entry_points[0].function.body), 0);
    assert_eq!(count_selects_in_func(&module.entry_points[0].function), 3);
    assert!(!wgsl.contains("if ("), "{wgsl}");
}

#[test]
fn two_local_small_pure_alu_diamond_and_asymmetric_arms_converted() {
    let src = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<u32, 8>;

@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) lid: u32) {
    let a = buf[0];
    let b = buf[1];
    var x: u32 = 10u;
    var y: u32 = 20u;

    // 2-sided 2-local diamond with pure ALU.
    if (lid == 0u) {
        x = a + 1u;
        y = b * 2u;
    } else {
        x = a ^ 3u;
        y = b - 1u;
    }

    // Asymmetric 2-local diamond: accept writes x, reject writes y.
    if (lid == 1u) {
        x = y + 4u;
    } else {
        y = x + 5u;
    }

    buf[2] = x;
    buf[3] = y;
}
"#;
    let (converted, module, wgsl) = run_wgsl(src);
    assert_eq!(converted, 2);
    assert_eq!(count_ifs_in_block(&module.entry_points[0].function.body), 0);
    assert_eq!(count_selects_in_func(&module.entry_points[0].function), 4);
    assert!(!wgsl.contains("if ("), "{wgsl}");
}

#[test]
fn nested_small_pure_ifs_collapse_bottom_up() {
    let src = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<u32, 8>;

@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) lid: u32) {
    let a = buf[0];
    let b = buf[1];
    var lv: u32 = 0u;
    if (lid > 0u) {
        if (lid > 1u) {
            lv = a;
        } else {
            lv = b;
        }
    }
    buf[2] = lv;
}
"#;
    let (converted, module, wgsl) = run_wgsl(src);
    assert_eq!(converted, 2);
    assert_eq!(count_ifs_in_block(&module.entry_points[0].function.body), 0);
    assert_eq!(count_selects_in_func(&module.entry_points[0].function), 2);
    assert!(!wgsl.contains("if ("), "{wgsl}");
}

#[test]
fn safe_total_math_and_runtime_casts_converted() {
    let src = r#"
@group(0) @binding(0) var<storage, read_write> fbuf: array<f32, 8>;
@group(0) @binding(1) var<storage, read_write> ubuf: array<u32, 8>;

@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) lid: u32) {
    let a = fbuf[0];
    let b = fbuf[1];
    let c = fbuf[2];
    let u = ubuf[0];
    var res: f32 = 0.0;
    if (lid > 0u) {
        res = clamp(fma(a, b, c), 0.0, 1.0);
    } else {
        res = floor(abs(bitcast<f32>(u)));
    }
    fbuf[3] = res;
}
"#;
    let (converted, module, wgsl) = run_wgsl(src);
    assert_eq!(converted, 1);
    assert_eq!(count_ifs_in_block(&module.entry_points[0].function.body), 0);
    assert_eq!(count_selects_in_func(&module.entry_points[0].function), 1);
    assert!(wgsl.contains("select("), "{wgsl}");
}

#[test]
fn identical_arm_values_skip_redundant_select() {
    let src = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<u32, 4>;

@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) lid: u32) {
    let a = buf[0];
    var lv: u32 = 0u;
    if (lid == 0u) {
        lv = a;
    } else {
        lv = a;
    }
    buf[1] = lv;
}
"#;
    let (converted, module, _wgsl) = run_wgsl(src);
    assert_eq!(converted, 1);
    assert_eq!(count_ifs_in_block(&module.entry_points[0].function.body), 0);
    assert_eq!(count_selects_in_func(&module.entry_points[0].function), 0);
}

#[test]
fn exact_four_emit_boundary_is_converted() {
    let src = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<u32, 4>;

@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) lid: u32) {
    let a = buf[0];
    var lv: u32 = 0u;
    if (lid > 0u) {
        let t1 = a + 1u;
        let t2 = t1 * 2u;
        let t3 = t2 ^ 3u;
        let t4 = t3 | 4u;
        lv = t4;
    }
    buf[1] = lv;
}
"#;
    let (converted, module, _wgsl) = run_wgsl(src);
    assert_eq!(converted, 1);
    assert_eq!(count_ifs_in_block(&module.entry_points[0].function.body), 0);
}

// ============================================================================
// Negative / Soundness Guard Tests (MUST NOT Convert)
// ============================================================================

#[test]
fn div_mod_and_shifts_not_converted() {
    let src = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<u32, 8>;

@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) lid: u32) {
    let a = buf[0];
    let d = buf[1];
    var lv: u32 = 0u;
    if (d != 0u) {
        lv = a / d;
    }
    if (d != 0u) {
        lv = a % d;
    }
    if (d < 32u) {
        lv = a << d;
    }
    if (d < 32u) {
        lv = a >> d;
    }
    buf[2] = lv + lid;
}
"#;
    let (converted, module, _wgsl) = run_wgsl(src);
    assert_eq!(converted, 0);
    assert_eq!(count_ifs_in_block(&module.entry_points[0].function.body), 4);
}

#[test]
fn image_sample_not_converted() {
    let src = r#"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<storage, read_write> buf: array<vec4<f32>, 4>;

@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) lid: u32) {
    var col: vec4<f32>;
    if (lid == 0u) {
        col = textureSampleLevel(tex, samp, vec2<f32>(0.5, 0.5), 0.0);
    }
    buf[0] = col;
}
"#;
    let (converted, module, _wgsl) = run_wgsl(src);
    assert_eq!(converted, 0);
    assert_eq!(count_ifs_in_block(&module.entry_points[0].function.body), 1);
}

#[test]
fn global_variable_loads_not_converted() {
    let src = r#"
struct Params {
    scale: u32,
}
@group(0) @binding(0) var<storage, read_write> buf: array<u32, 4>;
@group(0) @binding(1) var<uniform> params: Params;
var<workgroup> shared_val: u32;

@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) lid: u32) {
    var lv: u32 = 0u;
    if (lid < 4u) {
        lv = buf[lid];
    }
    if (lid == 0u) {
        lv = params.scale;
    }
    if (lid == 1u) {
        lv = shared_val;
    }
    buf[0] = lv;
}
"#;
    let (converted, module, _wgsl) = run_wgsl(src);
    assert_eq!(converted, 0);
    assert_eq!(count_ifs_in_block(&module.entry_points[0].function.body), 3);
}

#[test]
fn control_barrier_not_converted() {
    let src = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<u32, 4>;

@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) lid: u32) {
    let a = buf[0];
    var lv: u32 = 0u;
    if (lid == 0u) {
        workgroupBarrier();
        lv = a;
    }
    buf[1] = lv;
}
"#;
    let (converted, module, _wgsl) = run_wgsl(src);
    assert_eq!(converted, 0);
    assert_eq!(count_ifs_in_block(&module.entry_points[0].function.body), 1);
}

#[test]
fn more_than_four_emits_not_converted() {
    let src = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<u32, 4>;

@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) lid: u32) {
    let a = buf[0];
    var lv: u32 = 0u;
    if (lid > 0u) {
        let t1 = a + 1u;
        let t2 = t1 * 2u;
        let t3 = t2 ^ 3u;
        let t4 = t3 | 4u;
        let t5 = t4 + 5u;
        lv = t5;
    }
    buf[1] = lv;
}
"#;
    let (converted, module, _wgsl) = run_wgsl(src);
    assert_eq!(converted, 0);
    assert_eq!(count_ifs_in_block(&module.entry_points[0].function.body), 1);
}

#[test]
fn escaped_local_not_converted() {
    let src = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<u32, 4>;

fn bump(p: ptr<function, u32>) {
    *p = *p + 1u;
}

@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) lid: u32) {
    let a = buf[0];
    var lv: u32 = 0u;
    bump(&lv);
    if (lid > 0u) {
        lv = a + 1u;
    }
    buf[1] = lv;
}
"#;
    let (converted, module, _wgsl) = run_wgsl(src);
    assert_eq!(converted, 0);
    assert_eq!(count_ifs_in_block(&module.entry_points[0].function.body), 1);
}

#[test]
fn read_after_write_in_same_arm_not_converted() {
    let src = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<u32, 4>;

@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) lid: u32) {
    let a = buf[0];
    var lv1: u32 = 1u;
    var lv2: u32 = 2u;
    if (lid > 0u) {
        lv1 = a + 1u;
        lv2 = lv1 + 2u;
    }
    buf[1] = lv1 + lv2;
}
"#;
    let (converted, module, _wgsl) = run_wgsl(src);
    assert_eq!(converted, 0);
    assert_eq!(count_ifs_in_block(&module.entry_points[0].function.body), 1);
}

#[test]
fn more_than_two_target_locals_or_partial_store_not_converted() {
    let src = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<u32, 4>;

@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) lid: u32) {
    let a = buf[0];
    var x: u32 = 0u;
    var y: u32 = 0u;
    var z: u32 = 0u;
    var v: vec4<f32>;

    // 3 distinct locals across both arms (> 2).
    if (lid == 0u) {
        x = a + 1u;
        y = a + 2u;
    } else {
        z = a + 3u;
    }

    // Partial component store (not whole-accessed local).
    if (lid == 1u) {
        v.x = 1.0;
    }

    buf[1] = x + y + z + u32(v.x);
}
"#;
    let (converted, module, _wgsl) = run_wgsl(src);
    assert_eq!(converted, 0);
    assert_eq!(count_ifs_in_block(&module.entry_points[0].function.body), 2);
}

#[test]
fn unsafe_math_const_cond_and_unsafe_const_float_bitcast_not_converted() {
    // 1. sqrt (domain-restricted) and const condition.
    let src = r#"
@group(0) @binding(0) var<storage, read_write> fbuf: array<f32, 4>;

@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) lid: u32) {
    let x = fbuf[0];
    var out_f: f32 = 0.0;
    if (x >= 0.0) {
        out_f = sqrt(x);
    }
    if (true) {
        out_f = x;
    } else {
        out_f = 1.0;
    }
    fbuf[1] = out_f + f32(lid);
}
"#;
    let (converted, module, _wgsl) = run_wgsl(src);
    assert_eq!(converted, 0);
    assert_eq!(count_ifs_in_block(&module.entry_points[0].function.body), 2);

    // 2. Raw Naga IR arm containing an unsafe const `bitcast<f32>(0x7fc00000u)` (NaN).
    //    Must NOT be hoisted/converted by `convert_small_pure_ifs_to_select`.
    let base_src = r#"
@group(0) @binding(0) var<storage, read_write> fbuf: array<f32, 4>;

@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) lid: u32) {
    fbuf[0] = f32(lid);
}
"#;
    let mut module = naga::front::wgsl::parse_str(base_src).expect("parse base");
    let f32_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Scalar(Scalar::F32),
        },
        Span::UNDEFINED,
    );
    let func = &mut module.entry_points[0].function;
    let lv = func.local_variables.append(
        LocalVariable {
            name: Some("lv".to_string()),
            ty: f32_ty,
            init: None,
        },
        Span::UNDEFINED,
    );
    let lid_arg = func
        .expressions
        .append(Expression::FunctionArgument(0), Span::UNDEFINED);
    let zero_u = func
        .expressions
        .append(Expression::Literal(Literal::U32(0)), Span::UNDEFINED);
    let cond = func.expressions.append(
        Expression::Binary {
            op: naga::BinaryOperator::Equal,
            left: lid_arg,
            right: zero_u,
        },
        Span::UNDEFINED,
    );
    let nan_bits = func.expressions.append(
        Expression::Literal(Literal::U32(0x7fc0_0000)),
        Span::UNDEFINED,
    );
    let bad_bitcast = func.expressions.append(
        Expression::As {
            expr: nan_bits,
            kind: ScalarKind::Float,
            convert: None,
        },
        Span::UNDEFINED,
    );
    let lv_ptr = func
        .expressions
        .append(Expression::LocalVariable(lv), Span::UNDEFINED);

    let mut accept = Block::new();
    accept.push(
        Statement::Emit(Range::new_from_bounds(bad_bitcast, bad_bitcast)),
        Span::UNDEFINED,
    );
    accept.push(
        Statement::Store {
            pointer: lv_ptr,
            value: bad_bitcast,
        },
        Span::UNDEFINED,
    );

    func.body.push(
        Statement::Emit(Range::new_from_bounds(cond, cond)),
        Span::UNDEFINED,
    );
    func.body.push(
        Statement::If {
            condition: cond,
            accept,
            reject: Block::new(),
        },
        Span::UNDEFINED,
    );

    let func_ret_types: Vec<Option<Handle<Type>>> = Vec::new();
    let pure_const_helpers = compute_pure_const_helpers(&module);
    let func_has_barrier_or_uniform_op = compute_func_barrier_or_uniform_flags(&module);
    let ctx = ModuleContext {
        types: &module.types,
        constants: &module.constants,
        overrides: &module.overrides,
        global_variables: &module.global_variables,
        func_ret_types: &func_ret_types,
        pure_const_helpers: &pure_const_helpers,
        func_has_barrier_or_uniform_op: &func_has_barrier_or_uniform_op,
        u32_ty: None,
        f32_ty: Some(f32_ty),
    };
    let converted = convert_small_pure_ifs_to_select(&ctx, &mut module.entry_points[0].function);
    assert_eq!(converted, 0);
    assert_eq!(count_ifs_in_block(&module.entry_points[0].function.body), 1);
    // Still passes Naga validation and lexical scope dominance.
    validate_module_expression_scopes(&module).expect("scope dominance");
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&module)
        .expect("naga validation");
}

#[test]
fn converts_ifs_nested_inside_loop_and_switch() {
    let src = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<u32, 8>;

@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) lid: u32) {
    let a = buf[0];
    var acc: u32 = 0u;
    var i: u32 = 0u;
    loop {
        if (i >= 4u) {
            break;
        }
        if ((i & 1u) == 0u) {
            acc = acc + a;
        }
        continuing {
            if (lid == 0u) {
                i = i + 1u;
            } else {
                i = i + 2u;
            }
        }
    }
    switch (lid) {
        case 0u: {
            if (a > 10u) {
                acc = acc ^ 1u;
            }
        }
        default: {}
    }
    buf[1] = acc;
}
"#;
    let (converted, module, _wgsl) = run_wgsl(src);
    // 3 pure Ifs converted (loop body, loop continuing, switch case); `if (i >= 4u) { break; }` preserved.
    assert_eq!(converted, 3);
    assert_eq!(count_ifs_in_block(&module.entry_points[0].function.body), 1);
    assert_eq!(count_selects_in_func(&module.entry_points[0].function), 3);
}

#[test]
fn call_atomic_control_transfers_and_derivative_not_converted() {
    let src = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<u32, 4>;
@group(0) @binding(1) var<storage, read_write> atom: atomic<u32>;

fn helper(x: u32) -> u32 {
    return x + 1u;
}

@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) lid: u32) {
    let a = buf[0];
    var lv: u32 = 0u;
    if (lid == 0u) {
        lv = helper(a);
    }
    if (lid == 1u) {
        lv = atomicAdd(&atom, 1u);
    }
    if (lid == 2u) {
        lv = a;
        return;
    }
    loop {
        if (lid == 3u) {
            lv = a;
            continue;
        }
        if (lid == 4u) {
            lv = a;
            break;
        }
        break;
    }
    buf[1] = lv;
}
"#;
    let (converted, module, _wgsl) = run_wgsl(src);
    assert_eq!(converted, 0);
    assert_eq!(count_ifs_in_block(&module.entry_points[0].function.body), 5);

    // Fragment shader: `discard` (Kill) and `dpdx` (Derivative) must NEVER be converted.
    let frag_src = r#"
@fragment
fn fs_main(@location(0) x: f32) -> @location(0) vec4<f32> {
    var out_v: f32 = x;
    if (x < 0.0) {
        discard;
    }
    if (x > 0.5) {
        out_v = dpdx(x);
    }
    return vec4<f32>(out_v, 0.0, 0.0, 1.0);
}
"#;
    let (frag_converted, frag_mod, _wgsl) = run_wgsl(frag_src);
    assert_eq!(frag_converted, 0);
    assert_eq!(
        count_ifs_in_block(&frag_mod.entry_points[0].function.body),
        2
    );
}
