//! Unit tests for Track S7:
//! - `post_bounds_cleanup.rs`: explicit-LOD-safe adjacent `If` merging (`SampleLevel::Zero`,
//!   `Exact`, `Gradient` merge; `SampleLevel::Auto`, `Bias`, barriers, derivatives, control
//!   transfers, and condition-mutating writes do NOT merge) + bounded 2-pass convergence
//!   (hoisting duplicate/loop-enclosed `max(arrayLength(&buf), k) - k` and forwarding/CSE across
//!   merged `If` arms).
//! - `tint_robust_clamps.rs`: struct-wrapped runtime-sized `AddressSpace::Storage` array clamp
//!   removal while strictly preserving fixed-size arrays, non-Storage arrays, cross-buffer clamps,
//!   and `pg6_ro_pack`.

use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{
    BinaryOperator, Block, Expression, Function, Handle, MathFunction, Module, SampleLevel, Scalar,
    Statement, Type, TypeInner,
};

use super::bounds_guard_opt::optimize_function_bounds_guards;
use super::post_bounds_cleanup::run_post_bounds_cleanup;
use super::{
    IrOptStats, ModuleContext, compute_func_barrier_or_uniform_flags, compute_pure_const_helpers,
    drop_tint_redundant_index_clamps, validate_module_expression_scopes,
};

const BASELINE_CAPABILITIES: Capabilities =
    Capabilities::SHADER_FLOAT16_IN_FLOAT32.union(Capabilities::CUBE_ARRAY_TEXTURES);

fn parse_wgsl(src: &str) -> Module {
    let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| {
        panic!(
            "input WGSL parse failed:\n{}\n\nSRC:\n{src}",
            e.emit_to_string(src)
        )
    });
    let mut validator = Validator::new(ValidationFlags::all(), BASELINE_CAPABILITIES);
    validator.validate(&module).unwrap_or_else(|e| {
        panic!(
            "input WGSL validation failed:\n{}\n\nSRC:\n{src}",
            e.emit_to_string(src)
        )
    });
    module
}

fn validate_scopes_and_roundtrip_wgsl(module: &Module) -> String {
    validate_module_expression_scopes(module)
        .unwrap_or_else(|err| panic!("validate_module_expression_scopes failed: {err}"));

    let mut validator = Validator::new(ValidationFlags::all(), BASELINE_CAPABILITIES);
    let info = validator
        .validate(module)
        .unwrap_or_else(|e| panic!("naga validation failed:\n{}", e.emit_to_string("")));
    let wgsl =
        naga::back::wgsl::write_string(module, &info, naga::back::wgsl::WriterFlags::empty())
            .expect("naga WGSL emission must succeed");
    let reparsed = naga::front::wgsl::parse_str(&wgsl).unwrap_or_else(|e| {
        panic!(
            "WGSL round-trip parse failed:\n{}\n\nWGSL:\n{wgsl}",
            e.emit_to_string(&wgsl)
        )
    });
    let mut revalidator = Validator::new(ValidationFlags::all(), BASELINE_CAPABILITIES);
    revalidator.validate(&reparsed).unwrap_or_else(|e| {
        panic!(
            "WGSL round-trip validation failed:\n{}\n\nWGSL:\n{wgsl}",
            e.emit_to_string(&wgsl)
        )
    });
    wgsl
}

fn run_cleanup_on_ep0(module: &mut Module) -> (usize, IrOptStats) {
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
    let mut stats = IrOptStats::default();
    let changes = run_post_bounds_cleanup(&ctx, &mut module.entry_points[0].function, &mut stats);
    (changes, stats)
}

fn run_bounds_and_cleanup_on_ep0(module: &mut Module) -> (usize, IrOptStats) {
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
    let mut stats = IrOptStats::default();
    optimize_function_bounds_guards(&ctx, &mut module.entry_points[0].function, &mut stats);
    let changes = run_post_bounds_cleanup(&ctx, &mut module.entry_points[0].function, &mut stats);
    (changes, stats)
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

fn count_expr_matches(func: &Function, pred: impl Fn(&Expression) -> bool) -> usize {
    func.expressions.iter().filter(|(_, e)| pred(e)).count()
}

/// Convert all `ImageSample { level: SampleLevel::Exact(_), .. }` in `func` to `SampleLevel::Zero`
/// so we directly exercise Naga's `SampleLevel::Zero` IR variant as well as `SampleLevel::Exact`.
fn force_sample_level_zero(func: &mut Function) {
    for (_, expr) in func.expressions.iter_mut() {
        if let Expression::ImageSample { level, .. } = expr {
            *level = SampleLevel::Zero;
        }
    }
}

#[test]
fn explicit_lod_sample_level_zero_and_exact_adjacent_ifs_merge() {
    let wgsl = r#"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<storage, read_write> out_buf: array<vec4<f32>>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(local_invocation_index) lid: u32) {
    let cond = lid < 8u;
    let uv = vec2<f32>(f32(lid) * 0.125, 0.5);
    var a: vec4<f32>;
    var b: vec4<f32>;
    if (cond) {
        a = textureSampleLevel(tex, samp, uv, 0.0);
    }
    if (cond) {
        b = textureSampleLevel(tex, samp, uv + vec2<f32>(0.25, 0.0), 0.0);
    }
    out_buf[0] = a + b;
}
"#;

    // 1. Direct `SampleLevel::Zero` IR variant.
    let mut mod_zero = parse_wgsl(wgsl);
    force_sample_level_zero(&mut mod_zero.entry_points[0].function);
    assert_eq!(count_ifs_in_block(&mod_zero.entry_points[0].function.body), 2);
    let (changes_z, stats_z) = run_cleanup_on_ep0(&mut mod_zero);
    assert!(changes_z > 0, "expected SampleLevel::Zero adjacent Ifs to merge");
    assert_eq!(stats_z.dead_branches_folded, 1);
    assert_eq!(count_ifs_in_block(&mod_zero.entry_points[0].function.body), 1);
    let out_wgsl_zero = validate_scopes_and_roundtrip_wgsl(&mod_zero);
    assert_eq!(out_wgsl_zero.matches("if ").count(), 1, "{out_wgsl_zero}");

    // 2. `SampleLevel::Exact(0.0)` and `SampleLevel::Gradient`.
    let mut mod_exact = parse_wgsl(wgsl);
    assert_eq!(count_ifs_in_block(&mod_exact.entry_points[0].function.body), 2);
    let (changes_e, stats_e) = run_cleanup_on_ep0(&mut mod_exact);
    assert!(changes_e > 0);
    assert_eq!(stats_e.dead_branches_folded, 1);
    assert_eq!(count_ifs_in_block(&mod_exact.entry_points[0].function.body), 1);
    let _ = validate_scopes_and_roundtrip_wgsl(&mod_exact);

    let grad_wgsl = r#"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<storage, read_write> out_buf: array<vec4<f32>>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(local_invocation_index) lid: u32) {
    let cond = lid < 8u;
    let uv = vec2<f32>(f32(lid) * 0.125, 0.5);
    let ddx = vec2<f32>(0.01, 0.0);
    let ddy = vec2<f32>(0.0, 0.01);
    var a: vec4<f32>;
    var b: vec4<f32>;
    if (cond) {
        a = textureSampleGrad(tex, samp, uv, ddx, ddy);
    }
    if (cond) {
        b = textureSampleGrad(tex, samp, uv + vec2<f32>(0.25, 0.0), ddx, ddy);
    }
    out_buf[0] = a + b;
}
"#;
    let mut mod_grad = parse_wgsl(grad_wgsl);
    let (_, stats_g) = run_cleanup_on_ep0(&mut mod_grad);
    assert_eq!(stats_g.dead_branches_folded, 1);
    assert_eq!(count_ifs_in_block(&mod_grad.entry_points[0].function.body), 1);
    let _ = validate_scopes_and_roundtrip_wgsl(&mod_grad);
}

#[test]
fn implicit_lod_sample_level_auto_and_bias_not_merged() {
    let auto_wgsl = r#"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let cond = uv.x > 0.25;
    var a: vec4<f32>;
    var b: vec4<f32>;
    if (cond) {
        a = textureSample(tex, samp, uv);
    }
    if (cond) {
        b = textureSample(tex, samp, uv + vec2<f32>(0.1, 0.0));
    }
    return a + b;
}
"#;
    let mut mod_auto = parse_wgsl(auto_wgsl);
    assert_eq!(count_ifs_in_block(&mod_auto.entry_points[0].function.body), 2);
    let (_, stats_a) = run_cleanup_on_ep0(&mut mod_auto);
    assert_eq!(
        stats_a.dead_branches_folded, 0,
        "SampleLevel::Auto requires uniform control flow and must NOT merge"
    );
    assert_eq!(count_ifs_in_block(&mod_auto.entry_points[0].function.body), 2);
    let _ = validate_scopes_and_roundtrip_wgsl(&mod_auto);

    let bias_wgsl = r#"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let cond = uv.x > 0.25;
    var a: vec4<f32>;
    var b: vec4<f32>;
    if (cond) {
        a = textureSampleBias(tex, samp, uv, 0.5);
    }
    if (cond) {
        b = textureSampleBias(tex, samp, uv + vec2<f32>(0.1, 0.0), 0.5);
    }
    return a + b;
}
"#;
    let mut mod_bias = parse_wgsl(bias_wgsl);
    let (_, stats_b) = run_cleanup_on_ep0(&mut mod_bias);
    assert_eq!(
        stats_b.dead_branches_folded, 0,
        "SampleLevel::Bias requires uniform control flow and must NOT merge"
    );
    assert_eq!(count_ifs_in_block(&mod_bias.entry_points[0].function.body), 2);
    let _ = validate_scopes_and_roundtrip_wgsl(&mod_bias);
}

#[test]
fn explicit_lod_merge_rejects_barriers_derivatives_control_transfers_and_cond_mutation() {
    // 1. Barrier in first If.
    let barrier_wgsl = r#"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<storage, read_write> out_buf: array<vec4<f32>>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(local_invocation_index) lid: u32) {
    let cond = lid < 8u;
    let uv = vec2<f32>(0.25, 0.5);
    var a: vec4<f32>;
    var b: vec4<f32>;
    if (cond) {
        a = textureSampleLevel(tex, samp, uv, 0.0);
        workgroupBarrier();
    }
    if (cond) {
        b = textureSampleLevel(tex, samp, uv, 0.0);
    }
    out_buf[0] = a + b;
}
"#;
    let mut mod_bar = parse_wgsl(barrier_wgsl);
    let (_, stats_bar) = run_cleanup_on_ep0(&mut mod_bar);
    assert_eq!(stats_bar.dead_branches_folded, 0);
    assert_eq!(count_ifs_in_block(&mod_bar.entry_points[0].function.body), 2);
    let _ = validate_scopes_and_roundtrip_wgsl(&mod_bar);

    // 2. Derivative in fragment If.
    let deriv_wgsl = r#"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let cond = uv.x > 0.25;
    var a: vec4<f32>;
    var b: vec4<f32>;
    if (cond) {
        let d = dpdx(uv);
        a = textureSampleLevel(tex, samp, uv + d, 0.0);
    }
    if (cond) {
        b = textureSampleLevel(tex, samp, uv, 0.0);
    }
    return a + b;
}
"#;
    let mut mod_deriv = parse_wgsl(deriv_wgsl);
    let (_, stats_deriv) = run_cleanup_on_ep0(&mut mod_deriv);
    assert_eq!(stats_deriv.dead_branches_folded, 0);
    assert_eq!(count_ifs_in_block(&mod_deriv.entry_points[0].function.body), 2);
    let _ = validate_scopes_and_roundtrip_wgsl(&mod_deriv);

    // 3. Control transfer (`return`) in first If.
    let ret_wgsl = r#"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<storage, read_write> out_buf: array<vec4<f32>>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(local_invocation_index) lid: u32) {
    let cond = lid < 8u;
    let uv = vec2<f32>(0.25, 0.5);
    if (cond) {
        out_buf[0] = textureSampleLevel(tex, samp, uv, 0.0);
        return;
    }
    if (cond) {
        out_buf[1] = textureSampleLevel(tex, samp, uv, 0.0);
    }
}
"#;
    let mut mod_ret = parse_wgsl(ret_wgsl);
    let (_, stats_ret) = run_cleanup_on_ep0(&mut mod_ret);
    assert_eq!(stats_ret.dead_branches_folded, 0);
    assert_eq!(count_ifs_in_block(&mod_ret.entry_points[0].function.body), 2);
    let _ = validate_scopes_and_roundtrip_wgsl(&mod_ret);

    // 4. First If mutates a local variable read by the shared condition (dynamic `flag` not
    //    forwardable to a function arg, plus direct re-evaluated condition `if (flag < 8u)`).
    let cond_mut_wgsl = r#"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<storage, read_write> out_buf: array<vec4<f32>>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(local_invocation_index) lid: u32) {
    var flag: u32 = lid;
    if (lid == 0u) {
        flag = 3u;
    }
    let cond = flag < 8u;
    let uv = vec2<f32>(0.25, 0.5);
    var a: vec4<f32>;
    var b: vec4<f32>;
    if (cond) {
        flag = 99u;
        a = textureSampleLevel(tex, samp, uv, 0.0);
    }
    if (cond) {
        b = textureSampleLevel(tex, samp, uv + vec2<f32>(f32(flag), 0.0), 0.0);
    }
    out_buf[0] = a + b;
}
"#;
    let mut mod_mut = parse_wgsl(cond_mut_wgsl);
    let (_, stats_mut) = run_cleanup_on_ep0(&mut mod_mut);
    assert_eq!(
        stats_mut.dead_branches_folded, 0,
        "If writing a local read by the shared condition must NOT merge"
    );
    assert_eq!(count_ifs_in_block(&mod_mut.entry_points[0].function.body), 3);
    let _ = validate_scopes_and_roundtrip_wgsl(&mod_mut);

    let reeval_cond_wgsl = r#"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<storage, read_write> out_buf: array<vec4<f32>>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(local_invocation_index) lid: u32) {
    var flag: u32 = lid;
    let uv = vec2<f32>(0.25, 0.5);
    var a: vec4<f32>;
    var b: vec4<f32>;
    if (flag < 8u) {
        flag = 99u;
        a = textureSampleLevel(tex, samp, uv, 0.0);
    }
    if (flag < 8u) {
        b = textureSampleLevel(tex, samp, uv, 0.0);
    }
    out_buf[0] = a + b;
}
"#;
    let mut mod_reeval = parse_wgsl(reeval_cond_wgsl);
    let (_, stats_reeval) = run_cleanup_on_ep0(&mut mod_reeval);
    assert_eq!(
        stats_reeval.dead_branches_folded, 0,
        "re-evaluated condition mutated by first If must NOT merge"
    );
    assert_eq!(count_ifs_in_block(&mod_reeval.entry_points[0].function.body), 2);
    let _ = validate_scopes_and_roundtrip_wgsl(&mod_reeval);

    // 5. First If mutates a mutable `var<private>` global read by the shared condition.
    let glob_mut_wgsl = r#"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<storage, read_write> out_buf: array<vec4<f32>>;
var<private> g_flag: u32 = 0u;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(local_invocation_index) lid: u32) {
    g_flag = lid;
    let cond = g_flag < 8u;
    let uv = vec2<f32>(0.25, 0.5);
    var a: vec4<f32>;
    var b: vec4<f32>;
    if (cond) {
        g_flag = 42u;
        a = textureSampleLevel(tex, samp, uv, 0.0);
    }
    if (cond) {
        b = textureSampleLevel(tex, samp, uv + vec2<f32>(f32(g_flag), 0.0), 0.0);
    }
    out_buf[0] = a + b;
}
"#;
    let mut mod_gmut = parse_wgsl(glob_mut_wgsl);
    let (_, stats_gmut) = run_cleanup_on_ep0(&mut mod_gmut);
    assert_eq!(
        stats_gmut.dead_branches_folded, 0,
        "If writing a mutable global read by the shared condition must NOT merge"
    );
    assert_eq!(count_ifs_in_block(&mod_gmut.entry_points[0].function.body), 2);
    let _ = validate_scopes_and_roundtrip_wgsl(&mod_gmut);
}

#[test]
fn post_bounds_cleanup_hoists_duplicate_max_array_length_and_forwards_cses_merged_ifs() {
    // Models a post-fixpoint shader right before `bounds_guard_opt`:
    // - `len = arrayLength(&buf)` was already hoisted once to depth 0.
    // - Two sibling branches each have a wraparound guard `((base + 2u) < len) && ((base + 2u) >= base)`
    //   which `bounds_guard_opt` collapses into two duplicate `max(len, 2u) - 2u` subtrees!
    // - Two adjacent explicit-LOD `If` blocks share `cond`, where arm 1 writes local `shared_val`
    //   and computes `uv * 2.0 + vec2<f32>(0.25, 0.5)` and arm 2 reloads `shared_val` and
    //   recomputes the exact same `uv * 2.0 + vec2<f32>(0.25, 0.5)`.
    let wgsl = r#"
@group(0) @binding(0) var<storage, read> buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;
@group(0) @binding(2) var tex: texture_2d<f32>;
@group(0) @binding(3) var samp: sampler;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(local_invocation_index) lid: u32) {
    let len = arrayLength(&buf);
    let b0 = buf[0];
    let b1 = buf[1];
    var acc: u32 = 0u;
    if (lid == 0u) {
        let sum0 = b0 + 2u;
        let ok0 = select(false, sum0 >= b0, sum0 < len);
        if (ok0) {
            acc = buf[b0];
        }
    } else {
        let sum1 = b1 + 2u;
        let ok1 = select(false, sum1 >= b1, sum1 < len);
        if (ok1) {
            acc = buf[b1];
        }
    }

    let cond = acc > 0u;
    let uv = vec2<f32>(f32(lid) * 0.125, 0.25);
    var shared_val: vec4<f32>;
    var out_val: vec4<f32>;
    if (cond) {
        let scaled1 = uv * vec2<f32>(2.0, 2.0) + vec2<f32>(0.25, 0.5);
        shared_val = textureSampleLevel(tex, samp, scaled1, 0.0);
    }
    if (cond) {
        let scaled2 = uv * vec2<f32>(2.0, 2.0) + vec2<f32>(0.25, 0.5);
        let s2 = textureSampleLevel(tex, samp, scaled2, 0.0);
        out_val = shared_val + s2;
    }
    out_buf[0] = u32(out_val.x);
}
"#;
    let mut module = parse_wgsl(wgsl);
    force_sample_level_zero(&mut module.entry_points[0].function);

    let (changes, stats) = run_bounds_and_cleanup_on_ep0(&mut module);
    assert!(changes > 0, "post_bounds_cleanup must optimize merged Ifs and hoisted bounds");
    assert!(
        stats.dead_branches_folded >= 1,
        "explicit-LOD adjacent Ifs must merge: {stats:?}"
    );
    assert!(
        stats.locals_forwarded >= 1,
        "local `shared_val` must forward across merged If arms: {stats:?}"
    );
    assert!(
        stats.cse_eliminated >= 2,
        "duplicate `max(len, 2u) - 2u` and duplicate `scaled` must hoist/CSE: {stats:?}"
    );

    let func = &module.entry_points[0].function;
    let max_count = count_expr_matches(func, |e| {
        matches!(e, Expression::Math { fun: MathFunction::Max, .. })
    });
    let sub_count = count_expr_matches(func, |e| {
        matches!(
            e,
            Expression::Binary {
                op: BinaryOperator::Subtract,
                ..
            }
        )
    });
    assert_eq!(
        max_count, 1,
        "duplicate `max(arrayLength(&buf), 2u)` must hoist to a single depth-0 node"
    );
    assert_eq!(
        sub_count, 1,
        "duplicate `max(arrayLength(&buf), 2u) - 2u` must hoist to a single depth-0 node"
    );

    // `shared_val` must be completely forwarded and pruned after merging the two explicit-LOD Ifs!
    let has_shared_local = func
        .local_variables
        .iter()
        .any(|(_, lv)| lv.name.as_deref() == Some("shared_val"));
    assert!(
        !has_shared_local,
        "`shared_val` should be forwarded and pruned across merged If arms"
    );

    // Calling cleanup a second time must stop on pass 1 with 0 changes.
    let (second_changes, _) = run_cleanup_on_ep0(&mut module);
    assert_eq!(second_changes, 0, "cleanup must converge to a fixed point");

    let out_wgsl = validate_scopes_and_roundtrip_wgsl(&module);
    assert_eq!(
        out_wgsl.matches("max(").count(),
        1,
        "WGSL should have 1 hoisted max(len, 2u):\n{out_wgsl}"
    );
}

#[test]
fn post_bounds_cleanup_early_stops_when_no_changes() {
    let wgsl = r#"
@group(0) @binding(0) var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(local_invocation_index) lid: u32) {
    out_buf[0] = lid + 1u;
}
"#;
    let mut module = parse_wgsl(wgsl);
    let (changes, stats) = run_cleanup_on_ep0(&mut module);
    assert_eq!(changes, 0);
    assert!(stats.is_zero());
    let _ = validate_scopes_and_roundtrip_wgsl(&module);
}

#[test]
fn tint_robust_clamps_drops_struct_wrapped_storage_runtime_array_clamp() {
    let wgsl = r#"
struct StorageBuf {
    header: u32,
    data: array<u32>,
}

@group(0) @binding(0) var<storage, read> s: StorageBuf;
@group(0) @binding(1) var<storage, read_write> out_buf: StorageBuf;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(local_invocation_index) i: u32) {
    let len = arrayLength(&s.data);
    let clamped = min(i, max(len, 1u) - 1u);
    let val = s.data[clamped];
    out_buf.data[min(i, max(arrayLength(&out_buf.data), 1u) - 1u)] = select(0u, val, i < len);
}
"#;
    let mut module = parse_wgsl(wgsl);
    assert_eq!(drop_tint_redundant_index_clamps(&mut module), 2);
    let out_wgsl = validate_scopes_and_roundtrip_wgsl(&module);
    assert!(
        !out_wgsl.contains("min("),
        "redundant struct-wrapped storage clamps must be removed:\n{out_wgsl}"
    );
    assert!(
        out_wgsl.contains("s.data[i]") && out_wgsl.contains("out_buf.data[i]"),
        "raw index `i` must replace redundant clamp:\n{out_wgsl}"
    );
    assert!(
        out_wgsl.contains("select(0u, ") && out_wgsl.contains("arrayLength((&s.data))"),
        "zero-OOB semantic guard must be preserved:\n{out_wgsl}"
    );
}

#[test]
fn tint_robust_clamps_preserves_fixed_size_arrays_pg6_ro_pack_and_cross_buffer() {
    // 1. Fixed-size array inside a Storage struct must NOT have its clamp dropped.
    let fixed_wgsl = r#"
struct MixedBuf {
    fixed_arr: array<u32, 16>,
    data: array<u32>,
}

@group(0) @binding(0) var<storage, read> s: MixedBuf;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(local_invocation_index) i: u32) {
    let a = s.fixed_arr[min(i, 15u)];
    let b = s.fixed_arr[min(i, max(arrayLength(&s.data), 1u) - 1u)];
    out_buf[0] = a + b;
}
"#;
    let mut mod_fixed = parse_wgsl(fixed_wgsl);
    assert_eq!(
        drop_tint_redundant_index_clamps(&mut mod_fixed),
        0,
        "fixed-size storage struct arrays must never be unclamped"
    );
    let fixed_out = validate_scopes_and_roundtrip_wgsl(&mod_fixed);
    assert_eq!(fixed_out.matches("min(").count(), 2, "{fixed_out}");

    // 2. `pg6_ro_pack` (both bare global and inside `pg6_ro_pack_*` helper) must NEVER be touched.
    let ro_pack_wgsl = r#"
struct RoPackWrapped {
    words: array<u32>,
}

@group(3) @binding(5) var<storage, read> pg6_ro_pack: array<u32>;
@group(3) @binding(6) var<storage, read> pg6_ro_pack_wrapped: RoPackWrapped;
@group(0) @binding(0) var<storage, read_write> out_buf: array<u32>;

fn pg6_ro_pack_u32(idx: u32) -> u32 {
    return pg6_ro_pack[min(idx, max(arrayLength(&pg6_ro_pack), 1u) - 1u)];
}

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(local_invocation_index) i: u32) {
    let a = pg6_ro_pack_u32(i);
    let b = pg6_ro_pack[min(i, max(arrayLength(&pg6_ro_pack), 1u) - 1u)];
    let c = pg6_ro_pack_wrapped.words[min(i, max(arrayLength(&pg6_ro_pack_wrapped.words), 1u) - 1u)];
    out_buf[0] = a + b + c;
}
"#;
    let mut mod_pack = parse_wgsl(ro_pack_wgsl);
    assert_eq!(
        drop_tint_redundant_index_clamps(&mut mod_pack),
        0,
        "pg6_ro_pack globals and helpers must never be touched"
    );
    let pack_out = validate_scopes_and_roundtrip_wgsl(&mod_pack);
    assert_eq!(pack_out.matches("min(").count(), 3, "{pack_out}");

    // 3. Cross-buffer clamp (`s1.data` clamped against `arrayLength(&s2.data)`) must NOT be dropped.
    let cross_wgsl = r#"
struct StorageBuf {
    data: array<u32>,
}

@group(0) @binding(0) var<storage, read> s1: StorageBuf;
@group(0) @binding(1) var<storage, read> s2: StorageBuf;
@group(0) @binding(2) var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(local_invocation_index) i: u32) {
    out_buf[0] = s1.data[min(i, max(arrayLength(&s2.data), 1u) - 1u)];
}
"#;
    let mut mod_cross = parse_wgsl(cross_wgsl);
    assert_eq!(
        drop_tint_redundant_index_clamps(&mut mod_cross),
        0,
        "clamp against a different struct-wrapped storage buffer must NOT be dropped"
    );
    let cross_out = validate_scopes_and_roundtrip_wgsl(&mod_cross);
    assert!(cross_out.contains("min("), "{cross_out}");
}
