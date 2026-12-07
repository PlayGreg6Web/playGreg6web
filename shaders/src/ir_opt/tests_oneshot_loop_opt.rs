//! Unit and integration tests for Track S4:
//! - One-shot `Statement::Loop` detection (`is_one_shot_loop`) and barrier-free structured
//!   unwrapping (`unwrap_one_shot_loops`) with `<= 16` nesting cap.
//! - Linear-time single-pass backward liveness in `cfg_coalesce` on deep nested breakable ladders.
//! - Skipping unprofitable LICM hoisting out of one-shot loops in `licm`.

use std::time::Instant;

use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{Block, Module, Scalar, Statement, TypeInner};

use super::cfg_coalesce::coalesce_cfg_non_interfering_locals;
use super::dispatch_cfg::compute_func_barrier_or_uniform_flags;
use super::licm::hoist_module_loop_invariants;
use super::oneshot_loop_opt::{is_one_shot_loop, unwrap_one_shot_loops};
use super::{ModuleContext, compute_pure_const_helpers, validate_module_expression_scopes};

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

fn run_unwrap_on_module(module: &mut Module) -> usize {
    let func_ret_types: Vec<_> = module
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

    let mut total = 0usize;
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
        total += unwrap_one_shot_loops(&ctx, &mut ep.function);
    }
    let fn_handles: Vec<_> = module.functions.iter().map(|(h, _)| h).collect();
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
        total += unwrap_one_shot_loops(&ctx, &mut module.functions[fh]);
    }
    total
}

fn count_loops_in_block(block: &Block) -> usize {
    let mut count = 0;
    for stmt in block.iter() {
        match stmt {
            Statement::Loop {
                body, continuing, ..
            } => {
                count += 1 + count_loops_in_block(body) + count_loops_in_block(continuing);
            }
            Statement::Block(inner) => count += count_loops_in_block(inner),
            Statement::If { accept, reject, .. } => {
                count += count_loops_in_block(accept) + count_loops_in_block(reject);
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    count += count_loops_in_block(&c.body);
                }
            }
            _ => {}
        }
    }
    count
}

fn find_first_loop(block: &Block) -> Option<(&Block, &Block, Option<naga::Handle<naga::Expression>>)> {
    for stmt in block.iter() {
        match stmt {
            Statement::Loop {
                body,
                continuing,
                break_if,
            } => return Some((body, continuing, *break_if)),
            Statement::Block(inner) => {
                if let Some(found) = find_first_loop(inner) {
                    return Some(found);
                }
            }
            Statement::If { accept, reject, .. } => {
                if let Some(found) = find_first_loop(accept).or_else(|| find_first_loop(reject)) {
                    return Some(found);
                }
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    if let Some(found) = find_first_loop(&c.body) {
                        return Some(found);
                    }
                }
            }
            _ => {}
        }
    }
    None
}

#[test]
fn unwraps_one_early_break_accept_and_reject_preserving_scopes() {
    let src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var acc: u32 = 0u;
    let idx = gid.x;

    // 1 early exit in accept arm (`accept: [..., Break], reject: []`)
    loop {
        let a = in_u[idx] + 7u;
        if (a > 100u) {
            let early = a * 2u;
            acc = early + 1u;
            break;
        }
        let tail = a + 3u;
        acc = tail * 5u;
        break;
    }

    // 1 early exit in reject arm (`accept: [], reject: [..., Break]`)
    loop {
        let b = in_u[idx + 1u] ^ 0x55u;
        if (b < 50u) {
        } else {
            let early2 = b - 10u;
            acc = acc + early2;
            break;
        }
        let tail2 = b + 9u;
        acc = acc + tail2;
        break;
    }

    out_u[idx] = acc;
}
"#;

    let mut module = parse_wgsl(src);
    assert_eq!(count_loops_in_block(&module.entry_points[0].function.body), 2);

    let unwrapped = run_unwrap_on_module(&mut module);
    assert_eq!(unwrapped, 2, "both 1-exit one-shot loops must unwrap");
    assert_eq!(count_loops_in_block(&module.entry_points[0].function.body), 0);

    let wgsl = validate_scopes_and_roundtrip_wgsl(&module);
    assert!(!wgsl.contains("loop"), "unwrapped WGSL should have no loops:\n{wgsl}");
}

#[test]
fn unwraps_two_early_breaks_mixed_arms() {
    let src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var res: u32 = 0u;
    let x = in_u[gid.x];
    loop {
        let v0 = x + 1u;
        if (v0 == 0u) {
            res = 11u;
            break;
        }
        let v1 = v0 * 3u;
        if (v1 < 50u) {
        } else {
            res = v1 + 22u;
            break;
        }
        res = v1 + v0;
        break;
    }
    out_u[gid.x] = res;
}
"#;

    let mut module = parse_wgsl(src);
    let unwrapped = run_unwrap_on_module(&mut module);
    assert_eq!(unwrapped, 1);
    assert_eq!(count_loops_in_block(&module.entry_points[0].function.body), 0);

    let wgsl = validate_scopes_and_roundtrip_wgsl(&module);
    assert!(!wgsl.contains("loop"), "expected zero loops:\n{wgsl}");
}

#[test]
fn unwraps_three_early_breaks_and_skips_four_early_breaks() {
    let src_three = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var res: u32 = 0u;
    let x = in_u[gid.x];
    loop {
        let a = x + 1u;
        if (a == 1u) {
            res = 10u;
            break;
        }
        let b = a + 2u;
        if (b == 5u) {
            res = 20u;
            break;
        }
        let c = b + 3u;
        if (c == 9u) {
            res = 30u;
            break;
        }
        res = a + b + c;
        break;
    }
    out_u[gid.x] = res;
}
"#;

    let mut m3 = parse_wgsl(src_three);
    assert_eq!(run_unwrap_on_module(&mut m3), 1);
    assert_eq!(count_loops_in_block(&m3.entry_points[0].function.body), 0);
    let wgsl3 = validate_scopes_and_roundtrip_wgsl(&m3);
    assert!(!wgsl3.contains("loop"), "3-exit loop must unwrap:\n{wgsl3}");

    let src_four = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var res: u32 = 0u;
    let x = in_u[gid.x];
    loop {
        if (x == 1u) { res = 10u; break; }
        if (x == 2u) { res = 20u; break; }
        if (x == 3u) { res = 30u; break; }
        if (x == 4u) { res = 40u; break; }
        res = 50u;
        break;
    }
    out_u[gid.x] = res;
}
"#;

    let mut m4 = parse_wgsl(src_four);
    assert_eq!(run_unwrap_on_module(&mut m4), 0, "4-exit loop exceeds 1..=3 cap");
    assert_eq!(count_loops_in_block(&m4.entry_points[0].function.body), 1);
    let _ = validate_scopes_and_roundtrip_wgsl(&m4);
}

#[test]
fn unwraps_trailing_dual_break_if_else_and_mixed_break_return() {
    let src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var res: u32 = 0u;
    let x = in_u[gid.x];

    // Standalone trailing dual-break if/else
    loop {
        let a = x + 3u;
        if (a > 10u) {
            res = a * 2u;
            break;
        } else {
            res = a + 5u;
            break;
        }
    }

    // Early exit + trailing dual-break if/else
    loop {
        let b = res ^ 0xffu;
        if (b == 0u) {
            res = 1u;
            break;
        }
        if (b > 20u) {
            res = b - 1u;
            break;
        } else {
            out_u[gid.x] = b;
            return;
        }
    }

    out_u[gid.x] = res;
}
"#;

    let mut module = parse_wgsl(src);
    assert_eq!(count_loops_in_block(&module.entry_points[0].function.body), 2);
    let unwrapped = run_unwrap_on_module(&mut module);
    assert_eq!(unwrapped, 2);
    assert_eq!(count_loops_in_block(&module.entry_points[0].function.body), 0);

    let wgsl = validate_scopes_and_roundtrip_wgsl(&module);
    assert!(!wgsl.contains("loop"), "dual-break loops must unwrap:\n{wgsl}");
}

#[test]
fn real_loop_with_continue_is_not_unwrapped() {
    let src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var i: u32 = 0u;
    var acc: u32 = 0u;
    let n = in_u[gid.x];

    // Real loop with direct Continue
    loop {
        if (i < n) {
            acc = acc + i;
            i = i + 1u;
            continue;
        }
        break;
    }

    // Real loop with Continue inside a Switch arm
    var j: u32 = 0u;
    loop {
        switch (j) {
            case 0u: {
                j = 1u;
                continue;
            }
            default: {
                acc = acc + j;
            }
        }
        break;
    }

    // One-shot outer loop wrapping a real inner loop (inner Continue targets inner loop only)
    loop {
        if (acc == 0u) {
            break;
        }
        var k: u32 = 0u;
        loop {
            if (k < 4u) {
                acc = acc + 1u;
                k = k + 1u;
                continue;
            }
            break;
        }
        break;
    }

    out_u[gid.x] = acc;
}
"#;

    let mut module = parse_wgsl(src);
    let body = &module.entry_points[0].function.body;
    // Check is_one_shot_loop directly on the first loop (has direct Continue)
    let (l0_body, l0_cont, l0_bif) = find_first_loop(body).expect("must find first loop");
    assert!(!is_one_shot_loop(l0_body, l0_cont, l0_bif));

    assert_eq!(count_loops_in_block(body), 4);
    let unwrapped = run_unwrap_on_module(&mut module);
    assert_eq!(
        unwrapped, 1,
        "only the one-shot outer loop should unwrap; all 3 real loops with Continue must remain"
    );
    assert_eq!(count_loops_in_block(&module.entry_points[0].function.body), 3);

    let _ = validate_scopes_and_roundtrip_wgsl(&module);
}

#[test]
fn loop_with_control_barrier_or_derivative_is_not_unwrapped() {
    let barrier_src = r#"
@group(0) @binding(0) var<storage, read_write> out_u: array<u32>;
var<workgroup> shared_val: u32;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lidx: u32) {
    loop {
        if (lidx == 0u) {
            shared_val = gid.x;
        }
        workgroupBarrier();
        if (gid.x > 1000u) {
            break;
        }
        out_u[gid.x] = shared_val;
        break;
    }
}
"#;

    let mut barrier_mod = parse_wgsl(barrier_src);
    let (lb, lc, lbi) = find_first_loop(&barrier_mod.entry_points[0].function.body)
        .expect("barrier loop must exist");
    assert!(
        is_one_shot_loop(lb, lc, lbi),
        "barrier loop is still structurally one-shot for liveness"
    );
    assert_eq!(
        run_unwrap_on_module(&mut barrier_mod),
        0,
        "ControlBarrier loop must NOT be unwrapped"
    );
    assert_eq!(count_loops_in_block(&barrier_mod.entry_points[0].function.body), 1);
    let _ = validate_scopes_and_roundtrip_wgsl(&barrier_mod);

    let deriv_src = r#"
@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    var out_c: vec4<f32>;
    loop {
        if (uv.x < 0.0) {
            out_c = vec4<f32>(1.0);
            break;
        }
        let dx = dpdx(uv.x);
        out_c = vec4<f32>(dx, uv.y, 0.0, 1.0);
        break;
    }
    return out_c;
}
"#;

    let mut deriv_mod = parse_wgsl(deriv_src);
    assert_eq!(
        run_unwrap_on_module(&mut deriv_mod),
        0,
        "Derivative loop must NOT be unwrapped"
    );
    assert_eq!(count_loops_in_block(&deriv_mod.entry_points[0].function.body), 1);
    let _ = validate_scopes_and_roundtrip_wgsl(&deriv_mod);
}

#[test]
fn is_one_shot_loop_distinguishes_switch_break_from_loop_exit() {
    // Exhaustive switch where every arm returns -> one-shot!
    let exiting_switch_src = r#"
fn helper(x: u32) -> u32 {
    loop {
        switch (x) {
            case 0u: { return 10u; }
            case 1u: { return 20u; }
            default: { return 30u; }
        }
    }
    return 0u;
}
@compute @workgroup_size(1, 1, 1)
fn main() {
    let _r = helper(0u);
}
"#;
    let m_exit = parse_wgsl(exiting_switch_src);
    let (_, helper_fn) = m_exit.functions.iter().next().unwrap();
    let (b, c, bi) = find_first_loop(&helper_fn.body).unwrap();
    assert!(is_one_shot_loop(b, c, bi));

    // Switch where case 0u executes `break` (exiting the switch, NOT the loop!) -> NOT one-shot!
    let breaking_switch_src = r#"
fn helper(x_in: u32) -> u32 {
    var x: u32 = x_in;
    loop {
        switch (x) {
            case 0u: {
                x = 1u;
                break;
            }
            default: {
                return x;
            }
        }
    }
    return 0u;
}
@compute @workgroup_size(1, 1, 1)
fn main() {
    let _r = helper(0u);
}
"#;
    let m_brk = parse_wgsl(breaking_switch_src);
    let (_, helper_fn2) = m_brk.functions.iter().next().unwrap();
    let (b2, c2, bi2) = find_first_loop(&helper_fn2.body).unwrap();
    assert!(
        !is_one_shot_loop(b2, c2, bi2),
        "Switch break falls through to loop back edge"
    );

    // Switch where case 0u has conditional `break` before `return` -> NOT one-shot!
    let cond_breaking_switch_src = r#"
fn helper(x_in: u32) -> u32 {
    var x: u32 = x_in;
    loop {
        switch (x) {
            case 0u: {
                if (x == 0u) {
                    x = 2u;
                    break;
                }
                return 99u;
            }
            default: {
                return x;
            }
        }
    }
    return 0u;
}
@compute @workgroup_size(1, 1, 1)
fn main() {
    let _r = helper(0u);
}
"#;
    let m_cbrk = parse_wgsl(cond_breaking_switch_src);
    let (_, helper_fn3) = m_cbrk.functions.iter().next().unwrap();
    let (b3, c3, bi3) = find_first_loop(&helper_fn3.body).unwrap();
    assert!(
        !is_one_shot_loop(b3, c3, bi3),
        "conditional Switch break before return can reach loop back edge"
    );
}

#[test]
fn respects_nesting_depth_16_limit() {
    fn build_nested_src(outer_ifs: usize) -> String {
        let mut s = String::from(
            "@group(0) @binding(0) var<storage, read> in_u: array<u32>;\n\
             @group(0) @binding(1) var<storage, read_write> out_u: array<u32>;\n\
             @compute @workgroup_size(1, 1, 1)\n\
             fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
             var res: u32 = 0u;\n\
             let x = in_u[gid.x];\n",
        );
        for i in 0..outer_ifs {
            s.push_str(&format!("if (x > {i}u) {{\n"));
        }
        // 3 early exits => rewritten CF depth inside loop is 3
        s.push_str(
            "loop {\n\
               if (x == 100u) { res = 1u; break; }\n\
               if (x == 101u) { res = 2u; break; }\n\
               if (x == 102u) { res = 3u; break; }\n\
               res = 4u;\n\
               break;\n\
             }\n",
        );
        for _ in 0..outer_ifs {
            s.push_str("}\n");
        }
        s.push_str("out_u[gid.x] = res;\n}\n");
        s
    }

    // 13 outer ifs + 3 rewritten ifs = 16 <= 16 -> allowed!
    let mut m_ok = parse_wgsl(&build_nested_src(13));
    assert_eq!(run_unwrap_on_module(&mut m_ok), 1);
    assert_eq!(count_loops_in_block(&m_ok.entry_points[0].function.body), 0);
    let _ = validate_scopes_and_roundtrip_wgsl(&m_ok);

    // 14 outer ifs + 3 rewritten ifs = 17 > 16 -> skipped!
    let mut m_skip = parse_wgsl(&build_nested_src(14));
    assert_eq!(run_unwrap_on_module(&mut m_skip), 0);
    assert_eq!(count_loops_in_block(&m_skip.entry_points[0].function.body), 1);
    let _ = validate_scopes_and_roundtrip_wgsl(&m_skip);
}

#[test]
fn deep_nested_breakable_ladder_cfg_coalesce_is_linear_and_coalesces() {
    // Build a 28-deep nested one-shot breakable ladder (`2^28 > 2.6e8` without the 1-pass
    // one-shot fast path!) containing sequential non-interfering `var`s across levels so
    // `cfg_coalesce` must both terminate in milliseconds AND actually coalesce locals (proving
    // no `MAX_INNER_LOOP_LIVENESS_ITERS` conservative all-interfere fallback occurred).
    const DEPTH: usize = 28;
    let mut src = String::from(
        "@group(0) @binding(0) var<storage, read> in_u: array<u32>;\n\
         @group(0) @binding(1) var<storage, read_write> out_u: array<u32>;\n\
         @compute @workgroup_size(64, 1, 1)\n\
         fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
         let base = gid.x;\n\
         var acc: u32 = in_u[base];\n",
    );
    for i in 0..10 {
        src.push_str(&format!("var tmp_{i}: u32 = 0u;\n"));
    }
    for d in 0..DEPTH {
        let v = d % 10;
        src.push_str(&format!(
            "loop {{\n\
               tmp_{v} = acc + {d}u;\n\
               acc = tmp_{v} ^ 0x13u;\n\
               if (acc == {d}u) {{ break; }}\n"
        ));
    }
    src.push_str("acc = acc + 7u;\n");
    for _ in 0..DEPTH {
        src.push_str("break;\n}\n");
    }
    src.push_str("out_u[base] = acc;\n}\n");

    let mut module = parse_wgsl(&src);
    let locals_before = module.entry_points[0].function.local_variables.len();
    assert_eq!(locals_before, 11);

    let start = Instant::now();
    let stats =
        coalesce_cfg_non_interfering_locals(&module.types, &mut module.entry_points[0].function);
    let elapsed = start.elapsed();

    assert!(
        elapsed.as_secs() < 2,
        "28-deep one-shot ladder cfg_coalesce took {elapsed:?} (expected linear-time < 2s)"
    );
    assert!(
        stats.locals_coalesced >= 8,
        "expected non-interfering tmp_0..tmp_9 locals to coalesce across one-shot ladder, got {stats:?}"
    );
    assert!(
        module.entry_points[0].function.local_variables.len() <= 3,
        "expected <= 3 surviving locals after coalescing, got {}",
        module.entry_points[0].function.local_variables.len()
    );

    let _ = validate_scopes_and_roundtrip_wgsl(&module);
}

#[test]
fn licm_skips_one_shot_loops_but_hoists_real_loops() {
    let one_shot_src = r#"
struct Params {
    scale: u32,
    bias: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var acc: u32 = gid.x;
    loop {
        if (acc == 0u) {
            break;
        }
        let inv = params.scale * 3u + params.bias;
        acc = acc + inv;
        break;
    }
    out_u[gid.x] = acc;
}
"#;

    let mut one_shot_mod = parse_wgsl(one_shot_src);
    let one_shot_stats = hoist_module_loop_invariants(&mut one_shot_mod);
    assert!(
        one_shot_stats.is_zero(),
        "LICM must NOT hoist out of one-shot loop, got {one_shot_stats:?}"
    );
    let _ = validate_scopes_and_roundtrip_wgsl(&one_shot_mod);

    let real_loop_src = r#"
struct Params {
    scale: u32,
    bias: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var i: u32 = 0u;
    var acc: u32 = gid.x;
    loop {
        if (i >= 8u) {
            break;
        }
        let inv = params.scale * 3u + params.bias;
        acc = acc + inv + i;
        i = i + 1u;
    }
    out_u[gid.x] = acc;
}
"#;

    let mut real_loop_mod = parse_wgsl(real_loop_src);
    let real_stats = hoist_module_loop_invariants(&mut real_loop_mod);
    assert!(
        !real_stats.is_zero(),
        "LICM must still hoist pure invariants out of real multi-iteration loops"
    );
    let _ = validate_scopes_and_roundtrip_wgsl(&real_loop_mod);
}
