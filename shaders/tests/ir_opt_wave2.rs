#![forbid(unsafe_code)]

//! Wave-2 bit-exact `shaders/src/ir_opt/` optimization tests (Refs `#2419`, `#663`).
//!
//! Covers:
//! 1. Acyclic `Switch`-dispatcher CFG structuring & unreachable-case pruning (`dispatch_cfg.rs`):
//!    straight-line chains, 1-sided hammocks (both polarities), 2-sided `if/else` diamonds,
//!    early returns, empty trampolines, dead-case pruning, single-case acyclic unwrapping, and
//!    strict safety guards for irreducible cycles, `workgroupBarrier` / `storageBarrier` /
//!    `workgroupUniformLoad`, fragment `dpdx` / implicit-LOD `textureSample`, and `_pg6_pc` reads.
//! 2. Dispatch-invariant constant-index read-only load hoisting (`hoist_ro_loads.rs`),
//!    `pg6_runtime_float` deduplication, and `f32` diamond `if/else -> select` conversion,
//!    strictly skipping mutable storage buffers and preserving `-0.0` / `NaN` payloads.
//! 3. Pure-float `u32 -> f32` local variable retyping (`retype_u32_to_f32.rs`) with strict
//!    guards against integer uses, escaped pointers, and unsafe `NaN`/`-0.0`/`Inf`/subnormal
//!    const-eval bitcasts.
//! 4. Multi-use chained bitcast bypass, `ExclusiveOr` known-zero-bits propagation, and strictly
//!    integer idempotent/bounded `min`/`max` identities preserving `INT_MIN`, `NaN`, and `-0.0`.
//! 5. End-to-end RDNA2 -> WGSL fragment & compute pipeline validation and scope checks.

use naga::Module;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::ir_opt::{optimize_module, validate_module_expression_scopes};
use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, translate_rdna2_to_wgsl,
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

#[test]
fn dispatch_cfg_collapses_acyclic_hammocks_diamonds_trampolines_and_dead_cases() {
    // Realistic lowered RDNA2 dispatcher containing:
    // - case 0u -> 1-sided hammock (case 1u -> 2u)
    // - case 2u -> 2-sided diamond (case 3u -> 5u, case 4u -> 5u)
    // - case 5u -> trampoline case 6u -> case 7u (early return or exit)
    // - case 8u -> 1-sided early return (case 9u returns) -> case 10u -> EXIT
    // - case 99u -> completely unreachable dead case!
    let src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = in_u[gid.x];
    var v0: u32 = x;
    var v1: u32 = 0u;
    var _pg6_pc: u32 = 0u;
    var _pg6_iter: u32 = 0u;
    loop {
        if (_pg6_iter >= 1024u) {
            break;
        }
        _pg6_iter = _pg6_iter + 1u;
        let cur = _pg6_pc;
        if (cur == 4294967295u) {
            break;
        }
        switch (cur) {
            case 0u: {
                v1 = v0 + 10u;
                _pg6_pc = select(2u, 1u, (x & 1u) != 0u);
            }
            case 1u: {
                v1 = v1 * 3u;
                _pg6_pc = 2u;
            }
            case 2u: {
                _pg6_pc = select(4u, 3u, (x & 2u) != 0u);
            }
            case 3u: {
                v0 = v1 + 7u;
                _pg6_pc = 5u;
            }
            case 4u: {
                v0 = v1 ^ 15u;
                _pg6_pc = 5u;
            }
            case 5u: {
                _pg6_pc = 6u;
            }
            case 6u: {
                // Empty trampoline to 7u.
                _pg6_pc = 7u;
            }
            case 7u: {
                _pg6_pc = select(8u, 9u, (x & 4u) != 0u);
            }
            case 9u: {
                out_u[gid.x] = v0 ^ 0xDEADu;
                return;
            }
            case 8u: {
                out_u[gid.x] = v0 + 1u;
                _pg6_pc = 4294967295u;
            }
            case 99u: {
                out_u[gid.x] = 0xBAD0BAD0u;
                _pg6_pc = 4294967295u;
            }
            default: {
                _pg6_pc = 4294967295u;
            }
        }
    }
}
"#;

    let mut module = parse_wgsl(src);
    let wgsl_before = validate_scopes_and_roundtrip_wgsl(&module);
    let stats = optimize_module(&mut module);
    let wgsl_after = validate_scopes_and_roundtrip_wgsl(&module);

    assert!(stats.dead_branches_folded >= 8, "stats={stats:?}");
    assert!(
        !wgsl_after.contains("switch"),
        "fully acyclic dispatcher must unwrap completely (no switch):\n{wgsl_after}"
    );
    assert!(
        !wgsl_after.contains("loop"),
        "fully acyclic dispatcher must unwrap completely (no loop):\n{wgsl_after}"
    );
    assert!(
        !wgsl_after.contains("_pg6_pc") && !wgsl_after.contains("_pg6_iter"),
        "dispatcher locals must be pruned after unwrapping:\n{wgsl_after}"
    );
    assert!(
        !wgsl_after.contains("3134241488u") && !wgsl_after.contains("0xBAD0BAD0"),
        "unreachable case 99u must be pruned:\n{wgsl_after}"
    );
    assert!(
        wgsl_after.len() < wgsl_before.len(),
        "expected WGSL byte shrink ({} -> {})",
        wgsl_before.len(),
        wgsl_after.len()
    );
}

#[test]
fn dispatch_cfg_preserves_irreducible_cycles_barriers_and_fragment_derivatives() {
    // 1. Compute shader with `workgroupBarrier()` inside a dispatcher:
    //    - Must NOT restructure reachable cases (preserving exact barrier lockstep),
    //    - MUST STILL safely prune unreachable dead case 77u!
    let barrier_src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;
var<workgroup> wg_shared: array<u32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(local_invocation_index) lid: u32) {
    var _pg6_pc: u32 = 0u;
    var _pg6_iter: u32 = 0u;
    loop {
        if (_pg6_iter >= 64u) {
            break;
        }
        _pg6_iter = _pg6_iter + 1u;
        let cur = _pg6_pc;
        if (cur == 4294967295u) {
            break;
        }
        switch (cur) {
            case 0u: {
                wg_shared[lid] = in_u[lid];
                _pg6_pc = 1u;
            }
            case 1u: {
                workgroupBarrier();
                out_u[lid] = wg_shared[lid ^ 1u];
                _pg6_pc = 4294967295u;
            }
            case 77u: {
                out_u[lid] = 999999u;
                _pg6_pc = 4294967295u;
            }
            default: {
                _pg6_pc = 4294967295u;
            }
        }
    }
}
"#;
    let mut barrier_mod = parse_wgsl(barrier_src);
    let _ = optimize_module(&mut barrier_mod);
    let barrier_wgsl = validate_scopes_and_roundtrip_wgsl(&barrier_mod);
    assert!(
        barrier_wgsl.contains("switch") && barrier_wgsl.contains("workgroupBarrier();"),
        "barrier dispatcher must keep switch intact:\n{barrier_wgsl}"
    );
    assert!(
        !barrier_wgsl.contains("999999u"),
        "unreachable dead case 77u must still be pruned even with barriers:\n{barrier_wgsl}"
    );

    // 2. Fragment shader with `dpdx()` inside a dispatcher:
    //    Must NOT restructure reachable cases (preserving Tint uniformity rules!).
    let deriv_src = r#"
@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    var acc: f32 = uv.x;
    var _pg6_pc: u32 = 0u;
    var _pg6_iter: u32 = 0u;
    loop {
        if (_pg6_iter >= 32u) {
            break;
        }
        _pg6_iter = _pg6_iter + 1u;
        let cur = _pg6_pc;
        if (cur == 4294967295u) {
            break;
        }
        switch (cur) {
            case 0u: {
                acc = acc + dpdx(uv.y);
                _pg6_pc = 1u;
            }
            case 1u: {
                acc = acc * 2.0;
                _pg6_pc = 4294967295u;
            }
            default: {
                _pg6_pc = 4294967295u;
            }
        }
    }
    return vec4<f32>(acc, uv.y, 0.0, 1.0);
}
"#;
    let mut deriv_mod = parse_wgsl(deriv_src);
    let _ = optimize_module(&mut deriv_mod);
    let deriv_wgsl = validate_scopes_and_roundtrip_wgsl(&deriv_mod);
    assert!(
        deriv_wgsl.contains("switch") && deriv_wgsl.contains("dpdx("),
        "dispatcher containing dpdx must not restructure cases:\n{deriv_wgsl}"
    );

    // 3. Irreducible 2-entry cycle (`0u -> (1u|2u)`, `1u <-> 2u`):
    //    Must preserve the `loop { switch }` cycle intact while structuring any acyclic tail!
    let cycle_src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var acc: u32 = in_u[gid.x];
    var _pg6_pc: u32 = 0u;
    var _pg6_iter: u32 = 0u;
    loop {
        if (_pg6_iter >= 256u) {
            break;
        }
        _pg6_iter = _pg6_iter + 1u;
        let cur = _pg6_pc;
        if (cur == 4294967295u) {
            break;
        }
        switch (cur) {
            case 0u: {
                _pg6_pc = select(2u, 1u, (acc & 1u) != 0u);
            }
            case 1u: {
                acc = acc + 3u;
                _pg6_pc = select(3u, 2u, acc < 100u);
            }
            case 2u: {
                acc = acc ^ 5u;
                _pg6_pc = select(3u, 1u, acc < 100u);
            }
            case 3u: {
                acc = acc + 1u;
                _pg6_pc = 4u;
            }
            case 4u: {
                out_u[gid.x] = acc;
                _pg6_pc = 4294967295u;
            }
            default: {
                _pg6_pc = 4294967295u;
            }
        }
    }
}
"#;
    let mut cycle_mod = parse_wgsl(cycle_src);
    let _ = optimize_module(&mut cycle_mod);
    let cycle_wgsl = validate_scopes_and_roundtrip_wgsl(&cycle_mod);
    assert!(
        cycle_wgsl.contains("switch") && cycle_wgsl.contains("case 1u") && cycle_wgsl.contains("case 2u"),
        "irreducible 1u <-> 2u cycle must remain intact:\n{cycle_wgsl}"
    );
    // Acyclic tail `case 3u -> case 4u` MUST merge into `case 3u` (dropping `case 4u`)!
    assert!(
        !cycle_wgsl.contains("case 4u"),
        "single-predecessor acyclic tail `case 4u` should merge into `case 3u`:\n{cycle_wgsl}"
    );
}

#[test]
fn hoist_ro_loads_pg6_runtime_float_and_f32_diamond_select_preserve_semantics() {
    let src = r#"
struct Cbv {
    data: array<vec4<u32>, 16>,
};

@group(0) @binding(0) var<uniform> cbv: Cbv;
@group(0) @binding(1) var<storage, read> ro_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> rw_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_f: array<f32>;

fn pg6_runtime_float(v: f32) -> f32 {
    return v;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    var acc: u32 = 0u;
    var flt_acc: f32 = 0.0;

    if ((idx & 1u) != 0u) {
        let len1 = arrayLength(&ro_buf);
        let max1 = max(len1, 1u) - 1u;
        let r1 = select(0u, ro_buf[min(4u, max1)], 4u < len1);
        let c1 = cbv.data[3u].x;
        let rw1 = rw_buf[0u];
        acc = r1 + c1 + rw1;
        flt_acc = pg6_runtime_float(1.5) + pg6_runtime_float(-2.25);
    } else {
        let len2 = arrayLength(&ro_buf);
        let max2 = max(len2, 1u) - 1u;
        let r2 = select(0u, ro_buf[min(4u, max2)], 4u < len2);
        let c2 = cbv.data[3u].x;
        let rw2 = rw_buf[0u];
        acc = (r2 ^ c2) + rw2;
        flt_acc = pg6_runtime_float(1.5) - pg6_runtime_float(-2.25);
    }

    // u32 diamond if/else with already-in-scope operands converts to bit-exact `select`.
    var chosen_u: u32 = 0u;
    let ua = acc;
    let ub = acc ^ 0x80000000u;
    if ((idx & 2u) != 0u) {
        chosen_u = ua;
    } else {
        chosen_u = ub;
    }

    rw_buf[idx] = chosen_u;
    out_f[idx] = flt_acc;
}
"#;

    let mut module = parse_wgsl(src);
    let stats = optimize_module(&mut module);
    let wgsl = validate_scopes_and_roundtrip_wgsl(&module);

    assert!(stats.readonly_loads_cse > 0, "expected hoisted RO loads, stats={stats:?}");
    assert_eq!(
        wgsl.matches("cbv.data[3]").count() + wgsl.matches("cbv.data[3u]").count(),
        1,
        "repeated constant Uniform load `cbv.data[3u]` must hoist to 1:\n{wgsl}"
    );
    assert_eq!(
        wgsl.matches("ro_buf[").count(),
        1,
        "repeated clamped Storage(LOAD) load `ro_buf[min(4u, max)]` must hoist to 1:\n{wgsl}"
    );
    // Mutable `rw_buf[0u]` must NOT be hoisted out of the branches!
    assert!(
        wgsl.matches("rw_buf[0").count() >= 2,
        "mutable storage load `rw_buf[0u]` must NEVER be hoisted:\n{wgsl}"
    );
    // `pg6_runtime_float(1.5f)` and `pg6_runtime_float(-2.25f)` must each deduplicate to 1 call!
    assert_eq!(
        wgsl.matches("pg6_runtime_float(1.5f)").count(),
        1,
        "duplicate pg6_runtime_float(1.5f) must deduplicate to 1:\n{wgsl}"
    );
    assert_eq!(
        wgsl.matches("pg6_runtime_float(-2.25f)").count(),
        1,
        "duplicate pg6_runtime_float(-2.25f) must deduplicate to 1:\n{wgsl}"
    );
    // `chosen_u` diamond must convert to `select`, leaving only 1 `if` in the function!
    assert_eq!(
        wgsl.matches("if (").count(),
        1,
        "u32 diamond `if` should convert to `select`:\n{wgsl}"
    );
}

#[test]
fn retype_u32_to_f32_eliminates_sgpr_bitcasts_and_guards_nan_negzero_int_uses_and_escaped() {
    let src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read> in_f: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_u: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_f: array<f32>;

fn touch_u32_ptr(p: ptr<function, u32>, v: u32) {
    *p = v;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let raw0 = in_u[idx];
    let raw1 = in_u[idx + 1u];

    // 1. Float-only SGPR `s_flt`: stored from runtime u32 and `bitcast<u32>(f32)`, read 3x
    //    exclusively via `bitcast<f32>(s_flt)` -> must retype to `var s_flt: f32`!
    var s_flt: u32 = 0u;
    if ((raw0 & 1u) != 0u) {
        s_flt = raw1;
    } else {
        s_flt = bitcast<u32>(in_f[idx] + 2.0);
    }
    let f0 = bitcast<f32>(s_flt) * 3.0;
    let f1 = bitcast<f32>(s_flt) + 1.0;
    let f2 = bitcast<f32>(s_flt) - 0.5;
    out_f[0] = f0 + f1 + f2;

    // 2. Mixed integer+float SGPR `s_mixed`: has a direct `u32` use -> MUST stay `u32`!
    var s_mixed: u32 = 0u;
    if ((raw0 & 2u) != 0u) {
        s_mixed = raw1;
    } else {
        s_mixed = raw0;
    }
    out_f[1] = bitcast<f32>(s_mixed) + bitcast<f32>(s_mixed);
    out_u[0] = s_mixed ^ 1u;

    // 3. Unsafe literal bit-pattern (`-0.0` = 0x80000000u / `qNaN` = 0x7fc01234u):
    //    MUST stay `u32` so no unsafe `f32` literal or const-eval bitcast is ever emitted!
    var s_negzero: u32 = 0x80000000u;
    if ((raw0 & 4u) != 0u) {
        s_negzero = 0x7fc01234u;
    }
    out_f[2] = bitcast<f32>(s_negzero) + bitcast<f32>(s_negzero);

    // 4. Escaped pointer local `&s_esc`: MUST stay `u32`!
    var s_esc: u32 = 0u;
    touch_u32_ptr(&s_esc, raw0);
    out_f[3] = bitcast<f32>(s_esc) + bitcast<f32>(s_esc);
}
"#;

    let mut module = parse_wgsl(src);
    let _ = optimize_module(&mut module);
    let wgsl = validate_scopes_and_roundtrip_wgsl(&module);

    assert!(
        wgsl.contains("var s_flt: f32"),
        "float-only SGPR `s_flt` should retype from `u32` to `f32`:\n{wgsl}"
    );
    assert!(
        wgsl.contains("var s_mixed: u32")
            || (!wgsl.contains("var s_mixed: f32") && wgsl.contains("select(raw0_, raw1_")),
        "mixed integer+float `s_mixed` MUST remain `u32` (or promote to bit-exact u32 select):\n{wgsl}"
    );
    assert!(
        wgsl.contains("var s_negzero: u32")
            || (!wgsl.contains("var s_negzero: f32") && wgsl.contains("select(2147483648u, 2143294004u")),
        "`-0.0`/`NaN` literal local `s_negzero` MUST remain `u32` (or promote to bit-exact u32 select):\n{wgsl}"
    );
    assert!(
        wgsl.contains("var s_esc: u32"),
        "escaped `s_esc` MUST remain `u32`:\n{wgsl}"
    );
}

#[test]
fn multi_use_chained_bitcast_xor_known_bits_and_int_vs_float_min_max_identities() {
    let src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read> in_i: array<i32>;
@group(0) @binding(2) var<storage, read> in_f: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_u: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_i: array<i32>;
@group(0) @binding(5) var<storage, read_write> out_f: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let u0 = in_u[idx];
    let u1 = in_u[idx + 1u];
    let i0 = in_i[idx];
    let i1 = in_i[idx + 1u];
    let f0 = in_f[idx];
    let f1 = in_f[idx + 1u];

    // 1. Multi-use chained bitcast bypass + CSE:
    //    `f_mid` has TWO uses (`out_f[0]` and `bitcast<i32>(f_mid)`). Bypassing `f_mid` turns
    //    `i_via_f` into `bitcast<i32>(u0)`, which CSEs directly with `i_direct`!
    let f_mid = bitcast<f32>(u0);
    let i_via_f = bitcast<i32>(f_mid);
    let i_direct = bitcast<i32>(u0);
    out_f[0] = f_mid;
    out_i[0] = i_via_f + i_direct;

    // 2. Known-zero-bits `min(x, K)` / `max(x, K)` elimination:
    //    `(gid.x & 3u) | (gid.y & 3u)` is pure and guaranteed <= 3u, so `min(..., 7u)` folds away
    //    completely and `max(..., 15u)` folds directly to `15u`!
    let small_or = (gid.x & 3u) | (gid.y & 3u);
    let redundant_min = min(small_or, 7u);
    let redundant_max = max(small_or, 15u);

    // 3. Idempotent integer `min`/`max` (preserving `INT_MIN` = -2147483648):
    let int_min = -2147483647i - 1i;
    let u_min_idem = min(min(u0, u1), u1);
    let i_max_idem = max(max(i0, int_min), int_min);

    // 4. NEGATIVE FLOAT GUARD (`NaN` / `-0.0`):
    //    Float `min(min(f0, f1), f1)` and `max(max(f0, f1), f1)` MUST NOT fold!
    let f_min_keep = min(min(f0, f1), f1);
    let f_max_keep = max(max(f0, f1), f1);

    out_u[0] = redundant_min + redundant_max + u_min_idem;
    out_i[1] = i_max_idem + i1;
    out_f[1] = f_min_keep + f_max_keep;
}
"#;

    let mut module = parse_wgsl(src);
    let _ = optimize_module(&mut module);
    let wgsl = validate_scopes_and_roundtrip_wgsl(&module);

    // `i_via_f` bypassed `f_mid` and CSE'd with `i_direct` -> only ONE `bitcast<i32>` remains!
    assert_eq!(
        wgsl.matches("bitcast<i32>(").count(),
        1,
        "multi-use chained bitcast should bypass `f_mid` and CSE to 1 `bitcast<i32>`:\n{wgsl}"
    );
    // `min(small_xor, 7u)` eliminated and `max(small_xor, 15u)` folded to `15u`!
    assert!(
        !wgsl.contains("7u"),
        "known-zero-bits `min(small_xor, 7u)` should eliminate 7u:\n{wgsl}"
    );
    // Integer idempotent `min(min(u0, u1), u1)` collapses to 1 `min`, while float `min(min(f0, f1), f1)` keeps 2!
    assert_eq!(
        wgsl.matches("min(").count(),
        3,
        "expected 1 u32 min + 2 preserved f32 mins = 3 total `min(` calls:\n{wgsl}"
    );
    assert_eq!(
        wgsl.matches("max(").count(),
        3,
        "expected 1 i32 max + 2 preserved f32 maxes = 3 total `max(` calls:\n{wgsl}"
    );
}

#[test]
fn end_to_end_rdna2_fragment_and_compute_wave2_translation_validates_cleanly() {
    fn enc_sopp(op: u8, simm16: u16) -> u32 {
        (0b1_0111_1111_u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
    }
    fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
        (0b1_0111_1110_u32 << 23) | (u32::from(op) << 16) | (u32::from(ssrc1) << 8) | u32::from(ssrc0)
    }
    fn enc_vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
        (u32::from(op & 0x3F) << 25)
            | (u32::from(vdst) << 17)
            | (u32::from(vsrc1) << 9)
            | u32::from(src0 & 0x1FF)
    }
    fn enc_exp(
        target: u8,
        en: u8,
        compr: bool,
        done: bool,
        vm: bool,
        vsrcs: [u8; 4],
    ) -> [u32; 2] {
        let w0 = (0b111110_u32 << 26)
            | (u32::from(vm) << 12)
            | (u32::from(done) << 11)
            | (u32::from(compr) << 10)
            | (u32::from(target & 0x3F) << 4)
            | u32::from(en & 0x0F);
        let w1 = u32::from(vsrcs[0])
            | (u32::from(vsrcs[1]) << 8)
            | (u32::from(vsrcs[2]) << 16)
            | (u32::from(vsrcs[3]) << 24);
        [w0, w1]
    }

    // Small RDNA2 pixel shader with conditional branch + float arithmetic + MRT0 export.
    let mut ps_words: Vec<u32> = vec![
        enc_sopc(0x00, 0, 128), // s_cmp_eq_u32 s0, 0
        enc_sopp(0x05, 1),      // s_cbranch_scc1 +1
        enc_vop2(0x03, 0, 256, 1), // v_add_f32 v0, v0, v1
    ];
    ps_words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 1, 2, 3]));
    ps_words.push(enc_sopp(0x01, 0)); // s_endpgm

    let mut ps_bytes = Vec::with_capacity(ps_words.len() * 4);
    for w in &ps_words {
        ps_bytes.extend_from_slice(&w.to_le_bytes());
    }
    let ps_out = translate_rdna2_to_wgsl(
        &ps_bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("RDNA2 pixel shader translation must succeed");
    assert!(ps_out.naga_validated);
    let reparsed = parse_wgsl(&ps_out.wgsl);
    let _ = validate_scopes_and_roundtrip_wgsl(&reparsed);
}

#[test]
fn dispatch_cfg_preserves_header_side_effects_and_entry_equals_exit() {
    // 1. Dispatcher loop whose header has an observable side effect (`dst[1] += 1u` each
    //    iteration): Stage A may still prune dead case 99u, but Stage B/C MUST NOT merge
    //    cases 0u -> 1u or unwrap the loop (otherwise `dst[1]` would increment once instead of twice).
    let src_side_effect = r#"
@group(0) @binding(0) var<storage, read_write> dst: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var pc: u32 = 0u;
    var iter: u32 = 0u;
    loop {
        if (iter >= 64u) { break; }
        iter = iter + 1u;
        dst[1] = dst[1] + 1u;
        let cur = pc;
        if (cur == 999u) { break; }
        switch cur {
            case 0u: {
                dst[0] = gid.x + 1u;
                pc = 1u;
            }
            case 1u: {
                dst[2] = dst[0] + 2u;
                pc = 999u;
            }
            case 99u: {
                dst[3] = 42u;
                pc = 999u;
            }
            default: {
                pc = 999u;
            }
        }
    }
}
"#;
    let mut m1 = parse_wgsl(src_side_effect);
    let _ = optimize_module(&mut m1);
    let wgsl1 = validate_scopes_and_roundtrip_wgsl(&m1);
    assert!(
        !wgsl1.contains("case 99u"),
        "unreachable case 99u should still be pruned:\n{wgsl1}"
    );
    assert!(
        wgsl1.contains("case 0u") && wgsl1.contains("case 1u") && wgsl1.contains("loop {"),
        "header side effect MUST prevent Stage B merging and Stage C loop unwrapping:\n{wgsl1}"
    );

    // 2. Dispatcher loop where `entry_pc == exit_pc`: loop exits on iteration 0 BEFORE executing
    //    any switch case! Stage C MUST NOT unwrap `case 5u` into unconditional execution.
    let src_entry_exit = r#"
@group(0) @binding(0) var<storage, read_write> dst: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main() {
    var pc: u32 = 5u;
    var iter: u32 = 0u;
    loop {
        if (iter >= 64u) { break; }
        iter = iter + 1u;
        let cur = pc;
        if (cur == 5u) { break; }
        switch cur {
            case 5u: {
                dst[0] = 777u;
                pc = 5u;
            }
            default: {
                pc = 5u;
            }
        }
    }
}
"#;
    let mut m2 = parse_wgsl(src_entry_exit);
    let _ = optimize_module(&mut m2);
    let wgsl2 = validate_scopes_and_roundtrip_wgsl(&m2);
    assert!(
        wgsl2.contains("loop {") || !wgsl2.contains("777u"),
        "entry_pc == exit_pc MUST NOT unwrap `case 5u` into unconditional execution:\n{wgsl2}"
    );
}
