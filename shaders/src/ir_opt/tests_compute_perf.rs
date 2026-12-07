//! Compute-shader codegen optimization & safety-contract tests (`#663`, `#2578`).
//!
//! Verifies both measurable IR/WGSL instruction & local-variable reductions on realistic lowered
//! RDNA2 compute loops and strict bit-exactness / `wgsl_safety::validate_module_expression_scopes`
//! invariants (`NaN`, `-0.0`, `INT_MIN`, signed vs unsigned shifts, divergent barriers, and
//! WGSL/Tint const-eval safety).

use naga::Module;
use naga::valid::{Capabilities, ValidationFlags, Validator};

use super::{optimize_module, validate_module_expression_scopes};
use crate::rdna2_to_wgsl::{Rdna2StageOverride, Rdna2TranslateOptions, translate_rdna2_to_wgsl};
use crate::wave_emul::split_paired_branch_barriers;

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

fn count_module_exprs(module: &Module) -> usize {
    let ep_exprs: usize = module
        .entry_points
        .iter()
        .map(|ep| ep.function.expressions.len())
        .sum();
    let fn_exprs: usize = module
        .functions
        .iter()
        .map(|(_, f)| f.expressions.len())
        .sum();
    ep_exprs + fn_exprs
}

fn count_module_locals(module: &Module) -> usize {
    let ep_locals: usize = module
        .entry_points
        .iter()
        .map(|ep| ep.function.local_variables.len())
        .sum();
    let fn_locals: usize = module
        .functions
        .iter()
        .map(|(_, f)| f.local_variables.len())
        .sum();
    ep_locals + fn_locals
}

#[test]
fn heavy_compute_loop_reduces_array_length_stride_div_shifts_and_scratch_locals() {
    // Realistic lowered RDNA2 compute loop:
    // - Loop-invariant stride/shift/divisor SGPR locals feeding runtime-sized storage accesses
    // - Repeated `arrayLength(&buf)` + `max(len, 1u) - 1u` bounds clamping per load/store
    // - `exec_mask` / `scc` / `vcc` scratch locals + early-exit guard `if (exec_mask == 0u) { break; }`
    // - Bitfield shift-mask extraction, `bitcast<i32>` equality, and dead scratch overwrites
    let src = r#"
@group(0) @binding(0) var<storage, read> src_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst_buf: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var s_stride: u32 = 16u;
    var s_shift: u32 = 2u;
    var s_off: u32 = 0u;
    var s_iters: u32 = 32u;
    var v_idx: u32 = gid.x;
    var v_acc: u32 = 0u;
    var scc: bool = false;
    var vcc: bool = false;
    var exec_mask: u32 = 1u;
    var i: u32 = 0u;

    loop {
        if (i >= s_iters) {
            break;
        }
        // Dead branch implied by `exec_mask == 1u` (loop-invariant) and `i < 32u`.
        if (exec_mask == 0u) {
            break;
        }
        if (exec_mask != 0u) {
            // Buffer load 1 with `arrayLength` clamping + local stride/divisor/shift forwarding.
            let len1 = arrayLength(&src_buf);
            let max1 = max(len1, 1u) - 1u;
            let byte_addr1 = ((v_idx + i) * s_stride) + s_off;
            let word1 = byte_addr1 / s_stride;
            let rem1 = (v_idx + i) % s_stride;
            let idx1 = min((word1 << s_shift) + rem1, max1);
            let raw1 = src_buf[idx1];

            // Buffer load 2 on the SAME buffer: `arrayLength` + `max` + `sub` must CSE!
            let len2 = arrayLength(&src_buf);
            let max2 = max(1u, len2) - 1u;
            let idx2 = min(idx1 + 1u, max2);
            let raw2 = src_buf[idx2];

            // RDNA2 byte-extract / align / bitcast-eq / exec-mask patterns.
            let hi_byte = (raw1 >> 24u) & 0xFFu;
            let aligned = ((raw2 >> 2u) << 2u) & 0xFFFFFFFCu;
            let lo24 = (raw1 << 8u) >> 8u;
            vcc = bitcast<i32>(hi_byte) == bitcast<i32>(aligned);
            scc = select(0u, 1u, vcc) > 0u;
            let chosen = select(lo24, hi_byte, scc);
            v_acc = v_acc + chosen;
        }
        i = i + 1u;
    }

    // Repeated `arrayLength` on writable storage buffer must also CSE cleanly.
    let dlen1 = arrayLength(&dst_buf);
    let dmax1 = max(dlen1, 1u) - 1u;
    dst_buf[min(v_idx, dmax1)] = v_acc;
    let dlen2 = arrayLength(&dst_buf);
    let dmax2 = max(dlen2, 1u) - 1u;
    dst_buf[min(v_idx + 1u, dmax2)] = v_acc ^ 1u;
}
"#;

    let mut module = parse_wgsl(src);
    let exprs_before = count_module_exprs(&module);
    let locals_before = count_module_locals(&module);
    let wgsl_before = validate_scopes_and_roundtrip_wgsl(&module);

    let stats = optimize_module(&mut module);
    let exprs_after = count_module_exprs(&module);
    let locals_after = count_module_locals(&module);
    let wgsl_after = validate_scopes_and_roundtrip_wgsl(&module);

    assert!(
        exprs_after * 100 <= exprs_before * 70,
        "expected >=30% expression reduction ({exprs_before} -> {exprs_after}), stats={stats:?}\nWGSL:\n{wgsl_after}"
    );
    assert!(
        locals_after <= 2,
        "expected only loop-carried `v_acc` and `i` to survive (locals {locals_before} -> {locals_after}):\n{wgsl_after}"
    );
    assert!(
        wgsl_after.len() < wgsl_before.len(),
        "expected WGSL byte shrink ({} -> {})",
        wgsl_before.len(),
        wgsl_after.len()
    );
    assert_eq!(
        wgsl_after.matches("arrayLength((&src_buf))").count()
            + wgsl_after.matches("arrayLength(&src_buf)").count(),
        1,
        "duplicate arrayLength(&src_buf) must CSE to 1:\n{wgsl_after}"
    );
    assert_eq!(
        wgsl_after.matches("arrayLength((&dst_buf))").count()
            + wgsl_after.matches("arrayLength(&dst_buf)").count(),
        1,
        "duplicate arrayLength(&dst_buf) on read_write storage must CSE to 1:\n{wgsl_after}"
    );
    // Forwarded constant divisor/modulo `s_stride = 16u` must strength-reduce away `/` and `%`!
    assert!(
        !wgsl_after.contains(" / ") && !wgsl_after.contains(" % "),
        "forwarded power-of-two u32 div/mod must strength-reduce to shift/and:\n{wgsl_after}"
    );
    // `bitcast<i32>(a) == bitcast<i32>(b)` must cancel cleanly!
    assert!(
        !wgsl_after.contains("bitcast<i32>"),
        "bitcast<i32> equality must cancel to u32 equality:\n{wgsl_after}"
    );
    // `exec_mask`, `scc`, `vcc`, `s_stride`, `s_shift`, `s_off`, `s_iters`, `v_idx` must be pruned!
    for dead_name in [
        "var s_stride",
        "var s_shift",
        "var s_off",
        "var s_iters",
        "var scc",
        "var vcc",
        "var exec_mask",
    ] {
        assert!(
            !wgsl_after.contains(dead_name),
            "dead local `{dead_name}` should be eliminated:\n{wgsl_after}"
        );
    }
}

#[test]
fn shift_mask_bitfield_and_comparison_identities_preserve_signed_and_float_edge_cases() {
    let src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read> in_i: array<i32>;
@group(0) @binding(2) var<storage, read> in_f: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_u: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_i: array<i32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let u = in_u[idx];
    let u2 = in_u[idx + 1u];
    let s = in_i[idx];
    let f = in_f[idx];
    let f2 = in_f[idx + 1u];
    let b = (u != 0u);

    // 1. Safe u32 shift-mask / bitfield / absorption / multiply-shift simplifications.
    let u_hi = (u >> 24u) & 0xFFu;               // -> u >> 24u
    let u_lo24 = (u << 8u) >> 8u;                // -> u & 0x00FFFFFFu
    let u_align = (u >> 2u) << 2u;               // -> u & 0xFFFFFFFCu
    let u_sh_mask = (u << 2u) & 0xFFFFFFFCu;     // -> u << 2u
    let u_zero_sh = (u & 0xFFu) >> 8u;           // -> 0u
    let u_abs_and = (u | 0xFF00u) & 0xFFu;       // -> u & 0xFFu
    let u_abs_or = (u & 0xFFFFFF00u) | 0xFFu;    // -> u | 0xFFu
    let u_mul_sh = (u << 2u) * 3u;               // -> u * 12u
    let u_comp_and = u & (~u);                   // -> 0u
    let u_comp_or = u | (~u);                    // -> 0xFFFFFFFFu
    let u_not_xor = (~u) ^ 0xFFFFFFFFu;          // -> u
    let u_bool_mask = u32(b) & 1u;               // -> u32(b)
    let u_rt_cast = u32(i32(u));                 // -> u

    // 2. Integer comparisons, bool-cast comparisons, offset folding, and bitcast-eq.
    let c_bool_cast = u32(b) > 0u;               // -> b
    let c_offset = (u + 5u) == 12u;              // -> u == 7u
    let c_taut = (u >= 0u) && (u == u);          // -> true
    let c_contra = (u < 0u) || (b && !b);        // -> false
    let c_bc_int = bitcast<i32>(u) == bitcast<i32>(u2); // -> u == u2

    // 3. Nested same-condition select + chained swizzle composition.
    let nested_sel = select(u2, select(u_hi, u_lo24, b), b); // -> select(u2, u_lo24, b)
    let v4 = vec4<u32>(u, u2, u_hi, u_lo24);
    let swiz = v4.wzyx.wzyx;                     // -> v4

    // 4. NEGATIVE SAFETY GUARDS (MUST NEVER BE BROKEN!):
    //    - Signed `((s << 8u) >> 8u)` is sign-extension, NEVER `& 0x00FFFFFFi`!
    //    - Signed `(s >> 24u) & 0xFFi` clears sign-extended upper bits, NEVER `s >> 24u`!
    //    - Float `f == f` (`NaN != NaN`) and `bitcast<u32>(f) == bitcast<u32>(f2)` (`-0.0` vs `+0.0`)
    //      MUST NEVER fold or unwrap!
    let s_sext = (s << 8u) >> 8u;
    let s_ashr_mask = (s >> 24u) & 255i;
    let s_align = (s >> 2u) << 2u;               // Safe for i32 too -> s & -4i!
    let f_self_eq = (f == f);
    let f_bits_eq = bitcast<u32>(f) == bitcast<u32>(f2);

    out_u[0] = u_hi + u_lo24 + u_align + u_sh_mask + u_zero_sh + u_abs_and + u_abs_or
        + u_mul_sh + u_comp_and + u_comp_or + u_not_xor + u_bool_mask + u_rt_cast
        + nested_sel + swiz.x;
    out_u[1] = select(0u, 1u, c_bool_cast)
        + select(0u, 2u, c_offset)
        + select(0u, 4u, c_taut)
        + select(0u, 8u, c_contra)
        + select(0u, 16u, c_bc_int)
        + select(0u, 32u, f_self_eq)
        + select(0u, 64u, f_bits_eq);
    out_i[0] = s_sext + s_ashr_mask + s_align;
}
"#;

    let mut module = parse_wgsl(src);
    let exprs_before = count_module_exprs(&module);
    let stats = optimize_module(&mut module);
    let exprs_after = count_module_exprs(&module);
    let wgsl = validate_scopes_and_roundtrip_wgsl(&module);

    assert!(
        exprs_after < exprs_before,
        "expected expression shrink ({exprs_before} -> {exprs_after}), stats={stats:?}"
    );
    assert!(
        stats.identities_simplified >= 15,
        "expected >= 15 algebraic identities simplified, got {stats:?}\nWGSL:\n{wgsl}"
    );
    // Offset folding `(u + 5u) == 12u -> u == 7u`
    assert!(
        wgsl.contains("7u"),
        "expected `(u + 5u) == 12u` folded to `7u`:\n{wgsl}"
    );
    // `(u << 2u) * 3u -> u * 12u`
    assert!(
        wgsl.contains("12u"),
        "expected `(u << 2u) * 3u` folded to `12u`:\n{wgsl}"
    );
    // Signed sign-extension `(s << 8u) >> 8u` and `(s >> 24u) & 255i` MUST be preserved!
    assert!(
        wgsl.contains("<< 8u") && wgsl.contains(">> 8u"),
        "signed i32 sign-extension `(s << 8u) >> 8u` MUST be preserved:\n{wgsl}"
    );
    assert!(
        wgsl.contains(">> 24u") && wgsl.contains("255i"),
        "signed i32 arithmetic shift + mask `(s >> 24u) & 255i` MUST be preserved:\n{wgsl}"
    );
    // Float `f == f` and `bitcast<u32>(f) == bitcast<u32>(f2)` MUST be preserved!
    assert!(
        wgsl.contains("bitcast<u32>("),
        "float bitcast equality must NEVER unwrap to float equality:\n{wgsl}"
    );
    assert!(
        wgsl.contains("(f == f)") || wgsl.contains("== f"),
        "float self-equality `f == f` must NEVER fold to true (NaN != NaN):\n{wgsl}"
    );
}

#[test]
fn path_sensitive_branches_constant_switch_single_iter_loop_and_select_fold_cleanly() {
    let src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let x = in_u[idx];
    let y = in_u[idx + 1u];
    var res: u32 = 0u;

    // 1. Single-iteration loop with trailing unconditional `break` unwraps to straight-line code.
    var once: u32 = 0u;
    loop {
        once = x + 3u;
        break;
    }

    // 2. Constant-selector `switch` folds directly to matching arm (no inner `break`).
    var pc: u32 = 2u;
    switch (pc) {
        case 0u: {
            res = 111u;
        }
        case 2u: {
            res = once + 10u;
        }
        default: {
            res = 999u;
        }
    }

    // 3. Path-sensitive `If` implication + `Select` folding inside dominating `If`.
    let cond = (x == 0u);
    if (cond) {
        // Implied false: `x != 0u` is provably false here!
        if (x != 0u) {
            res = 7777u;
        }
        // Path-sensitive `select`: `cond` is known true -> selects `y + 1u`!
        let picked = select(x + 99u, y + 1u, cond);
        res = res + picked;
    } else {
        // Implied true: `x != 0u` is provably true here!
        if (x == 0u) {
            res = 8888u;
        }
    }

    // 4. `if (!c) {} else { B }` flips to `if (c) { B }` eliminating `!` and empty accept arm.
    let flag = (y < 10u);
    if (!flag) {
    } else {
        res = res + 42u;
    }

    // 5. Same-value merge across `If`/`Else`: both arms set `converged = 7u`.
    var converged: u32 = 0u;
    if (flag) {
        converged = 7u;
    } else {
        converged = 7u;
    }

    // 6. Early-exit `if (done) { return; }`: post-`If` knows `!done`!
    let done = (x == 5u);
    if (done) {
        out_u[idx] = res + converged;
        return;
    }
    if (x == 5u) {
        res = 6666u;
    }

    out_u[idx] = res + converged;
}
"#;

    let mut module = parse_wgsl(src);
    let stats = optimize_module(&mut module);
    let wgsl = validate_scopes_and_roundtrip_wgsl(&module);

    assert!(
        stats.dead_branches_folded >= 5,
        "expected >= 5 dead branch/switch/loop folds, got {stats:?}\nWGSL:\n{wgsl}"
    );
    // Single-iteration loop and constant switch must both disappear!
    assert!(
        !wgsl.contains("loop {"),
        "single-iteration loop should unwrap:\n{wgsl}"
    );
    assert!(
        !wgsl.contains("switch "),
        "constant switch should fold:\n{wgsl}"
    );
    // All provably dead sentinel values must be completely eliminated!
    for dead_sentinel in ["111u", "999u", "7777u", "8888u", "6666u", "99u"] {
        assert!(
            !wgsl.contains(dead_sentinel),
            "dead path sentinel `{dead_sentinel}` should be folded away:\n{wgsl}"
        );
    }
    // `converged` merged to constant `7u` and pruned!
    assert!(
        !wgsl.contains("var converged"),
        "convergent local `converged` should forward to `7u` and be pruned:\n{wgsl}"
    );
}

#[test]
fn preserves_switch_with_conditional_break_and_divergent_barriers_under_split() {
    // 1. A `switch` inside a `loop` whose matching case has a conditional `break` MUST NOT fold
    //    (inlining that `break` would erroneously break out of the enclosing `loop`!).
    // 2. A nested `if` containing `workgroupBarrier()` must preserve strict WGSL lexical scopes
    //    across both `optimize_module` and `split_paired_branch_barriers` (#2578).
    let src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;
var<workgroup> lds: array<u32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let cond = (in_u[0] != 0u);
    var acc: u32 = 0u;
    var i: u32 = 0u;

    loop {
        if (i >= 4u) {
            break;
        }
        var sel: u32 = 1u;
        switch (sel) {
            case 1u: {
                acc = acc + i;
                if (in_u[i] == 0u) {
                    break;
                }
                acc = acc + 10u;
            }
            default: {}
        }
        i = i + 1u;
    }

    var v_a: u32 = 0u;
    var v_b: u32 = 0u;
    if (cond) {
        v_a = in_u[tid] + 1u;
        lds[tid] = v_a;
        workgroupBarrier();
        acc = acc + lds[(tid + 1u) & 63u] + v_a;
    } else {
        v_b = in_u[tid] + 2u;
        lds[tid] = v_b;
        workgroupBarrier();
        acc = acc + lds[(tid + 1u) & 63u] + v_b;
    }

    out_u[gid.x] = acc;
}
"#;

    let mut module = parse_wgsl(src);
    let _stats = optimize_module(&mut module);
    let wgsl1 = validate_scopes_and_roundtrip_wgsl(&module);

    // Switch with interior conditional `break` inside `loop` MUST remain a `switch`!
    assert!(
        wgsl1.contains("switch "),
        "switch with interior conditional break inside loop MUST NOT inline break into loop:\n{wgsl1}"
    );
    assert!(
        wgsl1.contains("workgroupBarrier()"),
        "workgroupBarrier() must never be dropped:\n{wgsl1}"
    );

    // Also verify post-opt `split_paired_branch_barriers` preserves strict lexical scopes (#2578)!
    let _split = split_paired_branch_barriers(&mut module);
    let _wgsl2 = validate_scopes_and_roundtrip_wgsl(&module);
}

#[test]
fn const_eval_traps_nan_negzero_and_intmin_stay_bit_exact() {
    // Verify that loosening `local_forward` / `simplify` for runtime-sized storage arrays and
    // safe u32 divisors/shifts NEVER breaks Tint/WGSL const-eval guards on:
    // - `NaN` (`0x7fc00001u`), `-0.0` (`0x80000000u`), `+Inf` (`0x7f800000u`)
    // - `i32::MIN / -1i`, `i32::MIN % -1i`, `10u / 0u`, `x << 32u`
    // - Fixed-size array OOB `arr[99u]`
    let src = r#"
@group(0) @binding(0) var<storage, read_write> out_u: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_i: array<i32>;
@group(0) @binding(2) var<storage, read_write> out_f: array<f32>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var nan_bits: u32 = 0x7fc00001u;
    var neg_zero_bits: u32 = 0x80000000u;
    var inf_bits: u32 = 0x7f800000u;
    var zero_u: u32 = 0u;
    var sh32: u32 = 32u;
    var min_i: i32 = 0i;
    min_i = -2147483647i - 1i;
    var neg1_i: i32 = -1i;
    var oob_idx: u32 = 99u;
    var fixed_arr: array<u32, 4>;
    fixed_arr[0] = 1u;
    fixed_arr[1] = 2u;
    fixed_arr[2] = 3u;
    fixed_arr[3] = 4u;

    let f_nan = bitcast<f32>(nan_bits);
    let f_nz = bitcast<f32>(neg_zero_bits);
    let f_inf = bitcast<f32>(inf_bits);
    let bad_div_u = 10u / zero_u;
    let bad_sh = gid.x << sh32;
    let bad_div_i = min_i / neg1_i;
    let bad_mod_i = min_i % neg1_i;
    let oob_elem = fixed_arr[oob_idx];

    out_u[0] = bad_div_u + bad_sh + oob_elem;
    out_i[0] = bad_div_i + bad_mod_i;
    out_f[0] = f_nan + f_nz + f_inf;
}
"#;

    let mut module = parse_wgsl(src);
    let _stats = optimize_module(&mut module);
    let wgsl = validate_scopes_and_roundtrip_wgsl(&module);

    assert!(
        !wgsl.contains("10u / 0u"),
        "must not form const div-by-zero:\n{wgsl}"
    );
    assert!(
        !wgsl.contains("<< 32u"),
        "must not form const shift >= 32:\n{wgsl}"
    );
    assert!(
        !wgsl.contains("fixed_arr[99u]"),
        "must not form const OOB index:\n{wgsl}"
    );
    assert!(
        !wgsl.contains("bitcast<f32>(2143289345u)") && !wgsl.contains("bitcast<f32>(2139095040u)"),
        "must not emit Tint-rejected const-eval NaN/Inf bitcast<f32>:\n{wgsl}"
    );
}

#[test]
fn end_to_end_rdna2_compute_loop_optimizes_cleanly_with_valid_scopes() {
    fn enc_sopk(op: u8, sdst: u8, simm16: u16) -> u32 {
        (0b1011u32 << 28)
            | (u32::from(op & 0x1F) << 23)
            | (u32::from(sdst & 0x7F) << 16)
            | u32::from(simm16)
    }
    fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
        (0b10u32 << 30)
            | (u32::from(op & 0x7F) << 23)
            | (u32::from(sdst & 0x7F) << 16)
            | (u32::from(ssrc1) << 8)
            | u32::from(ssrc0)
    }
    fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
        (0b1_0111_1110_u32 << 23)
            | (u32::from(op & 0x7F) << 16)
            | (u32::from(ssrc1) << 8)
            | u32::from(ssrc0)
    }
    fn enc_sopp(op: u8, simm16: u16) -> u32 {
        (0b1_0111_1111_u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
    }
    fn enc_vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
        (u32::from(op & 0x3F) << 25)
            | (u32::from(vdst) << 17)
            | (u32::from(vsrc1) << 9)
            | u32::from(src0 & 0x1FF)
    }
    fn enc_mubuf(op: u8, offset: u16, vdata: u8, vaddr: u8, srsrc_q: u8) -> [u32; 2] {
        let w0 = (0b11_1000_u32 << 26) | (u32::from(op & 0x7F) << 18) | u32::from(offset & 0xFFF);
        let w1 = u32::from(vaddr)
            | (u32::from(vdata) << 8)
            | (u32::from(srsrc_q & 0x1F) << 16)
            | (0x80u32 << 24);
        [w0, w1]
    }

    // Synthetic RDNA2 compute shader with a counted loop doing vector ALU + buffer loads/stores:
    //   s_movk_i32 s4, 0          (loop counter)
    //   s_movk_i32 s5, 8          (loop limit)
    //   v_lshlrev_b32 v1, 2, v0   (byte offset = gid.x << 2)
    // loop:
    //   buffer_load_dword v2, v1, s[0:3], 0 offen
    //   v_and_b32 v3, 0xFF, v2    (dead-if-overwritten / mask chain)
    //   v_or_b32  v3, 0, v2       (identity OR 0)
    //   v_add_nc_u32 v4, v3, v4
    //   s_add_u32 s4, s4, 1       (sets scc, overwritten below!)
    //   s_cmp_lt_u32 s4, s5       (sets scc)
    //   s_cbranch_scc1 -7         (back to loop)
    //   buffer_store_dword v4, v1, s[0:3], 0 offen
    //   s_endpgm
    let load0 = enc_mubuf(0x14, 0, 2, 1, 0);
    let store0 = enc_mubuf(0x1C, 0, 4, 1, 0);
    let words: Vec<u32> = vec![
        enc_sopk(0x00, 4, 0),      // s_movk_i32 s4, 0
        enc_sopk(0x00, 5, 8),      // s_movk_i32 s5, 8
        enc_vop2(0x18, 1, 130, 0), // v_lshlrev_b32 v1, 2, v0
        // loop body (pc = 3 dwords):
        load0[0],
        load0[1],
        enc_vop2(0x1B, 3, 128, 2), // v_and_b32 v3, 0, v2 (overwritten next!)
        enc_vop2(0x1C, 3, 128, 2), // v_or_b32 v3, 0, v2
        enc_vop2(0x25, 4, 256 + 3, 4), // v_add_nc_u32 v4, v3, v4
        enc_sop2(0x00, 4, 4, 129), // s_add_u32 s4, s4, 1
        enc_sopc(0x0A, 4, 5),      // s_cmp_lt_u32 s4, s5
        enc_sopp(0x05, (-8i16) as u16), // s_cbranch_scc1 back to load0
        store0[0],
        store0[1],
        enc_sopp(0x01, 0), // s_endpgm
    ];
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }

    let res = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("RDNA2 compute loop must translate, optimize, and pass all Naga + scope checks");

    assert!(
        res.ir_opt.total_changes() > 0,
        "expected ir_opt to optimize lowered RDNA2 compute loop: {:?}",
        res.ir_opt
    );
    // Verify emitted WGSL round-trips cleanly through Naga's parser + validator.
    let reparsed = parse_wgsl(&res.wgsl);
    validate_module_expression_scopes(&reparsed).expect("re-parsed WGSL scopes must validate");
}

#[test]
fn known_bits_and_andn2_select_shrink_exec_mask_and_preserve_signed_and_float_edge_cases() {
    let src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read> in_f: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_u: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_i: array<i32>;
@group(0) @binding(4) var<storage, read_write> out_f: array<f32>;

fn touch_ptr(p: ptr<function, u32>, v: u32) {
    *p = v;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let x = in_u[idx];
    let y = in_u[idx + 1u];
    let fx = in_f[idx];

    // 1. Boolean-valued `u32` local (`exec_mask`): upper 31 bits provably zero across all stores.
    var exec_mask: u32 = 1u;
    let c0 = (x < 10u);
    let c1 = (y > 20u);
    exec_mask = exec_mask & select(0u, 1u, c0);
    // Redundant `& 1u` on 0/1 local and redundant inner mask `(x & 1u) & exec_mask`.
    out_u[0] = exec_mask & 1u;
    out_u[1] = (x & 1u) & exec_mask;
    // Bit-exact `andn2` with select mask: `exec_mask & ~(select(0u, exec_mask, c1))` -> `select(exec_mask, 0u, c1)`.
    let em_snap = exec_mask;
    out_u[2] = em_snap & ~(select(0u, em_snap, c1));

    // 2. Disjoint known-zero bits & impossible equality & zeroing non-nested shift (on pure inputs).
    let px = gid.x;
    let py = gid.y;
    out_u[3] = (px & 0xffu) & (py << 8u);
    out_u[4] = select(11u, 22u, (px & 0xfu) == 0x100u);
    out_u[5] = (px & 0xffu) >> 8u;

    // 3. `exec_mask != 0u` implies `exec_mask == 1u` inside branch.
    if (exec_mask != 0u) {
        out_u[6] = exec_mask + 9u;
    }

    // 4. NEGATIVE GUARDS:
    // (a) Escaped `u32` local must NOT be assumed 0/1.
    var esc: u32 = 1u;
    touch_ptr(&esc, x);
    out_u[7] = esc & 1u;

    // (b) Signed `i32` arithmetic right shift and `INT_MIN` must NEVER be broken.
    let si = bitcast<i32>(x);
    out_i[0] = (si & 0xffi) >> 8u;
    out_i[1] = abs(bitcast<i32>(0x80000000u));

    // (c) IEEE-754 float identities (`fx * 0.0`, `fx + 0.0`, `-0.0` / `NaN` bit patterns) untouched.
    out_f[0] = fx * 0.0;
    out_f[1] = fx + 0.0;
    out_f[2] = bitcast<f32>(x | 0x80000000u);
}
"#;

    let mut module = parse_wgsl(src);
    let stats = optimize_module(&mut module);
    let wgsl = validate_scopes_and_roundtrip_wgsl(&module);

    assert!(
        stats.identities_simplified >= 5,
        "expected known-bits simplifications, got {stats:?}\nWGSL:\n{wgsl}"
    );
    assert!(
        wgsl.contains("out_u[3] = 0u;"),
        "disjoint `(x & 0xffu) & (y << 8u)` should fold to 0u:\n{wgsl}"
    );
    assert!(
        wgsl.contains("out_u[4] = 11u;"),
        "impossible `(x & 0xfu) == 0x100u` should fold to false -> 11u:\n{wgsl}"
    );
    assert!(
        wgsl.contains("out_u[5] = 0u;"),
        "zeroing `(x & 0xffu) >> 8u` should fold to 0u:\n{wgsl}"
    );
    assert!(
        wgsl.contains("out_u[6] = 10u;"),
        "`exec_mask != 0u` should propagate `exec_mask == 1u` -> `1u + 9u = 10u`:\n{wgsl}"
    );
    assert!(
        !wgsl.contains("~("),
        "`em_snap & ~(select(0u, em_snap, c1))` should simplify to select without bitwise not:\n{wgsl}"
    );
    // Negative guards preserved:
    assert!(
        wgsl.contains("255i"),
        "signed `i32` masked right shift must stay untouched:\n{wgsl}"
    );
    assert!(
        wgsl.contains("out_f[0] = (fx * 0f);") && wgsl.contains("out_f[1] = (fx + 0f);"),
        "float `fx * 0.0` and `fx + 0.0` must stay untouched (NaN/-0.0 safety):\n{wgsl}"
    );
}

#[test]
fn hoist_array_lengths_pure_const_helpers_and_diamond_if_to_select() {
    let src = r#"
@group(0) @binding(0) var<storage, read> sbuf0: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_f: array<f32>;

fn pg6_u32_bits_to_float(bits: u32) -> f32 {
    return bitcast<f32>(bits);
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let sel = sbuf0[min(idx, max(arrayLength(&sbuf0), 1u) - 1u)];
    var pc: u32 = 0u;
    var side_pc: u32 = 0u;
    var acc_f: f32 = 0.0;
    var acc_nan: f32 = 0.0;

    switch (sel) {
        case 0u: {
            let v0 = sbuf0[min(idx + 1u, max(arrayLength(&sbuf0), 1u) - 1u)];
            // Pure diamond `If/Else -> Select` on same non-escaped local.
            let c = (v0 == 0u);
            if (c) {
                pc = 10u;
            } else {
                pc = 20u;
            }
            // Repeated `-0.0` and distinct NaN payload helper calls.
            acc_f = pg6_u32_bits_to_float(0x80000000u);
            acc_nan = pg6_u32_bits_to_float(0x7fc00001u);
        }
        case 1u: {
            let v1 = sbuf0[min(idx + 2u, max(arrayLength(&sbuf0), 1u) - 1u)];
            // Identical-literal diamond must collapse directly to a plain store (no `select`).
            if (v1 > 5u) {
                pc = 33u;
            } else {
                pc = 33u;
            }
            // Repeated `-0.0` and NaN payload helper calls.
            acc_f = pg6_u32_bits_to_float(0x80000000u);
            acc_nan = pg6_u32_bits_to_float(0x7fc00001u);
        }
        default: {
            let v2 = sbuf0[min(idx + 3u, max(arrayLength(&sbuf0), 1u) - 1u)];
            // NEGATIVE GUARD: side-effecting store in one arm MUST NOT be converted to `select`!
            if (v2 == 7u) {
                out_u[3] = 99u;
                side_pc = 40u;
            } else {
                side_pc = 50u;
            }
            acc_f = pg6_u32_bits_to_float(0x80000000u);
            acc_nan = pg6_u32_bits_to_float(0x7fc00001u);
        }
    }

    out_u[0] = pc;
    out_u[1] = side_pc;
    out_f[0] = acc_f;
    out_f[1] = acc_nan;
}
"#;

    let mut module = parse_wgsl(src);
    let _stats = optimize_module(&mut module);
    let wgsl = validate_scopes_and_roundtrip_wgsl(&module);

    assert_eq!(
        wgsl.matches("arrayLength(").count(),
        1,
        "4 repeated `arrayLength(&sbuf0)` calls should hoist to exactly 1:\n{wgsl}"
    );
    assert_eq!(
        wgsl.matches("pg6_u32_bits_to_float(2147483648u)").count(),
        1,
        "3 repeated `-0.0` helper calls should deduplicate to exactly 1:\n{wgsl}"
    );
    assert_eq!(
        wgsl.matches("pg6_u32_bits_to_float(2143289345u)").count(),
        1,
        "3 repeated distinct NaN-payload helper calls should deduplicate to exactly 1 without collapsing into `-0.0`:\n{wgsl}"
    );
    assert!(
        wgsl.contains("pc = select(20u, 10u, "),
        "pure diamond `if (c) {{ pc = 10u; }} else {{ pc = 20u; }}` should convert to select:\n{wgsl}"
    );
    assert!(
        wgsl.contains("pc = 33u;"),
        "identical-literal diamond should fold directly to `pc = 33u;`:\n{wgsl}"
    );
    assert_eq!(
        wgsl.matches("if ").count(),
        1,
        "only the side-effecting `if (v2 == 7u)` should remain:\n{wgsl}"
    );
}

#[test]
fn retype_f32_locals_to_u32_eliminates_bitcasts_and_preserves_nan_negzero_and_escaped() {
    let src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read> in_f: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_u: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_f: array<f32>;

fn write_f_ptr(p: ptr<function, f32>, v: f32) {
    *p = v;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let a = in_u[idx];
    let b = in_u[idx + 1u];

    // 1. Integer-heavy `f32` VGPR: storing/loading through `bitcast<f32>`/`bitcast<u32>`.
    //    Retyping `v_int` to `u32` preserves exact NaN/subnormal/-0.0 bit patterns while eliminating bitcasts!
    var v_int: f32 = 0.0;
    if ((a & 1u) != 0u) {
        v_int = bitcast<f32>(a ^ 0x7fc12345u);
    } else {
        v_int = bitcast<f32>(b | 0x80000000u);
    }
    let u0 = bitcast<u32>(v_int);
    let u1 = bitcast<u32>(v_int) + 1u;
    out_u[0] = u0 ^ u1;
    // Mixed float consumer still sees bit-exact `f32` value via `bitcast<f32>(v_int)`.
    out_f[0] = v_int;

    // 2. Float-dominant `f32` VGPR: must remain `f32` (not profitable to retype).
    var v_flt: f32 = 1.0;
    if ((a & 2u) != 0u) {
        v_flt = in_f[idx] + 2.0;
    } else {
        v_flt = in_f[idx + 1u] * 3.0;
    }
    out_f[1] = v_flt + v_flt;

    // 3. Escaped `f32` local (`&v_esc` passed by pointer): must NEVER be retyped!
    var v_esc: f32 = 0.0;
    write_f_ptr(&v_esc, bitcast<f32>(a));
    out_u[1] = bitcast<u32>(v_esc);
}
"#;

    let mut module = parse_wgsl(src);
    let _stats = optimize_module(&mut module);
    let wgsl = validate_scopes_and_roundtrip_wgsl(&module);

    assert!(
        wgsl.contains("var v_int: u32")
            || (!wgsl.contains("var v_int: f32") && wgsl.contains("select((b | 2147483648u), (a ^ 2143363909u)")),
        "integer-heavy `v_int` should be retyped from `f32` to `u32` (or promoted to bitcast-free u32 select):\n{wgsl}"
    );
    assert!(
        wgsl.contains("var v_flt: f32"),
        "float-dominant `v_flt` must remain `f32`:\n{wgsl}"
    );
    assert!(
        wgsl.contains("var v_esc: f32"),
        "escaped `v_esc` must NEVER be retyped:\n{wgsl}"
    );
}

#[test]
fn local_forward_self_update_switch_case_and_stale_load_soundness() {
    let src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let x = in_u[idx];
    let y = in_u[idx + 1u];

    // 1. Self-updating local `lv = lv + 5u; out[0] = lv;` forwards cleanly.
    var acc: u32 = x;
    acc = acc + 5u;
    out_u[0] = acc;

    // 2. Non-fallthrough `switch` case literal propagation when local is NOT overwritten before `switch`.
    var pc: u32 = x;
    if (y == 6u) {
        pc = 6u;
    }
    switch (pc) {
        case 6u: {
            out_u[1] = pc + 100u;
        }
        default: {
            out_u[1] = pc;
        }
    }

    // 3. CRITICAL SOUNDNESS GUARD: stale loads overwritten before `if`/`switch` MUST NOT mis-propagate!
    var stale_v: u32 = x;
    let old_v = stale_v;
    stale_v = 99u;
    if (old_v == 0u) {
        out_u[2] = stale_v;
    }

    var stale_em: u32 = select(0u, 1u, y != 0u);
    let old_em = stale_em;
    stale_em = 0u;
    if (old_em != 0u) {
        out_u[3] = stale_em;
    }

    var stale_pc: u32 = x;
    let old_pc = stale_pc;
    stale_pc = 77u;
    switch (old_pc) {
        case 2u: {
            out_u[4] = stale_pc;
        }
        default: {}
    }

    // 4. Barrier ordering preserved cleanly.
    workgroupBarrier();
    out_u[5] = y;
}
"#;

    let mut module = parse_wgsl(src);
    let _stats = optimize_module(&mut module);
    let wgsl = validate_scopes_and_roundtrip_wgsl(&module);

    assert!(
        wgsl.contains("out_u[1] = 106u;"),
        "live `switch (pc)` case 6u should forward `pc = 6u` -> `106u`:\n{wgsl}"
    );
    assert!(
        wgsl.contains("out_u[2] = 99u;"),
        "stale load `old_v == 0u` MUST NOT overwrite `stale_v = 99u`:\n{wgsl}"
    );
    assert!(
        wgsl.contains("out_u[3] = 0u;"),
        "stale load `old_em != 0u` MUST NOT overwrite `stale_em = 0u` with `1u`:\n{wgsl}"
    );
    assert!(
        wgsl.contains("out_u[4] = 77u;"),
        "stale load `switch (old_pc)` case 2u MUST NOT overwrite `stale_pc = 77u`:\n{wgsl}"
    );
    assert!(
        wgsl.contains("workgroupBarrier();"),
        "workgroupBarrier must be preserved:\n{wgsl}"
    );
}

#[test]
fn deep_one_shot_loop_nest_keeps_dse_linear_and_exact() {
    // 40 nested one-shot `loop { ...; break; }` blocks with early breaks (the shape the RDNA2
    // CFG structurer emits for multi-level exits). A per-loop liveness fixpoint that re-runs
    // every nested loop twice would take 2^40 steps here.
    const DEPTH: u32 = 40;
    let mut body = String::new();
    for k in 0..DEPTH {
        body.push_str(&format!(
            "loop {{\nif (in_u[{k}u] == {k}u) {{ x = {}u; break; }}\n",
            k + 1000
        ));
    }
    for _ in 0..DEPTH {
        body.push_str("break;\n}\n");
    }
    let src = format!(
        "@group(0) @binding(0) var<storage, read> in_u: array<u32, 64>;\n\
         @group(0) @binding(1) var<storage, read_write> out_u: array<u32>;\n\
         @compute @workgroup_size(1)\nfn main() {{\nvar x: u32 = 7u;\n{body}out_u[0] = x;\n}}\n"
    );
    let mut module = parse_wgsl(&src);
    optimize_module(&mut module);
    let wgsl = validate_scopes_and_roundtrip_wgsl(&module);
    for k in [1000u32, 1020, 1039] {
        assert!(wgsl.contains(&format!("{k}u")), "store of {k}u must stay live:\n{wgsl}");
    }
}
