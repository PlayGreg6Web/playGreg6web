//! Dedicated tests for Wave 3 / R10 #6 (pure-helper runtime CSE, exact constant
//! `Pack2x16float`/`Unpack2x16float` folding, `bitcast(Compose)` folding) and
//! R1 Phase 2c (root-SRV 64-bit TLAS VA seeding in `rt_address_sources.rs`) (`#2419`).

use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{
    AddressSpace, Expression, Function, GlobalVariable, Literal, MathFunction, MemoryDecorations,
    Module, Range, ResourceBinding, Scalar, ShaderStage as NagaStage, Span, Statement,
    StorageAccess, Type, TypeInner, UnaryOperator, VectorSize,
};
use playgta6_shaders::ir_opt::{optimize_module, validate_module_expression_scopes};
use playgta6_shaders::rdna2_to_wgsl::{
    RT_PRELUDE_VERSION, Rdna2StageOverride, Rdna2TranslateOptions, Rdna2WgslOutput,
    RtAddressSource, translate_rdna2_to_wgsl,
};

fn parse_wgsl(src: &str) -> Module {
    let module = naga::front::wgsl::parse_str(src).expect("WGSL parse must succeed");
    Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .expect("input WGSL must validate");
    module
}

fn validate_and_roundtrip_wgsl(module: &Module) -> String {
    validate_module_expression_scopes(module).expect("expression scopes must stay valid");
    let info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(module)
        .expect("optimized Naga module must validate");
    let wgsl = naga::back::wgsl::write_string(
        module,
        &info,
        naga::back::wgsl::WriterFlags::empty(),
    )
    .expect("WGSL write must succeed");
    let reparsed = naga::front::wgsl::parse_str(&wgsl).expect("round-trip WGSL must parse");
    Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&reparsed)
        .expect("round-trip WGSL must validate");
    wgsl
}

// ---------------------------------------------------------------------------
// R10 #6a: Pure-helper runtime CSE
// ---------------------------------------------------------------------------

#[test]
fn pure_helper_runtime_cse_dedups_dominating_and_preserves_sibling_branches() {
    let src = r#"
@group(0) @binding(0) var<storage, read> src_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst_buf: array<f32>;

fn pg6_unpack_half_pair(x: u32) -> vec2<f32> {
    return unpack2x16float(x);
}

fn pg6_u32_bits_to_float(x: u32) -> f32 {
    return bitcast<f32>(x);
}

fn impure_helper(idx: u32) -> u32 {
    dst_buf[idx + 64u] = f32(idx);
    return idx + 1u;
}

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let raw0 = src_buf[i];
    let raw1 = src_buf[i + 1u];

    // Duplicate runtime calls in the same dominating scope -> CSE to 1 call each.
    let u0 = pg6_unpack_half_pair(raw0);
    let u1 = pg6_unpack_half_pair(raw0);
    let f0 = pg6_u32_bits_to_float(raw1);
    let f1 = pg6_u32_bits_to_float(raw1);

    // Dominating outer call reused inside a nested `if`, while sibling `if`/`else`
    // calls on `raw1` MUST NOT CSE across non-dominating branches.
    var branch_acc: f32 = 0.0;
    if (raw0 > 10u) {
        let dom_reuse = pg6_unpack_half_pair(raw0);
        let sib_a = pg6_unpack_half_pair(raw1);
        branch_acc = dom_reuse.x + sib_a.x;
    } else {
        let sib_b = pg6_unpack_half_pair(raw1);
        branch_acc = sib_b.y;
    }

    // Impure helper MUST NEVER be CSE'd.
    let imp0 = impure_helper(i);
    let imp1 = impure_helper(i);

    dst_buf[i] = u0.x + u1.y + f0 + f1 + branch_acc + f32(imp0 + imp1);
}
"#;

    let mut module = parse_wgsl(src);
    let stats = optimize_module(&mut module);
    let wgsl = validate_and_roundtrip_wgsl(&module);

    assert!(stats.cse_eliminated >= 3, "expected CSE stats: {stats:?}");
    // `pg6_unpack_half_pair`: 1 fn decl + 1 outer `raw0` call (u1 and dom_reuse eliminated)
    // + 2 sibling `raw1` calls in if/else = 4 occurrences.
    assert_eq!(
        wgsl.matches("pg6_unpack_half_pair(").count(),
        4,
        "expected 1 decl + 1 dominating raw0 call + 2 non-dominating sibling raw1 calls:\n{wgsl}"
    );
    // `pg6_u32_bits_to_float`: 1 fn decl + 1 call (f1 eliminated) = 2 occurrences.
    assert_eq!(
        wgsl.matches("pg6_u32_bits_to_float(").count(),
        2,
        "expected 1 decl + 1 call for pg6_u32_bits_to_float:\n{wgsl}"
    );
    // `impure_helper`: 1 fn decl + 2 calls preserved = 3 occurrences.
    assert_eq!(
        wgsl.matches("impure_helper(").count(),
        3,
        "impure helper calls must never be CSE'd:\n{wgsl}"
    );
}

#[test]
fn pure_const_helpers_cse_dedups_pack_half_pair_perm_b32_and_byte_perm_via_optimize_module() {
    let src = r#"
@group(0) @binding(0) var<storage, read> src_u: array<u32>;
@group(0) @binding(1) var<storage, read> src_f: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst_u: array<u32>;

fn pg6_pack_half_pair(v: vec2<f32>) -> u32 {
    return pack2x16float(v);
}

fn pg6_unpack_half_pair(x: u32) -> vec2<f32> {
    return unpack2x16float(x);
}

fn pg6_unpack_half_lo(x: u32) -> f32 {
    return pg6_unpack_half_pair(x).x;
}

fn pg6_perm_b32(a: u32, b: u32, sel: u32) -> u32 {
    return (a & sel) | (b & ~sel);
}

fn pg6_byte_perm(s0: u32, s1: u32, s2: u32) -> u32 {
    var res: u32 = 0u;
    var k: u32 = 0u;
    loop {
        if (k >= 4u) {
            break;
        }
        let sh = k * 8u;
        let sel = (s2 >> sh) & 0xffu;
        let src_word = select(s1, s0, (sel & 4u) != 0u);
        let b = (src_word >> ((sel & 3u) << 3u)) & 0xffu;
        res = res | (b << sh);
        k = k + 1u;
    }
    return res;
}

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let a = src_u[i];
    let b = src_u[i + 1u];
    let s = src_u[i + 2u];
    let v0 = vec2<f32>(src_f[i], src_f[i + 1u]);
    let v1 = vec2<f32>(src_f[i + 2u], src_f[i + 3u]);

    // Dominating redundant calls must all CSE down to 1 call each.
    let pk0 = pg6_pack_half_pair(v0);
    let pk1 = pg6_pack_half_pair(v0);
    let pm0 = pg6_perm_b32(a, b, s);
    let pm1 = pg6_perm_b32(a, b, s);
    let bp0 = pg6_byte_perm(a, b, s);
    let bp1 = pg6_byte_perm(a, b, s);
    let lo0 = pg6_unpack_half_lo(a);
    let lo1 = pg6_unpack_half_lo(a);

    // Dominating outer calls reused inside nested `if`, while non-dominating sibling `if`/`else`
    // calls MUST NOT CSE across branches.
    var branch_acc: u32 = 0u;
    if (a > 7u) {
        let pk_dom = pg6_pack_half_pair(v0);
        let pk_sib = pg6_pack_half_pair(v1);
        let pm_sib = pg6_perm_b32(a, b, s + 1u);
        let bp_dom = pg6_byte_perm(a, b, s);
        let bp_sib = pg6_byte_perm(b, a, s);
        branch_acc = pk_dom ^ pk_sib ^ pm_sib ^ bp_dom ^ bp_sib;
    } else {
        let pk_sib = pg6_pack_half_pair(v1);
        let pm_sib = pg6_perm_b32(a, b, s + 1u);
        let bp_sib = pg6_byte_perm(b, a, s);
        branch_acc = pk_sib + pm_sib + bp_sib;
    }

    dst_u[i] = pk0 + pk1 + pm0 + pm1 + bp0 + bp1 + bitcast<u32>(lo0 + lo1) + branch_acc;
}
"#;

    let mut module = parse_wgsl(src);
    let stats = optimize_module(&mut module);
    let wgsl = validate_and_roundtrip_wgsl(&module);

    assert!(stats.cse_eliminated >= 6, "expected CSE stats: {stats:?}");
    // `pg6_pack_half_pair`: 1 fn decl + 1 outer v0 call (pk1 & pk_dom CSE'd) + 2 sibling v1 calls = 4.
    assert_eq!(
        wgsl.matches("pg6_pack_half_pair(").count(),
        4,
        "expected 1 decl + 1 outer + 2 sibling calls for pg6_pack_half_pair:\n{wgsl}"
    );
    // `pg6_perm_b32`: 1 fn decl + 1 outer call (pm1 CSE'd) + 2 sibling calls = 4.
    // (Naga may append `_` to identifiers ending in digits.)
    assert_eq!(
        wgsl.matches("pg6_perm_b32").count(),
        4,
        "expected 1 decl + 1 outer + 2 sibling calls for pg6_perm_b32:\n{wgsl}"
    );
    // `pg6_byte_perm`: 1 fn decl + 1 outer call (bp1 & bp_dom CSE'd) + 2 sibling calls = 4.
    assert_eq!(
        wgsl.matches("pg6_byte_perm(").count(),
        4,
        "expected 1 decl + 1 outer + 2 sibling calls for pg6_byte_perm:\n{wgsl}"
    );
    // Transitive pure helper `pg6_unpack_half_lo`: 1 fn decl + 1 call (lo1 CSE'd) = 2.
    assert_eq!(
        wgsl.matches("pg6_unpack_half_lo(").count(),
        2,
        "expected 1 decl + 1 call for transitive pure helper pg6_unpack_half_lo:\n{wgsl}"
    );
}

#[test]
fn pure_const_helpers_cse_preserves_bit_exact_nan_negzero_and_int_min() {
    let src = r#"
@group(0) @binding(0) var<storage, read> src_u: array<u32>;
@group(0) @binding(1) var<storage, read> src_f: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst_u: array<u32>;

fn pg6_u32_bits_to_float(x: u32) -> f32 {
    return bitcast<f32>(x);
}

fn pg6_pack_half_pair(v: vec2<f32>) -> u32 {
    return pack2x16float(v);
}

fn pg6_perm_b32(a: u32, b: u32, sel: u32) -> u32 {
    return (a & sel) | (b & ~sel);
}

fn pg6_byte_perm(s0: u32, s1: u32, s2: u32) -> u32 {
    var res: u32 = 0u;
    var k: u32 = 0u;
    loop {
        if (k >= 4u) {
            break;
        }
        let sh = k * 8u;
        let sel = (s2 >> sh) & 0xffu;
        let src_word = select(s1, s0, (sel & 4u) != 0u);
        let b = (src_word >> ((sel & 3u) << 3u)) & 0xffu;
        res = res | (b << sh);
        k = k + 1u;
    }
    return res;
}

fn pg6_bitfield_extract_i32(v: i32, off: u32, cnt: u32) -> i32 {
    return extractBits(v, off, cnt);
}

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let b = src_u[i];
    let sel = src_u[i + 1u];
    let f_rt = src_f[i];

    // 1. Signed `-0.0` vs `+0.0` and distinct `NaN` payloads into `pg6_pack_half_pair`:
    //    duplicate identical inputs CSE, while `-0.0` vs `+0.0` and `NaN1` vs `NaN2` NEVER collide.
    let neg_zero = pg6_u32_bits_to_float(0x80000000u);
    let pos_zero = pg6_u32_bits_to_float(0x00000000u);
    let nan1 = pg6_u32_bits_to_float(0x7fc00001u);
    let nan2 = pg6_u32_bits_to_float(0x7fc00002u);

    let pk_nz0 = pg6_pack_half_pair(vec2<f32>(neg_zero, f_rt));
    let pk_nz1 = pg6_pack_half_pair(vec2<f32>(neg_zero, f_rt));
    let pk_pz = pg6_pack_half_pair(vec2<f32>(pos_zero, f_rt));
    let pk_n1a = pg6_pack_half_pair(vec2<f32>(nan1, f_rt));
    let pk_n1b = pg6_pack_half_pair(vec2<f32>(nan1, f_rt));
    let pk_n2 = pg6_pack_half_pair(vec2<f32>(nan2, f_rt));

    // 2. `INT_MIN` (`-2147483648` / `0x80000000u`) into `pg6_byte_perm`, `pg6_perm_b32`, and
    //    signed `pg6_bitfield_extract_i32`: identical calls CSE, distinct edge values stay distinct.
    let int_min_i = bitcast<i32>(0x80000000u);
    let int_min_u = bitcast<u32>(int_min_i);
    let bp_imin0 = pg6_byte_perm(int_min_u, b, sel);
    let bp_imin1 = pg6_byte_perm(int_min_u, b, sel);
    let bp_zero = pg6_byte_perm(0u, b, sel);

    let pm_imin0 = pg6_perm_b32(int_min_u, b, sel);
    let pm_imin1 = pg6_perm_b32(int_min_u, b, sel);
    let pm_imax = pg6_perm_b32(0x7fffffffu, b, sel);

    let bfe_imin0 = pg6_bitfield_extract_i32(int_min_i, 16u, 16u);
    let bfe_imin1 = pg6_bitfield_extract_i32(int_min_i, 16u, 16u);
    let bfe_zero = pg6_bitfield_extract_i32(0i, 16u, 16u);

    dst_u[i] = pk_nz0
        + pk_nz1
        + pk_pz
        + pk_n1a
        + pk_n1b
        + pk_n2
        + bp_imin0
        + bp_imin1
        + bp_zero
        + pm_imin0
        + pm_imin1
        + pm_imax
        + bitcast<u32>(bfe_imin0 + bfe_imin1 + bfe_zero);
}
"#;

    let mut module = parse_wgsl(src);
    let stats = optimize_module(&mut module);
    let wgsl = validate_and_roundtrip_wgsl(&module);

    assert!(stats.cse_eliminated >= 5, "expected CSE stats: {stats:?}");
    // `pg6_pack_half_pair`: 1 fn decl + 4 distinct calls (neg_zero, pos_zero, nan1, nan2) = 5.
    assert_eq!(
        wgsl.matches("pg6_pack_half_pair(").count(),
        5,
        "expected 1 decl + 4 distinct calls (-0.0, +0.0, NaN1, NaN2) for pg6_pack_half_pair:\n{wgsl}"
    );
    // `pg6_byte_perm`: 1 fn decl + 2 distinct calls (INT_MIN, 0u) = 3.
    assert_eq!(
        wgsl.matches("pg6_byte_perm(").count(),
        3,
        "expected 1 decl + 2 distinct calls (INT_MIN, 0u) for pg6_byte_perm:\n{wgsl}"
    );
    // `pg6_perm_b32`: 1 fn decl + 2 distinct calls (INT_MIN, INT_MAX) = 3.
    assert_eq!(
        wgsl.matches("pg6_perm_b32").count(),
        3,
        "expected 1 decl + 2 distinct calls (INT_MIN, INT_MAX) for pg6_perm_b32:\n{wgsl}"
    );
    // `pg6_bitfield_extract_i32`: 1 fn decl + 2 distinct calls (INT_MIN, 0i) = 3.
    assert_eq!(
        wgsl.matches("pg6_bitfield_extract_i32").count(),
        3,
        "expected 1 decl + 2 distinct calls (INT_MIN, 0i) for pg6_bitfield_extract_i32:\n{wgsl}"
    );
    // Ensure distinct bit patterns for -0.0 (2147483648u), NaN1 (2143289345u), NaN2 (2143289346u) survive.
    assert!(
        wgsl.contains("2147483648u") && wgsl.contains("2143289345u") && wgsl.contains("2143289346u"),
        "bit-exact -0.0 / INT_MIN and distinct NaN payloads must be preserved:\n{wgsl}"
    );
}

#[test]
fn pure_const_helpers_rejects_rt_stubs_globals_barriers_atomics_ptr_args_and_1arg_loops() {
    let src = r#"
@group(0) @binding(0) var<storage, read> src_u: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst_u: array<u32>;
@group(0) @binding(2) var<storage, read_write> stat_buf: array<atomic<u32>>;
var<private> priv_counter: u32 = 0u;

// Placeholder RT prelude stubs replaced after WGSL emission MUST NEVER be marked pure.
fn pg6_load32_stub(addr: vec2<u32>) -> u32 {
    return 0u;
}

fn pg6_bvh_intersect(
    desc: vec4<u32>,
    node: vec2<u32>,
    extent: f32,
    origin: vec3<f32>,
    dir: vec3<f32>,
    inv_dir: vec3<f32>,
) -> vec4<u32> {
    return vec4<u32>(0u);
}

fn read_priv_helper(x: u32) -> u32 {
    return priv_counter + x;
}

fn barrier_helper(x: u32) -> u32 {
    workgroupBarrier();
    return x + 1u;
}

fn atomic_helper(x: u32) -> u32 {
    return atomicAdd(&stat_buf[0], 1u) + x;
}

fn ptr_arg_helper(p: ptr<function, u32>) -> u32 {
    *p = *p + 1u;
    return *p;
}

fn loop_1arg_helper(x: u32) -> u32 {
    var i: u32 = 0u;
    var acc: u32 = x;
    loop {
        if (i >= 4u) {
            break;
        }
        acc = acc + i;
        i = i + 1u;
    }
    return acc;
}

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let v = src_u[i];
    let addr = vec2<u32>(v, 0u);

    let l0 = pg6_load32_stub(addr);
    let l1 = pg6_load32_stub(addr);

    let bvh0 = pg6_bvh_intersect(vec4<u32>(v), addr, 1.0, vec3<f32>(0.0), vec3<f32>(1.0), vec3<f32>(1.0));
    let bvh1 = pg6_bvh_intersect(vec4<u32>(v), addr, 1.0, vec3<f32>(0.0), vec3<f32>(1.0), vec3<f32>(1.0));

    let p0 = read_priv_helper(v);
    priv_counter = priv_counter + 1u;
    let p1 = read_priv_helper(v);

    let bar0 = barrier_helper(v);
    let bar1 = barrier_helper(v);

    let at0 = atomic_helper(v);
    let at1 = atomic_helper(v);

    var local_acc: u32 = v;
    let ptr0 = ptr_arg_helper(&local_acc);
    let ptr1 = ptr_arg_helper(&local_acc);

    // 1-arg scalar loop helper inside conditional branches MUST NOT be hoisted to entry.
    var loop_out: u32 = 0u;
    if (v == 1u) {
        loop_out = loop_1arg_helper(5u);
    } else if (v == 2u) {
        loop_out = loop_1arg_helper(5u);
    }

    dst_u[i] = l0 + l1 + bvh0.x + bvh1.x + p0 + p1 + bar0 + bar1 + at0 + at1 + ptr0 + ptr1 + loop_out;
}
"#;

    let mut module = parse_wgsl(src);
    let _stats = optimize_module(&mut module);
    let wgsl = validate_and_roundtrip_wgsl(&module);

    for (name, expected) in [
        ("pg6_load32_stub(", 3usize),
        ("pg6_bvh_intersect(", 3usize),
        ("read_priv_helper(", 3usize),
        ("barrier_helper(", 3usize),
        ("atomic_helper(", 3usize),
        ("ptr_arg_helper(", 3usize),
        ("loop_1arg_helper(", 3usize),
    ] {
        assert_eq!(
            wgsl.matches(name).count(),
            expected,
            "{name} must never be CSE'd or speculatively hoisted:\n{wgsl}"
        );
    }
}

#[test]
fn rdna2_v_perm_b32_duplicate_runtime_calls_cse_end_to_end() {
    // Two identical runtime `v_perm_b32` (VOP3 op 0x344) on SGPR user-data/VGPR inputs followed
    // by a third `v_perm_b32` with swapped inputs, combined into an exported result.
    let mut words = Vec::new();
    // v1 = s0, v2 = s1, v3 = s2 (runtime inputs from SGPR user data)
    words.push(enc_vop1(0x01, 1, 0)); // v_mov_b32 v1, s0
    words.push(enc_vop1(0x01, 2, 1)); // v_mov_b32 v2, s1
    words.push(enc_vop1(0x01, 3, 2)); // v_mov_b32 v3, s2
    // Duplicate calls: v4 = v_perm_b32(v1, v2, v3) and v5 = v_perm_b32(v1, v2, v3)
    words.extend_from_slice(&enc_vop3(0x344, 4, 256 + 1, 256 + 2, 256 + 3));
    words.extend_from_slice(&enc_vop3(0x344, 5, 256 + 1, 256 + 2, 256 + 3));
    // Distinct call: v6 = v_perm_b32(v2, v1, v3)
    words.extend_from_slice(&enc_vop3(0x344, 6, 256 + 2, 256 + 1, 256 + 3));
    // Combine v4, v5, v6 so all are live (store to LDS or buffer via v_add_nc_u32 -> global/lds)
    // Use ds_write_b32 to keep v4+v5+v6 live in a compute shader:
    // v_add_nc_u32 v7, v4, v5 (VOP3 op 0x255)
    words.extend_from_slice(&enc_vop3(0x255, 7, 256 + 4, 256 + 5, 0));
    words.extend_from_slice(&enc_vop3(0x255, 7, 256 + 7, 256 + 6, 0));
    // ds_write_b32 v0, v7 (DS op 0x0D: w0 = (0b110110 << 26) | (0x0D << 18), w1 = (v7 << 8) | v0)
    words.push((0b1101_10u32 << 26) | (0x0Du32 << 18));
    words.push((7u32 << 8) | 0u32);
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let out = translate_compute(&words);
    assert_eq!(
        out.wgsl.matches("fn pg6_byte_perm(").count(),
        1,
        "expected single pg6_byte_perm definition:\n{}",
        out.wgsl
    );
    // 1 definition + 2 live call sites (duplicate v4/v5 collapsed to 1 + distinct v6) = 3.
    assert_eq!(
        out.wgsl.matches("pg6_byte_perm(").count(),
        3,
        "expected duplicate runtime v_perm_b32 calls to CSE from 3 calls to 2 (1 def + 2 calls):\n{}",
        out.wgsl
    );
}

// ---------------------------------------------------------------------------
// R10 #6b: Constant Pack2x16float / Unpack2x16float & bitcast(Compose) folding
// ---------------------------------------------------------------------------

fn build_pack2x16_test_module(a: f32, b: f32, negate_a_as_unary: bool) -> Module {
    let mut module = Module::default();
    let u32_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Scalar(Scalar::U32),
        },
        Span::UNDEFINED,
    );
    let f32_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Scalar(Scalar::F32),
        },
        Span::UNDEFINED,
    );
    let vec2_f32_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Vector {
                size: VectorSize::Bi,
                scalar: Scalar::F32,
            },
        },
        Span::UNDEFINED,
    );
    let arr_u32_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Array {
                base: u32_ty,
                size: naga::ArraySize::Dynamic,
                stride: 4,
            },
        },
        Span::UNDEFINED,
    );
    let out_g = module.global_variables.append(
        GlobalVariable {
            name: Some("out_u".to_string()),
            space: AddressSpace::Storage {
                access: StorageAccess::LOAD | StorageAccess::STORE,
            },
            binding: Some(ResourceBinding {
                group: 0,
                binding: 0,
            }),
            ty: arr_u32_ty,
            init: None,
            memory_decorations: MemoryDecorations::empty(),
        },
        Span::UNDEFINED,
    );

    let mut func = Function {
        name: Some("main".to_string()),
        ..Function::default()
    };
    let g_expr = func
        .expressions
        .append(Expression::GlobalVariable(out_g), Span::UNDEFINED);
    let zero_u = func
        .expressions
        .append(Expression::Literal(Literal::U32(0)), Span::UNDEFINED);
    let ptr0 = func.expressions.append(
        Expression::AccessIndex {
            base: g_expr,
            index: 0,
        },
        Span::UNDEFINED,
    );
    let a_expr = if negate_a_as_unary {
        let pos_a = func
            .expressions
            .append(Expression::Literal(Literal::F32(a.abs())), Span::UNDEFINED);
        let neg_a = func.expressions.append(
            Expression::Unary {
                op: UnaryOperator::Negate,
                expr: pos_a,
            },
            Span::UNDEFINED,
        );
        func.body
            .push(Statement::Emit(Range::new_from_bounds(neg_a, neg_a)), Span::UNDEFINED);
        neg_a
    } else {
        func.expressions
            .append(Expression::Literal(Literal::F32(a)), Span::UNDEFINED)
    };
    let b_expr = func
        .expressions
        .append(Expression::Literal(Literal::F32(b)), Span::UNDEFINED);
    let v2 = func.expressions.append(
        Expression::Compose {
            ty: vec2_f32_ty,
            components: vec![a_expr, b_expr],
        },
        Span::UNDEFINED,
    );
    let packed = func.expressions.append(
        Expression::Math {
            fun: MathFunction::Pack2x16float,
            arg: v2,
            arg1: None,
            arg2: None,
            arg3: None,
        },
        Span::UNDEFINED,
    );
    let _ = zero_u;
    func.body
        .push(Statement::Emit(Range::new_from_bounds(ptr0, ptr0)), Span::UNDEFINED);
    func.body
        .push(Statement::Emit(Range::new_from_bounds(v2, packed)), Span::UNDEFINED);
    func.body.push(
        Statement::Store {
            pointer: ptr0,
            value: packed,
        },
        Span::UNDEFINED,
    );

    module.entry_points.push(naga::EntryPoint {
        name: "main".to_string(),
        stage: NagaStage::Compute,
        early_depth_test: None,
        workgroup_size: [1, 1, 1],
        workgroup_size_overrides: None,
        function: func,
        mesh_info: None,
        task_payload: None,
        incoming_ray_payload: None,
    });
    let _ = f32_ty;
    module
}

fn build_unpack2x16_test_module(bits: u32) -> Module {
    let mut module = Module::default();
    let f32_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Scalar(Scalar::F32),
        },
        Span::UNDEFINED,
    );
    let vec2_f32_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Vector {
                size: VectorSize::Bi,
                scalar: Scalar::F32,
            },
        },
        Span::UNDEFINED,
    );
    let arr_v2_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Array {
                base: vec2_f32_ty,
                size: naga::ArraySize::Dynamic,
                stride: 8,
            },
        },
        Span::UNDEFINED,
    );
    let out_g = module.global_variables.append(
        GlobalVariable {
            name: Some("out_v".to_string()),
            space: AddressSpace::Storage {
                access: StorageAccess::LOAD | StorageAccess::STORE,
            },
            binding: Some(ResourceBinding {
                group: 0,
                binding: 0,
            }),
            ty: arr_v2_ty,
            init: None,
            memory_decorations: MemoryDecorations::empty(),
        },
        Span::UNDEFINED,
    );

    let mut func = Function {
        name: Some("main".to_string()),
        ..Function::default()
    };
    let g_expr = func
        .expressions
        .append(Expression::GlobalVariable(out_g), Span::UNDEFINED);
    let ptr0 = func.expressions.append(
        Expression::AccessIndex {
            base: g_expr,
            index: 0,
        },
        Span::UNDEFINED,
    );
    let lit = func
        .expressions
        .append(Expression::Literal(Literal::U32(bits)), Span::UNDEFINED);
    let unpacked = func.expressions.append(
        Expression::Math {
            fun: MathFunction::Unpack2x16float,
            arg: lit,
            arg1: None,
            arg2: None,
            arg3: None,
        },
        Span::UNDEFINED,
    );
    func.body
        .push(Statement::Emit(Range::new_from_bounds(ptr0, ptr0)), Span::UNDEFINED);
    func.body.push(
        Statement::Emit(Range::new_from_bounds(unpacked, unpacked)),
        Span::UNDEFINED,
    );
    func.body.push(
        Statement::Store {
            pointer: ptr0,
            value: unpacked,
        },
        Span::UNDEFINED,
    );

    module.entry_points.push(naga::EntryPoint {
        name: "main".to_string(),
        stage: NagaStage::Compute,
        early_depth_test: None,
        workgroup_size: [1, 1, 1],
        workgroup_size_overrides: None,
        function: func,
        mesh_info: None,
        task_payload: None,
        incoming_ray_payload: None,
    });
    let _ = f32_ty;
    module
}

#[test]
fn constant_pack2x16float_folds_finite_negzero_rne_and_skips_edge_cases() {
    // 1. Finite normals: (1.0 -> 0x3C00, 2.0 -> 0x4000) => 0x4000_3C00 = 1073757184u.
    let mut m1 = build_pack2x16_test_module(1.0, 2.0, false);
    let stats1 = optimize_module(&mut m1);
    let wgsl1 = validate_and_roundtrip_wgsl(&m1);
    assert!(stats1.math_ops_folded >= 1, "stats: {stats1:?}");
    assert!(!wgsl1.contains("pack2x16float"), "should fold:\n{wgsl1}");
    assert!(
        wgsl1.contains("1073757184u"),
        "expected 0x40003C00u (1073757184u):\n{wgsl1}"
    );

    // 2. Signed negative zero via unary `-0.0` paired with `1.0`:
    //    (-0.0 -> 0x8000, 1.0 -> 0x3C00) => 0x3C00_8000 = 1006665728u.
    let mut m2 = build_pack2x16_test_module(-0.0, 1.0, true);
    let stats2 = optimize_module(&mut m2);
    let wgsl2 = validate_and_roundtrip_wgsl(&m2);
    assert!(stats2.math_ops_folded >= 1, "stats: {stats2:?}");
    assert!(!wgsl2.contains("pack2x16float"), "should fold:\n{wgsl2}");
    assert!(
        wgsl2.contains("1006665728u"),
        "expected exact -0.0 preservation 0x3C008000u (1006665728u):\n{wgsl2}"
    );

    // 3. Round-to-nearest-even ties:
    //    a = 1.0 + 1/2048 (even mantissa 0 -> stays 0x3C00)
    //    b = 1.0 + 1/1024 + 1/2048 (odd mantissa 1 -> rounds up to 0x3C02)
    //    packed = (0x3C02 << 16) | 0x3C00 = 0x3C02_3C00 = 1006779392u.
    let tie_even = 1.0_f32 + 1.0_f32 / 2048.0_f32;
    let tie_odd = 1.0_f32 + 1.0_f32 / 1024.0_f32 + 1.0_f32 / 2048.0_f32;
    let mut m3 = build_pack2x16_test_module(tie_even, tie_odd, false);
    let _ = optimize_module(&mut m3);
    let wgsl3 = validate_and_roundtrip_wgsl(&m3);
    assert!(!wgsl3.contains("pack2x16float"), "should fold:\n{wgsl3}");
    assert!(
        wgsl3.contains("1006779392u"),
        "expected RNE tie result 0x3C023C00u (1006779392u):\n{wgsl3}"
    );

    // 4. Negative guards: overflow (> 65504.0) and f16 subnormal range (1e-6 < 2^-14) MUST NOT fold.
    let mut m_over = build_pack2x16_test_module(70000.0, 1.0, false);
    let stats_over = optimize_module(&mut m_over);
    let wgsl_over = validate_and_roundtrip_wgsl(&m_over);
    assert_eq!(stats_over.math_ops_folded, 0);
    assert!(
        wgsl_over.contains("pack2x16float("),
        "overflow must not fold:\n{wgsl_over}"
    );

    let mut m_sub = build_pack2x16_test_module(1e-6_f32, 1.0, false);
    let stats_sub = optimize_module(&mut m_sub);
    let wgsl_sub = validate_and_roundtrip_wgsl(&m_sub);
    assert_eq!(stats_sub.math_ops_folded, 0);
    assert!(
        wgsl_sub.contains("pack2x16float("),
        "f16 subnormal must not fold:\n{wgsl_sub}"
    );
}

#[test]
fn constant_unpack2x16float_folds_finite_and_skips_nan_inf_subnormal_negzero() {
    // 1. Finite distinct lanes: 0x4000_3C00 => vec2<f32>(1.0, 2.0).
    let mut m1 = build_unpack2x16_test_module(0x4000_3C00);
    let stats1 = optimize_module(&mut m1);
    let wgsl1 = validate_and_roundtrip_wgsl(&m1);
    assert!(stats1.math_ops_folded >= 1, "stats: {stats1:?}");
    assert!(!wgsl1.contains("unpack2x16float"), "should fold:\n{wgsl1}");
    assert!(
        wgsl1.contains("vec2<f32>(1f, 2f)") || wgsl1.contains("vec2(1f, 2f)"),
        "expected folded vec2(1.0, 2.0):\n{wgsl1}"
    );

    // 2. Finite identical lanes: 0x3C00_3C00 => vec2<f32>(1.0).
    let mut m_same = build_unpack2x16_test_module(0x3C00_3C00);
    let stats_same = optimize_module(&mut m_same);
    let wgsl_same = validate_and_roundtrip_wgsl(&m_same);
    assert!(stats_same.math_ops_folded >= 1);
    assert!(!wgsl_same.contains("unpack2x16float"), "should fold:\n{wgsl_same}");

    // 3. Negative guards: NaN (0x7E00), +Inf (0x7C00), f16 subnormal (0x0001), -0.0 (0x8000) MUST NOT fold.
    for (label, bits) in [
        ("NaN", 0x7E00_3C00u32),
        ("+Inf", 0x7C00_3C00u32),
        ("-Inf", 0xFC00_3C00u32),
        ("f16 subnormal", 0x0001_3C00u32),
        ("-0.0", 0x8000_3C00u32),
    ] {
        let mut m = build_unpack2x16_test_module(bits);
        let stats = optimize_module(&mut m);
        let wgsl = validate_and_roundtrip_wgsl(&m);
        assert_eq!(
            stats.math_ops_folded, 0,
            "{label} (0x{bits:08x}) must not fold"
        );
        assert!(
            wgsl.contains("unpack2x16float("),
            "{label} (0x{bits:08x}) must keep unpack2x16float:\n{wgsl}"
        );
    }

    // 4. Runtime `pack2x16float(unpack2x16float(u))` MUST NEVER be folded (NaN/subnormal/rounding).
    let rt_src = r#"
@group(0) @binding(0) var<storage, read> src_u: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst_u: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let u = src_u[gid.x];
    dst_u[gid.x] = pack2x16float(unpack2x16float(u));
}
"#;
    let mut rt_mod = parse_wgsl(rt_src);
    let _ = optimize_module(&mut rt_mod);
    let rt_wgsl = validate_and_roundtrip_wgsl(&rt_mod);
    assert!(
        rt_wgsl.contains("pack2x16float(") && rt_wgsl.contains("unpack2x16float("),
        "runtime pack(unpack(u)) must never be cancelled:\n{rt_wgsl}"
    );
}

#[test]
fn bitcast_compose_cancels_matching_element_bitcasts_and_preserves_mismatched() {
    let src = r#"
@group(0) @binding(0) var<storage, read> src_f: array<f32>;
@group(0) @binding(1) var<storage, read> src_u: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst_v2: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> dst_v4: array<vec4<u32>>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let a = src_f[i];
    let b = src_f[i + 1u];
    // Matching element bitcasts -> folds directly to `vec2<f32>(a, b)`!
    dst_v2[i] = bitcast<vec2<f32>>(vec2<u32>(bitcast<u32>(a), bitcast<u32>(b)));

    // 4-lane matching i32 <-> u32 bitcast(Compose) -> folds to `vec4<u32>(u0, u1, u2, u3)`.
    let u0 = src_u[i];
    let u1 = src_u[i + 1u];
    let u2 = src_u[i + 2u];
    let u3 = src_u[i + 3u];
    dst_v4[i] = bitcast<vec4<u32>>(vec4<i32>(
        bitcast<i32>(u0),
        bitcast<i32>(u1),
        bitcast<i32>(u2),
        bitcast<i32>(u3),
    ));

    // Negative guard: second element is a raw `u32` (not `bitcast<u32>(f32)`) -> MUST keep bitcast.
    dst_v2[i + 1u] = bitcast<vec2<f32>>(vec2<u32>(bitcast<u32>(a), u0));
}
"#;

    let mut module = parse_wgsl(src);
    let stats = optimize_module(&mut module);
    let wgsl = validate_and_roundtrip_wgsl(&module);

    assert!(stats.bitcasts_cancelled >= 2, "stats: {stats:?}");
    assert!(
        !wgsl.contains("bitcast<vec4<u32>>"),
        "4-lane bitcast(Compose) must fold:\n{wgsl}"
    );
    // Only the negative-guard `bitcast<vec2<f32>>` should remain (exact count 1).
    assert_eq!(
        wgsl.matches("bitcast<vec2<f32>>").count(),
        1,
        "only the mixed-element bitcast<vec2<f32>> should remain:\n{wgsl}"
    );
}

// ---------------------------------------------------------------------------
// R1 Phase 2c: Root-SRV 64-bit TLAS VA seeding in rt_address_sources.rs
// ---------------------------------------------------------------------------

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn enc_sopp(op: u8, simm16: u16) -> u32 {
    (0b1011_1111_1u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
}

fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
    (0b1011_1110_1u32 << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(op) << 8)
        | u32::from(ssrc0)
}

fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b10u32 << 30)
        | (u32::from(op & 0x7F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    let w0 = (0b1101_01u32 << 26) | (u32::from(op & 0x3FF) << 16) | u32::from(vdst);
    let w1 = (u32::from(src2 & 0x1FF) << 18)
        | (u32::from(src1 & 0x1FF) << 9)
        | u32::from(src0 & 0x1FF);
    [w0, w1]
}

fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b0111_111u32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_mimg_bvh(op: u8, vaddr: u8, vdata: u8, srsrc: u8) -> [u32; 2] {
    let w0 = (0b111100u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (0xFu32 << 8)
        | u32::from((op >> 7) & 0x1);
    let w1 = (u32::from(srsrc & 0x1F) << 16) | (u32::from(vdata) << 8) | u32::from(vaddr);
    [w0, w1]
}

fn translate_compute(words: &[u32]) -> Rdna2WgslOutput {
    let bytes = words_to_bytes(words);
    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&bytes, &opts).expect("compute translation must succeed");
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    out
}

#[test]
fn root_srv_64bit_va_lshr64_by_8_into_synthesized_bvh_srsrc_emits_bvh_root() {
    // Root SRV 64-bit TLAS VA in s[4:5], shifted >> 8 into 40-bit 256 B base of synthesized
    // BVH srsrc s[8:11] via `s_lshr_b64` + `s_or_b32` (type_8).
    let mut words = Vec::new();
    words.push(enc_sop2(0x21, 8, 4, 0x88)); // s_lshr_b64 s[8:9], s[4:5], 8 (inline 8 = 0x88)
    words.push(enc_sop2(0x10, 9, 9, 0xFF)); // s_or_b32 s9, s9, lit32
    words.push(0x8000_0000); // flags/type bits
    words.push(enc_sop1(0x03, 10, 0x80)); // s_mov_b32 s10, 0
    words.push(enc_sop1(0x03, 11, 0xFF)); // s_mov_b32 s11, 0x8000_0000 (type_8)
    words.push(0x8000_0000);
    words.extend_from_slice(&enc_mimg_bvh(0xE7, 0, 16, 2)); // image_bvh64_intersect_ray ..., s[8:11]
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let out = translate_compute(&words);
    assert!(out.rt_arena);
    assert_eq!(out.rt_prelude_version, Some(RT_PRELUDE_VERSION));
    assert_eq!(out.bvh_ops, 1);
    assert_eq!(
        out.address_sources,
        vec![RtAddressSource::user_data(4, true)],
        "s_lshr_b64 >> 8 + s_or_b32 into synthesized BVH srsrc must emit user_data(4, bvh_root=true)"
    );
}

#[test]
fn root_srv_64bit_va_split_32bit_shift_or_and_bfe_into_bvh_srsrc_emits_single_bvh_root() {
    // 32-bit split/shift synthesis of 40-bit 256 B base from root-SRV pair s[4:5]:
    //   s_lshr_b32 s8, s4, 8
    //   s_lshl_b32 s12, s5, 24
    //   s_or_b32   s8, s8, s12            ; s8 combines s4 and s5!
    //   s_bfe_u32  s9, s5, 0x00080008     ; word 1 = (s5 >> 8) & 0xFF
    //   s_or_b32   s9, s9, 0x80000000     ; OR type_8 / flags
    //   s_mov_b32  s10, 0
    //   s_mov_b32  s11, 0x80000000
    //   image_bvh_intersect_ray v[16:19], v[0:10], s[8:11]
    let mut words = Vec::new();
    words.push(enc_sop2(0x20, 8, 4, 0x88)); // s_lshr_b32 s8, s4, 8
    words.push(enc_sop2(0x1E, 12, 5, 0x98)); // s_lshl_b32 s12, s5, 24 (inline 24 = 0x80 + 24 = 0x98)
    words.push(enc_sop2(0x10, 8, 8, 12)); // s_or_b32 s8, s8, s12
    words.push(enc_sop2(0x27, 9, 5, 0xFF)); // s_bfe_u32 s9, s5, 0x00080008
    words.push(0x0008_0008);
    words.push(enc_sop2(0x10, 9, 9, 0xFF)); // s_or_b32 s9, s9, 0x80000000
    words.push(0x8000_0000);
    words.push(enc_sop1(0x03, 10, 0x80)); // s_mov_b32 s10, 0
    words.push(enc_sop1(0x03, 11, 0xFF)); // s_mov_b32 s11, 0x80000000
    words.push(0x8000_0000);
    words.extend_from_slice(&enc_mimg_bvh(0xE6, 0, 16, 2)); // image_bvh_intersect_ray ..., s[8:11]
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let out = translate_compute(&words);
    assert!(out.rt_arena);
    assert_eq!(out.bvh_ops, 1);
    assert_eq!(
        out.address_sources,
        vec![RtAddressSource::user_data(4, true)],
        "32-bit split/shift + s_bfe_u32 must emit only user_data(4, true), never spurious user_data(5, true)"
    );

    // Also test the 40-bit compact variant where word 1 is a pure constant (hi mask empty).
    let mut compact_words = Vec::new();
    compact_words.push(enc_sop2(0x20, 8, 4, 0x88)); // s_lshr_b32 s8, s4, 8
    compact_words.push(enc_sop2(0x1E, 12, 5, 0x98)); // s_lshl_b32 s12, s5, 24
    compact_words.push(enc_sop2(0x10, 8, 8, 12)); // s_or_b32 s8, s8, s12
    compact_words.push(enc_sop1(0x03, 9, 0xFF)); // s_mov_b32 s9, 0x80000000 (constant word 1)
    compact_words.push(0x8000_0000);
    compact_words.push(enc_sop1(0x03, 10, 0x80)); // s_mov_b32 s10, 0
    compact_words.push(enc_sop1(0x03, 11, 0xFF)); // s_mov_b32 s11, 0x80000000
    compact_words.push(0x8000_0000);
    compact_words.extend_from_slice(&enc_mimg_bvh(0xE7, 0, 16, 2)); // image_bvh64_intersect_ray
    compact_words.push(enc_sopp(0x01, 0));

    let compact_out = translate_compute(&compact_words);
    assert_eq!(
        compact_out.address_sources,
        vec![RtAddressSource::user_data(4, true)],
        "40-bit compact word-0 synthesis with constant word 1 must emit only user_data(4, true)"
    );
}

#[test]
fn root_srv_64bit_va_alignbit_into_bvh64_vaddr_and_alignbyte_into_srsrc() {
    // 1. Direct root-SRV 64-bit TLAS VA s[4:5] shifted >> 3 into v[0:1] via `v_alignbit_b32` +
    //    `v_lshrrev_b32`, paired with base-0 synthetic BVH srsrc s[8:11]:
    let mut words = Vec::new();
    words.extend_from_slice(&enc_vop3(0x14E, 0, 5, 4, 0x83)); // v_alignbit_b32 v0, s5, s4, 3
    words.extend_from_slice(&enc_vop3(0x116, 1, 0x83, 5, 0)); // v_lshrrev_b32 v1, 3, s5
    words.push(enc_sop1(0x03, 8, 0x80)); // s_mov_b32 s8, 0
    words.push(enc_sop1(0x03, 9, 0x80)); // s_mov_b32 s9, 0
    words.push(enc_sop1(0x03, 10, 0x80)); // s_mov_b32 s10, 0
    words.push(enc_sop1(0x03, 11, 0x80)); // s_mov_b32 s11, 0
    words.extend_from_slice(&enc_mimg_bvh(0xE7, 0, 16, 2)); // image_bvh64_intersect_ray v[16:19], v[0:11], s[8:11]
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute(&words);
    assert!(out.rt_arena);
    assert_eq!(out.bvh_ops, 1);
    assert_eq!(
        out.address_sources,
        vec![RtAddressSource::user_data(4, true)],
        "v_alignbit_b32 root-SRV TLAS VA >> 3 into vaddr[0:1] must emit user_data(4, true)"
    );

    // 2. Root-SRV 64-bit TLAS VA s[6:7] shifted >> 8 via `v_alignbyte_b32` + `v_readfirstlane_b32`
    //    into synthesized BVH srsrc s[8:11]:
    let mut words2 = Vec::new();
    words2.extend_from_slice(&enc_vop3(0x14F, 20, 7, 6, 0x81)); // v_alignbyte_b32 v20, s7, s6, 1
    words2.extend_from_slice(&enc_vop3(0x116, 21, 0x88, 7, 0)); // v_lshrrev_b32 v21, 8, s7
    words2.push(enc_vop1(0x02, 8, 256 + 20)); // v_readfirstlane_b32 s8, v20
    words2.push(enc_vop1(0x02, 9, 256 + 21)); // v_readfirstlane_b32 s9, v21
    words2.push(enc_sop1(0x03, 10, 0x80));
    words2.push(enc_sop1(0x03, 11, 0xFF));
    words2.push(0x8000_0000);
    words2.extend_from_slice(&enc_mimg_bvh(0xE7, 0, 16, 2));
    words2.push(enc_sopp(0x01, 0));

    let out2 = translate_compute(&words2);
    assert!(out2.rt_arena);
    assert_eq!(
        out2.address_sources,
        vec![RtAddressSource::user_data(6, true)],
        "v_alignbyte_b32 + v_readfirstlane_b32 into srsrc must emit user_data(6, true)"
    );
}
