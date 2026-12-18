//! Unit & integration tests for:
//! 1. Exact-fit `pg6_wave_lds` sizing (`[64, 1, 1]` -> 64 dwords instead of 256, scaling cleanly
//!    across wave multiples and falling back to 256 when > 256).
//! 2. Sound static-bound exact-fit `var<workgroup> lds` sizing (shrinking to power-of-2
//!    `64`..=`2048` dwords when every LDS access is provably bounded, while keeping full
//!    `4096` / `8192` dwords whenever any dynamic or unproven LDS address exists).
//! 3. Safe post-Naga WGSL compaction (`compact_wgsl_temp_names`): shortening verbose internal
//!    local/temp names (`v_128_`, `s_64_`, `ds_app_base_12`, `_e*`) and stripping redundant
//!    typed function-scope `var` zero initializers while preserving entry points, struct members,
//!    reflection bindings, `const`/`let`/`override`/untyped-`var`/`-0.0`, and full Naga round-trip.

use playgta6_shaders::convert::ShaderStage;
use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, WaveEmulMode, compact_wgsl_temp_names,
    translate_rdna2_to_wgsl,
};

fn enc_ds(op: u8, off0: u8, off1: u8, addr: u8, data0: u8, data1: u8, vdst: u8) -> [u8; 8] {
    let w0: u32 = (0x36u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(off1) << 8)
        | u32::from(off0);
    let w1: u32 = (u32::from(vdst) << 24)
        | (u32::from(data1) << 16)
        | (u32::from(data0) << 8)
        | u32::from(addr);
    let mut out = [0u8; 8];
    out[0..4].copy_from_slice(&w0.to_le_bytes());
    out[4..8].copy_from_slice(&w1.to_le_bytes());
    out
}

fn enc_vop1_lit(op: u8, vdst: u8, imm: u32) -> [u8; 8] {
    let w0: u32 =
        (0b0111_111u32 << 25) | (u32::from(vdst) << 17) | (u32::from(op) << 9) | 255u32;
    let mut out = [0u8; 8];
    out[0..4].copy_from_slice(&w0.to_le_bytes());
    out[4..8].copy_from_slice(&imm.to_le_bytes());
    out
}

fn enc_vop1_src(op: u8, vdst: u8, src0: u16) -> [u8; 4] {
    let w0: u32 = (0b0111_111u32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op) << 9)
        | u32::from(src0 & 0x1FF);
    w0.to_le_bytes()
}

fn enc_vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> [u8; 4] {
    let w0: u32 = (u32::from(op & 0x3F) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF);
    w0.to_le_bytes()
}

fn enc_vop2_lit(op: u8, vdst: u8, vsrc1: u8, lit: u32) -> [u8; 8] {
    let w0: u32 =
        (u32::from(op & 0x3F) << 25) | (u32::from(vdst) << 17) | (u32::from(vsrc1) << 9) | 255u32;
    let mut out = [0u8; 8];
    out[0..4].copy_from_slice(&w0.to_le_bytes());
    out[4..8].copy_from_slice(&lit.to_le_bytes());
    out
}

fn enc_sop1_lit(op: u8, sdst: u8, imm: u32) -> [u8; 8] {
    let w0: u32 =
        (0b1011_1110_1u32 << 23) | (u32::from(sdst) << 16) | (u32::from(op) << 8) | 255u32;
    let mut out = [0u8; 8];
    out[0..4].copy_from_slice(&w0.to_le_bytes());
    out[4..8].copy_from_slice(&imm.to_le_bytes());
    out
}

fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> [u8; 4] {
    let w0: u32 = (0b10u32 << 30)
        | (u32::from(op & 0x7F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0);
    w0.to_le_bytes()
}

fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> [u8; 4] {
    let w0: u32 =
        (0b1011_1111_0u32 << 23) | (u32::from(op & 0x7F) << 16) | (u32::from(ssrc1) << 8) | u32::from(ssrc0);
    w0.to_le_bytes()
}

fn enc_sopp(op: u8, simm16: u16) -> [u8; 4] {
    let w0: u32 = (0b1011_1111_1u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16);
    w0.to_le_bytes()
}

fn enc_mubuf_store(offset: u16, vaddr: u8, vdata: u8, srsrc_group: u8) -> [u8; 8] {
    // MUBUF `buffer_store_dword` (`0x1C`) with offen=1.
    let w0: u32 =
        (0b1110_00u32 << 26) | (0x1Cu32 << 18) | (1u32 << 12) | u32::from(offset & 0x0FFF);
    let w1: u32 = (128u32 << 24)
        | (u32::from(srsrc_group & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    let mut out = [0u8; 8];
    out[0..4].copy_from_slice(&w0.to_le_bytes());
    out[4..8].copy_from_slice(&w1.to_le_bytes());
    out
}

fn enc_s_endpgm() -> [u8; 4] {
    enc_sopp(0x01, 0)
}

fn verify_naga_wgsl_roundtrip(wgsl: &str) {
    let stripped: String = wgsl
        .lines()
        .filter(|l| {
            let t = l.trim();
            !t.starts_with("enable subgroups") && !t.starts_with("diagnostic(off, subgroup")
        })
        .collect::<Vec<_>>()
        .join("\n");
    let mut frontend = naga::front::wgsl::Frontend::new_with_options(naga::front::wgsl::Options {
        parse_doc_comments: false,
        capabilities: naga::valid::Capabilities::SUBGROUP,
    });
    let module = frontend
        .parse(&stripped)
        .unwrap_or_else(|e| panic!("WGSL failed Naga parse:\n{}\n\nWGSL:\n{wgsl}", e.emit_to_string(&stripped)));
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::SUBGROUP,
    );
    validator
        .validate(&module)
        .unwrap_or_else(|e| panic!("WGSL failed Naga validation:\n{}\n\nWGSL:\n{wgsl}", e.emit_to_string(&stripped)));
}

#[test]
fn wave_lds_exact_fit_small_workgroup_gets_64_dwords_and_scales_safely() {
    // Minimal compute shader with `ds_swizzle_b32` (forces `pg6_wave_lds` in WorkgroupLds mode)
    // storing the swizzled value to a storage buffer so the op stays live.
    let mut code = Vec::new();
    // ds_swizzle_b32 v1, v0 offset:0x801B (QuadPerm 3,2,1,0)
    code.extend_from_slice(&enc_ds(0x35, 0x1B, 0x80, 0, 0, 0, 1));
    code.extend_from_slice(&enc_mubuf_store(0, 0, 1, 1));
    code.extend_from_slice(&enc_s_endpgm());

    let cases: &[([u32; 3], u32)] = &[
        ([64, 1, 1], 64),
        ([8, 8, 1], 64),
        ([32, 1, 1], 64),
        ([128, 1, 1], 128),
        ([16, 8, 1], 128),
        ([192, 1, 1], 192),
        ([256, 1, 1], 256),
        ([16, 16, 1], 256),
        ([512, 1, 1], 512),
        ([256, 2, 1], 512),
        ([1024, 1, 1], 1024),
        ([2048, 1, 1], 1024),
    ];

    for &(wg_size, expected_dwords) in cases {
        let opts = Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            workgroup_size: wg_size,
            wave_emul_mode: WaveEmulMode::WorkgroupLds,
            ..Rdna2TranslateOptions::default()
        };
        let out = translate_rdna2_to_wgsl(&code, &opts)
            .unwrap_or_else(|e| panic!("wg_size {wg_size:?} failed: {e}"));
        assert_eq!(out.stage, ShaderStage::Compute);
        assert_eq!(out.unsupported_op_count, 0, "wgsl:\n{}", out.wgsl);
        let expected_decl = format!("var<workgroup> pg6_wave_lds: array<u32, {expected_dwords}>;");
        assert!(
            out.wgsl.contains(&expected_decl),
            "wg_size {wg_size:?} expected `{expected_decl}`:\n{}",
            out.wgsl
        );
        verify_naga_wgsl_roundtrip(&out.wgsl);
    }
}

#[test]
fn lds_exact_fit_shrinks_statically_bounded_and_preserves_4096_for_unbounded_dynamic() {
    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        wave_emul_mode: WaveEmulMode::Subgroups,
        ..Rdna2TranslateOptions::default()
    };

    // 1. Purely constant LDS address: v10 = 16, offset = 12 -> dword 7 -> exact-fit 64 dwords.
    let mut const_lds = Vec::new();
    const_lds.extend_from_slice(&enc_vop1_lit(0x01, 10, 16));
    const_lds.extend_from_slice(&enc_vop1_lit(0x01, 2, 42));
    const_lds.extend_from_slice(&enc_ds(0x0D, 12, 0, 10, 2, 0, 0)); // ds_write_b32
    const_lds.extend_from_slice(&enc_ds(0x36, 12, 0, 10, 0, 0, 3)); // ds_read_b32
    const_lds.extend_from_slice(&enc_mubuf_store(0, 0, 3, 1));
    const_lds.extend_from_slice(&enc_s_endpgm());
    let out_const = translate_rdna2_to_wgsl(&const_lds, &opts).expect("const LDS must translate");
    assert!(
        out_const.wgsl.contains("var<workgroup> lds: array<u32, 64>;"),
        "const-bounded LDS should shrink to 64 dwords:\n{}",
        out_const.wgsl
    );
    verify_naga_wgsl_roundtrip(&out_const.wgsl);

    // 2. Masked dynamic LDS address: `v2 = (v0 & 63) << 2`, offset 0 -> max dword 63 -> 64 dwords.
    let mut masked_64 = Vec::new();
    masked_64.extend_from_slice(&enc_vop2(0x1B, 2, 128 + 63, 0)); // v_and_b32 v2, 63, v0
    masked_64.extend_from_slice(&enc_vop2(0x1A, 2, 128 + 2, 2)); // v_lshlrev_b32 v2, 2, v2
    masked_64.extend_from_slice(&enc_ds(0x0D, 0, 0, 2, 0, 0, 0));
    masked_64.extend_from_slice(&enc_ds(0x36, 0, 0, 2, 0, 0, 3));
    masked_64.extend_from_slice(&enc_mubuf_store(0, 0, 3, 1));
    masked_64.extend_from_slice(&enc_s_endpgm());
    let out_m64 = translate_rdna2_to_wgsl(&masked_64, &opts).expect("masked-64 LDS must translate");
    assert!(
        out_m64.wgsl.contains("var<workgroup> lds: array<u32, 64>;"),
        "masked [0..63] LDS should shrink to 64 dwords:\n{}",
        out_m64.wgsl
    );
    verify_naga_wgsl_roundtrip(&out_m64.wgsl);

    // 3. Masked dynamic address + offset spilling past 64 dwords (`max = 63 + 4 = 67` -> 128 dwords).
    let mut masked_128 = Vec::new();
    masked_128.extend_from_slice(&enc_vop2(0x1B, 2, 128 + 63, 0)); // v_and_b32 v2, 63, v0
    masked_128.extend_from_slice(&enc_vop2(0x1A, 2, 128 + 2, 2)); // v_lshlrev_b32 v2, 2, v2
    masked_128.extend_from_slice(&enc_ds(0x0D, 16, 0, 2, 0, 0, 0)); // offset:16 (+4 dwords)
    masked_128.extend_from_slice(&enc_ds(0x36, 16, 0, 2, 0, 0, 3));
    masked_128.extend_from_slice(&enc_mubuf_store(0, 0, 3, 1));
    masked_128.extend_from_slice(&enc_s_endpgm());
    let out_m128 =
        translate_rdna2_to_wgsl(&masked_128, &opts).expect("masked-128 LDS must translate");
    assert!(
        out_m128.wgsl.contains("var<workgroup> lds: array<u32, 128>;"),
        "masked [0..67] LDS should exact-fit 128 dwords:\n{}",
        out_m128.wgsl
    );
    verify_naga_wgsl_roundtrip(&out_m128.wgsl);

    // 4. Masked dynamic address up to 511 dwords (`v0 & 0x1FF` << 2) -> 512 dwords.
    let mut masked_512 = Vec::new();
    masked_512.extend_from_slice(&enc_vop2_lit(0x1B, 2, 0, 0x1FF)); // v_and_b32 v2, 0x1FF, v0
    masked_512.extend_from_slice(&enc_vop2(0x1A, 2, 128 + 2, 2)); // v_lshlrev_b32 v2, 2, v2
    masked_512.extend_from_slice(&enc_ds(0x0D, 0, 0, 2, 0, 0, 0));
    masked_512.extend_from_slice(&enc_ds(0x36, 0, 0, 2, 0, 0, 3));
    masked_512.extend_from_slice(&enc_mubuf_store(0, 0, 3, 1));
    masked_512.extend_from_slice(&enc_s_endpgm());
    let out_m512 =
        translate_rdna2_to_wgsl(&masked_512, &opts).expect("masked-512 LDS must translate");
    assert!(
        out_m512.wgsl.contains("var<workgroup> lds: array<u32, 512>;"),
        "masked [0..511] LDS should exact-fit 512 dwords:\n{}",
        out_m512.wgsl
    );
    verify_naga_wgsl_roundtrip(&out_m512.wgsl);

    // 5. Unbounded dynamic LDS address (`v2 = v0 << 2`) MUST retain full 4096 dwords.
    let mut unbounded = Vec::new();
    unbounded.extend_from_slice(&enc_vop2(0x1A, 2, 128 + 2, 0)); // v_lshlrev_b32 v2, 2, v0
    unbounded.extend_from_slice(&enc_ds(0x0D, 0, 0, 2, 0, 0, 0));
    unbounded.extend_from_slice(&enc_ds(0x36, 0, 0, 2, 0, 0, 3));
    unbounded.extend_from_slice(&enc_mubuf_store(0, 0, 3, 1));
    unbounded.extend_from_slice(&enc_s_endpgm());
    let out_unb = translate_rdna2_to_wgsl(&unbounded, &opts).expect("unbounded LDS must translate");
    assert!(
        out_unb.wgsl.contains("var<workgroup> lds: array<u32, 4096>;"),
        "unbounded dynamic LDS must retain 4096 dwords:\n{}",
        out_unb.wgsl
    );
    assert!(out_unb.wgsl.contains("4095u"), "{}", out_unb.wgsl);
    verify_naga_wgsl_roundtrip(&out_unb.wgsl);

    // 6. Loop mutating LDS address (`v2 = v2 + 4` across backward branch) MUST stay at 4096 dwords.
    let mut loop_lds = Vec::new();
    loop_lds.extend_from_slice(&enc_vop1_lit(0x01, 2, 0)); // byte 0..8: v2 = 0
    loop_lds.extend_from_slice(&enc_sop1_lit(0x03, 4, 0)); // byte 8..16: s4 = 0
    // Loop body starts at byte 16:
    loop_lds.extend_from_slice(&enc_ds(0x0D, 0, 0, 2, 0, 0, 0)); // byte 16..24
    loop_lds.extend_from_slice(&enc_vop2(0x25, 2, 128 + 4, 2)); // byte 24..28: v_add_nc_u32 v2, 4, v2
    loop_lds.extend_from_slice(&enc_sop2(0x00, 4, 4, 128 + 1)); // byte 28..32: s_add_u32 s4, s4, 1
    loop_lds.extend_from_slice(&enc_sopc(0x0A, 4, 128 + 8)); // byte 32..36: s_cmp_lt_u32 s4, 8
    // Backward branch from PC=36 (+4 = 40) to byte 16 => delta = -24 bytes = -6 dwords.
    loop_lds.extend_from_slice(&enc_sopp(0x05, (-6i16) as u16)); // byte 36..40: s_cbranch_scc1 -6
    loop_lds.extend_from_slice(&enc_ds(0x36, 0, 0, 2, 0, 0, 3));
    loop_lds.extend_from_slice(&enc_mubuf_store(0, 0, 3, 1));
    loop_lds.extend_from_slice(&enc_s_endpgm());
    let out_loop = translate_rdna2_to_wgsl(&loop_lds, &opts).expect("loop LDS must translate");
    assert!(
        out_loop.wgsl.contains("var<workgroup> lds: array<u32, 4096>;"),
        "loop-mutated LDS address must conservatively keep 4096 dwords:\n{}",
        out_loop.wgsl
    );
    verify_naga_wgsl_roundtrip(&out_loop.wgsl);

    // 7. Statically bounded `ds_cmpst_rtn_b32` with dynamic masked address uses exact 63u mask.
    let mut cas_bounded = Vec::new();
    cas_bounded.extend_from_slice(&enc_vop2(0x1B, 10, 128 + 63, 0)); // v10 = v0 & 63
    cas_bounded.extend_from_slice(&enc_vop2(0x1A, 10, 128 + 2, 10)); // v10 <<= 2
    cas_bounded.extend_from_slice(&enc_vop1_lit(0x01, 14, 1));
    cas_bounded.extend_from_slice(&enc_vop1_lit(0x01, 15, 2));
    cas_bounded.extend_from_slice(&enc_ds(0x30, 0, 0, 10, 14, 15, 3));
    cas_bounded.extend_from_slice(&enc_mubuf_store(0, 0, 3, 1));
    cas_bounded.extend_from_slice(&enc_s_endpgm());
    let out_cas =
        translate_rdna2_to_wgsl(&cas_bounded, &opts).expect("bounded CAS LDS must translate");
    assert!(
        out_cas
            .wgsl
            .contains("var<workgroup> lds: array<atomic<u32>, 64>;"),
        "bounded atomic LDS should shrink to 64 dwords:\n{}",
        out_cas.wgsl
    );
    assert!(
        out_cas.wgsl.contains("63u"),
        "ds_cmpst must mask to exact declared array length (63u):\n{}",
        out_cas.wgsl
    );
    verify_naga_wgsl_roundtrip(&out_cas.wgsl);
}

#[test]
fn wgsl_compact_preserves_entry_points_structs_bindings_shrinks_and_naga_validates() {
    let raw = r#"// preserve v_129_, s_64_, ds_app_base_12, and var x: u32 = 0u; in line comment
/* nested /* ds_app_base_12 = 0u; */ block comment */
struct Cb0 {
    data: array<vec4<u32>, 4>,
    v_128_: u32,
}
const C_ZERO: u32 = 0u;
var<private> priv_zero: u32 = 0u;
@group(0) @binding(0) var<uniform> cb0: Cb0;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;
var<workgroup> lds: array<u32, 64>;
@compute @workgroup_size(64, 1, 1)
fn cs_main(@builtin(local_invocation_id) local_id: vec3<u32>) {
    var v_129_: f32 = 0.0;
    var s_64_: u32 = 0u;
    var ds_app_base_12: u32 = 0u;
    var<function> signed_zero: i32 = 0i;
    var flag_zero: bool = false;
    var untyped_zero = 0u;
    var neg_zero: f32 = -0.0;
    let let_zero: u32 = 0u;
    for (var loop_i: u32 = 0u; loop_i < 2u; loop_i = loop_i + 1u) {
        s_64_ = s_64_ + loop_i;
    }
    let _e100001 = cb0.v_128_ + C_ZERO + priv_zero + untyped_zero + let_zero;
    let _e100002 = _e100001 + s_64_ + ds_app_base_12 + u32(signed_zero);
    v_129_ = f32(_e100002) + neg_zero;
    if (!flag_zero) {
        lds[local_id.x & 63u] = bitcast<u32>(v_129_);
        out_buf[local_id.x] = lds[local_id.x & 63u];
    }
}
"#;

    let compacted = compact_wgsl_temp_names(raw);
    assert!(
        compacted.len() < raw.len(),
        "expected compaction to shrink WGSL ({} -> {}):\n{compacted}",
        raw.len(),
        compacted.len()
    );
    // Deterministic and idempotent.
    assert_eq!(compacted, compact_wgsl_temp_names(raw));
    assert_eq!(compacted, compact_wgsl_temp_names(&compacted));

    // Entry point, struct, struct member (`v_128_`), reflection bindings, and workgroup LDS preserved!
    assert!(compacted.contains("fn cs_main(@builtin(local_invocation_id) local_id: vec3<u32>)"));
    assert!(compacted.contains("struct Cb0 {"));
    assert!(compacted.contains("v_128_: u32,"));
    assert!(compacted.contains("cb0.v_128_"));
    assert!(compacted.contains("@group(0) @binding(0) var<uniform> cb0: Cb0;"));
    assert!(compacted.contains("@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;"));
    assert!(compacted.contains("var<workgroup> lds: array<u32, 64>;"));

    // Non-strippable initializers (`const`, module `var<private>`, untyped `var`, `-0.0`, `let`, `for`).
    assert!(compacted.contains("const C_ZERO: u32 = 0u;"));
    assert!(compacted.contains("var<private> priv_zero: u32 = 0u;"));
    assert!(compacted.contains("var untyped_zero = 0u;"));
    assert!(compacted.contains("var neg_zero: f32 = -0.0;"));
    assert!(compacted.contains("let let_zero: u32 = 0u;"));
    assert!(compacted.contains("for (var loop_i: u32 = 0u;"));

    // Comments preserved verbatim.
    assert!(compacted.contains(
        "// preserve v_129_, s_64_, ds_app_base_12, and var x: u32 = 0u; in line comment"
    ));
    assert!(compacted.contains("/* nested /* ds_app_base_12 = 0u; */ block comment */"));

    // Redundant typed function-scope zero initializers stripped!
    assert!(compacted.contains("var<function> signed_zero: i32;"));
    assert!(compacted.contains("var flag_zero: bool;"));
    assert!(!compacted.contains("= 0i;"));
    assert!(!compacted.contains("= false;"));

    // Verbose internal locals and Naga `_e*` temps compacted!
    assert!(!compacted.contains("var v_129_"));
    assert!(!compacted.contains("var s_64_"));
    assert!(!compacted.contains("var ds_app_base_12"));
    assert!(!compacted.contains("_e100001"));
    assert!(!compacted.contains("_e100002"));

    // Full Naga parse + validate round-trip!
    verify_naga_wgsl_roundtrip(&compacted);
}

#[test]
fn end_to_end_rdna2_compute_shader_compacts_high_regs_and_ds_app_base_safely() {
    // Exercise `ds_append` (emits `ds_app_base_*`), high VGPR `v128`, high SGPR `s64`,
    // and a storage buffer output so everything stays live through `ir_opt`.
    let mut code = Vec::new();
    code.extend_from_slice(&enc_sop1_lit(0x03, 124, 0x0020)); // s_mov_b32 m0, 0x20
    code.extend_from_slice(&enc_sop2(0x00, 64, 0, 128 + 3)); // s_add_u32 s64, s0, 3
    code.extend_from_slice(&enc_ds(0x3E, 8, 0, 0, 0, 0, 128)); // ds_append v128, offset:8
    // Mix s64 into v128 via v_add_nc_u32 v128, s64, v128 and store to UAV.
    code.extend_from_slice(&enc_vop2(0x25, 128, 64, 128));
    code.extend_from_slice(&enc_vop1_src(0x01, 1, 256 + 128)); // v_mov_b32 v1, v128
    code.extend_from_slice(&enc_mubuf_store(0, 0, 1, 1));
    code.extend_from_slice(&enc_s_endpgm());

    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        wave_emul_mode: WaveEmulMode::Subgroups,
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&code, &opts).expect("shader should translate");
    assert_eq!(out.unsupported_op_count, 0, "wgsl:\n{}", out.wgsl);
    assert_eq!(out.entry_point, "cs_main");
    assert!(out.wgsl.contains("fn cs_main("), "{}", out.wgsl);
    assert!(
        out.wgsl.contains("var<workgroup> lds: array<atomic<u32>, 64>;"),
        "bounded m0 ds_append should exact-fit 64 dwords:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("ds_app_base_"),
        "verbose ds_app_base_* local should be compacted:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("v_128_"),
        "verbose v_128_ local should be compacted:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("s_64_"),
        "verbose s_64_ local should be compacted:\n{}",
        out.wgsl
    );
    verify_naga_wgsl_roundtrip(&out.wgsl);
}
