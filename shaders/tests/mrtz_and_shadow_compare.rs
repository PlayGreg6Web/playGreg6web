//! Integration tests for Wave 6F-3 (R22 P1 #7 + P0 #1):
//! 1. `EXP MRTZ` depth (`SV_Depth`, `en & 0x1`) & coverage (`SV_Coverage`, `en & 0x4`) export
//!    lowering without bogus Reverse-Z-killing `frag_depth = 0.0` writes.
//! 2. Dual-use shadow map & sampler splitting onto dedicated `texture_depth_*` +
//!    `sampler_comparison` bindings sharing the exact same `origin_analysis` D3D12 descriptor
//!    source so 2D / 2D-Array / Cube / Cube-Array PCSS + PCF shaders always use hardware
//!    `textureSampleCompare*` / `textureGatherCompare` with the sampler's real `ComparisonFunc`.

use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, Rdna2WgslOutput, WgslBindingSource,
    translate_rdna2_to_wgsl,
};
use playgta6_shaders::reflect::{
    SidecarBindingKind, SidecarBuildOptions, SidecarStageInput, StageReflectionSidecar,
};

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
    0xBE80_0000 | (u32::from(sdst & 0x7F) << 16) | (u32::from(op) << 8) | u32::from(ssrc0)
}

fn enc_sopp(op: u8, simm16: i16) -> u32 {
    0xBF80_0000 | (u32::from(op) << 16) | u32::from(simm16 as u16)
}

fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (u32::from(vdst) << 17) | (u32::from(op) << 9) | u32::from(src0 & 0x1FF)
}

fn enc_vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (u32::from(op) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_vopc(op: u8, vsrc1: u8, src0: u16) -> u32 {
    0x7C00_0000 | (u32::from(op) << 17) | (u32::from(vsrc1) << 9) | u32::from(src0 & 0x1FF)
}

fn enc_vintrp(op: u8, vdst: u8, attr: u8, attrchan: u8, vsrc: u8) -> u32 {
    0xC800_0000
        | (u32::from(vdst) << 18)
        | (u32::from(op) << 16)
        | (u32::from(attr) << 10)
        | (u32::from(attrchan) << 8)
        | u32::from(vsrc)
}

fn enc_smem(op: u8, sdata: u8, sbase_pair: u8, offset: u32) -> [u32; 2] {
    let w0 = 0xF400_0000
        | (u32::from(op) << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase_pair & 0x3F);
    let w1 = (0x7Du32 << 25) | (offset & 0x001F_FFFF);
    [w0, w1]
}

fn enc_mimg(
    op: u8,
    dmask: u8,
    dim: u8,
    vaddr: u8,
    vdata: u8,
    srsrc: u8,
    ssamp: u8,
) -> [u32; 2] {
    let w0 = 0xF000_0000
        | (u32::from(op) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3);
    let w1 = u32::from(vaddr)
        | (u32::from(vdata) << 8)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(ssamp & 0x1F) << 21);
    [w0, w1]
}

fn enc_exp(target: u8, en: u8, compr: bool, done: bool, vm: bool, vsrc: [u8; 4]) -> [u32; 2] {
    let w0 = 0xF800_0000
        | u32::from(en & 0xF)
        | (u32::from(target & 0x3F) << 4)
        | (u32::from(compr) << 10)
        | (u32::from(done) << 11)
        | (u32::from(vm) << 12);
    let w1 = u32::from(vsrc[0])
        | (u32::from(vsrc[1]) << 8)
        | (u32::from(vsrc[2]) << 16)
        | (u32::from(vsrc[3]) << 24);
    [w0, w1]
}

fn validate_wgsl_roundtrip(wgsl: &str) {
    let module = naga::front::wgsl::parse_str(wgsl)
        .unwrap_or_else(|err| panic!("WGSL round-trip parse failed: {err}\n{wgsl}"));
    let caps = Capabilities::SHADER_FLOAT16_IN_FLOAT32
        | Capabilities::CUBE_ARRAY_TEXTURES
        | Capabilities::MULTISAMPLED_SHADING;
    Validator::new(ValidationFlags::all(), caps)
        .validate(&module)
        .unwrap_or_else(|err| panic!("Naga validation failed: {err:?}\n{wgsl}"));
}

fn translate_and_validate(words: &[u32], stage: Rdna2StageOverride) -> Rdna2WgslOutput {
    let bytes = words_to_bytes(words);
    let opts = Rdna2TranslateOptions {
        stage,
        ..Default::default()
    };
    let out = translate_rdna2_to_wgsl(&bytes, &opts)
        .unwrap_or_else(|err| panic!("translation failed: {err:?}"));
    validate_wgsl_roundtrip(&out.wgsl);
    out
}

fn build_and_validate_sidecar(hash: u64, out: &Rdna2WgslOutput) -> StageReflectionSidecar {
    let sidecar = StageReflectionSidecar::build(
        &[SidecarStageInput {
            hash,
            stage: out.stage,
            bindings: &out.bindings,
            vertex_inputs: &out.vertex_inputs,
            vertex_input_mode: &out.binding_summary.vertex_input_mode,
            vs_outputs: &out.vs_outputs,
            ps_inputs: &out.ps_inputs,
            mesh_output: out.mesh_output,
            rt_arena: out.rt_arena,
            rect_list_expanded: false,
            ro_pack: out.ro_pack.as_ref(),
            st_spill: out.st_spill.as_ref(),
        }],
        &SidecarBuildOptions::default(),
    );
    let json = sidecar.render_json();
    let parsed = StageReflectionSidecar::parse_json(&json)
        .unwrap_or_else(|err| panic!("sidecar JSON parse failed: {err}\n{json}"));
    let errs = parsed.validate();
    assert!(errs.is_empty(), "sidecar validation errors: {errs:?}\n{json}");
    assert!(
        parsed.stages.contains_key(&hash),
        "stage missing from sidecar (skipped?): {json}"
    );
    parsed
}

// ===========================================================================
// Part A: R22 P1 #7 — EXP MRTZ Depth & Coverage (SV_Coverage)
// ===========================================================================

#[test]
fn mrtz_coverage_only_emits_sample_mask_and_never_writes_frag_depth() {
    let mut words = Vec::new();
    words.push(enc_vop1(0x01, 4, 242)); // v4 = 1.0
    words.push(enc_vop1(0x01, 5, 240)); // v5 = 0.5
    words.push(enc_vop1(0x01, 6, 128)); // v6 = 0
    words.push(enc_vop1(0x01, 7, 242)); // v7 = 1.0
    words.push(enc_vop1(0x01, 8, 128 + 3)); // v8 = 3u (2-sample coverage mask)
    words.extend_from_slice(&enc_exp(0, 0xF, false, false, true, [4, 5, 6, 7])); // mrt0
    words.extend_from_slice(&enc_exp(8, 0x4, false, true, true, [0, 0, 8, 0])); // mrtz en=0x4 (coverage only)
    words.push(enc_sopp(0x01, 0));

    let out = translate_and_validate(&words, Rdna2StageOverride::Pixel);
    assert_eq!(out.unsupported_op_count, 0);
    assert!(
        !out.binding_summary.exports_depth,
        "coverage-only MRTZ (en=0x4) must NOT claim exports_depth"
    );
    assert!(
        !out.wgsl.contains("@builtin(frag_depth)"),
        "coverage-only MRTZ must NOT declare or write @builtin(frag_depth) (would kill Reverse-Z pixels!):\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("@builtin(sample_mask)"),
        "coverage-only MRTZ (en=0x4) must emit @builtin(sample_mask):\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("frag_sample_mask: u32"),
        "expected u32 frag_sample_mask output member:\n{}",
        out.wgsl
    );
}

#[test]
fn mrtz_coverage_only_without_color_mrt_omits_bogus_mrt0_and_frag_depth() {
    let mut words = Vec::new();
    words.push(enc_vop1(0x01, 3, 128 + 0xF)); // v3 = 0xFu
    words.extend_from_slice(&enc_exp(8, 0x4, false, true, true, [0, 0, 3, 0])); // mrtz en=0x4 only
    words.push(enc_sopp(0x01, 0));

    let out = translate_and_validate(&words, Rdna2StageOverride::Pixel);
    assert!(!out.binding_summary.exports_depth);
    assert!(
        out.binding_summary.output_locations.is_empty(),
        "coverage-only PS should not synthesize a bogus @location(0) color MRT: {:?}",
        out.binding_summary.output_locations
    );
    assert!(!out.wgsl.contains("@builtin(frag_depth)"), "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("@location(0)"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("@builtin(sample_mask)"), "WGSL:\n{}", out.wgsl);
}

#[test]
fn mrtz_depth_and_coverage_together_emits_both_builtins() {
    let mut words = Vec::new();
    words.push(enc_vop1(0x01, 4, 242)); // mrt0.r = 1.0
    words.push(enc_vop1(0x01, 8, 240)); // v8 = 0.5 (depth)
    words.push(enc_vop1(0x01, 9, 128 + 5)); // v9 = 5u (sample mask)
    words.extend_from_slice(&enc_exp(0, 0xF, false, false, true, [4, 4, 4, 4])); // mrt0
    words.extend_from_slice(&enc_exp(8, 0x5, false, true, true, [8, 0, 9, 0])); // mrtz en=0x5 (depth + coverage)
    words.push(enc_sopp(0x01, 0));

    let out = translate_and_validate(&words, Rdna2StageOverride::Pixel);
    assert!(out.binding_summary.exports_depth);
    assert!(out.wgsl.contains("@builtin(frag_depth)"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("@builtin(sample_mask)"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("0.5"), "expected depth value 0.5:\n{}", out.wgsl);
    assert!(out.wgsl.contains("5u"), "expected coverage mask 5u:\n{}", out.wgsl);
}

#[test]
fn mrtz_stencil_only_does_not_emit_frag_depth_and_preserves_vm_discard() {
    let mut words = Vec::new();
    words.push(enc_vintrp(0, 2, 0, 0, 0));
    words.push(enc_vintrp(1, 2, 0, 0, 1));
    // v_cmpx_gt_f32 v2, 0.5 (op 0x14 in VOPC: updates exec_mask for kill)
    words.push(enc_vopc(0x14, 2, 240));
    words.push(enc_vop1(0x01, 4, 242));
    words.push(enc_vop1(0x01, 8, 128 + 7)); // stencil ref
    words.extend_from_slice(&enc_exp(0, 0xF, false, false, true, [4, 4, 4, 4]));
    words.extend_from_slice(&enc_exp(8, 0x2, false, true, true, [0, 8, 0, 0])); // stencil-only MRTZ (en=0x2)
    words.push(enc_sopp(0x01, 0));

    let out = translate_and_validate(&words, Rdna2StageOverride::Pixel);
    assert_eq!(out.unsupported_op_count, 0);
    assert!(!out.binding_summary.exports_depth);
    assert!(!out.wgsl.contains("@builtin(frag_depth)"), "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("@builtin(sample_mask)"), "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("discard;"),
        "vm=true done=true stencil-only MRTZ must still emit exec_mask discard:\n{}",
        out.wgsl
    );
}

#[test]
fn mrtz_conditional_coverage_branch_defaults_sample_mask_to_full_coverage() {
    let mut words = Vec::new();
    words.push(enc_vintrp(0, 2, 0, 0, 0));
    words.push(enc_vintrp(1, 2, 0, 0, 1));
    words.push(enc_vop1(0x01, 4, 242));
    words.push(enc_vop1(0x01, 8, 128 + 1)); // v8 = 1u
    // v_cmp_gt_f32 vcc, 0.5, v2 -> s_cbranch_vccz +2 (skip coverage export on one path)
    words.push(enc_vopc(0x04, 2, 240));
    words.push(enc_sopp(0x06, 2)); // skip 2 dwords (the 8-byte exp mrtz)
    words.extend_from_slice(&enc_exp(8, 0x4, false, false, false, [0, 0, 8, 0]));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 4, 4, 4]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_and_validate(&words, Rdna2StageOverride::Pixel);
    assert!(!out.binding_summary.exports_depth);
    assert!(!out.wgsl.contains("@builtin(frag_depth)"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("@builtin(sample_mask)"), "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("4294967295u") || out.wgsl.contains("0xffffffffu"),
        "conditional sample_mask must default to 0xFFFFFFFFu (full coverage) in prologue:\n{}",
        out.wgsl
    );
}

#[test]
fn mrtz_compressed_depth_and_coverage_en05_validates() {
    let mut words = Vec::new();
    words.push(enc_vop1(0x01, 8, 240));
    words.push(enc_vop1(0x01, 9, 128 + 3));
    words.extend_from_slice(&enc_exp(8, 0x5, true, true, true, [8, 9, 0, 0])); // compr=true
    words.push(enc_sopp(0x01, 0));

    let out = translate_and_validate(&words, Rdna2StageOverride::Pixel);
    assert!(out.binding_summary.exports_depth);
    assert!(out.wgsl.contains("@builtin(frag_depth)"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("@builtin(sample_mask)"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("unpack2x16float("), "WGSL:\n{}", out.wgsl);
}

// ===========================================================================
// Part B: R22 P0 #1 — Reverse-Z Dual-Use Shadow Map Sampler Split
// ===========================================================================

#[test]
fn dual_use_pcss_2d_shadow_map_splits_depth_binding_and_uses_hw_compare() {
    // Classic Reverse-Z PCSS pattern:
    //   - T# loaded from user SGPR table s[4:5] + 0x20 into s[16:23] (srsrc = 4)
    //   - Regular sampler S_raw loaded from s[6:7] + 0x00 into s[24:27] (ssamp = 6)
    //   - Compare sampler S_cmp loaded from s[6:7] + 0x10 into s[28:31] (ssamp = 7)
    //   - Blocker search: image_gather4 (non-compare) on T# + S_raw
    //   - PCF filter: image_sample_c_lz AND image_gather4_c on SAME T# + S_cmp
    let mut words = Vec::new();
    // Pixel stage user data starts at s8:
    //   s[12:13] = Table(user_sgpr=8), s[14:15] = Table(user_sgpr=9)
    words.push(enc_sop1(0x03, 12, 8));
    words.push(enc_sop1(0x03, 13, 0x80));
    words.push(enc_sop1(0x03, 14, 9));
    words.push(enc_sop1(0x03, 15, 0x80));
    words.extend_from_slice(&enc_smem(0x03, 16, 12 >> 1, 0x20)); // s_load_dwordx8 s[16:23], s[12:13], 0x20
    words.extend_from_slice(&enc_smem(0x02, 24, 14 >> 1, 0x00)); // s_load_dwordx4 s[24:27], s[14:15], 0x00
    words.extend_from_slice(&enc_smem(0x02, 28, 14 >> 1, 0x10)); // s_load_dwordx4 s[28:31], s[14:15], 0x10
    words.push(enc_sopp(0x0C, 0)); // s_waitcnt
    words.push(enc_vop1(0x01, 1, 240)); // v1 = z_ref = 0.5
    words.push(enc_vintrp(0, 2, 0, 0, 0)); // v2 = u
    words.push(enc_vintrp(1, 2, 0, 0, 1));
    words.push(enc_vintrp(0, 3, 0, 1, 0)); // v3 = v
    words.push(enc_vintrp(1, 3, 0, 1, 1));
    // Non-compare blocker search: image_gather4 (0x40) on srsrc=4, ssamp=6 (uv in v[2:3])
    words.extend_from_slice(&enc_mimg(0x40, 0x1, 1, 2, 6, 4, 6));
    // Hardware PCF compare: image_sample_c_lz (0x2F) on srsrc=4, ssamp=7 (z_ref=v1, u=v2, v=v3)
    words.extend_from_slice(&enc_mimg(0x2F, 0x1, 1, 1, 10, 4, 7));
    // Hardware gather compare: image_gather4_c (0x48) on srsrc=4, ssamp=7 (z_ref=v1, u=v2, v=v3)
    words.extend_from_slice(&enc_mimg(0x48, 0x1, 1, 1, 12, 4, 7));
    words.push(enc_vop2(0x03, 6, 256 + 10, 6));
    words.push(enc_vop2(0x03, 7, 256 + 12, 7));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [6, 7, 8, 9]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_and_validate(&words, Rdna2StageOverride::Pixel);

    // Must NOT fall back to hardcoded Forward-Z software `<=` comparison.
    assert!(
        !out.wgsl.contains("<="),
        "2D dual-use PCSS shadow map must NEVER fall back to Forward-Z `<=`:\n{}",
        out.wgsl
    );
    assert!(out.wgsl.contains("texture_2d<f32>"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("texture_depth_2d"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("textureGather(0"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("textureSampleCompareLevel("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("textureGatherCompare("), "WGSL:\n{}", out.wgsl);

    let expected_tex_src = Some(WgslBindingSource::Table {
        user_sgpr: 8,
        table_byte_offset: 0x20,
    });
    let float_tex = out
        .bindings
        .iter()
        .find(|b| b.kind == "texture_2d")
        .expect("missing float texture_2d binding");
    let depth_tex = out
        .bindings
        .iter()
        .find(|b| b.kind == "texture_depth_2d")
        .expect("missing split texture_depth_2d binding");
    assert_eq!(float_tex.source, expected_tex_src);
    assert_eq!(depth_tex.source, expected_tex_src);
    assert_ne!(
        (float_tex.group, float_tex.binding),
        (depth_tex.group, depth_tex.binding),
        "split depth binding must have a distinct WGSL binding slot"
    );
    assert_eq!(float_tex.sample_type, None);
    assert_eq!(depth_tex.sample_type, Some("depth"));

    // S_raw stays regular `sampler`, S_cmp stays single `sampler_comparison` (no extra sampler split).
    let reg_samps: Vec<_> = out.bindings.iter().filter(|b| b.kind == "sampler").collect();
    let cmp_samps: Vec<_> = out
        .bindings
        .iter()
        .filter(|b| b.kind == "sampler_comparison")
        .collect();
    assert_eq!(reg_samps.len(), 1, "bindings: {:?}", out.bindings);
    assert_eq!(cmp_samps.len(), 1, "bindings: {:?}", out.bindings);

    // Sidecar reflection validates cleanly with both float and depth views sharing one source.
    let sidecar = build_and_validate_sidecar(0xF601, &out);
    let stage_ref = &sidecar.stages[&0xF601];
    let tex_bindings: Vec<_> = stage_ref
        .bindings
        .iter()
        .filter(|b| b.kind == SidecarBindingKind::Texture)
        .collect();
    assert_eq!(tex_bindings.len(), 2);
    assert!(tex_bindings.iter().any(|b| b.sample_type.is_none()));
    assert!(tex_bindings.iter().any(|b| b.sample_type == Some("depth")));
    assert_eq!(tex_bindings[0].source, tex_bindings[1].source);
}

#[test]
fn dual_use_shadow_maps_split_cleanly_across_2d_2darray_cube_cubearray_and_image_load() {
    // Verify all 4 WebGPU depth-capable dimensions:
    //   - dim=1 (2D): image_load + image_sample_c
    //   - dim=5 (2DArray / CSM): image_sample_lz + image_sample_c_lz
    //   - dim=3 (Cube): image_gather4 + image_sample_c_lz
    //   - dim=7 (CubeArray): image_sample_lz + image_gather4_c
    let cases: &[(u8, u8, u8, &str, &str)] = &[
        (1, 0x00, 0x28, "texture_2d", "texture_depth_2d"),
        (5, 0x27, 0x2F, "texture_2d_array", "texture_depth_2d_array"),
        (3, 0x40, 0x2F, "texture_cube", "texture_depth_cube"),
        (7, 0x27, 0x48, "texture_cube_array", "texture_depth_cube_array"),
    ];

    for (idx, &(dim, non_cmp_op, cmp_op, float_kind, depth_kind)) in cases.iter().enumerate() {
        let mut words = Vec::new();
        words.push(enc_sop1(0x03, 12, 8));
        words.push(enc_sop1(0x03, 13, 0x80));
        words.push(enc_sop1(0x03, 14, 9));
        words.push(enc_sop1(0x03, 15, 0x80));
        words.extend_from_slice(&enc_smem(0x03, 16, 12 >> 1, 0x20)); // T#
        words.extend_from_slice(&enc_smem(0x02, 24, 14 >> 1, 0x00)); // S_raw
        words.extend_from_slice(&enc_smem(0x02, 28, 14 >> 1, 0x10)); // S_cmp
        words.push(enc_sopp(0x0C, 0));
        words.push(enc_vop1(0x01, 1, 240)); // v1 = z_ref = 0.5
        words.push(enc_vintrp(0, 2, 0, 0, 0)); // v2 = u
        words.push(enc_vintrp(1, 2, 0, 0, 1));
        words.push(enc_vintrp(0, 3, 0, 1, 0)); // v3 = v
        words.push(enc_vintrp(1, 3, 0, 1, 1));
        words.push(enc_vintrp(0, 4, 0, 2, 0)); // v4 = w / slice / face
        words.push(enc_vintrp(1, 4, 0, 2, 1));
        words.extend_from_slice(&enc_mimg(non_cmp_op, 0x1, dim, 2, 6, 4, 6));
        words.extend_from_slice(&enc_mimg(cmp_op, 0x1, dim, 1, 10, 4, 7));
        words.push(enc_vop2(0x03, 6, 256 + 10, 6));
        words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [6, 6, 6, 6]));
        words.push(enc_sopp(0x01, 0));

        let out = translate_and_validate(&words, Rdna2StageOverride::Pixel);
        assert!(
            !out.wgsl.contains("0.5f <="),
            "dim={dim} ({depth_kind}) must use hardware depth compare, never software `0.5f <=`:\n{}",
            out.wgsl
        );
        let float_b = out
            .bindings
            .iter()
            .find(|b| b.kind == float_kind)
            .unwrap_or_else(|| panic!("dim={dim}: missing {float_kind} in {:?}", out.bindings));
        let depth_b = out
            .bindings
            .iter()
            .find(|b| b.kind == depth_kind)
            .unwrap_or_else(|| panic!("dim={dim}: missing {depth_kind} in {:?}", out.bindings));
        assert!(float_b.source.is_some(), "dim={dim}: expected resolved Table source");
        assert_eq!(float_b.source, depth_b.source);
        assert_eq!(depth_b.sample_type, Some("depth"));
        assert!(
            out.wgsl.contains("textureSampleCompare") || out.wgsl.contains("textureGatherCompare"),
            "dim={dim}: expected hardware compare builtin:\n{}",
            out.wgsl
        );
        build_and_validate_sidecar(0xF610 + idx as u64, &out);
    }
}

#[test]
fn dual_use_sampler_splits_into_sampler_and_sampler_comparison_sharing_source() {
    // Same sampler S0 (Table s[6:7]+0x00) used for BOTH:
    //   - non-compare image_sample on T0 (Table s[4:5]+0x00)
    //   - compare image_sample_c on T0 (dual-use texture!)
    //   - compare image_sample_c on T1 (Table s[4:5]+0x20, compare-only texture!)
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 12, 8));
    words.push(enc_sop1(0x03, 13, 0x80));
    words.push(enc_sop1(0x03, 14, 9));
    words.push(enc_sop1(0x03, 15, 0x80));
    words.extend_from_slice(&enc_smem(0x03, 16, 12 >> 1, 0x00)); // T0 in s[16:23] (srsrc=4)
    words.extend_from_slice(&enc_smem(0x03, 24, 12 >> 1, 0x20)); // T1 in s[24:31] (srsrc=6)
    words.extend_from_slice(&enc_smem(0x02, 32, 14 >> 1, 0x00)); // S0 in s[32:35] (ssamp=8)
    words.push(enc_sopp(0x0C, 0));
    words.push(enc_vop1(0x01, 1, 240)); // z_ref
    words.push(enc_vintrp(0, 2, 0, 0, 0));
    words.push(enc_vintrp(1, 2, 0, 0, 1));
    words.push(enc_vintrp(0, 3, 0, 1, 0));
    words.push(enc_vintrp(1, 3, 0, 1, 1));
    words.extend_from_slice(&enc_mimg(0x20, 0x1, 1, 2, 6, 4, 8)); // image_sample T0, S0
    words.extend_from_slice(&enc_mimg(0x28, 0x1, 1, 1, 8, 4, 8)); // image_sample_c T0, S0
    words.extend_from_slice(&enc_mimg(0x28, 0x1, 1, 1, 10, 6, 8)); // image_sample_c T1, S0
    words.push(enc_vop2(0x03, 6, 256 + 8, 6));
    words.push(enc_vop2(0x03, 6, 256 + 10, 6));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [6, 6, 6, 6]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_and_validate(&words, Rdna2StageOverride::Pixel);
    assert!(!out.wgsl.contains("<="), "WGSL:\n{}", out.wgsl);
    assert_eq!(
        out.wgsl.matches("textureSampleCompare(").count(),
        2,
        "expected 2 hardware textureSampleCompare calls:\n{}",
        out.wgsl
    );

    let expected_samp_src = Some(WgslBindingSource::Table {
        user_sgpr: 9,
        table_byte_offset: 0x00,
    });
    let reg_s = out
        .bindings
        .iter()
        .find(|b| b.kind == "sampler")
        .expect("missing regular sampler");
    let cmp_s = out
        .bindings
        .iter()
        .find(|b| b.kind == "sampler_comparison")
        .expect("missing split sampler_comparison");
    assert_eq!(reg_s.source, expected_samp_src);
    assert_eq!(cmp_s.source, expected_samp_src);
    assert_ne!((reg_s.group, reg_s.binding), (cmp_s.group, cmp_s.binding));

    // T0 splits (float + depth), T1 stays single depth-only binding -> 1 float + 2 depth total.
    let float_texs: Vec<_> = out.bindings.iter().filter(|b| b.kind == "texture_2d").collect();
    let depth_texs: Vec<_> = out
        .bindings
        .iter()
        .filter(|b| b.kind == "texture_depth_2d")
        .collect();
    assert_eq!(float_texs.len(), 1, "bindings: {:?}", out.bindings);
    assert_eq!(depth_texs.len(), 2, "bindings: {:?}", out.bindings);

    let sidecar = build_and_validate_sidecar(0xF620, &out);
    let stage_ref = &sidecar.stages[&0xF620];
    let s_reg = stage_ref
        .bindings
        .iter()
        .find(|b| b.kind == SidecarBindingKind::Sampler)
        .expect("sidecar missing Sampler");
    let s_cmp = stage_ref
        .bindings
        .iter()
        .find(|b| b.kind == SidecarBindingKind::ComparisonSampler)
        .expect("sidecar missing ComparisonSampler");
    assert_eq!(s_reg.source, s_cmp.source);
}

#[test]
fn compute_stage_dual_use_shadow_map_uses_texture_sample_compare_level() {
    let mut words = Vec::new();
    words.extend_from_slice(&enc_smem(0x03, 16, 4 >> 1, 0x20)); // T#
    words.extend_from_slice(&enc_smem(0x02, 24, 6 >> 1, 0x00)); // S_cmp
    words.push(enc_sopp(0x0C, 0));
    words.push(enc_vop1(0x01, 1, 240)); // z_ref
    words.push(enc_vop1(0x01, 2, 240)); // u
    words.push(enc_vop1(0x01, 3, 240)); // v
    words.extend_from_slice(&enc_mimg(0x00, 0x1, 1, 2, 6, 4, 6)); // image_load
    words.extend_from_slice(&enc_mimg(0x28, 0x1, 1, 1, 8, 4, 6)); // image_sample_c
    words.push(enc_vop2(0x03, 6, 256 + 8, 6));
    words.push(enc_sopp(0x01, 0));

    let out = translate_and_validate(&words, Rdna2StageOverride::Compute);
    assert!(!out.wgsl.contains("<="), "WGSL:\n{}", out.wgsl);
    assert!(
        !out.wgsl.contains("textureSampleCompare("),
        "compute stage must never emit implicit-derivative textureSampleCompare:\n{}",
        out.wgsl
    );
    assert!(out.wgsl.contains("textureSampleCompareLevel("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("textureLoad("), "WGSL:\n{}", out.wgsl);
}

#[test]
fn compare_3d_fallback_and_2d_shadow_map_sharing_one_sampler_both_validate() {
    // 3D texture (dim=2) cannot be `texture_depth_3d` in WebGPU, so its `image_sample_c`
    // stays on the regular `texture_3d<f32>` + `sampler` fallback, while a 2D shadow map
    // sharing the EXACT SAME sampler still gets hardware `texture_depth_2d` + `sampler_comparison`!
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 12, 8));
    words.push(enc_sop1(0x03, 13, 0x80));
    words.push(enc_sop1(0x03, 14, 9));
    words.push(enc_sop1(0x03, 15, 0x80));
    words.extend_from_slice(&enc_smem(0x03, 16, 12 >> 1, 0x00)); // T_3d in s[16:23] (srsrc=4)
    words.extend_from_slice(&enc_smem(0x03, 24, 12 >> 1, 0x20)); // T_2d in s[24:31] (srsrc=6)
    words.extend_from_slice(&enc_smem(0x02, 32, 14 >> 1, 0x00)); // S0 shared in s[32:35] (ssamp=8)
    words.push(enc_sopp(0x0C, 0));
    words.push(enc_vop1(0x01, 1, 240)); // z_ref
    words.push(enc_vintrp(0, 2, 0, 0, 0)); // u
    words.push(enc_vintrp(1, 2, 0, 0, 1));
    words.push(enc_vintrp(0, 3, 0, 1, 0)); // v
    words.push(enc_vintrp(1, 3, 0, 1, 1));
    words.push(enc_vintrp(0, 4, 0, 2, 0)); // w
    words.push(enc_vintrp(1, 4, 0, 2, 1));
    words.extend_from_slice(&enc_mimg(0x28, 0x1, 2, 1, 6, 4, 8)); // image_sample_c on 3D T_3d
    words.extend_from_slice(&enc_mimg(0x28, 0x1, 1, 1, 8, 6, 8)); // image_sample_c on 2D T_2d
    words.push(enc_vop2(0x03, 6, 256 + 8, 6));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [6, 6, 6, 6]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_and_validate(&words, Rdna2StageOverride::Pixel);
    assert!(out.wgsl.contains("texture_3d<f32>"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("texture_depth_2d"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("sampler_comparison"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("textureSampleCompare("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("textureSample("), "WGSL:\n{}", out.wgsl);
    build_and_validate_sidecar(0xF630, &out);
}

#[test]
fn pure_compare_only_shadow_map_emits_single_depth_and_comparison_binding() {
    let mut words = Vec::new();
    words.extend_from_slice(&enc_smem(0x03, 16, 4 >> 1, 0x20)); // T#
    words.extend_from_slice(&enc_smem(0x02, 24, 6 >> 1, 0x10)); // S_cmp
    words.push(enc_sopp(0x0C, 0));
    words.push(enc_vop1(0x01, 1, 240));
    words.push(enc_vintrp(0, 2, 0, 0, 0));
    words.push(enc_vintrp(1, 2, 0, 0, 1));
    words.push(enc_vintrp(0, 3, 0, 1, 0));
    words.push(enc_vintrp(1, 3, 0, 1, 1));
    words.extend_from_slice(&enc_mimg(0x28, 0x1, 1, 1, 6, 4, 6)); // compare-only
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [6, 6, 6, 6]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_and_validate(&words, Rdna2StageOverride::Pixel);
    let tex_count = out
        .bindings
        .iter()
        .filter(|b| b.kind.starts_with("texture"))
        .count();
    let samp_count = out
        .bindings
        .iter()
        .filter(|b| b.kind.starts_with("sampler"))
        .count();
    assert_eq!(tex_count, 1, "pure compare-only shadow map must not split: {:?}", out.bindings);
    assert_eq!(samp_count, 1, "pure compare-only sampler must not split: {:?}", out.bindings);
    assert!(out.bindings.iter().any(|b| b.kind == "texture_depth_2d"));
    assert!(out.bindings.iter().any(|b| b.kind == "sampler_comparison"));
}
