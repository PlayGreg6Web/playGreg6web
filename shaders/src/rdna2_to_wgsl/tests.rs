
use naga::valid::{ValidationFlags, Validator};

use crate::convert::{ShaderStage, format_shader_hash};
use crate::rdna2::decode_program;

use super::ir_state::alloc_group0_binding;
use super::isa_helpers::*;
use super::origin_analysis::*;
use super::origin_lattice::*;
use super::types::*;
use super::wgsl_emit::*;

#[path = "tests_alu_cfg.rs"]
mod alu_cfg;
#[path = "tests_analysis.rs"]
mod analysis;
#[path = "tests_cbv_index_offset.rs"]
mod cbv_index_offset;
#[path = "tests_frag_builtins.rs"]
mod frag_builtins;
#[path = "tests_scalar_rc.rs"]
mod scalar_rc;
#[path = "tests_stage_limits.rs"]
mod stage_limits;

use crate::convert::fnv1a_64;

pub(super) fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

pub(super) fn enc_sopp(op: u8, simm16: u16) -> u32 {
    (0b1011_1111_1u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
}

pub(super) fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
    (0b1011_1110_1u32 << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(op) << 8)
        | u32::from(ssrc0)
}

pub(super) fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b10u32 << 30)
        | (u32::from(op & 0x7F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

pub(super) fn enc_smem(
    op: u8,
    sdata: u8,
    sbase_pair: u8,
    soffset: u8,
    offset: i32,
    glc: bool,
    dlc: bool,
) -> [u32; 2] {
    let w0 = (0b111101u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(glc) << 16)
        | (u32::from(dlc) << 14)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase_pair & 0x3F);
    let w1 = (u32::from(soffset & 0x7F) << 25) | ((offset as u32) & 0x001F_FFFF);
    [w0, w1]
}

pub(super) fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b0111_111u32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op) << 9)
        | u32::from(src0 & 0x1FF)
}

pub(super) fn enc_vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
    (0b0111_110u32 << 25)
        | (u32::from(op) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

pub(super) fn enc_vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (u32::from(op & 0x3F) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn enc_vop3(
    op: u16,
    vdst: u8,
    src0: u16,
    src1: u16,
    src2: u16,
    clamp: bool,
    omod: u8,
    abs: u8,
    neg: u8,
) -> [u32; 2] {
    let w0 = (0b110101u32 << 26)
        | (u32::from(op & 0x3FF) << 16)
        | (u32::from(clamp) << 15)
        | (u32::from(abs & 0x7) << 8)
        | u32::from(vdst);
    let w1 = (u32::from(neg & 0x7) << 29)
        | (u32::from(omod & 0x3) << 27)
        | (u32::from(src2 & 0x1FF) << 18)
        | (u32::from(src1 & 0x1FF) << 9)
        | u32::from(src0 & 0x1FF);
    [w0, w1]
}

pub(super) fn enc_vintrp(op: u8, vdst: u8, attr: u8, attrchan: u8, vsrc: u8) -> u32 {
    (0b110010u32 << 26)
        | (u32::from(vdst) << 18)
        | (u32::from(op & 0x3) << 16)
        | (u32::from(attr & 0x3F) << 10)
        | (u32::from(attrchan & 0x3) << 8)
        | u32::from(vsrc)
}

pub(super) fn enc_exp(
    target: u8,
    en: u8,
    compr: bool,
    done: bool,
    vm: bool,
    vsrc: [u8; 4],
) -> [u32; 2] {
    let w0 = (0b111110u32 << 26)
        | (u32::from(vm) << 12)
        | (u32::from(done) << 11)
        | (u32::from(compr) << 10)
        | (u32::from(target & 0x3F) << 4)
        | u32::from(en & 0xF);
    let w1 = u32::from(vsrc[0])
        | (u32::from(vsrc[1]) << 8)
        | (u32::from(vsrc[2]) << 16)
        | (u32::from(vsrc[3]) << 24);
    [w0, w1]
}

#[allow(clippy::too_many_arguments)]
pub(super) fn enc_mimg(
    op: u8,
    dmask: u8,
    dim: u8,
    vaddr: u8,
    vdata: u8,
    srsrc: u8,
    ssamp: u8,
) -> [u32; 2] {
    let w0 = (0b111100u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3)
        | u32::from((op >> 7) & 0x1);
    let w1 = (u32::from(ssamp & 0x1F) << 21)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

pub(super) fn assert_naga_wgsl_valid(wgsl: &str) {
    let module = naga::front::wgsl::parse_str(wgsl)
        .unwrap_or_else(|e| panic!("WGSL parse failed:\n{}\nWGSL:\n{wgsl}", e.emit_to_string(wgsl)));
    let mut validator = Validator::new(ValidationFlags::all(), BASELINE_WEBGPU_CAPABILITIES);
    validator
        .validate(&module)
        .unwrap_or_else(|e| panic!("WGSL validation failed:\n{}\nWGSL:\n{wgsl}", e.emit_to_string(wgsl)));
}

#[test]
fn translates_fullscreen_triangle_vertex_shader_and_validates_with_naga() {
    // Real procedural fullscreen-triangle RDNA2 VS:
    //   v_lshlrev_b32 v1, 1, v0           ; (vid << 1)
    //   v_and_b32     v1, 2, v1           ; u_int = (vid << 1) & 2
    //   v_and_b32     v2, 2, v0           ; v_int = vid & 2
    //   v_cvt_f32_u32 v1, v1              ; u = f32(u_int)
    //   v_cvt_f32_u32 v2, v2              ; v = f32(v_int)
    //   v_fma_f32     v3, v1, 2.0, -1.0   ; pos.x = u * 2.0 - 1.0
    //   v_fma_f32     v4, -v2, 2.0, 1.0   ; pos.y = 1.0 - v * 2.0
    //   v_mov_b32     v5, 0.0             ; pos.z = 0.0
    //   v_mov_b32     v6, 1.0             ; pos.w = 1.0
    //   exp pos0 v3, v4, v5, v6
    //   exp param0 v1, v2, off, off done
    //   s_endpgm
    let mut words = Vec::new();
    words.push(enc_vop2(0x1A, 1, 128 + 1, 0)); // v_lshlrev_b32 v1, 1, v0
    words.push(enc_vop2(0x1B, 1, 128 + 2, 1)); // v_and_b32 v1, 2, v1
    words.push(enc_vop2(0x1B, 2, 128 + 2, 0)); // v_and_b32 v2, 2, v0
    words.push(enc_vop1(0x06, 1, 256 + 1)); // v_cvt_f32_u32 v1, v1
    words.push(enc_vop1(0x06, 2, 256 + 2)); // v_cvt_f32_u32 v2, v2
    words.extend_from_slice(&enc_vop3(0x14B, 3, 256 + 1, 244, 243, false, 0, 0, 0)); // fma(v1, 2.0, -1.0)
    words.extend_from_slice(&enc_vop3(0x14B, 4, 256 + 2, 244, 242, false, 0, 0, 0b001)); // fma(-v2, 2.0, 1.0)
    words.push(enc_vop1(0x01, 5, 128)); // v_mov_b32 v5, 0
    words.push(enc_vop1(0x01, 6, 242)); // v_mov_b32 v6, 1.0
    words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [3, 4, 5, 6])); // pos0
    words.extend_from_slice(&enc_exp(32, 0x3, false, true, false, [1, 2, 0, 0])); // param0 done
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default())
        .expect("fullscreen-triangle VS translation should succeed");

    assert!(out.naga_validated);
    assert_eq!(out.stage, ShaderStage::Vertex);
    assert_eq!(out.entry_point, "vs_main");
    assert_eq!(out.hash_fnv1a64, fnv1a_64(&bytes));
    assert_eq!(out.translated_op_count, 12);
    assert_eq!(out.unsupported_op_count, 0);
    assert_eq!(out.binding_summary.vertex_input_mode, "vertex_index");
    assert!(out.binding_summary.exports_position);
    assert_eq!(out.binding_summary.output_locations, vec![0]);

    assert!(out.wgsl.contains("@vertex"));
    assert!(out.wgsl.contains("@builtin(vertex_index)"));
    assert!(out.wgsl.contains("@builtin(position)"));
    assert!(out.wgsl.contains("@location(0)"));
    assert!(out.wgsl.contains("struct VsOut"));
    assert!(out.wgsl.contains("fma("));
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn translates_textured_splash_blit_pixel_shader_with_vintrp_mimg_exp() {
    // Textured splash-blit PS:
    //   v_interp_p1_f32 v2, v0, attr0.x
    //   v_interp_p2_f32 v2, v1, attr0.x
    //   v_interp_p1_f32 v3, v0, attr0.y
    //   v_interp_p2_f32 v3, v1, attr0.y
    //   image_sample v4, v2, s[8:15], s[4:7] dmask:0xf dim:1
    //   s_waitcnt vmcnt(0)
    //   exp mrt0 v4, v5, v6, v7 done vm
    //   s_endpgm
    let mut words = Vec::new();
    words.push(enc_vintrp(0, 2, 0, 0, 0));
    words.push(enc_vintrp(1, 2, 0, 0, 1));
    words.push(enc_vintrp(0, 3, 0, 1, 0));
    words.push(enc_vintrp(1, 3, 0, 1, 1));
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 2, 4, 2, 1));
    words.push(enc_sopp(0x0C, 0x3F70)); // s_waitcnt vmcnt(0)
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default())
        .expect("textured splash-blit PS should translate cleanly");

    assert!(out.naga_validated);
    assert_eq!(out.stage, ShaderStage::Fragment);
    assert_eq!(out.entry_point, "fs_main");
    assert_eq!(out.translated_op_count, 8);
    assert_eq!(out.unsupported_op_count, 0);
    assert!(out.binding_summary.has_texture_2d);
    assert!(out.binding_summary.has_sampler);
    assert!(!out.binding_summary.has_cbv);
    assert_eq!(out.binding_summary.fragment_input_locations, vec![0]);
    assert_eq!(out.binding_summary.output_locations, vec![0]);
    assert_eq!(
        out.bindings,
        vec![
            WgslBindingInfo {
                group: 0,
                binding: 1,
                kind: "texture_2d",
                name: "tex0".to_string(),
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                view_dimension: Some("2d"),
                source: None,
                storage_format: None,
                unresolved_reason: Some("unwritten_sgpr"),
                sample_type: None,
            },
            WgslBindingInfo {
                group: 0,
                binding: 2,
                kind: "sampler",
                name: "samp0".to_string(),
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                view_dimension: None,
                source: None,
                storage_format: None,
                unresolved_reason: Some("system_or_unmapped_sgpr"),
                sample_type: None,
            },
        ]
    );

    assert!(out.wgsl.contains("@fragment"));
    assert!(out.wgsl.contains("fn fs_main("));
    assert!(!out.wgsl.contains("fn ps_main("));
    assert!(out.wgsl.contains("struct FragIn"));
    assert!(out.wgsl.contains("struct PsOut"));
    assert!(out.wgsl.contains("texture_2d<f32>"));
    assert!(out.wgsl.contains("sampler"));
    assert!(
        out.wgsl.contains("textureSample("),
        "expected textureSample in WGSL:\n{}",
        out.wgsl
    );
    assert!(out.wgsl.contains("tex0") && out.wgsl.contains("samp0"));
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn translates_smem_cbv_modulated_pixel_shader() {
    // CBV-modulated PS:
    //   s_load_dwordx4 s[4:7], s[0:1], 0x10 glc
    //   s_waitcnt lgkmcnt(0)
    //   v_interp_p1_f32 v2, v0, attr0.x
    //   v_interp_p2_f32 v2, v1, attr0.x
    //   v_interp_p1_f32 v3, v0, attr0.y
    //   v_interp_p2_f32 v3, v1, attr0.y
    //   image_sample_lz v4, v2, s[8:15], s[12:15] dmask:0xf dim:1
    //   v_mul_f32 v4, s4, v4
    //   v_mul_f32 v5, s5, v5
    //   v_mul_f32 v6, s6, v6
    //   v_mul_f32 v7, s7, v7
    //   exp mrt0 v4, v5, v6, v7 done vm
    //   s_endpgm
    let mut words = Vec::new();
    words.extend_from_slice(&enc_smem(0x02, 4, 0, 0x7D, 0x10, true, false));
    words.push(enc_sopp(0x0C, 0xC07F));
    words.push(enc_vintrp(0, 2, 0, 0, 0));
    words.push(enc_vintrp(1, 2, 0, 0, 1));
    words.push(enc_vintrp(0, 3, 0, 1, 0));
    words.push(enc_vintrp(1, 3, 0, 1, 1));
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 2, 4, 2, 3)); // image_sample_lz
    words.push(enc_vop2(0x08, 4, 4, 4)); // v_mul_f32 v4, s4, v4
    words.push(enc_vop2(0x08, 5, 5, 5)); // v_mul_f32 v5, s5, v5
    words.push(enc_vop2(0x08, 6, 6, 6)); // v_mul_f32 v6, s6, v6
    words.push(enc_vop2(0x08, 7, 7, 7)); // v_mul_f32 v7, s7, v7
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default())
        .expect("CBV-modulated PS should translate cleanly");

    assert!(out.naga_validated);
    assert_eq!(out.stage, ShaderStage::Fragment);
    assert!(out.binding_summary.has_cbv);
    // s_load_dwordx4 at offset 0x10 reads dwords 4..=7 -> vec4 index 1 -> 2 vec4s (32 bytes).
    assert_eq!(out.binding_summary.cbv_vec4_count, 2);
    assert_eq!(out.bindings[0].min_binding_size_bytes, Some(32));
    assert_eq!(out.bindings[0].highest_vec4_offset, Some(1));
    assert!(out.binding_summary.has_texture_2d);
    assert!(out.binding_summary.has_sampler);
    assert_eq!(out.unsupported_op_count, 0);
    assert!(out.wgsl.contains("struct Rdna2Cbv"));
    assert!(out.wgsl.contains("array<vec4<u32>, 2>"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("@group(0) @binding(0)"));
    assert!(
        out.wgsl.contains("var<uniform>") && out.wgsl.contains("cb0") && out.wgsl.contains("Rdna2Cbv"),
        "expected uniform cb0 binding in WGSL:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("textureSampleLevel("),
        "expected textureSampleLevel in WGSL:\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);

    let json = out.to_json();
    assert!(json.contains("\"has_cbv\": true"));
    assert!(json.contains("\"naga_validated\": true"));
}

#[test]
fn translates_compressed_f16_export_pixel_shader_with_unpack2x16float() {
    // Packed f16 output PS:
    //   v_mov_b32 v0, 1.0
    //   v_mov_b32 v1, 0.5
    //   v_cvt_pkrtz_f16_f32 v2, v0, v1
    //   v_cvt_pkrtz_f16_f32 v3, v1, v0
    //   exp mrt0 v2, v3, off, off done compr vm
    //   s_endpgm
    let mut words = Vec::new();
    words.push(enc_vop1(0x01, 0, 242)); // 1.0
    words.push(enc_vop1(0x01, 1, 240)); // 0.5
    words.push(enc_vop2(0x2F, 2, 256 + 0, 1)); // v_cvt_pkrtz_f16_f32 v2, v0, v1
    words.push(enc_vop2(0x2F, 3, 256 + 1, 0)); // v_cvt_pkrtz_f16_f32 v3, v1, v0
    words.extend_from_slice(&enc_exp(0, 0xF, true, true, true, [2, 3, 0, 0])); // compr
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default())
        .expect("compressed f16 export PS should translate cleanly");

    assert!(out.naga_validated);
    assert_eq!(out.stage, ShaderStage::Fragment);
    assert_eq!(out.unsupported_op_count, 0);
    assert!(out.wgsl.contains("pack2x16float"));
    assert!(out.wgsl.contains("unpack2x16float"));
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn translates_valu_salu_modifiers_and_gracefully_handles_unsupported_ops() {
    // Exercise VOP3 abs/neg/clamp/omod, VOPC + v_cndmask_b32, SALU, math builtins,
    // and an unsupported DS instruction to verify graceful comment fallback.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 2, 128 + 7)); // s_mov_b32 s2, 7
    words.push(enc_sop2(0x00, 3, 2, 128 + 3)); // s_add_u32 s3, s2, 3
    words.push(enc_vop1(0x06, 0, 3)); // v_cvt_f32_u32 v0, s3
    words.push(enc_vop1(0x2A, 1, 256 + 0)); // v_rcp_f32 v1, v0
    words.push(enc_vop1(0x2E, 2, 256 + 1)); // v_rsq_f32 v2, v1
    words.push(enc_vop1(0x33, 3, 256 + 2)); // v_sqrt_f32 v3, v2
    words.push(enc_vop1(0x24, 4, 256 + 3)); // v_floor_f32 v4, v3
    words.push(enc_vop1(0x20, 5, 256 + 3)); // v_fract_f32 v5, v3
    words.push(enc_vopc(0x01, 256 + 4, 5)); // v_cmp_lt_f32 vcc, v4, v5
    words.push(enc_vop2(0x01, 6, 256 + 4, 5)); // v_cndmask_b32 v6, v4, v5, vcc
    words.extend_from_slice(&enc_vop3(
        0x141,
        7,
        256 + 6,
        242,
        240,
        true,  // clamp
        1,     // mul:2
        0b001, // |v6|
        0b010, // -1.0
    ));
    // Unsupported DS instruction: ds_swizzle_b32 v8, v0, v1
    let ds_w0 = (0b110110u32 << 26) | (0x3Du32 << 18);
    let ds_w1 = (8u32 << 24) | (1u32 << 8);
    words.extend_from_slice(&[ds_w0, ds_w1]);
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [6, 7, 4, 5]));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default())
        .expect("program with unsupported DS op must still produce valid WGSL");

    assert!(out.naga_validated);
    assert_eq!(out.stage, ShaderStage::Fragment);
    assert_eq!(out.unsupported_op_count, 1);
    assert!(out.translated_op_count >= 12);
    assert!(out.wgsl.contains("// unsupported_op"));
    assert!(out.wgsl.contains("ds_swizzle_b32"));
    assert!(out.wgsl.contains("inverseSqrt("));
    assert!(out.wgsl.contains("sqrt("));
    assert!(out.wgsl.contains("floor("));
    assert!(out.wgsl.contains("fract("));
    assert!(out.wgsl.contains("abs("));
    assert!(out.wgsl.contains("clamp("));
    assert!(out.wgsl.contains("select("));
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn handles_empty_truncated_misaligned_and_fuzz_inputs_without_panicking() {
    // Empty and sub-word buffers across all stage overrides
    for len in 0..=3 {
        let buf = vec![0x5Au8; len];
        for stage in [
            Rdna2StageOverride::Auto,
            Rdna2StageOverride::Vertex,
            Rdna2StageOverride::Pixel,
            Rdna2StageOverride::Compute,
        ] {
            let opts = Rdna2TranslateOptions {
                stage,
                ..Rdna2TranslateOptions::default()
            };
            let out = translate_rdna2_to_wgsl(&buf, &opts)
                .expect("empty/sub-word buffer must produce valid WGSL");
            assert!(out.naga_validated);
            assert_naga_wgsl_valid(&out.wgsl);
        }
    }

    // Truncated 64-bit instructions (missing second word)
    let truncated_words = [
        enc_smem(0x02, 0, 0, 0x7D, 0, false, false)[0],
        enc_exp(12, 0xF, false, true, false, [0, 1, 2, 3])[0],
        enc_vop3(0x14B, 0, 0, 0, 0, false, 0, 0, 0)[0],
        enc_mimg(0x20, 0xF, 1, 0, 0, 0, 0)[0],
        enc_vop2(0x2C, 0, 256, 1),
    ];
    for w0 in truncated_words {
        let mut buf = w0.to_le_bytes().to_vec();
        buf.push(0xCC);
        let out = translate_rdna2_to_wgsl(&buf, &Rdna2TranslateOptions::default())
            .expect("truncated instruction must degrade gracefully to valid WGSL");
        assert!(out.naga_validated);
        assert!(out.unsupported_op_count >= 1);
        assert!(out.wgsl.contains("(truncated)"));
        assert_naga_wgsl_valid(&out.wgsl);
    }

    // Deterministic pseudo-random fuzz buffers across all stage overrides
    let mut state: u64 = 0xCAFE_BABE_1337_4242;
    for sample_len in [16usize, 64, 131, 256] {
        let mut fuzz = Vec::with_capacity(sample_len);
        for _ in 0..sample_len {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            fuzz.push((state & 0xFF) as u8);
        }
        for stage in [
            Rdna2StageOverride::Auto,
            Rdna2StageOverride::Vertex,
            Rdna2StageOverride::Pixel,
            Rdna2StageOverride::Compute,
        ] {
            let opts = Rdna2TranslateOptions {
                stage,
                ..Rdna2TranslateOptions::default()
            };
            let out = translate_rdna2_to_wgsl(&fuzz, &opts)
                .expect("arbitrary fuzz bytes must still produce Naga-valid WGSL");
            assert!(out.naga_validated);
            assert_naga_wgsl_valid(&out.wgsl);
        }
    }
}

#[test]
fn translates_attribute_driven_vertex_shader_with_mubuf_and_multi_vgpr_inputs() {
    // Attribute-driven VS using MUBUF buffer_load_format_xyzw + multi-VGPR uv inputs:
    //   buffer_load_format_xyzw v0, v0, s[4:7], 0 idxen
    //   exp pos0 v0, v1, v2, v3
    //   exp param0 v4, v5, off, off done
    //   s_endpgm
    let mubuf_w0 = (0b111000u32 << 26) | (0x03u32 << 18) | (1 << 13);
    let mubuf_w1 = (128u32 << 24) | (1u32 << 16);
    let mut words = Vec::new();
    words.extend_from_slice(&[mubuf_w0, mubuf_w1]);
    words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [0, 1, 2, 3]));
    words.extend_from_slice(&enc_exp(32, 0x3, false, true, false, [4, 5, 0, 0]));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default())
        .expect("attribute-driven VS should translate cleanly");

    assert!(out.naga_validated);
    assert_eq!(out.stage, ShaderStage::Vertex);
    assert_eq!(out.binding_summary.vertex_input_mode, "attributes");
    assert_eq!(out.unsupported_op_count, 0);
    assert!(out.wgsl.contains("struct VsIn"));
    assert!(out.wgsl.contains("@location(0)"));
    assert!(out.wgsl.contains("@location(1)"));
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn translates_compute_shader_with_barrier_image_load_dynamic_smem_and_vop3p() {
    // Compute shader exercising:
    //   s_mov_b32 s2, 16
    //   s_load_dwordx2 s[4:5], s[0:1], s2, 0x4
    //   image_load v4, v0, s[8:15] dmask:0xf dim:1
    //   v_pk_add_f16 v6, v4, v5, v0
    //   v_dot2_f32_f16 v7, v4, v5, v6 clamp
    //   s_barrier
    //   s_endpgm
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 2, 128 + 16)); // s_mov_b32 s2, 16
    words.extend_from_slice(&enc_smem(0x01, 4, 0, 2, 4, false, false)); // dynamic soffset=s2
    words.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 4, 2, 0)); // image_load
    // VOP3P: prefix 0b110011, op 0x0F (v_pk_add_f16), vdst=6, src0=v4, src1=v5, src2=v0
    let vop3p_add_w0 = (0b110011u32 << 26) | (0x0Fu32 << 16) | 6;
    let vop3p_add_w1 = ((256u32 + 0) << 18) | ((256u32 + 5) << 9) | (256u32 + 4);
    words.extend_from_slice(&[vop3p_add_w0, vop3p_add_w1]);
    // VOP3P: op 0x13 (v_dot2_f32_f16), clamp=1, vdst=7, src0=v4, src1=v5, src2=v6
    let vop3p_dot_w0 = (0b110011u32 << 26) | (0x13u32 << 16) | (1 << 15) | 7;
    let vop3p_dot_w1 = ((256u32 + 6) << 18) | ((256u32 + 5) << 9) | (256u32 + 4);
    words.extend_from_slice(&[vop3p_dot_w0, vop3p_dot_w1]);
    // Observe v7 via LDS (`ds_write_b32`) so dead-store elimination retains `dot(...)`.
    let ds_write_w0 = (0b110110u32 << 26) | (0x0Du32 << 18);
    let ds_write_w1 = 7u32 << 8; // addr=v0, data0=v7
    words.extend_from_slice(&[ds_write_w0, ds_write_w1]);
    words.push(enc_sopp(0x0A, 0)); // s_barrier
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default())
        .expect("compute shader should translate cleanly");

    assert!(out.naga_validated);
    assert_eq!(out.stage, ShaderStage::Compute);
    assert_eq!(out.entry_point, "cs_main");
    assert_eq!(out.unsupported_op_count, 0);
    assert!(out.binding_summary.has_cbv);
    // Dynamic soffset falls back cleanly to at least 16 vec4s (256 bytes).
    assert_eq!(out.binding_summary.cbv_vec4_count, DEFAULT_DYNAMIC_CBV_VEC4_COUNT);
    assert_eq!(out.bindings[0].min_binding_size_bytes, Some(256));
    assert!(out.binding_summary.has_texture_2d);
    assert!(out.wgsl.contains("@compute"));
    assert!(out.wgsl.contains("workgroupBarrier()"));
    assert!(out.wgsl.contains("textureLoad("));
    assert!(out.wgsl.contains("dot("));
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn translates_multi_mrt_and_depth_export_pixel_shader_with_explicit_lod() {
    // Multi-MRT + MRTZ PS with image_sample_l:
    //   v_interp_mov_f32 v2, p0, attr0.x
    //   v_interp_mov_f32 v3, p0, attr0.y
    //   v_mov_b32 v4, 2.0
    //   image_sample_l v5, v2, s[8:15], s[4:7] dmask:0xf dim:1
    //   exp mrt0 v5, v6, v7, v8
    //   exp mrt1 v8, v7, v6, v5
    //   exp mrtz v4, off, off, off done vm
    //   s_endpgm
    let mut words = Vec::new();
    words.push(enc_vintrp(2, 2, 0, 0, 2)); // v_interp_mov_f32 v2, p0, attr0.x
    words.push(enc_vintrp(2, 3, 0, 1, 2)); // v_interp_mov_f32 v3, p0, attr0.y
    words.push(enc_vop1(0x01, 4, 244)); // v_mov_b32 v4, 2.0
    words.extend_from_slice(&enc_mimg(0x24, 0xF, 1, 2, 5, 2, 1)); // image_sample_l
    words.extend_from_slice(&enc_exp(0, 0xF, false, false, false, [5, 6, 7, 8])); // mrt0
    words.extend_from_slice(&enc_exp(1, 0xF, false, false, false, [8, 7, 6, 5])); // mrt1
    words.extend_from_slice(&enc_exp(8, 0x1, false, true, true, [4, 0, 0, 0])); // mrtz
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default())
        .expect("multi-MRT + MRTZ PS should translate cleanly");

    assert!(out.naga_validated);
    assert_eq!(out.stage, ShaderStage::Fragment);
    assert_eq!(out.unsupported_op_count, 0);
    assert_eq!(out.binding_summary.output_locations, vec![0, 1]);
    assert!(out.binding_summary.exports_depth);
    assert!(out.wgsl.contains("@builtin(frag_depth)"));
    assert!(out.wgsl.contains("textureSampleLevel("));
    assert_naga_wgsl_valid(&out.wgsl);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn enc_vop3p(
    op: u8,
    vdst: u8,
    src0: u16,
    src1: u16,
    src2: u16,
    clamp: bool,
    op_sel: u8,
    op_sel_hi: u8,
    neg_lo: u8,
    neg_hi: u8,
) -> [u32; 2] {
    let w0 = (0b110011u32 << 26)
        | (u32::from(op & 0x7F) << 16)
        | (u32::from(clamp) << 15)
        | (u32::from((op_sel_hi >> 2) & 0x1) << 14)
        | (u32::from(op_sel & 0x7) << 11)
        | (u32::from(neg_hi & 0x7) << 8)
        | u32::from(vdst);
    let w1 = (u32::from(neg_lo & 0x7) << 29)
        | (u32::from(op_sel_hi & 0x3) << 27)
        | (u32::from(src2 & 0x1FF) << 18)
        | (u32::from(src1 & 0x1FF) << 9)
        | u32::from(src0 & 0x1FF);
    [w0, w1]
}

pub(super) fn enc_mubuf(op: u8, offset: u16, vdata: u8, vaddr: u8, srsrc: u8, idxen: bool) -> [u32; 2] {
    let w0 = (0b111000u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(idxen) << 13)
        | u32::from(offset & 0xFFF);
    let w1 = (128u32 << 24)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

pub(super) fn enc_mtbuf(
    op: u8,
    format: u8,
    offset: u16,
    vdata: u8,
    vaddr: u8,
    srsrc: u8,
    idxen: bool,
) -> [u32; 2] {
    let w0 = (0b111010u32 << 26)
        | (u32::from(format & 0x7F) << 19)
        | (u32::from(op & 0x7) << 16)
        | (u32::from(idxen) << 13)
        | u32::from(offset & 0xFFF);
    let w1 = (128u32 << 24)
        | (u32::from((op >> 3) & 0x1) << 21)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

#[test]
fn translates_frame1_vertex_shader_with_24b_offsets_and_all_new_opcodes() {
    // Synthetic Frame-1 vertex shader exercising:
    //   - s_setprio 0
    //   - s_mov_b64 s[6:7], s[2:3]
    //   - s_bfe_u32 s8, s6, 0x00080004 (offset=4, width=8)
    //   - s_load_dwordx4 s[12:15], s[0:1], 0x0
    //   - buffer_load_dwordx3 v[1:3], v0, s[4:7], 0 idxen offset:0       -> @location(0) position: vec3<f32>
    //   - tbuffer_load_format_xyzw v[4:7], v0, s[4:7], 0 idxen offset:12 -> @location(1) color: vec4<f32>
    //   - buffer_load_dwordx2 v[8:9], v0, s[4:7], 0 idxen offset:16      -> @location(2) uv: vec2<f32>
    //   - v_fmaak_f16 v10, v8, v9, 0x00003c00 (f16 1.0)
    //   - v_cmp_gt_f32 vcc, v1, 0.0
    //   - v_cndmask_b32 v11, v2, v3, vcc (VOP2 opcode 0x00!)
    //   - v_cndmask_b32 v12, v4, v5, s8  (VOP3 opcode 0x100!)
    //   - exp pos0 v1, v11, v3, v7
    //   - exp param0 v12, v5, v6, v7
    //   - exp param1 v8, v9, v10, off done
    //   - s_endpgm
    let mut words = vec![
        enc_sopp(0x0F, 0),            // s_setprio 0
        enc_sop1(0x04, 6, 2),         // s_mov_b64 s[6:7], s[2:3]
        enc_sop2(0x27, 8, 6, 0xFF),   // s_bfe_u32 s8, s6, 0x00080004
        0x0008_0004,
    ];
    words.extend_from_slice(&enc_smem(0x02, 12, 0, 0x7D, 0, false, false)); // s_load_dwordx4 -> cb0
    words.extend_from_slice(&enc_mubuf(0x0F, 0, 1, 0, 1, true)); // buffer_load_dwordx3 @ offset 0
    words.extend_from_slice(&enc_mtbuf(0x03, 4, 12, 4, 0, 1, true)); // tbuffer_load_format_xyzw @ offset 12
    words.extend_from_slice(&enc_mubuf(0x0D, 16, 8, 0, 1, true)); // buffer_load_dwordx2 @ offset 16
    words.push(enc_vop2(0x38, 10, 256 + 8, 9)); // v_fmaak_f16 v10, v8, v9, 0x3c00
    words.push(0x0000_3C00); // f16 1.0
    words.push(enc_vopc(0x04, 256 + 1, 1)); // v_cmp_gt_f32 vcc, v1, v1
    words.push(enc_vop2(0x00, 11, 256 + 2, 3)); // v_cndmask_b32 (VOP2 0x00)
    words.extend_from_slice(&enc_vop3(
        0x100,
        12,
        256 + 4,
        256 + 5,
        8,
        false,
        0,
        0,
        0,
    )); // v_cndmask_b32 (VOP3 0x100)
    words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [1, 11, 3, 7]));
    words.extend_from_slice(&enc_exp(32, 0xF, false, false, false, [12, 5, 6, 7]));
    words.extend_from_slice(&enc_exp(33, 0x7, false, true, false, [8, 9, 10, 0]));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default())
        .expect("Frame-1 synthetic VS should translate cleanly");

    assert!(out.naga_validated);
    assert_eq!(out.stage, ShaderStage::Vertex);
    assert_eq!(out.entry_point, "vs_main");
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.binding_summary.vertex_input_mode, "attributes");
    assert!(out.binding_summary.has_cbv);
    assert_eq!(
        out.bindings,
        vec![WgslBindingInfo {
            group: 0,
            binding: 0,
            kind: "uniform",
            name: "cb0".to_string(),
            min_binding_size_bytes: Some(16),
            highest_vec4_offset: Some(0),
            view_dimension: None,
            source: None,
            storage_format: None,
            unresolved_reason: Some("system_or_unmapped_sgpr"),
            sample_type: None,
        }]
    );

    // Distinct @location(0), @location(1), @location(2) with exact types & no `enable f16;`.
    assert!(out.wgsl.contains("@location(0) position: vec3<f32>"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("@location(1) color: vec4<f32>"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("@location(2) uv: vec2<f32>"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("vs_in.position"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("vs_in.color"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("vs_in.uv"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("select("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("pack2x16float("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("unpack2x16float("), "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("enable f16"), "must not require shader-f16");
    assert!(!out.wgsl.contains("<f16>"), "must not emit f16 type");
    assert_naga_wgsl_valid(&out.wgsl);

    let json = out.to_json();
    assert!(json.contains("\"bindings\": ["), "JSON:\n{json}");
    assert!(
        json.contains("{\"group\": 0, \"binding\": 0, \"kind\": \"uniform\", \"name\": \"cb0\", \"min_binding_size_bytes\": 16, \"highest_vec4_offset\": 0, \"unresolved_reason\": \"system_or_unmapped_sgpr\"}"),
        "JSON:\n{json}"
    );
}

#[test]
fn maps_arbitrary_vertex_fetch_offsets_deterministically_without_collisions() {
    // Fetches at arbitrary non-canonical offsets 8 (vec2), 24 (vec4), 40 (f32).
    let mut words = Vec::new();
    words.extend_from_slice(&enc_mubuf(0x0D, 24, 4, 0, 1, true)); // offset 24 (2 comps)
    words.extend_from_slice(&enc_mubuf(0x0E, 40, 8, 0, 1, true)); // offset 40 (4 comps)
    words.extend_from_slice(&enc_mtbuf(0x00, 4, 8, 1, 0, 1, true)); // offset 8 (1 comp)
    words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [1, 4, 8, 11]));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default())
        .expect("arbitrary-offset VS should translate cleanly");

    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0);
    // Sorted by ascending byte offset: 8 -> loc 0 (f32), 24 -> loc 1 (vec2), 40 -> loc 2 (vec4).
    // (Naga's WGSL namer appends `_` to identifiers ending in digits.)
    assert!(out.wgsl.contains("@location(0) attr_8_: f32"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("@location(1) attr_24_: vec2<f32>"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("@location(2) attr_40_: vec4<f32>"), "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn translates_frame1_pixel_shader_with_v_cndmask_and_v_fma_mix_feeding_compr_mrt0() {
    // Synthetic Frame-1 pixel shader exercising:
    //   - v_interp_p1/p2 attr0.xyzw (color/uv input)
    //   - v_cmp_gt_f32 vcc, v2, 0.5
    //   - v_cndmask_b32 v6, v2, 1.0, vcc (VOP2 opcode 0x00!)
    //   - v_fma_mixlo_f16 v8, v6, 0.5, 0.25 clamp  (low 16 bits -> R)
    //   - v_fma_mixhi_f16 v8, v3, 1.0, 0.0         (high 16 bits -> G, preserving R!)
    //   - v_fma_mixlo_f16 v9, v4, 1.0, 0.0         (low 16 bits -> B)
    //   - v_fma_mixhi_f16 v9, 1.0, 1.0, 0.0        (high 16 bits -> A, preserving B!)
    //   - exp mrt0 v8, v9, off, off done compr vm
    //   - s_endpgm
    let mut words = vec![
        enc_vintrp(0, 2, 0, 0, 0),
        enc_vintrp(1, 2, 0, 0, 1),
        enc_vintrp(0, 3, 0, 1, 0),
        enc_vintrp(1, 3, 0, 1, 1),
        enc_vintrp(0, 4, 0, 2, 0),
        enc_vintrp(1, 4, 0, 2, 1),
        enc_vopc(0x04, 240, 2), // v_cmp_gt_f32 vcc, 0.5, v2
        enc_vop2(0x00, 6, 242, 2), // v_cndmask_b32 v6, 1.0, v2, vcc (VOP2 0x00)
    ];
    // v_fma_mixlo_f16 v8, v6, 0.5, 0x3e800000 (0.25f) clamp (f32 sources: op_sel_hi = 0)
    words.extend_from_slice(&enc_vop3p(
        0x21,
        8,
        256 + 6,
        240,
        0xFF,
        true,
        0,
        0,
        0,
        0,
    ));
    words.push(0.25f32.to_bits());
    // v_fma_mixhi_f16 v8, v3, 1.0, 0.0 (op_sel_hi = 0, neg_hi = 0b001 abs on src0)
    words.extend_from_slice(&enc_vop3p(
        0x22,
        8,
        256 + 3,
        242,
        128,
        false,
        0,
        0,
        0,
        0b001,
    ));
    // v_fma_mixlo_f16 v9, v8.lo (f16 source! op_sel_hi = 0b001, op_sel = 0b000), v4, 0.0
    words.extend_from_slice(&enc_vop3p(
        0x21,
        9,
        256 + 8,
        256 + 4,
        128,
        false,
        0b000,
        0b001,
        0,
        0,
    ));
    // v_fma_mixhi_f16 v9, 1.0, 1.0, 0.0
    words.extend_from_slice(&enc_vop3p(
        0x22,
        9,
        242,
        242,
        128,
        false,
        0,
        0,
        0,
        0,
    ));
    words.extend_from_slice(&enc_exp(0, 0xF, true, true, true, [8, 9, 0, 0])); // compr vm done
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default())
        .expect("Frame-1 synthetic PS should translate cleanly");

    assert!(out.naga_validated);
    assert_eq!(out.stage, ShaderStage::Fragment);
    assert_eq!(out.entry_point, "fs_main");
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(out.bindings.is_empty());

    // Entry point must be fs_main, packing + unpacking v8/v9 with real fma computations.
    assert!(out.wgsl.contains("fn fs_main("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("fma("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("pack2x16float("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("unpack2x16float("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("select("), "WGSL:\n{}", out.wgsl);
    // Verify bit-preserving masks for mixlo (0xFFFFu / 0xFFFF0000u) and mixhi.
    assert!(
        out.wgsl.contains("65535u") || out.wgsl.contains("0xffffu"),
        "expected low-16 mask in WGSL:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("4294901760u") || out.wgsl.contains("0xffff0000u"),
        "expected high-16 mask in WGSL:\n{}",
        out.wgsl
    );
    // Must NOT hardcode zero mrt_0 export and must NOT emit f16 type.
    assert!(!out.wgsl.contains("enable f16"), "must not require shader-f16");
    assert!(!out.wgsl.contains("<f16>"), "must not emit f16 type");
    assert!(out.wgsl.contains("ps_out.mrt_0_ = vec4<f32>("), "WGSL:\n{}", out.wgsl);
    assert!(
        !out.wgsl.contains("ps_out.mrt_0_ = vec4<f32>(0f, 0f, 0f, 0f)"),
        "compressed mrt0 export must unpack computed v_fma_mix* halves:\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);

    let json = out.to_json();
    assert!(json.contains("\"entry_point\": \"fs_main\""), "JSON:\n{json}");
    assert!(json.contains("\"bindings\": []"), "JSON:\n{json}");
}

#[test]
fn bindings_json_accurately_lists_all_emitted_group_binding_declarations() {
    // CBV + MIMG shader -> group 0 binding 0 (cb0), binding 1 (tex0), binding 2 (samp0).
    let mut words = Vec::new();
    words.extend_from_slice(&enc_smem(0x02, 4, 0, 0x7D, 0, false, false));
    words.push(enc_vintrp(0, 2, 0, 0, 0));
    words.push(enc_vintrp(0, 3, 0, 1, 0));
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 2, 4, 2, 1));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default()).unwrap();
    assert_eq!(out.bindings.len(), 3);
    assert_eq!(out.bindings[0].group, 0);
    assert_eq!(out.bindings[0].binding, 0);
    assert_eq!(out.bindings[0].kind, "uniform");
    assert_eq!(out.bindings[0].name, "cb0");
    assert_eq!(out.bindings[0].min_binding_size_bytes, Some(16));
    assert_eq!(out.bindings[0].highest_vec4_offset, Some(0));
    assert_eq!(out.bindings[1].group, 0);
    assert_eq!(out.bindings[1].binding, 1);
    assert_eq!(out.bindings[1].kind, "texture_2d");
    assert_eq!(out.bindings[1].name, "tex0");
    assert_eq!(out.bindings[1].min_binding_size_bytes, None);
    assert_eq!(out.bindings[1].highest_vec4_offset, None);
    assert_eq!(out.bindings[2].group, 0);
    assert_eq!(out.bindings[2].binding, 2);
    assert_eq!(out.bindings[2].kind, "sampler");
    assert_eq!(out.bindings[2].name, "samp0");
    assert_eq!(out.bindings[2].min_binding_size_bytes, None);
    assert_eq!(out.bindings[2].highest_vec4_offset, None);

    // Every declared binding in `out.bindings` must match a real `@group(g) @binding(b)` in WGSL.
    for b in &out.bindings {
        let needle = format!("@group({}) @binding({})", b.group, b.binding);
        assert!(out.wgsl.contains(&needle), "missing {needle} in WGSL:\n{}", out.wgsl);
    }

    let json = out.to_json();
    assert!(
        json.contains("{\"group\": 0, \"binding\": 0, \"kind\": \"uniform\", \"name\": \"cb0\", \"min_binding_size_bytes\": 16, \"highest_vec4_offset\": 0, \"unresolved_reason\": \"system_or_unmapped_sgpr\"}"),
        "JSON:\n{json}"
    );
    assert!(
        json.contains("{\"group\": 0, \"binding\": 1, \"kind\": \"texture_2d\", \"name\": \"tex0\", \"view_dimension\": \"2d\", \"unresolved_reason\": \"unwritten_sgpr\"}"),
        "JSON:\n{json}"
    );
    assert!(
        json.contains("{\"group\": 0, \"binding\": 2, \"kind\": \"sampler\", \"name\": \"samp0\", \"unresolved_reason\": \"loaded_from_unknown_ptr\"}"),
        "JSON:\n{json}"
    );
}

#[test]
fn translates_textured_splash_ui_ps_with_cbv_image_sample_lz_v_pk_fma_f16_and_pkrtz_compr() {
    // Synthetic textured splash/UI pixel shader exercising:
    //   s_wqm_b64 exec, exec
    //   v_interp_p1_f32 / v_interp_p2_f32 attr0.xy (UV)
    //   s_buffer_load_dwordx4 s[4:7], s[0:3], 0x0 (tint/bias CBV)
    //   s_waitcnt lgkmcnt(0)
    //   image_sample_lz v4, v2, s[8:15], s[12:15] dmask:0xf dim:1
    //   s_waitcnt vmcnt(0)
    //   v_cvt_pkrtz_f16_f32 v8, v4, v5
    //   v_cvt_pkrtz_f16_f32 v9, v6, v7
    //   v_pk_fma_f16 v8, v8, s4, s5 op_sel:[0,1,0] op_sel_hi:[1,0,1] neg_lo:[0,0,1] neg_hi:[1,0,0] clamp
    //   v_pk_fma_f16 v9, v9, s6, 1.0 op_sel:[0,0,0] op_sel_hi:[1,1,0] clamp
    //   exp mrt0 v8, v9, off, off done compr vm
    //   s_endpgm
    let mut words = Vec::new();
    words.push(enc_sop1(0x0A, 126, 126)); // s_wqm_b64 exec, exec
    words.push(enc_vintrp(0, 2, 0, 0, 0));
    words.push(enc_vintrp(1, 2, 0, 0, 1));
    words.push(enc_vintrp(0, 3, 0, 1, 0));
    words.push(enc_vintrp(1, 3, 0, 1, 1));
    words.extend_from_slice(&enc_smem(0x0A, 4, 0, 0x7D, 0x0, false, false)); // s_buffer_load_dwordx4
    words.push(enc_sopp(0x0C, 0xC07F)); // s_waitcnt lgkmcnt(0)
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 2, 4, 2, 3)); // image_sample_lz
    words.push(enc_sopp(0x0C, 0x3F70)); // s_waitcnt vmcnt(0)
    words.push(enc_vop2(0x2F, 8, 256 + 4, 5)); // v_cvt_pkrtz_f16_f32 v8, v4, v5
    words.push(enc_vop2(0x2F, 9, 256 + 6, 7)); // v_cvt_pkrtz_f16_f32 v9, v6, v7
    words.extend_from_slice(&enc_vop3p(
        0x0E,
        8,
        256 + 8,
        4, // s4
        5, // s5
        true,
        0b010, // op_sel: src1 uses hi for lo lane
        0b101, // op_sel_hi: src1 uses lo for hi lane (.yx swap)
        0b100, // neg_lo on src2
        0b001, // neg_hi on src0
    ));
    words.extend_from_slice(&enc_vop3p(
        0x0E,
        9,
        256 + 9,
        6,   // s6
        242, // inline 1.0 broadcast via op_sel_hi bit 2 = 0
        true,
        0b000,
        0b011,
        0b000,
        0b000,
    ));
    words.extend_from_slice(&enc_exp(0, 0xF, true, true, true, [8, 9, 0, 0])); // compr done vm
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default())
        .expect("textured splash/UI PS should translate cleanly");

    assert!(out.naga_validated);
    assert_eq!(out.stage, ShaderStage::Fragment);
    assert_eq!(out.entry_point, "fs_main");
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.translated_op_count, 15);
    assert_eq!(
        out.bindings,
        vec![
            WgslBindingInfo {
                group: 0,
                binding: 0,
                kind: "uniform",
                name: "cb0".to_string(),
                min_binding_size_bytes: Some(16),
                highest_vec4_offset: Some(0),
                view_dimension: None,
                source: None,
                storage_format: None,
                unresolved_reason: Some("system_or_unmapped_sgpr"),
                sample_type: None,
            },
            WgslBindingInfo {
                group: 0,
                binding: 1,
                kind: "texture_2d",
                name: "tex0".to_string(),
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                view_dimension: Some("2d"),
                source: None,
                storage_format: None,
                unresolved_reason: Some("unwritten_sgpr"),
                sample_type: None,
            },
            WgslBindingInfo {
                group: 0,
                binding: 2,
                kind: "sampler",
                name: "samp0".to_string(),
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                view_dimension: None,
                source: None,
                storage_format: None,
                unresolved_reason: Some("unwritten_sgpr"),
                sample_type: None,
            },
        ]
    );
    assert!(out.wgsl.contains("textureSampleLevel("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("unpack2x16float("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("pack2x16float("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("fma("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("clamp("), "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("enable f16"), "must not require shader-f16");
    assert!(!out.wgsl.contains("<f16>"), "must not emit f16 type");
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn translates_vs_and_fs_with_v_pk_ops_v_med3_f32_image_sample_l_and_s_buffer_load_x8_x16() {
    // 1) Synthetic Vertex Shader exercising s_buffer_load_dwordx8 + x16 across two CBVs (cb0, cb1),
    //    v_pk_mul_f16, v_pk_add_f16, v_pk_min_f16, v_pk_max_f16, v_pk_fmac_f16, v_med3_f32,
    //    and image_sample_l.
    let mut vs_words = Vec::new();
    // s_buffer_load_dwordx8 s[4:11], s[0:3], 0x20 (cb0 words 8..15)
    vs_words.extend_from_slice(&enc_smem(0x0B, 4, 0, 0x7D, 0x20, false, false));
    // s_buffer_load_dwordx16 s[16:31], s[4:7], 0x40 (cb1 words 16..31)
    vs_words.extend_from_slice(&enc_smem(0x0C, 16, 2, 0x7D, 0x40, false, false));
    vs_words.push(enc_sopp(0x0C, 0xC07F));
    vs_words.push(enc_vop1(0x06, 1, 256 + 0)); // v_cvt_f32_u32 v1, v0
    vs_words.push(enc_vop1(0x01, 2, 240)); // v_mov_b32 v2, 0.5
    // v_med3_f32 v2, v1, s4, s5
    vs_words.extend_from_slice(&enc_vop3(0x157, 2, 256 + 1, 4, 5, true, 0, 0, 0));
    // v_pk_mul_f16 v3, v1, s6 op_sel:[0,0] op_sel_hi:[1,1]
    vs_words.extend_from_slice(&enc_vop3p(0x10, 3, 256 + 1, 6, 0, false, 0, 0b011, 0, 0));
    // v_pk_add_f16 v3, v3, s7 op_sel:[0,1] op_sel_hi:[1,0] neg_lo:[0,1] clamp
    vs_words.extend_from_slice(&enc_vop3p(
        0x0F,
        3,
        256 + 3,
        7,
        0,
        true,
        0b010,
        0b001,
        0b010,
        0,
    ));
    // v_pk_min_f16 v4, v3, s8
    vs_words.extend_from_slice(&enc_vop3p(0x11, 4, 256 + 3, 8, 0, false, 0, 0b011, 0, 0));
    // v_pk_max_f16 v4, v4, s16
    vs_words.extend_from_slice(&enc_vop3p(0x12, 4, 256 + 4, 16, 0, false, 0, 0b011, 0, 0));
    // v_pk_fmac_f16 v4, v3, s31 (VOP2 0x3C)
    vs_words.push(enc_vop2(0x3C, 4, 31, 3));
    // image_sample_l v5, v0, s[8:15], s[12:15] dmask:0xf dim:1
    vs_words.extend_from_slice(&enc_mimg(0x24, 0xF, 1, 0, 5, 2, 3));
    vs_words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [5, 6, 7, 8])); // pos0
    vs_words.extend_from_slice(&enc_exp(32, 0x3, false, true, false, [2, 4, 0, 0])); // param0 done
    vs_words.push(enc_sopp(0x01, 0));

    let vs_bytes = words_to_bytes(&vs_words);
    let vs_out = translate_rdna2_to_wgsl(&vs_bytes, &Rdna2TranslateOptions::default())
        .expect("VS with v_pk_*_f16, v_med3_f32, image_sample_l, and s_buffer_load_x8/x16 must succeed");
    assert!(vs_out.naga_validated);
    assert_eq!(vs_out.stage, ShaderStage::Vertex);
    assert_eq!(vs_out.unsupported_op_count, 0, "WGSL:\n{}", vs_out.wgsl);
    assert_eq!(vs_out.bindings.len(), 4); // cb0@0, tex0@1, samp0@2, cb1@3
    assert_eq!(vs_out.bindings[0].name, "cb0");
    assert_eq!(vs_out.bindings[0].min_binding_size_bytes, Some(64));
    assert_eq!(vs_out.bindings[0].highest_vec4_offset, Some(3));
    assert_eq!(vs_out.bindings[1].name, "tex0");
    assert_eq!(vs_out.bindings[2].name, "samp0");
    assert_eq!(vs_out.bindings[3].name, "cb1");
    assert_eq!(vs_out.bindings[3].binding, 3);
    assert_eq!(vs_out.bindings[3].min_binding_size_bytes, Some(128));
    assert_eq!(vs_out.bindings[3].highest_vec4_offset, Some(7));
    assert!(vs_out.wgsl.contains("textureSampleLevel("));
    assert!(
        vs_out.wgsl.contains("cb0_.data[2]") && vs_out.wgsl.contains("cb0_.data[3]"),
        "expected cb0_.data[2..4] in WGSL:\n{}",
        vs_out.wgsl
    );
    assert!(
        vs_out.wgsl.contains("cb1_.data[4]") && vs_out.wgsl.contains("cb1_.data[7]"),
        "expected cb1_.data[4..8] in WGSL:\n{}",
        vs_out.wgsl
    );
    assert!(!vs_out.wgsl.contains("enable f16"));
    assert_naga_wgsl_valid(&vs_out.wgsl);

    // 2) Synthetic Fragment Shader exercising s_buffer_load_dwordx8, image_sample_l,
    //    v_med3_f32, v_pk_mul_f16, v_pk_add_f16, and VOP3 v_cvt_pkrtz_f16_f32 clamp.
    let mut fs_words = Vec::new();
    fs_words.extend_from_slice(&enc_smem(0x0B, 4, 0, 0x7D, 0x0, false, false)); // s_buffer_load_dwordx8
    fs_words.push(enc_vintrp(0, 2, 0, 0, 0));
    fs_words.push(enc_vintrp(1, 2, 0, 0, 1));
    fs_words.push(enc_vintrp(0, 3, 0, 1, 0));
    fs_words.push(enc_vintrp(1, 3, 0, 1, 1));
    fs_words.push(enc_vop1(0x01, 4, 242)); // lod = 1.0 in v4
    fs_words.extend_from_slice(&enc_mimg(0x24, 0xF, 1, 2, 5, 2, 1)); // image_sample_l v[5:8], v[2:4]
    fs_words.extend_from_slice(&enc_vop3(0x157, 5, 256 + 5, 4, 5, false, 0, 0, 0)); // v_med3_f32
    // VOP3 v_cvt_pkrtz_f16_f32 (0x12E) with clamp
    fs_words.extend_from_slice(&enc_vop3(0x12F, 9, 256 + 5, 256 + 6, 0, true, 0, 0, 0));
    fs_words.extend_from_slice(&enc_vop3(0x12F, 10, 256 + 7, 256 + 8, 0, true, 0, 0, 0));
    fs_words.extend_from_slice(&enc_vop3p(0x10, 9, 256 + 9, 6, 0, false, 0, 0b011, 0, 0)); // v_pk_mul_f16
    fs_words.extend_from_slice(&enc_vop3p(0x0F, 9, 256 + 9, 7, 0, true, 0, 0b011, 0, 0)); // v_pk_add_f16
    fs_words.extend_from_slice(&enc_exp(0, 0xF, true, true, true, [9, 10, 0, 0]));
    fs_words.push(enc_sopp(0x01, 0));

    let fs_bytes = words_to_bytes(&fs_words);
    let fs_out = translate_rdna2_to_wgsl(&fs_bytes, &Rdna2TranslateOptions::default())
        .expect("FS with v_pk_mul/add_f16, v_med3_f32, image_sample_l, and s_buffer_load_x8 must succeed");
    assert!(fs_out.naga_validated);
    assert_eq!(fs_out.stage, ShaderStage::Fragment);
    assert_eq!(fs_out.unsupported_op_count, 0, "WGSL:\n{}", fs_out.wgsl);
    assert!(fs_out.wgsl.contains("textureSampleLevel("));
    assert!(fs_out.wgsl.contains("pack2x16float("));
    assert!(fs_out.wgsl.contains("unpack2x16float("));
    assert!(!fs_out.wgsl.contains("enable f16"));
    assert_naga_wgsl_valid(&fs_out.wgsl);
}

#[test]
fn translates_all_mimg_sampling_and_load_variants_with_dmask_and_multi_texture_bindings() {
    // Fragment shader exercising all 7 required MIMG variants + partial dmasks + 2 textures:
    //   image_sample      (0x20) dmask:0xf on tex0 (srsrc=2)
    //   image_sample_lz   (0x27) dmask:0x3 (RG compacted to v10..v11) on tex0
    //   image_sample_l    (0x24) dmask:0x9 (RA compacted to v12..v13) on tex1 (srsrc=4)
    //   image_sample_b    (0x25) dmask:0xf (bias in v1, uv in v2..v3) on tex0
    //   image_sample_c    (0x28) dmask:0x1 (z_ref in v1, uv in v2..v3 -> shadow factor in v18) on tex1
    //   image_load        (0x00) dmask:0x3 on tex0
    //   image_load_mip    (0x01) dmask:0x5 (RB compacted to v21..v22) on tex1
    let mut words = Vec::new();
    words.push(enc_vop1(0x01, 1, 240)); // v1 = 0.5 (bias / z_ref)
    words.push(enc_vintrp(0, 2, 0, 0, 0)); // v2 = uv.x
    words.push(enc_vintrp(1, 2, 0, 0, 1));
    words.push(enc_vintrp(0, 3, 0, 1, 0)); // v3 = uv.y
    words.push(enc_vintrp(1, 3, 0, 1, 1));
    words.push(enc_vop1(0x01, 4, 244)); // v4 = 2.0 (lod / mip)
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 2, 6, 2, 1)); // image_sample -> v6..v9
    words.extend_from_slice(&enc_mimg(0x27, 0x3, 1, 2, 10, 2, 1)); // image_sample_lz (RG) -> v10..v11
    words.extend_from_slice(&enc_mimg(0x24, 0x9, 1, 2, 12, 4, 1)); // image_sample_l (RA) on tex1 -> v12..v13
    words.extend_from_slice(&enc_mimg(0x25, 0xF, 1, 1, 14, 2, 1)); // image_sample_b -> v14..v17
    words.extend_from_slice(&enc_mimg(0x28, 0x1, 1, 1, 18, 4, 1)); // image_sample_c on tex1 -> v18
    words.extend_from_slice(&enc_mimg(0x00, 0x3, 1, 2, 19, 2, 0)); // image_load -> v19..v20
    words.extend_from_slice(&enc_mimg(0x01, 0x5, 1, 2, 21, 4, 0)); // image_load_mip on tex1 -> v21..v22
    // Combine into mrt0
    words.push(enc_vop2(0x03, 6, 256 + 10, 6));
    words.push(enc_vop2(0x03, 7, 256 + 12, 14));
    words.push(enc_vop2(0x08, 8, 256 + 18, 19));
    words.push(enc_vop2(0x03, 9, 256 + 21, 9));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [6, 7, 8, 9]));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default())
        .expect("all MIMG sampling & load variants must translate cleanly");

    assert!(out.naga_validated);
    assert_eq!(out.stage, ShaderStage::Fragment);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_eq!(
        out.bindings,
        vec![
            WgslBindingInfo {
                group: 0,
                binding: 1,
                kind: "texture_2d",
                name: "tex0".to_string(),
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                view_dimension: Some("2d"),
                source: None,
                storage_format: None,
                unresolved_reason: Some("unwritten_sgpr"),
                sample_type: None,
            },
            WgslBindingInfo {
                group: 0,
                binding: 2,
                kind: "sampler",
                name: "samp0".to_string(),
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                view_dimension: None,
                source: None,
                storage_format: None,
                unresolved_reason: Some("system_or_unmapped_sgpr"),
                sample_type: None,
            },
            WgslBindingInfo {
                group: 0,
                binding: FRAGMENT_EXTRA_BINDING_BASE,
                kind: "texture_2d",
                name: "tex1".to_string(),
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                view_dimension: Some("2d"),
                source: None,
                storage_format: None,
                unresolved_reason: Some("unwritten_sgpr"),
                sample_type: None,
            },
            WgslBindingInfo {
                group: 0,
                binding: FRAGMENT_EXTRA_BINDING_BASE + 1,
                kind: "texture_depth_2d",
                name: "tex1_cmp".to_string(),
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                view_dimension: Some("2d"),
                source: None,
                storage_format: None,
                unresolved_reason: Some("unwritten_sgpr"),
                sample_type: Some("depth"),
            },
            WgslBindingInfo {
                group: 0,
                binding: FRAGMENT_EXTRA_BINDING_BASE + 2,
                kind: "sampler_comparison",
                name: "samp0_cmp".to_string(),
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                view_dimension: None,
                source: None,
                storage_format: None,
                unresolved_reason: Some("system_or_unmapped_sgpr"),
                sample_type: None,
            },
        ]
    );
    assert!(out.wgsl.contains("textureSample("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("textureSampleLevel("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("textureSampleBias("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("textureSampleCompare("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("textureLoad("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("tex0") && out.wgsl.contains("tex1"));
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn translates_common_gfx10_3_scalar_and_vector_alu_ops_with_zero_unsupported() {
    // Exercises all common UI/splash scalar & vector ALU ops:
    //   s_lshl_b32, s_lshr_b32, s_and_b32, s_or_b32, s_xor_b32, s_pack_ll/lh/hh_b32_b16,
    //   v_med3_f32, v_floor_f32, v_fract_f32, v_rcp_f32, v_rsq_f32, v_sqrt_f32,
    //   v_exp_f32, v_log_f32, v_cvt_f32_ubyte0..3, v_bfi_b32, v_lshl_or_b32, v_or3_b32,
    //   v_med3_i32, v_med3_u32, v_rcp_f16, v_sqrt_f16
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 2, 128 + 15)); // s_mov_b32 s2, 15
    words.push(enc_sop2(0x1E, 3, 2, 128 + 2)); // s_lshl_b32 s3, s2, 2
    words.push(enc_sop2(0x20, 4, 3, 128 + 1)); // s_lshr_b32 s4, s3, 1
    words.push(enc_sop2(0x0E, 5, 4, 128 + 7)); // s_and_b32 s5, s4, 7
    words.push(enc_sop2(0x10, 6, 5, 128 + 8)); // s_or_b32 s6, s5, 8
    words.push(enc_sop2(0x12, 7, 6, 128 + 3)); // s_xor_b32 s7, s6, 3
    words.push(enc_sop2(0x32, 8, 5, 6)); // s_pack_ll_b32_b16 s8, s5, s6
    words.push(enc_sop2(0x33, 9, 8, 7)); // s_pack_lh_b32_b16 s9, s8, s7
    words.push(enc_sop2(0x34, 10, 9, 8)); // s_pack_hh_b32_b16 s10, s9, s8
    words.push(enc_vop1(0x06, 0, 7)); // v_cvt_f32_u32 v0, s7
    words.push(enc_vop1(0x24, 1, 256 + 0)); // v_floor_f32 v1, v0
    words.push(enc_vop1(0x20, 2, 256 + 0)); // v_fract_f32 v2, v0
    words.push(enc_vop1(0x2A, 3, 256 + 0)); // v_rcp_f32 v3, v0
    words.push(enc_vop1(0x2E, 4, 256 + 3)); // v_rsq_f32 v4, v3
    words.push(enc_vop1(0x33, 5, 256 + 4)); // v_sqrt_f32 v5, v4
    words.push(enc_vop1(0x25, 6, 256 + 5)); // v_exp_f32 v6, v5
    words.push(enc_vop1(0x27, 7, 256 + 6)); // v_log_f32 v7, v6
    words.extend_from_slice(&enc_vop3(0x157, 8, 256 + 7, 256 + 1, 256 + 2, true, 0, 0, 0)); // v_med3_f32
    words.push(enc_vop1(0x11, 9, 10)); // v_cvt_f32_ubyte0 v9, s10
    words.push(enc_vop1(0x12, 10, 10)); // v_cvt_f32_ubyte1 v10, s10
    words.push(enc_vop1(0x13, 11, 10)); // v_cvt_f32_ubyte2 v11, s10
    words.push(enc_vop1(0x14, 12, 10)); // v_cvt_f32_ubyte3 v12, s10
    words.extend_from_slice(&enc_vop3(0x14A, 13, 10, 256 + 9, 256 + 10, false, 0, 0, 0)); // v_bfi_b32
    words.extend_from_slice(&enc_vop3(0x36E, 14, 256 + 13, 128 + 2, 256 + 11, false, 0, 0, 0)); // v_lshl_or_b32
    words.extend_from_slice(&enc_vop3(0x370, 15, 256 + 14, 256 + 12, 7, false, 0, 0, 0)); // v_or3_b32
    words.extend_from_slice(&enc_vop3(0x158, 16, 256 + 13, 256 + 14, 256 + 15, false, 0, 0, 0)); // v_med3_i32
    words.extend_from_slice(&enc_vop3(0x159, 17, 256 + 13, 256 + 14, 256 + 15, false, 0, 0, 0)); // v_med3_u32
    words.push(enc_vop1(0x54, 18, 256 + 8)); // v_rcp_f16
    words.push(enc_vop1(0x55, 18, 256 + 18)); // v_sqrt_f16
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [8, 9, 17, 18]));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default())
        .expect("common GFX10.3 ALU ops must translate cleanly");

    assert!(out.naga_validated);
    assert_eq!(out.stage, ShaderStage::Fragment);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("floor("));
    assert!(out.wgsl.contains("fract("));
    assert!(out.wgsl.contains("inverseSqrt("));
    assert!(out.wgsl.contains("sqrt("));
    assert!(out.wgsl.contains("exp2("));
    assert!(out.wgsl.contains("log2("));
    assert!(out.wgsl.contains("clamp("));
    assert!(!out.wgsl.contains("enable f16"));
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn tight_cbv_sizing_48_byte_frame1_cbv_avoids_256_byte_overdeclaration() {
    // Synthetic shader reading only cb[0]..cb[2] (byte offsets 0..44):
    //   s_buffer_load_dwordx4 s[4:7],  s[0:3], 0x00  (cb[0]: bytes 0..15)
    //   s_buffer_load_dwordx4 s[8:11], s[0:3], 0x10  (cb[1]: bytes 16..31)
    //   s_buffer_load_dword   s12,     s[0:3], 0x2C  (cb[2].w: bytes 44..47)
    //   v_mov_b32 v0, s4
    //   v_add_f32 v1, s8, s12
    //   exp mrt0 v0, v1, v0, v1 done vm
    //   s_endpgm
    let mut words = Vec::new();
    words.extend_from_slice(&enc_smem(0x0A, 4, 0, 0x7D, 0x00, false, false));
    words.extend_from_slice(&enc_smem(0x0A, 8, 0, 0x7D, 0x10, false, false));
    words.extend_from_slice(&enc_smem(0x08, 12, 0, 0x7D, 0x2C, false, false));
    words.push(enc_vop1(0x01, 0, 4));
    words.push(enc_vop2(0x03, 1, 8, 0));
    words.push(enc_vop2(0x03, 1, 12, 1));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 1, 0, 1]));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default())
        .expect("small 48-byte CBV shader should translate cleanly");

    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.binding_summary.cbv_vec4_count, 3);
    assert_eq!(
        out.bindings,
        vec![WgslBindingInfo {
            group: 0,
            binding: 0,
            kind: "uniform",
            name: "cb0".to_string(),
            min_binding_size_bytes: Some(48),
            highest_vec4_offset: Some(2),
            view_dimension: None,
            source: None,
            storage_format: None,
            unresolved_reason: Some("system_or_unmapped_sgpr"),
            sample_type: None,
        }]
    );
    assert!(
        out.wgsl.contains("array<vec4<u32>, 3>"),
        "expected tightly sized 3-vec4 (48 B) CBV array in WGSL:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("array<vec4<u32>, 16>"),
        "must NOT over-declare 256-byte CBV for 48-byte read:\n{}",
        out.wgsl
    );
    assert!(out.wgsl.contains("cb0_.data[2]"), "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);

    let json = out.to_json();
    assert!(
        json.contains(
            "{\"group\": 0, \"binding\": 0, \"kind\": \"uniform\", \"name\": \"cb0\", \"min_binding_size_bytes\": 48, \"highest_vec4_offset\": 2, \"unresolved_reason\": \"system_or_unmapped_sgpr\"}"
        ),
        "JSON:\n{json}"
    );
}

#[test]
fn tight_cbv_sizing_large_cbv_reads_vec4_20_without_clamping() {
    // Synthetic shader reading cb[20] (byte offset 20 * 16 = 320 = 0x140):
    //   s_buffer_load_dwordx4 s[4:7], s[0:3], 0x140
    //   v_mov_b32 v0, s4
    //   v_mov_b32 v1, s7
    //   exp mrt0 v0, v1, v0, v1 done vm
    //   s_endpgm
    let mut words = Vec::new();
    words.extend_from_slice(&enc_smem(0x0A, 4, 0, 0x7D, 0x140, false, false));
    words.push(enc_vop1(0x01, 0, 4));
    words.push(enc_vop1(0x01, 1, 7));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 1, 0, 1]));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default())
        .expect("large 336-byte CBV shader should translate cleanly");

    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.binding_summary.cbv_vec4_count, 21);
    assert_eq!(
        out.bindings,
        vec![WgslBindingInfo {
            group: 0,
            binding: 0,
            kind: "uniform",
            name: "cb0".to_string(),
            min_binding_size_bytes: Some(336),
            highest_vec4_offset: Some(20),
            view_dimension: None,
            source: None,
            storage_format: None,
            unresolved_reason: Some("system_or_unmapped_sgpr"),
            sample_type: None,
        }]
    );
    assert!(
        out.wgsl.contains("array<vec4<u32>, 21>"),
        "expected 21-vec4 (336 B) CBV array in WGSL:\n{}",
        out.wgsl
    );
    assert!(out.wgsl.contains("cb0_.data[20]"), "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);

    let json = out.to_json();
    assert!(
        json.contains(
            "{\"group\": 0, \"binding\": 0, \"kind\": \"uniform\", \"name\": \"cb0\", \"min_binding_size_bytes\": 336, \"highest_vec4_offset\": 20, \"unresolved_reason\": \"system_or_unmapped_sgpr\"}"
        ),
        "JSON:\n{json}"
    );
}

#[test]
fn tight_cbv_sizing_multiple_cbvs_sized_independently() {
    // Synthetic shader with two CBVs:
    //   cb0 (sbase=0): reads vec4 1 (offset 0x10) -> N=2 (32 bytes), highest_vec4_offset=1
    //   cb1 (sbase=2): reads vec4 5 (offset 0x50) -> N=6 (96 bytes), highest_vec4_offset=5
    let mut words = Vec::new();
    words.extend_from_slice(&enc_smem(0x0A, 4, 0, 0x7D, 0x10, false, false));
    words.extend_from_slice(&enc_smem(0x0A, 8, 2, 0x7D, 0x50, false, false));
    words.push(enc_vop1(0x01, 0, 4));
    words.push(enc_vop1(0x01, 1, 8));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 1, 0, 1]));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default())
        .expect("multi-CBV shader should translate cleanly");

    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.binding_summary.cbv_vec4_count, 6);
    assert_eq!(
        out.bindings,
        vec![
            WgslBindingInfo {
                group: 0,
                binding: 0,
                kind: "uniform",
                name: "cb0".to_string(),
                min_binding_size_bytes: Some(32),
                highest_vec4_offset: Some(1),
                view_dimension: None,
                source: None,
                storage_format: None,
                unresolved_reason: Some("system_or_unmapped_sgpr"),
                sample_type: None,
            },
            WgslBindingInfo {
                group: 0,
                binding: FRAGMENT_EXTRA_BINDING_BASE,
                kind: "uniform",
                name: "cb1".to_string(),
                min_binding_size_bytes: Some(96),
                highest_vec4_offset: Some(5),
                view_dimension: None,
                source: None,
                storage_format: None,
                unresolved_reason: Some("descriptor_loaded_from_cbv_or_buffer"),
                sample_type: None,
            },
        ]
    );
    assert!(
        out.wgsl.contains("array<vec4<u32>, 2>"),
        "expected cb0 sized to 2 vec4s (32 B):\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("array<vec4<u32>, 6>"),
        "expected cb1 sized to 6 vec4s (96 B):\n{}",
        out.wgsl
    );
    assert!(out.wgsl.contains("cb0_.data[1]"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("cb1_.data[5]"), "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);

    let json = out.to_json();
    assert!(
        json.contains(
            "{\"group\": 0, \"binding\": 0, \"kind\": \"uniform\", \"name\": \"cb0\", \"min_binding_size_bytes\": 32, \"highest_vec4_offset\": 1, \"unresolved_reason\": \"system_or_unmapped_sgpr\"}"
        ),
        "JSON:\n{json}"
    );
    assert!(
        json.contains(
            "{\"group\": 0, \"binding\": 16, \"kind\": \"uniform\", \"name\": \"cb1\", \"min_binding_size_bytes\": 96, \"highest_vec4_offset\": 5, \"unresolved_reason\": \"descriptor_loaded_from_cbv_or_buffer\"}"
        ),
        "JSON:\n{json}"
    );
}

#[test]
fn tight_cbv_sizing_dynamic_soffset_falls_back_to_max_static_or_16() {
    // Case A: Dynamic soffset with small static offset (0x04) -> falls back to 16 vec4s (256 B).
    let mut words_small = Vec::new();
    words_small.push(enc_sop1(0x03, 2, 128 + 16)); // s_mov_b32 s2, 16
    words_small.extend_from_slice(&enc_smem(0x09, 4, 0, 2, 0x04, false, false)); // dynamic soffset=s2
    words_small.push(enc_vop1(0x01, 0, 4));
    words_small.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 0, 0, 0]));
    words_small.push(enc_sopp(0x01, 0));

    let out_small = translate_rdna2_to_wgsl(
        &words_to_bytes(&words_small),
        &Rdna2TranslateOptions::default(),
    )
    .expect("dynamic CBV shader should translate cleanly");
    assert!(out_small.naga_validated);
    assert_eq!(out_small.bindings[0].min_binding_size_bytes, Some(256));
    assert_eq!(out_small.bindings[0].highest_vec4_offset, Some(0));
    assert!(
        out_small.wgsl.contains("array<vec4<u32>, 16>"),
        "WGSL:\n{}",
        out_small.wgsl
    );
    assert_naga_wgsl_valid(&out_small.wgsl);

    // Case B: Dynamic soffset + static read at cb[20] -> max(20 + 1, 16) = 21 vec4s (336 B).
    let mut words_large = Vec::new();
    words_large.push(enc_sop1(0x03, 2, 128 + 16));
    words_large.extend_from_slice(&enc_smem(0x09, 4, 0, 2, 0x04, false, false));
    words_large.extend_from_slice(&enc_smem(0x0A, 8, 0, 0x7D, 0x140, false, false));
    words_large.push(enc_vop1(0x01, 0, 4));
    words_large.push(enc_vop1(0x01, 1, 8));
    words_large.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 1, 0, 1]));
    words_large.push(enc_sopp(0x01, 0));

    let out_large = translate_rdna2_to_wgsl(
        &words_to_bytes(&words_large),
        &Rdna2TranslateOptions::default(),
    )
    .expect("dynamic + large static CBV shader should translate cleanly");
    assert!(out_large.naga_validated);
    assert_eq!(out_large.bindings[0].min_binding_size_bytes, Some(336));
    assert_eq!(out_large.bindings[0].highest_vec4_offset, Some(20));
    assert!(
        out_large.wgsl.contains("array<vec4<u32>, 21>"),
        "WGSL:\n{}",
        out_large.wgsl
    );
    assert_naga_wgsl_valid(&out_large.wgsl);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn enc_mubuf_full(
    op: u8,
    offset: u16,
    offen: bool,
    idxen: bool,
    vaddr: u8,
    vdata: u8,
    srsrc: u8,
    soffset: u8,
) -> [u32; 2] {
    let w0 = (0b111000u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(idxen) << 13)
        | (u32::from(offen) << 12)
        | u32::from(offset & 0xFFF);
    let w1 = (u32::from(soffset) << 24)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

pub(super) fn enc_ds(op: u8, offset0: u8, offset1: u8, addr: u8, data0: u8, data1: u8, vdst: u8) -> [u32; 2] {
    let w0 = (0b110110u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(offset1) << 8)
        | u32::from(offset0);
    let w1 = (u32::from(vdst) << 24)
        | (u32::from(data1) << 16)
        | (u32::from(data0) << 8)
        | u32::from(addr);
    [w0, w1]
}

#[test]
fn translates_compute_buffer_copy_transform_with_storage_bindings_and_bounds_clamping() {
    // Compute shader: global_idx = (wg_id.x << 6) + local_id.x, byte_off = global_idx << 4
    //   v_lshl_add_u32 v3, s0, 6, v0          ; s0 seeded from wg_id.x, v0 from local_id.x
    //   v_lshlrev_b32  v3, 4, v3              ; byte offset = global_idx * 16
    //   buffer_load_dwordx4 v[4:7], v3, s[4:7], 0 offen          (srsrc=1 -> read-only-storage)
    //   buffer_load_ubyte   v8,     v3, s[4:7], 0 offen offset:2 (srsrc=1 -> read-only-storage)
    //   buffer_load_ushort  v9,     v3, s[4:7], 0 offen offset:4 (srsrc=1 -> read-only-storage)
    //   v_add_f32 v4, v4, 1.0
    //   v_mul_f32 v5, v5, 2.0
    //   v_add_nc_u32 v6, v6, v8
    //   v_add_nc_u32 v7, v7, v9
    //   buffer_store_dwordx4 v[4:7], v3, s[8:11], 0 offen        (srsrc=2 -> storage)
    //   s_endpgm
    let mut words = Vec::new();
    words.extend_from_slice(&enc_vop3(0x346, 3, 0, 128 + 6, 256 + 0, false, 0, 0, 0)); // v_lshl_add_u32 v3, s0, 6, v0
    words.push(enc_vop2(0x1A, 3, 128 + 4, 3)); // v_lshlrev_b32 v3, 4, v3
    words.extend_from_slice(&enc_mubuf_full(0x0E, 0, true, false, 3, 4, 1, 128)); // buffer_load_dwordx4
    words.extend_from_slice(&enc_mubuf_full(0x08, 2, true, false, 3, 8, 1, 128)); // buffer_load_ubyte
    words.extend_from_slice(&enc_mubuf_full(0x0A, 4, true, false, 3, 9, 1, 128)); // buffer_load_ushort
    words.push(enc_vop2(0x03, 4, 242, 4)); // v_add_f32 v4, 1.0, v4
    words.push(enc_vop2(0x08, 5, 244, 5)); // v_mul_f32 v5, 2.0, v5
    words.push(enc_vop2(0x25, 6, 256 + 8, 6)); // v_add_nc_u32 v6, v8, v6
    words.push(enc_vop2(0x25, 7, 256 + 9, 7)); // v_add_nc_u32 v7, v9, v7
    words.extend_from_slice(&enc_mubuf_full(0x1E, 0, true, false, 3, 4, 2, 128)); // buffer_store_dwordx4
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default())
        .expect("compute buffer copy/transform shader must translate cleanly");

    assert!(out.naga_validated);
    assert_eq!(out.stage, ShaderStage::Compute);
    assert_eq!(out.entry_point, "cs_main");
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(out.binding_summary.has_storage_buffer);
    assert!(!out.binding_summary.has_storage_texture);
    assert!(!out.binding_summary.has_lds);
    assert_eq!(
        out.bindings,
        vec![
            WgslBindingInfo {
                group: 0,
                binding: 3,
                kind: "read-only-storage",
                name: "sbuf0".to_string(),
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                view_dimension: None,
                source: None,
                storage_format: None,
                unresolved_reason: Some("unwritten_sgpr"),
                sample_type: None,
            },
            WgslBindingInfo {
                group: 0,
                binding: 4,
                kind: "storage",
                name: "uav_buf0".to_string(),
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                view_dimension: None,
                source: None,
                storage_format: None,
                unresolved_reason: Some("unwritten_sgpr"),
                sample_type: None,
            },
        ]
    );

    assert!(out.wgsl.contains("@compute @workgroup_size(64, 1, 1)"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("@builtin(local_invocation_id) local_id: vec3<u32>"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("@builtin(workgroup_id) wg_id: vec3<u32>"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("@builtin(global_invocation_id) global_id: vec3<u32>"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("var<storage> sbuf0_: array<u32>") || out.wgsl.contains("var<storage, read> sbuf0_: array<u32>"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("var<storage, read_write> uav_buf0_: array<u32>"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("arrayLength("), "expected bounds clamping via arrayLength:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("var<workgroup>"), "must NOT emit LDS when no DS ops exist:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("enable f16"), "must not emit enable f16");
    assert_naga_wgsl_valid(&out.wgsl);

    let json = out.to_json();
    assert!(json.contains("\"kind\": \"read-only-storage\""), "JSON:\n{json}");
    assert!(json.contains("\"kind\": \"storage\""), "JSON:\n{json}");
    assert!(json.contains("\"has_storage_buffer\": true"), "JSON:\n{json}");
}

#[test]
fn translates_compute_texture_filter_with_image_sample_lz_and_image_store() {
    // Compute 2D texture filter (workgroup_size 8x8x1):
    //   v_cvt_f32_u32 v4, v0   ; u = f32(local_id.x)
    //   v_cvt_f32_u32 v5, v1   ; v = f32(local_id.y)
    //   image_sample_lz v[6:9], v[4:5], s[8:15], s[4:7] dmask:0xf dim:1
    //   s_waitcnt vmcnt(0)
    //   v_mul_f32 v6, v6, 0.5
    //   image_store v[6:9], v[0:1], s[16:23] dmask:0xf dim:1
    //   image_store_mip v[6:9], v[0:2], s[16:23] dmask:0xf dim:1
    //   s_endpgm
    let mut words = Vec::new();
    words.push(enc_vop1(0x06, 4, 256 + 0));
    words.push(enc_vop1(0x06, 5, 256 + 1));
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 4, 6, 2, 1)); // image_sample_lz -> tex0@1, samp0@2
    words.push(enc_sopp(0x0C, 0x3F70));
    words.push(enc_vop2(0x08, 6, 240, 6));
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 6, 4, 0)); // image_store -> uav_tex0@3
    words.extend_from_slice(&enc_mimg(0x09, 0xF, 1, 0, 6, 4, 0)); // image_store_mip -> uav_tex0@3
    words.push(enc_sopp(0x01, 0));

    let opts = Rdna2TranslateOptions {
        workgroup_size: [8, 8, 1],
        ..Rdna2TranslateOptions::default()
    };
    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(&bytes, &opts)
        .expect("compute texture filter shader must translate cleanly");

    assert!(out.naga_validated);
    assert_eq!(out.stage, ShaderStage::Compute);
    assert_eq!(out.entry_point, "cs_main");
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(out.binding_summary.has_texture_2d);
    assert!(out.binding_summary.has_sampler);
    assert!(out.binding_summary.has_storage_texture);
    assert!(!out.binding_summary.has_lds);
    assert_eq!(
        out.bindings,
        vec![
            WgslBindingInfo {
                group: 0,
                binding: 1,
                kind: "texture_2d",
                name: "tex0".to_string(),
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                view_dimension: Some("2d"),
                source: None,
                storage_format: None,
                unresolved_reason: Some("unwritten_sgpr"),
                sample_type: None,
            },
            WgslBindingInfo {
                group: 0,
                binding: 2,
                kind: "sampler",
                name: "samp0".to_string(),
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                view_dimension: None,
                source: None,
                storage_format: None,
                unresolved_reason: Some("unwritten_sgpr"),
                sample_type: None,
            },
            WgslBindingInfo {
                group: 0,
                binding: 3,
                kind: "storage-texture",
                name: "uav_tex0".to_string(),
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                view_dimension: Some("2d"),
                source: None,
                storage_format: Some(WGPU_STORAGE_FORMAT_RGBA8_UNORM),
                unresolved_reason: Some("unwritten_sgpr"),
                sample_type: None,
            },
        ]
    );

    assert!(out.wgsl.contains("@compute @workgroup_size(8, 8, 1)"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("texture_2d<f32>"), "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("texture_storage_2d<rgba8unorm,write>")
            || out.wgsl.contains("texture_storage_2d<rgba8unorm, write>"),
        "WGSL:\n{}",
        out.wgsl
    );
    assert!(out.wgsl.contains("textureSampleLevel("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("textureStore("), "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("enable f16"));
    assert_naga_wgsl_valid(&out.wgsl);

    let json = out.to_json();
    assert!(json.contains("\"kind\": \"storage-texture\""), "JSON:\n{json}");
    assert!(json.contains("\"has_storage_texture\": true"), "JSON:\n{json}");
}

#[test]
fn translates_compute_lds_reduction_exchange_with_barrier_and_buffer_store() {
    // Compute LDS reduction/exchange covering ds_write_b32, ds_write2_b32, ds_write_b64,
    // ds_write_b128, s_barrier, ds_read_b32, ds_read2_b32, ds_read_b64, ds_read_b128,
    // and buffer_store_dword{,x2,x3,x4}:
    let mut words = Vec::new();
    words.push(enc_vop2(0x1A, 3, 128 + 2, 0)); // v_lshlrev_b32 v3, 2, v0 (byte addr = local_id.x * 4)
    words.push(enc_vop1(0x01, 4, 242)); // v4 = 1.0
    words.push(enc_vop1(0x01, 5, 244)); // v5 = 2.0
    words.push(enc_vop1(0x01, 6, 240)); // v6 = 0.5
    words.push(enc_vop1(0x01, 7, 246)); // v7 = 4.0
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 3, 4, 0, 0)); // ds_write_b32
    words.extend_from_slice(&enc_ds(0x0E, 1, 2, 3, 4, 5, 0)); // ds_write2_b32
    words.extend_from_slice(&enc_ds(0x4D, 16, 0, 3, 4, 0, 0)); // ds_write_b64
    words.extend_from_slice(&enc_ds(0xDF, 32, 0, 3, 4, 0, 0)); // ds_write_b128
    words.push(enc_sopp(0x0A, 0)); // s_barrier
    words.extend_from_slice(&enc_ds(0x36, 0, 0, 3, 0, 0, 8)); // ds_read_b32 -> v8
    words.extend_from_slice(&enc_ds(0x37, 1, 2, 3, 0, 0, 9)); // ds_read2_b32 -> v9..v10
    words.extend_from_slice(&enc_ds(0x76, 16, 0, 3, 0, 0, 11)); // ds_read_b64 -> v11..v12
    words.extend_from_slice(&enc_ds(0xFF, 32, 0, 3, 0, 0, 13)); // ds_read_b128 -> v13..v16
    words.push(enc_vop2(0x03, 8, 256 + 9, 8)); // v_add_f32 v8, v9, v8
    words.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 3, 8, 1, 128)); // buffer_store_dword
    words.extend_from_slice(&enc_mubuf_full(0x1D, 16, true, false, 3, 11, 1, 128)); // buffer_store_dwordx2
    words.extend_from_slice(&enc_mubuf_full(0x1F, 32, true, false, 3, 13, 1, 128)); // buffer_store_dwordx3
    words.extend_from_slice(&enc_mubuf_full(0x0C, 0, true, false, 3, 17, 1, 128)); // buffer_load_dword on same UAV
    words.extend_from_slice(&enc_mubuf_full(0x0D, 8, true, false, 3, 18, 2, 128)); // buffer_load_dwordx2 on SRV
    words.extend_from_slice(&enc_mubuf_full(0x0F, 16, true, false, 3, 20, 2, 128)); // buffer_load_dwordx3 on SRV
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default())
        .expect("compute LDS reduction shader must translate cleanly");

    assert!(out.naga_validated);
    assert_eq!(out.stage, ShaderStage::Compute);
    assert_eq!(out.entry_point, "cs_main");
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(out.binding_summary.has_lds);
    assert!(out.binding_summary.has_storage_buffer);
    // srsrc=1 has both loads and stores -> merged into a single read_write `storage` binding.
    // srsrc=2 has only loads -> `read-only-storage` binding.
    assert_eq!(out.bindings.len(), 2);
    assert_eq!(out.bindings[0].kind, "storage");
    assert_eq!(out.bindings[1].kind, "read-only-storage");

    assert!(out.wgsl.contains("var<workgroup> lds: array<u32, 4096>;"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("workgroupBarrier();"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("4095u"), "expected safe 4095u LDS index mask:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("enable f16"));
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn compute_workgroup_id_sgprs_respect_user_data_overwrite_and_custom_base() {
    // Case A: s0 overwritten by s_mov_b32 before read -> must NOT seed s_0 = wg_id.x,
    // while s1 is read before write -> MUST seed s_1 = wg_id.y.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 0, 128 + 42)); // s_mov_b32 s0, 42 (overwrites s0)
    words.push(enc_sop2(0x00, 3, 0, 1)); // s_add_u32 s3, s0, s1 (reads s1 before write)
    words.push(enc_vop1(0x01, 4, 3)); // v_mov_b32 v4, s3
    words.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 0, 4, 1, 128));
    words.push(enc_sopp(0x01, 0));

    let out_a = translate_rdna2_to_wgsl(&words_to_bytes(&words), &Rdna2TranslateOptions::default())
        .expect("compute shader should translate cleanly");
    assert!(out_a.naga_validated);
    assert!(!out_a.wgsl.contains("wg_id.x"), "WGSL:\n{}", out_a.wgsl);
    assert!(
        out_a.wgsl.contains("wg_id.y") && out_a.wgsl.contains("42u"),
        "WGSL:\n{}",
        out_a.wgsl
    );
    assert_naga_wgsl_valid(&out_a.wgsl);

    // Case B: Custom workgroup_id_sgpr_base = Some(4) -> seeds s4 = wg_id.x.
    let mut words_b = Vec::new();
    words_b.push(enc_vop2(0x25, 4, 4, 0)); // v_add_nc_u32 v4, s4, v0
    words_b.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 0, 4, 1, 128));
    words_b.push(enc_sopp(0x01, 0));

    let opts_b = Rdna2TranslateOptions {
        workgroup_id_sgpr_base: Some(4),
        ..Rdna2TranslateOptions::default()
    };
    let out_b = translate_rdna2_to_wgsl(&words_to_bytes(&words_b), &opts_b)
        .expect("custom wg_id sgpr base compute shader should translate cleanly");
    assert!(out_b.naga_validated);
    assert!(out_b.wgsl.contains("wg_id.x"), "WGSL:\n{}", out_b.wgsl);
    assert_naga_wgsl_valid(&out_b.wgsl);
}

#[test]
fn tint_const_eval_safe_nan_and_shift_overflow() {
    // Exercises all live Chrome/Dawn Tint const-eval rejection patterns from Test #38:
    //   1. bitcast<f32>(4294967295u) / bitcast<f32>(4294967288u) (inline -1 / -8 as f32)
    //   2. unpack2x16float(32505u) / unpack2x16float(4294967295u) (f16 NaN in v_fmaak_f16 & v_pk_add_f16)
    //   3. 4294967295u << 16u (s_pack_ll_b32_b16), 3204448256u << 3u (s_lshl3_add_u32),
    //      4294967295u << 1u (s_lshl1_add_u32), and u32 const add/sub/mul overflow.
    let mut words = vec![
        // s_mov_b32 s2, 7
        enc_sop1(0x03, 2, 128 + 7),
        // s_pack_ll_b32_b16 s3, s2, -1  (src1 = 193 -> 4294967295u << 16u)
        enc_sop2(0x32, 3, 2, 193),
        // s_lshl3_add_u32 s4, -0.5, s2  (src0 = 241 -> 3204448256u << 3u)
        enc_sop2(0x30, 4, 241, 2),
        // s_lshl1_add_u32 s5, -1, s2    (src0 = 193 -> 4294967295u << 1u)
        enc_sop2(0x2E, 5, 193, 2),
        // s_add_u32 s6, -1, 16          (4294967295u + 16u const overflow -> folds to 15u)
        enc_sop2(0x00, 6, 193, 128 + 16),
        // v_mov_b32 v0, -1              (src0 = 193 -> bitcast<f32>(4294967295u))
        enc_vop1(0x01, 0, 193),
        // v_add_f32 v1, -8, v0          (src0 = 200 -> bitcast<f32>(4294967288u))
        enc_vop2(0x03, 1, 200, 0),
        // v_fmaak_f16 v2, v0, v1, 0x00007ef9 (32505u -> f16 NaN in unpack2x16float)
        enc_vop2(0x38, 2, 256, 1),
        0x0000_7EF9,
    ];
    // v_pk_add_f16 v3, -1, v2       (src0 = 193 -> unpack2x16float(4294967295u))
    words.extend_from_slice(&enc_vop3p(0x0F, 3, 193, 256 + 2, 0, false, 0, 0b011, 0, 0));
    // v_rcp_f32 v4, 0.0             (1.0 / 0.0 const-eval guard)
    words.push(enc_vop1(0x2A, 4, 128));
    // v_add_f32 v4, s3, v4
    words.push(enc_vop2(0x03, 4, 3, 4));
    // v_add_f32 v4, s4, v4
    words.push(enc_vop2(0x03, 4, 4, 4));
    // v_add_f32 v4, s5, v4
    words.push(enc_vop2(0x03, 4, 5, 4));
    // v_add_f32 v4, s6, v4
    words.push(enc_vop2(0x03, 4, 6, 4));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 1, 2, 4]));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default())
        .expect("shader with NaN bitcasts, f16 NaN unpacks, and shift overflows must validate");

    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);

    // Must NEVER emit raw const-eval NaN bitcast<f32>, unpack2x16float, or overflowing shifts.
    assert!(
        !out.wgsl.contains("bitcast<f32>(4294967295u)"),
        "raw NaN bitcast<f32>(4294967295u) must not appear:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("bitcast<f32>(4294967288u)"),
        "raw NaN bitcast<f32>(4294967288u) must not appear:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("unpack2x16float(4294967295u)"),
        "raw NaN unpack2x16float(4294967295u) must not appear:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("unpack2x16float(32505u)"),
        "raw NaN unpack2x16float(32505u) must not appear:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("4294967295u << 16u"),
        "overflowing const shift 4294967295u << 16u must be folded:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("3204448256u << 3u"),
        "overflowing const shift 3204448256u << 3u must be folded:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("4294967295u << 1u"),
        "overflowing const shift 4294967295u << 1u must be folded:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("fn pg6_u32_bits_to_float("),
        "expected pg6_u32_bits_to_float runtime helper in WGSL:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("fn pg6_unpack_half_pair("),
        "expected pg6_unpack_half_pair runtime helper in WGSL:\n{}",
        out.wgsl
    );
}

#[test]
fn coalesces_descriptor_table_s_load_vsharp_into_s_buffer_load_cb0() {
    // Real PSO #50450 pattern:
    //   s_load_dwordx4        s[12:15], s[0:1], 0x0   ; fetch V# descriptor from root table
    //   s_waitcnt             lgkmcnt(0)
    //   s_buffer_load_dwordx4 s[8:11], s[12:15], 0x20 ; read actual CBV data[2] via V#
    //   s_waitcnt             lgkmcnt(0)
    //   v_mov_b32             v0, s8
    //   v_mov_b32             v1, s9
    //   v_mov_b32             v2, s10
    //   v_mov_b32             v3, s11
    //   exp mrt0              v0, v1, v2, v3 done vm
    //   s_endpgm
    let mut words = Vec::new();
    words.extend_from_slice(&enc_smem(0x02, 12, 0, 0x7D, 0x0, false, false)); // s_load_dwordx4 s[12:15], s[0:1], 0x0
    words.push(enc_sopp(0x0C, 0xC07F)); // s_waitcnt lgkmcnt(0)
    words.extend_from_slice(&enc_smem(0x0A, 8, 6, 0x7D, 0x20, false, false)); // s_buffer_load_dwordx4 s[8:11], s[12:15], 0x20 (sbase=6 -> s12)
    words.push(enc_sopp(0x0C, 0xC07F));
    words.push(enc_vop1(0x01, 0, 8));
    words.push(enc_vop1(0x01, 1, 9));
    words.push(enc_vop1(0x01, 2, 10));
    words.push(enc_vop1(0x01, 3, 11));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 1, 2, 3]));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default())
        .expect("descriptor-table V# -> s_buffer_load PS should translate cleanly");

    assert!(out.naga_validated);
    assert_eq!(out.stage, ShaderStage::Fragment);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_eq!(
        out.bindings,
        vec![WgslBindingInfo {
            group: 0,
            binding: 0,
            kind: "uniform",
            name: "cb0".to_string(),
            min_binding_size_bytes: Some(48),
            highest_vec4_offset: Some(2),
            view_dimension: None,
            source: None,
            storage_format: None,
            unresolved_reason: Some("loaded_from_unknown_ptr"),
            sample_type: None,
        }]
    );
    assert_eq!(out.binding_summary.cbv_vec4_count, 3);
    assert!(
        out.wgsl.contains("@group(0) @binding(0)"),
        "expected @group(0) @binding(0) in WGSL:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("@binding(3)"),
        "must NOT emit spurious @binding(3) for coalesced descriptor-table CBV:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("array<vec4<u32>, 3>"),
        "expected tightly sized array<vec4<u32>, 3> (48 B) in WGSL:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("cb0_.data[2]"),
        "expected direct cb0_.data[2] read in WGSL:\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);

    // Also verify in-place overwrite: s_buffer_load_dwordx4 s[12:15], s[12:15], 0x20
    // followed by VALU consuming s12..s15 still coalesces to a single cb0 @binding(0)!
    let mut inplace_words = Vec::new();
    inplace_words.extend_from_slice(&enc_smem(0x02, 12, 0, 0x7D, 0x0, false, false));
    inplace_words.push(enc_sopp(0x0C, 0xC07F));
    inplace_words.extend_from_slice(&enc_smem(0x0A, 12, 6, 0x7D, 0x20, false, false));
    inplace_words.push(enc_sopp(0x0C, 0xC07F));
    inplace_words.push(enc_vop1(0x01, 0, 12));
    inplace_words.push(enc_vop1(0x01, 1, 13));
    inplace_words.push(enc_vop1(0x01, 2, 14));
    inplace_words.push(enc_vop1(0x01, 3, 15));
    inplace_words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 1, 2, 3]));
    inplace_words.push(enc_sopp(0x01, 0));

    let inplace_out = translate_rdna2_to_wgsl(
        &words_to_bytes(&inplace_words),
        &Rdna2TranslateOptions::default(),
    )
    .expect("in-place V# overwrite s_buffer_load PS should translate cleanly");
    assert!(inplace_out.naga_validated);
    assert_eq!(inplace_out.bindings.len(), 1);
    assert_eq!(inplace_out.bindings[0].binding, 0);
    assert_eq!(inplace_out.bindings[0].min_binding_size_bytes, Some(48));
    assert!(!inplace_out.wgsl.contains("@binding(3)"));
    assert!(inplace_out.wgsl.contains("cb0_.data[2]"));
    assert_naga_wgsl_valid(&inplace_out.wgsl);
}

#[test]
fn is_safe_wgsl_f32_literal_predicate_bounds() {
    // Safe normal floats and +0.0 emit directly as WGSL f32 literals.
    assert!(is_safe_wgsl_f32_literal(0.0_f32));
    assert!(is_safe_wgsl_f32_literal(1.0_f32));
    assert!(is_safe_wgsl_f32_literal(-1.0_f32));
    assert!(is_safe_wgsl_f32_literal(0.5_f32));
    assert!(is_safe_wgsl_f32_literal(f32::MIN_POSITIVE));
    assert!(is_safe_wgsl_f32_literal(-f32::MIN_POSITIVE));
    assert!(is_safe_wgsl_f32_literal(3.39e38_f32));
    assert!(is_safe_wgsl_f32_literal(-3.39e38_f32));

    // Near-f32::MAX values (where Naga decimal printing can round up past f32::MAX)
    // must route through pg6_u32_bits_to_float(bits).
    assert!(!is_safe_wgsl_f32_literal(f32::MAX));
    assert!(!is_safe_wgsl_f32_literal(-f32::MAX));
    assert!(!is_safe_wgsl_f32_literal(f32::from_bits(0x7F7F_FFFF)));
    assert!(!is_safe_wgsl_f32_literal(f32::from_bits(0xFF7F_FFFF)));
    assert!(!is_safe_wgsl_f32_literal(f32::from_bits(0x7F7F_FFFE)));
    assert!(!is_safe_wgsl_f32_literal(f32::from_bits(0xFF7F_FFFE)));
    assert!(!is_safe_wgsl_f32_literal(3.4e38_f32));
    assert!(!is_safe_wgsl_f32_literal(-3.4e38_f32));

    // -0.0, subnormals, infinities, and NaNs also route through pg6_u32_bits_to_float.
    assert!(!is_safe_wgsl_f32_literal(-0.0_f32));
    assert!(!is_safe_wgsl_f32_literal(f32::from_bits(0x0000_0001)));
    assert!(!is_safe_wgsl_f32_literal(f32::from_bits(0x007F_FFFF)));
    assert!(!is_safe_wgsl_f32_literal(f32::from_bits(0x8000_0001)));
    assert!(!is_safe_wgsl_f32_literal(f32::INFINITY));
    assert!(!is_safe_wgsl_f32_literal(f32::NEG_INFINITY));
    assert!(!is_safe_wgsl_f32_literal(f32::NAN));
}

#[test]
fn f32_max_and_neg_f32_max_literals_route_through_bitcast_helper() {
    // Reproduces Chrome/Dawn Tint parse rejection from Test #42:
    //   v_min3_f32 / v_max3_f32 / v_min_f32 / v_max_f32 / v_mov_b32 with
    //   0x7f7fffff (f32::MAX), 0xff7fffff (-f32::MAX), and 0x7f7ffffe.
    let mut words = Vec::new();
    // v_min3_f32 v0, 0x7f7fffff, v1, v2
    words.extend_from_slice(&enc_vop3(0x151, 0, 255, 256 + 1, 256 + 2, false, 0, 0, 0));
    words.push(0x7F7F_FFFF);
    // v_max3_f32 v1, 0xff7fffff, v0, v2
    words.extend_from_slice(&enc_vop3(0x154, 1, 255, 256, 256 + 2, false, 0, 0, 0));
    words.push(0xFF7F_FFFF);
    // v_min_f32 v2, 0x7f7fffff, v0
    words.push(enc_vop2(0x0F, 2, 255, 0));
    words.push(0x7F7F_FFFF);
    // v_max_f32 v3, 0xff7fffff, v1
    words.push(enc_vop2(0x10, 3, 255, 1));
    words.push(0xFF7F_FFFF);
    // v_mov_b32 v4, 0x7f7ffffe (near-max, also routed via bitcast helper)
    words.push(enc_vop1(0x01, 4, 255));
    words.push(0x7F7F_FFFE);
    // v_add_f32 v3, v3, v4
    words.push(enc_vop2(0x03, 3, 256 + 3, 4));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 1, 2, 3]));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default())
        .expect("shader with f32::MAX / -f32::MAX literals must translate cleanly");

    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);

    assert!(
        !out.wgsl.contains("340282350000000000000000000000000000000f"),
        "Naga rounded-up f32::MAX decimal literal must NOT appear in WGSL:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("340282330000000000000000000000000000000f"),
        "near-f32::MAX literal 0x7f7ffffe must NOT appear as raw decimal in WGSL:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("fn pg6_u32_bits_to_float("),
        "expected pg6_u32_bits_to_float runtime helper in WGSL:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("pg6_u32_bits_to_float(2139095039u)"),
        "expected exact 0x7f7fffff (2139095039u) bitcast call in WGSL:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("pg6_u32_bits_to_float(4286578687u)"),
        "expected exact 0xff7fffff (4286578687u) bitcast call in WGSL:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("pg6_u32_bits_to_float(2139095038u)"),
        "expected exact 0x7f7ffffe (2139095038u) bitcast call in WGSL:\n{}",
        out.wgsl
    );
}

/// Synthetic Xbox Series preamble (36 bytes): 6 arbitrary header dwords + the fixed tail
/// `[0xd5800000, 0x03fe0100, 0x00000ac0]` (the last decodes as `v_cndmask_b32 v0, 64, v5, vcc`).
pub(super) fn xbox_preamble_words() -> Vec<u32> {
    vec![
        0x0000_0001,
        0x0000_0024,
        0x1234_5678,
        0x0000_0000,
        0xCAFE_F00D,
        0x0000_0100,
        0xd580_0000,
        0x03fe_0100,
        0x0000_0ac0,
    ]
}

/// PSO #12114-shaped UI vertex shader body (starting at the real entry point):
///   s_inst_prefetch 0x3
///   s_mov_b32 s9, 0
///   s_mov_b64 s[12:13], s[0:1]
///   s_bfe_u32 s13, s13, 0x00080000
///   s_load_dwordx4 s[8:11], s[8:9], 0x0      ; CBV V# table
///   s_load_dwordx4 s[12:15], s[12:13], 0x0   ; vertex-buffer V# table
///   v_add_nc_u32 v0, s2, v0
///   tbuffer_load_format_xyzw v[4:7], v0, s[12:15], 0 format:56 idxen          ; COLOR0
///   tbuffer_load_format_x    v1,     v0, s[12:15], 0 format:1  idxen offset:7 ; COLOR1.w
///   buffer_load_dwordx2      v[2:3], v0, s[12:15], 0 idxen offset:8           ; POSITION0
///   s_buffer_load_dwordx16 s[8:23], s[8:11], 0x0
///   v_mul_f32 v8, s8, v2 ; v_mul_f32 v9, s9, v3
///   exp pos0 v8, v9, v2, v3 done ; exp param0 v4, v5, v6, v1 ; s_endpgm
pub(super) fn pso_12114_vs_body_words() -> Vec<u32> {
    let mut words = vec![
        0xbfa0_0003,                  // s_inst_prefetch 0x3
        enc_sop1(0x03, 9, 128),       // s_mov_b32 s9, 0
        enc_sop1(0x04, 12, 0),        // s_mov_b64 s[12:13], s[0:1]
        enc_sop2(0x27, 13, 13, 0xFF), // s_bfe_u32 s13, s13, 0x00080000
        0x0008_0000,
    ];
    words.extend_from_slice(&enc_smem(0x02, 8, 4, 0x7D, 0, false, false));
    words.extend_from_slice(&enc_smem(0x02, 12, 6, 0x7D, 0, false, false));
    words.push(enc_vop2(0x25, 0, 2, 0)); // v_add_nc_u32 v0, s2, v0
    words.extend_from_slice(&enc_mtbuf(0x03, 56, 0, 4, 0, 3, true));
    words.extend_from_slice(&enc_mtbuf(0x00, 1, 7, 1, 0, 3, true));
    words.extend_from_slice(&enc_mubuf(0x0D, 8, 2, 0, 3, true));
    words.extend_from_slice(&enc_smem(0x0C, 8, 4, 0x7D, 0, false, false));
    words.push(enc_vop2(0x08, 8, 8, 2)); // v_mul_f32 v8, s8, v2
    words.push(enc_vop2(0x08, 9, 9, 3)); // v_mul_f32 v9, s9, v3
    words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [8, 9, 2, 3]));
    words.extend_from_slice(&enc_exp(32, 0xF, false, false, false, [4, 5, 6, 1]));
    words.push(enc_sopp(0x01, 0));
    words
}

/// WGSL text without the leading `// Translated ...` / `// hash: ...` header lines.
pub(super) fn wgsl_without_hash_header(wgsl: &str) -> String {
    wgsl.lines()
        .filter(|l| !l.starts_with("// hash:"))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn skips_xbox_preamble_preserves_full_blob_hash_and_never_clobbers_v0() {
    let body = pso_12114_vs_body_words();
    let mut words = xbox_preamble_words();
    words.extend_from_slice(&body);
    let full = words_to_bytes(&words);
    let bare = words_to_bytes(&body);
    assert_eq!(&full[0x24..], &bare[..]);

    let decoded = decode_program(&full);
    assert_eq!(decoded[0].offset, 0x24);
    assert_eq!(decoded[0].mnemonic, "s_inst_prefetch");
    assert!(decoded.iter().all(|i| i.mnemonic != "v_cndmask_b32"));

    let out = translate_rdna2_to_wgsl(&full, &Rdna2TranslateOptions::default())
        .expect("preamble-prefixed VS should translate");
    assert!(out.naga_validated);
    assert_eq!(out.stage, ShaderStage::Vertex);
    // Shader identity key: FNV-1a 64 over the FULL blob (matches d3d12_xs native_code_identity).
    assert_eq!(out.hash_fnv1a64, fnv1a_64(&full));
    assert_ne!(out.hash_fnv1a64, fnv1a_64(&bare));
    assert!(
        out.wgsl.contains(&format_shader_hash(fnv1a_64(&full))),
        "WGSL:\n{}",
        out.wgsl
    );
    // No bogus `v_cndmask_b32 v0, 64, v5, vcc` (v0 clobber / v5 pre-read -> legacy uv).
    assert!(!out.wgsl.contains("select("), "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("64f"), "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains(" uv:"), "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("@location(3)"), "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("unknown_enc"), "WGSL:\n{}", out.wgsl);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);

    // The stripped body translates identically apart from the hash header line.
    let bare_out = translate_rdna2_to_wgsl(&bare, &Rdna2TranslateOptions::default())
        .expect("bare VS body should translate");
    assert_eq!(bare_out.hash_fnv1a64, fnv1a_64(&bare));
    assert_eq!(
        wgsl_without_hash_header(&out.wgsl),
        wgsl_without_hash_header(&bare_out.wgsl)
    );
    assert_eq!(out.bindings, bare_out.bindings);
    assert_eq!(out.translated_op_count, bare_out.translated_op_count);
}

#[test]
fn pso_12114_vertex_buffer_vsharp_emits_no_bogus_cbv_and_three_vs_inputs() {
    let mut words = xbox_preamble_words();
    words.extend_from_slice(&pso_12114_vs_body_words());
    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default())
        .expect("PSO #12114-shaped VS should translate");

    assert!(out.naga_validated);
    assert_eq!(out.stage, ShaderStage::Vertex);
    assert_eq!(out.binding_summary.vertex_input_mode, "attributes");
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);

    // Only the CBV descriptor-table slot `cb0` at @binding(0); no `cb1` for the VB V#.
    assert_eq!(out.bindings.len(), 1, "bindings: {:?}", out.bindings);
    assert_eq!(out.bindings[0].group, 0);
    assert_eq!(out.bindings[0].binding, 0);
    assert_eq!(out.bindings[0].kind, "uniform");
    assert_eq!(out.bindings[0].name, "cb0");
    assert_eq!(out.bindings[0].highest_vec4_offset, Some(3));
    assert!(
        out.wgsl.contains("var<uniform> cb0_"),
        "WGSL:\n{}",
        out.wgsl
    );
    assert!(!out.wgsl.contains("cb1"), "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("@binding(3)"), "WGSL:\n{}", out.wgsl);

    // VsIn: exactly locations 0 (COLOR0 unorm8x4), 1 (COLOR1 unorm8x4, `.w` read by the
    // offset:7 8-bit fetch) and 2 (POSITION0 float2).
    assert!(out.wgsl.contains("struct VsIn"), "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("@location(0) position: vec4<f32>"),
        "WGSL:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("@location(1) attr_4_: vec4<f32>"),
        "WGSL:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("@location(2) attr_8_: vec2<f32>"),
        "WGSL:\n{}",
        out.wgsl
    );
    assert!(!out.wgsl.contains("@location(3)"), "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("attr_7"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("vs_in.attr_4_.w"), "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("vs_in.attr_4_.x"), "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn vertex_buffer_vsharp_also_read_by_s_buffer_load_still_binds_cbv() {
    // A V# consumed by both an idxen vertex fetch and `s_buffer_load` is a real CBV.
    let mut words = vec![];
    words.extend_from_slice(&enc_smem(0x02, 12, 0, 0x7D, 0, false, false)); // s_load_dwordx4 s[12:15], s[0:1]
    words.extend_from_slice(&enc_mubuf(0x0D, 0, 2, 0, 3, true)); // buffer_load_dwordx2 v[2:3] idxen
    words.extend_from_slice(&enc_smem(0x08, 16, 6, 0x7D, 0, false, false)); // s_buffer_load_dword s16, s[12:15]
    words.push(enc_vop2(0x08, 8, 16, 2)); // v_mul_f32 v8, s16, v2
    words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [8, 3, 2, 3]));
    words.push(enc_sopp(0x01, 0));
    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default())
        .expect("VS should translate");
    assert_eq!(out.bindings.len(), 1, "bindings: {:?}", out.bindings);
    assert_eq!(out.bindings[0].name, "cb0");
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn rt_arena_bvh_and_flat_load_roundtrip_test_prelude_cleanly() {
    // Regression guard (#2340): ensures `TEST_RT_PRELUDE_V1` in `wgsl_emit.rs` is valid WGSL
    // (no stray Rust visibility qualifiers) and round-trips through `naga::front::wgsl::parse_str`
    // for both `image_bvh_intersect_ray` (0xE6) and `global_load_dword` (FLAT seg=2, op=0x0C).
    let enc_mimg_bvh = |op: u8, vaddr: u8, vdata: u8, srsrc: u8| -> [u32; 2] {
        let w0 = (0b111100u32 << 26)
            | (u32::from(op & 0x7F) << 18)
            | (0xFu32 << 8)
            | u32::from((op >> 7) & 0x1);
        let w1 = (u32::from(srsrc & 0x1F) << 16) | (u32::from(vdata) << 8) | u32::from(vaddr);
        [w0, w1]
    };
    let enc_flat_global_load_dword = |addr: u8, vdst: u8| -> [u32; 2] {
        // FLAT encoding: bits [31:26] = 0b110111, op [24:18] = 0x0C, seg [15:14] = 2 (GLOBAL)
        let w0 = (0b110111u32 << 26) | (0x0Cu32 << 18) | (2u32 << 14);
        let w1 = (u32::from(vdst) << 24) | (0x7Fu32 << 16) | u32::from(addr);
        [w0, w1]
    };

    let mut words = Vec::new();
    words.extend_from_slice(&enc_flat_global_load_dword(0, 4));
    words.extend_from_slice(&enc_mimg_bvh(0xE6, 0, 16, 0));
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let bytes = words_to_bytes(&words);
    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&bytes, &opts)
        .expect("rt_arena compute shader must round-trip with TEST_RT_PRELUDE_V1");
    assert!(out.rt_arena);
    assert_eq!(out.rt_prelude_version, Some(RT_PRELUDE_VERSION));
    assert!(out.wgsl.contains("pg6_load32("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("pg6_bvh_intersect("), "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("fn pg6_load32("), "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("fn pg6_bvh_intersect("), "WGSL:\n{}", out.wgsl);
}

#[test]
fn tex_dim_wgsl_binding_kind_covers_all_depth_and_sampled_dimensions() {
    use crate::binding_pack::StageBindingCounts;
    use crate::rdna2_to_wgsl::isa_helpers::TexDim;
    use crate::reflect::SidecarBindingKind;

    let cases = [
        (TexDim::D2, false, "texture_2d", "2d"),
        (TexDim::D2Array, false, "texture_2d_array", "2d-array"),
        (TexDim::D3, false, "texture_3d", "3d"),
        (TexDim::Cube, false, "texture_cube", "cube"),
        (TexDim::CubeArray, false, "texture_cube_array", "cube-array"),
        (TexDim::D2, true, "texture_depth_2d", "2d"),
        (TexDim::D2Array, true, "texture_depth_2d_array", "2d-array"),
        (TexDim::D3, true, "texture_depth_2d", "3d"),
        (TexDim::Cube, true, "texture_depth_cube", "cube"),
        (TexDim::CubeArray, true, "texture_depth_cube_array", "cube-array"),
    ];

    for (dim, is_depth, expected_kind, expected_view_dim) in cases {
        let kind = dim.wgsl_binding_kind(is_depth);
        assert_eq!(kind, expected_kind, "dim={dim:?} is_depth={is_depth}");
        assert_eq!(dim.view_dimension_name(), expected_view_dim);
        assert_eq!(
            SidecarBindingKind::from_wgsl_kind(kind),
            Some(SidecarBindingKind::Texture),
            "sidecar must accept kind={kind}"
        );
        assert_eq!(kind.starts_with("texture_depth_"), is_depth);
    }

    // Verify `StageBindingCounts::from_wgsl_bindings` counts every sampled/depth/MS texture kind.
    let all_tex_kinds = [
        "texture_1d",
        "texture_2d",
        "texture_2d_array",
        "texture_3d",
        "texture_cube",
        "texture_cube_array",
        "texture_depth_2d",
        "texture_depth_2d_array",
        "texture_depth_cube",
        "texture_depth_cube_array",
        "texture_multisampled_2d",
        "texture_depth_multisampled_2d",
    ];
    let bindings: Vec<WgslBindingInfo> = all_tex_kinds
        .iter()
        .enumerate()
        .map(|(i, &kind)| WgslBindingInfo {
            group: 0,
            binding: i as u32,
            kind,
            name: format!("tex{i}"),
            view_dimension: Some("2d"),
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: None,
            unresolved_reason: None,
            sample_type: if kind.starts_with("texture_depth_") {
                Some("depth")
            } else {
                None
            },
        })
        .collect();
    let counts = StageBindingCounts::from_wgsl_bindings(&bindings, false, false);
    assert_eq!(counts.sampled_textures, all_tex_kinds.len());
}
