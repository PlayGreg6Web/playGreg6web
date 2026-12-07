//! Dual-source blending export contract (#3253).
//!
//! RDNA2 has no dedicated dual-source export: a pixel shader feeding a `src1` blend exports the
//! second source to MRT1 while the pipeline binds one color target. The translator emits those
//! exports as `@location(0)` / `@location(1)` struct members of one type, and the web worker
//! (`web/workers/dual_source_blend_compat.js`) rewrites the pair to `@location(0) @blend_src(0|1)`
//! plus `enable dual_source_blending;` when the pipeline blends with `src1` factors.
//! These tests pin that output shape and Naga-validate the rewritten form. Synthetic code only.

use naga::front::wgsl as wgsl_in;
use naga::valid::{Capabilities, ValidationFlags, Validator};

use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, Rdna2WgslOutput, translate_rdna2_to_wgsl,
};

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn enc_sopp(op: u8, simm16: u16) -> u32 {
    (0b1011_1111_1u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
}

fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b0111_111u32 << 25) | (u32::from(vdst) << 17) | (u32::from(op) << 9) | u32::from(src0 & 0x1FF)
}

fn enc_exp(target: u8, en: u8, done: bool, vsrc: [u8; 4]) -> [u32; 2] {
    let w0 = (0b111110u32 << 26)
        | (u32::from(done) << 12)
        | (u32::from(done) << 11)
        | (u32::from(target & 0x3F) << 4)
        | u32::from(en & 0xF);
    let w1 = u32::from(vsrc[0])
        | (u32::from(vsrc[1]) << 8)
        | (u32::from(vsrc[2]) << 16)
        | (u32::from(vsrc[3]) << 24);
    [w0, w1]
}

fn translate_pixel(words: &[u32]) -> Rdna2WgslOutput {
    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Pixel,
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&words_to_bytes(words), &opts)
        .unwrap_or_else(|err| panic!("RDNA2 -> WGSL translation failed: {err}"));
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    out
}

/// Mirrors `patchDualSourceBlendWgsl` for translator-shaped output (one `@location(0)` and one
/// `@location(1)` output member, no other output locations).
fn rewrite_for_dual_source(wgsl: &str) -> String {
    assert_eq!(
        wgsl.matches("@location(1) mrt_1_").count(),
        1,
        "WGSL:\n{wgsl}"
    );
    assert_eq!(
        wgsl.matches("@location(0) mrt_0_").count(),
        1,
        "WGSL:\n{wgsl}"
    );
    let body = wgsl
        .replacen(
            "@location(0) mrt_0_",
            "@location(0) @blend_src(0) mrt_0_",
            1,
        )
        .replacen(
            "@location(1) mrt_1_",
            "@location(0) @blend_src(1) mrt_1_",
            1,
        );
    format!("enable dual_source_blending;\n{body}")
}

fn validate(wgsl: &str, caps: Capabilities) -> Result<(), String> {
    let module = wgsl_in::parse_str(wgsl).map_err(|err| err.emit_to_string(wgsl))?;
    Validator::new(ValidationFlags::all(), caps)
        .validate(&module)
        .map(|_| ())
        .map_err(|err| err.emit_to_string(wgsl))
}

fn two_source_pixel_shader() -> Vec<u32> {
    let mut words = vec![
        enc_vop1(0x01, 2, 242), // v_mov_b32 v2, 1.0
        enc_vop1(0x01, 3, 240), // v_mov_b32 v3, 0.5
        enc_vop1(0x01, 4, 128), // v_mov_b32 v4, 0
        enc_vop1(0x01, 5, 242), // v_mov_b32 v5, 1.0
    ];
    words.extend_from_slice(&enc_exp(0, 0xF, false, [2, 3, 4, 5])); // mrt0: blend source 0
    words.extend_from_slice(&enc_exp(1, 0xF, true, [5, 4, 3, 2])); // mrt1: blend source 1
    words.push(enc_sopp(0x01, 0)); // s_endpgm
    words
}

#[test]
fn mrt0_mrt1_exports_rewrite_to_a_valid_blend_src_pair() {
    let out = translate_pixel(&two_source_pixel_shader());
    assert_eq!(out.binding_summary.output_locations, vec![0, 1]);
    assert!(
        out.wgsl.contains("mrt_0_: vec4<f32>"),
        "WGSL:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("mrt_1_: vec4<f32>"),
        "WGSL:\n{}",
        out.wgsl
    );

    let patched = rewrite_for_dual_source(&out.wgsl);
    validate(&patched, Capabilities::DUAL_SOURCE_BLENDING)
        .unwrap_or_else(|err| panic!("blend_src rewrite failed validation:\n{err}"));
    // The capability gate is real: the rewritten module needs the optional feature.
    assert!(validate(&patched, Capabilities::empty()).is_err());
}

#[test]
fn mrt0_only_export_has_no_second_blend_source() {
    let mut words = vec![enc_vop1(0x01, 2, 242)];
    words.extend_from_slice(&enc_exp(0, 0xF, true, [2, 2, 2, 2]));
    words.push(enc_sopp(0x01, 0));
    let out = translate_pixel(&words);
    // Single output: the worker falls back to src factors instead of a blend_src rewrite.
    assert_eq!(out.binding_summary.output_locations, vec![0]);
    assert!(!out.wgsl.contains("@location(1)"), "WGSL:\n{}", out.wgsl);
}
