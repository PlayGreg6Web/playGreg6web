//! Regression tests for Wave 15 Track D:
//! 1. Typed `MUBUF` sub-dword (`R16_UINT`/`R8_UINT`) `buffer_load_format_x` lane extraction.
//! 2. Narrowed 1-component 16-bit `buffer_store_format_xyzw` runtime `pg6_sbuf_strides` + atomic
//!    sub-dword RMW (`atomicAnd` + `atomicOr`), plus 32-bit negative safety guard.
//! 3. Un-narrowed 4x16-bit (`R16G16B16A16_UINT`, `stride == 8u`) `buffer_load_format_xyzw` and
//!    `buffer_store_format_xyzw` 2-dword unpack/pack without clobbering dwords +2/+3, plus 32-bit
//!    negative safety guard.
//! 4. Top-level compute uniform-CF `Execnz` wave-reduction flattening (`pg6_wave_lds` +
//!    `workgroupBarrier()`) preserving `select(0u, ..., ...)` inactive-lane zeroing.
//! 5. Dynamic loop-varying scalar heap T# fetch AND Wave32 odd-SGPR `v_cmp_neq_f32` adjacent to a
//!    heap base resolving cleanly to `tex_bank` with zero unresolved bindings.
//! 6. Storage format inference: SGPR-held `1/255` + `v_lshrrev_b64` / linear-to-sRGB `-0.055f`
//!    staying `rgba8unorm`, 2-channel `.x`-padded integer stores inferring `rg32uint`/`rg32sint`,
//!    and 3D zero-only `d16` 1-channel stores avoiding false `rgba16float` promotion.

use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, WgslBindingSource, translate_rdna2_to_wgsl,
};

const BASELINE_WEBGPU_CAPABILITIES: Capabilities =
    Capabilities::SHADER_FLOAT16_IN_FLOAT32.union(Capabilities::CUBE_ARRAY_TEXTURES);
const NULL_SOFFSET: u8 = 0x7D;

fn validate_wgsl_roundtrip(wgsl: &str) {
    let module = naga::front::wgsl::parse_str(wgsl).unwrap_or_else(|e| {
        panic!("WGSL parse failed:\n{}\n\nWGSL:\n{wgsl}", e.emit_to_string(wgsl))
    });
    Validator::new(ValidationFlags::all(), BASELINE_WEBGPU_CAPABILITIES)
        .validate(&module)
        .unwrap_or_else(|e| {
            panic!("Naga validation failed:\n{}\n\nWGSL:\n{wgsl}", e.emit_to_string(wgsl))
        });
}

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

fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b1011_1111_0u32 << 23)
        | (u32::from(op & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b0111_111u32 << 25) | (u32::from(vdst) << 17) | (u32::from(op) << 9) | u32::from(src0 & 0x1FF)
}

fn enc_vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (u32::from(op & 0x3F) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
    (0b0111_110u32 << 25)
        | (u32::from(op) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    let w0 = (0b110101u32 << 26) | (u32::from(op & 0x3FF) << 16) | u32::from(vdst);
    let w1 =
        (u32::from(src2 & 0x1FF) << 18) | (u32::from(src1 & 0x1FF) << 9) | u32::from(src0 & 0x1FF);
    [w0, w1]
}

fn enc_smem(op: u8, sdata: u8, sbase_pair: u8, soffset: u8, offset: u32) -> [u32; 2] {
    let w0 = (0b111101u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase_pair & 0x3F);
    let w1 = (u32::from(soffset & 0x7F) << 25) | (offset & 0x001F_FFFF);
    [w0, w1]
}

#[allow(clippy::too_many_arguments)]
fn enc_mubuf(
    op8: u8,
    offset: u16,
    offen: bool,
    idxen: bool,
    vaddr: u8,
    vdata: u8,
    srsrc: u8,
    soffset: u8,
) -> [u32; 2] {
    let w0 = (0b111000u32 << 26)
        | (u32::from(op8) << 18)
        | (u32::from(idxen) << 13)
        | (u32::from(offen) << 12)
        | u32::from(offset & 0x0FFF);
    let w1 = (u32::from(soffset) << 24)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

#[allow(clippy::too_many_arguments)]
fn enc_mimg(
    op: u8,
    dmask: u8,
    dim: u8,
    vaddr: u8,
    vdata: u8,
    srsrc: u8,
    ssamp: u8,
    d16: bool,
) -> [u32; 2] {
    let w0 = (0b111100u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3)
        | u32::from((op >> 7) & 0x1);
    let w1 = (u32::from(d16) << 31)
        | (u32::from(ssamp & 0x1F) << 21)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn enc_vintrp(op: u8, vdst: u8, vsrc: u8, attr: u8, attr_chan: u8) -> u32 {
    (0b110010u32 << 26)
        | (u32::from(vdst) << 18)
        | (u32::from(op & 0x3) << 16)
        | (u32::from(attr & 0x3F) << 10)
        | (u32::from(attr_chan & 0x3) << 8)
        | u32::from(vsrc)
}

fn enc_exp(target: u8, en: u8, compr: bool, done: bool, vm: bool, vsrcs: [u8; 4]) -> [u32; 2] {
    let w0 = (0b111110u32 << 26)
        | (u32::from(vm) << 12)
        | (u32::from(done) << 11)
        | (u32::from(compr) << 10)
        | (u32::from(target & 0x3F) << 4)
        | u32::from(en & 0xF);
    let w1 = (u32::from(vsrcs[3]) << 24)
        | (u32::from(vsrcs[2]) << 16)
        | (u32::from(vsrcs[1]) << 8)
        | u32::from(vsrcs[0]);
    [w0, w1]
}

fn translate_compute_full(words: &[u32], wg_x: u32) -> playgta6_shaders::rdna2_to_wgsl::Rdna2WgslOutput {
    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            workgroup_size: [wg_x, 1, 1],
            ..Default::default()
        },
    )
    .expect("compute shader must translate cleanly");
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    validate_wgsl_roundtrip(&out.wgsl);
    out
}

fn has_storage_tex_decl(wgsl: &str, dim_suffix: &str, fmt_name: &str) -> bool {
    wgsl.contains(&format!("texture_storage_{dim_suffix}<{fmt_name},write>"))
        || wgsl.contains(&format!("texture_storage_{dim_suffix}<{fmt_name}, write>"))
}

// ============================================================================
// 1. Typed MUBUF sub-dword (`R16_UINT`/`R8_UINT`) `buffer_load_format_x`
// ============================================================================

#[test]
fn mubuf_load_format_x_emits_branch_free_subdword_lane_extract() {
    // Load table-sourced V# into s[8:11] (read) and s[12:15] (write), then run
    // `buffer_load_format_x v4, v0, s[8:11], 0 idxen` and store v4 to s[12:15].
    let mut w = vec![
        enc_sop1(0x03, 20, 4),    // s20 = s4 (table ptr)
        enc_sop1(0x03, 21, 0x80), // s21 = 0
    ];
    w.extend_from_slice(&enc_smem(0x02, 8, 10, NULL_SOFFSET, 0x00));
    w.extend_from_slice(&enc_smem(0x02, 12, 10, NULL_SOFFSET, 0x10));
    w.push(enc_sopp(0x0C, 0));
    w.extend_from_slice(&enc_mubuf(0x00, 0, false, true, 0, 4, 2, 0x80)); // buffer_load_format_x
    w.extend_from_slice(&enc_mubuf(0x04, 0, false, true, 0, 4, 3, 0x80)); // buffer_store_format_x
    w.push(enc_sopp(0x01, 0));

    let out = translate_compute_full(&w, 64);
    assert!(
        out.wgsl.contains("pg6_sbuf_strides"),
        "table-sourced formatted load must use runtime pg6_sbuf_strides:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("== 2u") && out.wgsl.contains("65535u"),
        "expected branch-free R16_UINT sub-dword lane extract (`== 2u` & `0xFFFF`):\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("== 1u") && out.wgsl.contains("255u"),
        "expected branch-free R8_UINT sub-dword lane extract (`== 1u` & `0xFF`):\n{}",
        out.wgsl
    );
}

// ============================================================================
// 2. Narrowed 1-comp 16-bit `buffer_store_format_xyzw` atomic sub-dword RMW
// ============================================================================

#[test]
fn narrowed_16bit_buffer_store_format_xyzw_uses_runtime_stride_and_atomic_rmw() {
    // 16-bit value (`v_bfe_u32 v4, v0, 0, 16`) splatted across v[4:7], stored via
    // `buffer_store_format_xyzw` to a table-sourced UAV `s[12:15]`.
    let mut w = vec![
        enc_sop1(0x03, 20, 4),
        enc_sop1(0x03, 21, 0x80),
    ];
    w.extend_from_slice(&enc_smem(0x02, 12, 10, NULL_SOFFSET, 0x20));
    w.push(enc_sopp(0x0C, 0));
    w.extend_from_slice(&enc_vop3(0x148, 4, 256, 128, 128 + 16)); // v_bfe_u32 v4, v0, 0, 16
    w.push(enc_vop1(0x01, 5, 256 + 4));
    w.push(enc_vop1(0x01, 6, 256 + 4));
    w.push(enc_vop1(0x01, 7, 256 + 4));
    w.extend_from_slice(&enc_mubuf(0x07, 0, false, true, 0, 4, 3, 0x80)); // buffer_store_format_xyzw
    w.push(enc_sopp(0x01, 0));

    let out = translate_compute_full(&w, 64);
    assert!(
        out.wgsl.contains("pg6_sbuf_strides"),
        "narrowed 16-bit formatted store must retain a pg6_sbuf_strides slot:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("array<atomic<u32>>"),
        "narrowed 16-bit formatted store UAV must upgrade to array<atomic<u32>>:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("atomicAnd") && out.wgsl.contains("atomicOr") && out.wgsl.contains("atomicStore"),
        "narrowed 16-bit formatted store must emit sub-dword atomicAnd+atomicOr / dword atomicStore:\n{}",
        out.wgsl
    );
}

#[test]
fn narrowed_32bit_buffer_store_format_xyzw_stays_non_atomic() {
    // Negative guard: genuine 32-bit `v_add_nc_u32` splatted across v[4:7] must NOT upgrade to atomic.
    let mut w = vec![
        enc_sop1(0x03, 20, 4),
        enc_sop1(0x03, 21, 0x80),
    ];
    w.extend_from_slice(&enc_smem(0x02, 12, 10, NULL_SOFFSET, 0x20));
    w.push(enc_sopp(0x0C, 0));
    w.push(enc_vop2(0x25, 4, 128 + 1, 0)); // v_add_nc_u32 v4, 1, v0
    w.push(enc_vop1(0x01, 5, 256 + 4));
    w.push(enc_vop1(0x01, 6, 256 + 4));
    w.push(enc_vop1(0x01, 7, 256 + 4));
    w.extend_from_slice(&enc_mubuf(0x07, 0, false, true, 0, 4, 3, 0x80));
    w.push(enc_sopp(0x01, 0));

    let out = translate_compute_full(&w, 64);
    assert!(
        !out.wgsl.contains("atomicAnd"),
        "32-bit narrowed formatted store must NOT emit sub-dword atomic RMW:\n{}",
        out.wgsl
    );
}

// ============================================================================
// 3. Un-narrowed 4x16-bit (`R16G16B16A16_UINT`, `stride == 8u`) xyzw load/store
// ============================================================================

#[test]
fn mubuf_xyzw_4x16bit_load_and_store_emit_stride8_2dword_unpack_and_pack() {
    // Load 4 components into v[4:7], consume via 16-bit `v_mul_f16` (proves 16-bit load),
    // also produce 4 16-bit values in v[8:11] via `v_bfe_u32(..., 0, 16)` / `v_lshrrev_b32(..., 16, ...)`,
    // and store via `buffer_store_format_xyzw` to s[12:15].
    let mut w = vec![
        enc_sop1(0x03, 20, 4),
        enc_sop1(0x03, 21, 0x80),
    ];
    w.extend_from_slice(&enc_smem(0x02, 8, 10, NULL_SOFFSET, 0x00));
    w.extend_from_slice(&enc_smem(0x02, 12, 10, NULL_SOFFSET, 0x10));
    w.push(enc_sopp(0x0C, 0));
    w.extend_from_slice(&enc_mubuf(0x03, 0, false, true, 0, 4, 2, 0x80)); // buffer_load_format_xyzw
    // Consume v4..v7 with 16-bit v_mul_f16 (VOP2 op 0x35)
    w.push(enc_vop2(0x35, 8, 256 + 4, 5));
    w.push(enc_vop2(0x35, 9, 256 + 6, 7));
    // Produce v10, v11 via 16-bit bitfield extract / shift right 16
    w.extend_from_slice(&enc_vop3(0x148, 10, 256, 128, 128 + 16));
    w.push(enc_vop2(0x16, 11, 128 + 16, 0)); // v_lshrrev_b32 v11, 16, v0
    w.extend_from_slice(&enc_mubuf(0x07, 0, false, true, 0, 8, 3, 0x80)); // buffer_store_format_xyzw
    w.push(enc_sopp(0x01, 0));

    let out = translate_compute_full(&w, 64);
    assert!(
        out.wgsl.contains("== 8u"),
        "4x16-bit buffer_load/store_format_xyzw must emit `stride == 8u` fast path:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("65535u") && out.wgsl.contains("<< 16u"),
        "4x16-bit stride==8u path must unpack/pack low+high 16-bit halves:\n{}",
        out.wgsl
    );
}

#[test]
fn mubuf_xyzw_32bit_float_load_does_not_emit_stride8_u16_unpack() {
    // Negative guard: 32-bit `v_mul_f32` consumers must NOT trigger 4x16-bit `stride == 8u` unpack.
    let mut w = vec![
        enc_sop1(0x03, 20, 4),
        enc_sop1(0x03, 21, 0x80),
    ];
    w.extend_from_slice(&enc_smem(0x02, 8, 10, NULL_SOFFSET, 0x00));
    w.extend_from_slice(&enc_smem(0x02, 12, 10, NULL_SOFFSET, 0x10));
    w.push(enc_sopp(0x0C, 0));
    w.extend_from_slice(&enc_mubuf(0x03, 0, false, true, 0, 4, 2, 0x80));
    w.push(enc_vop2(0x08, 8, 256 + 4, 5)); // v_mul_f32 v8, v4, v5
    w.push(enc_vop2(0x08, 9, 256 + 6, 7)); // v_mul_f32 v9, v6, v7
    w.push(enc_vop2(0x08, 10, 256 + 8, 4));
    w.push(enc_vop2(0x08, 11, 256 + 9, 6));
    w.extend_from_slice(&enc_mubuf(0x07, 0, false, true, 0, 8, 3, 0x80));
    w.push(enc_sopp(0x01, 0));

    let out = translate_compute_full(&w, 64);
    assert!(
        !out.wgsl.contains("== 8u"),
        "32-bit float buffer_load/store_format_xyzw must NOT emit stride==8u u16 unpack/pack:\n{}",
        out.wgsl
    );
}

// ============================================================================
// 4. Uniform-CF `Execnz` wave-reduction flattening (`pg6_wave_lds`)
// ============================================================================

#[test]
fn top_level_execnz_wave_reduction_flattens_with_lds_and_preserves_inactive_lane_zeroing() {
    // Models ML deformer / neural skinning wave reduction inside a top-level Execnz guard:
    //   v_cmpx_gt_u32 exec, 32, v0          // disable lanes >= 32
    //   s_cbranch_execz +end                // top-level Execnz guard
    //   s_or_saveexec_b64 s[22:23], -1      // temporarily enable all lanes
    //   v_cndmask_b32 v22, 0, v1, s[22:23]  // zero inactive lanes!
    //   v_add_f16 v22, v22 row_shr:1, v22   // cross-lane DPP16 reduction
    //   v_permlanex16_b32 v23, v22, -1, -1  // cross-row wave shuffle
    //   v_readlane_b32 s10, v23, 31         // wave broadcast
    //   s_mov_b64 exec, s[22:23]            // restore original EXEC
    //   v_mov_b32 v4, s10
    //   buffer_store_dword v4, v0, s[8:11], 0 idxen
    // end:
    //   s_endpgm
    let mut body = Vec::new();
    body.push(enc_sop1(0x25, 22, 193)); // s_or_saveexec_b64 s[22:23], -1
    body.extend_from_slice(&enc_vop3(0x101, 22, 128, 256 + 1, 22)); // v_cndmask_b32 v22, 0, v1, s22
    body.push(enc_vop2(0x32, 22, 0xFA, 22)); // v_add_f16 v22, dpp16, v22
    let dpp_row_shr1 = 22u32 | (0x111u32 << 8) | (1u32 << 19) | (0xFu32 << 24) | (0xFu32 << 28);
    body.push(dpp_row_shr1);
    body.extend_from_slice(&enc_vop3(0x378, 23, 256 + 22, 193, 193)); // v_permlanex16_b32
    body.extend_from_slice(&enc_vop3(0x360, 10, 256 + 23, 128 + 31, 0)); // v_readlane_b32 s10, v23, 31
    body.push(enc_sop1(0x04, 126, 22)); // s_mov_b64 exec, s[22:23]
    body.push(enc_vop1(0x01, 4, 10)); // v4 = s10
    body.extend_from_slice(&enc_mubuf(0x1C, 0, false, true, 0, 4, 2, 0x80)); // buffer_store_dword

    let mut w = vec![
        enc_sop1(0x03, 20, 4),
        enc_sop1(0x03, 21, 0x80),
    ];
    w.extend_from_slice(&enc_smem(0x02, 8, 10, NULL_SOFFSET, 0x00));
    w.push(enc_vop1(0x01, 1, 256)); // v1 = v0
    w.push(enc_vopc(0xD4, 128 + 32, 0)); // v_cmpx_gt_u32 exec, 32, v0
    w.push(enc_sopp(0x08, body.len() as u16)); // s_cbranch_execz end
    w.extend_from_slice(&body);
    w.push(enc_sopp(0x01, 0)); // s_endpgm

    let out = translate_compute_full(&w, 64);
    assert!(
        out.wgsl.contains("pg6_wave_lds") && out.wgsl.contains("workgroupBarrier()"),
        "flattened Execnz wave reduction must emit pg6_wave_lds + workgroupBarrier() at uniform CF:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("select(0u,") || out.wgsl.contains("select(0,"),
        "flattened Execnz subtree must NOT fold away v_cndmask_b32 inactive-lane zeroing:\n{}",
        out.wgsl
    );
}

// ============================================================================
// 5. Dynamic loop-varying scalar heap T# + Wave32 odd-SGPR v_cmp_neq_f32
// ============================================================================

#[test]
fn dynamic_loop_scalar_heap_tsharp_resolves_to_tex_bank_without_unresolved_reason() {
    // Pixel shader with a loop-varying scalar heap offset `s2` (`s2 = s2 + 32` inside loop)
    // feeding `s_load_dwordx8 s[32:39], s[20:21], s2` -> `image_sample`.
    let mut w = vec![
        enc_sop1(0x03, 20, 15),  // s20 = s15 (resource heap base)
        enc_sop1(0x03, 21, 128), // s21 = 0
    ];
    // Static sampler S# in s[44:47] from table s8 + 0x80
    w.extend_from_slice(&enc_smem(0x02, 44, 4, NULL_SOFFSET, 0x80));
    w.push(enc_sop1(0x03, 2, 128)); // s2 = 0 (loop counter)
    w.push(enc_vintrp(0, 2, 0, 0, 0));
    w.push(enc_vintrp(1, 2, 0, 0, 1));
    w.push(enc_vintrp(0, 3, 0, 1, 0));
    w.push(enc_vintrp(1, 3, 0, 1, 1));
    // Loop header:
    let loop_start = w.len();
    w.push(enc_sop2(0x1E, 3, 2, 128 + 5)); // s3 = s2 << 5
    w.extend_from_slice(&enc_smem(0x03, 32, 10, 3, 0)); // s_load_dwordx8 s[32:39], s[20:21], s3
    w.push(enc_sopp(0x0C, 0));
    w.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 2, 4, 32 / 4, 44 / 4, false));
    w.push(enc_sop2(0x00, 2, 2, 128 + 1)); // s_add_u32 s2, s2, 1
    w.push(enc_sopc(0x04, 2, 128 + 4)); // s_cmp_lt_u32 s2, 4
    let back_rel = (loop_start as i32 - (w.len() as i32 + 1)) as i16 as u16;
    w.push(enc_sopp(0x05, back_rel)); // s_cbranch_scc1 loop_start
    w.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    w.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&w), &Rdna2TranslateOptions::default())
        .expect("dynamic loop heap shader must translate");
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    validate_wgsl_roundtrip(&out.wgsl);
    assert!(
        out.bindings.iter().all(|b| b.unresolved_reason.is_none()),
        "dynamic loop heap T# must resolve cleanly to tex_bank (0 unresolved): {:?}\n{}",
        out.bindings,
        out.wgsl
    );
    assert!(
        out.bindings.iter().any(|b| matches!(b.source, Some(WgslBindingSource::TexBankSlot { .. }))),
        "expected TexBankSlot binding for loop-varying scalar heap T#: {:?}\n{}",
        out.bindings,
        out.wgsl
    );
}

#[test]
fn wave32_odd_sgpr_v_cmp_does_not_clobber_adjacent_heap_base_sgpr() {
    // Compute shader where heap base is in `s[22:23]` (from user SGPR `s14`), and a Wave32
    // `v_cmp_neq_f32 s21, 0, v0` writes odd SGPR `s21` right next to `s22` before
    // `s_load_dwordx8 s[32:39], s[22:23], s4` -> `image_load`.
    let mut w = vec![
        enc_sop1(0x03, 22, 14),  // s22 = s14 (heap base lo)
        enc_sop1(0x03, 23, 128), // s23 = 0   (heap base hi)
        enc_sop1(0x03, 20, 4),   // s20 = s4  (table ptr for output UAV)
        enc_sop1(0x03, 21, 128), // s21 = 0
    ];
    w.extend_from_slice(&enc_smem(0x02, 8, 10, NULL_SOFFSET, 0x00)); // output buffer s[8:11]
    // Odd-SGPR Wave32 VOP3 `v_cmp_neq_f32 s21, 0, v0` (op 0x04D, sdst = 21) — MUST NOT clobber s22!
    w.extend_from_slice(&enc_vop3(0x04D, 21, 128, 256, 0));
    w.push(enc_vop1(0x02, 4, 256)); // v_readfirstlane_b32 s4, v0 (dynamic heap offset)
    w.push(enc_sop2(0x1E, 4, 4, 128 + 5)); // s4 <<= 5
    w.extend_from_slice(&enc_smem(0x03, 32, 22 / 2, 4, 0)); // s_load_dwordx8 s[32:39], s[22:23], s4
    w.push(enc_sopp(0x0C, 0));
    w.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 4, 32 / 4, 0, false)); // image_load 2D
    w.extend_from_slice(&enc_mubuf(0x1F, 0, false, true, 0, 4, 2, 0x80)); // buffer_store_dwordx4
    w.push(enc_sopp(0x01, 0));

    let out = translate_compute_full(&w, 32);
    assert!(
        out.bindings.iter().all(|b| b.unresolved_reason.is_none()),
        "odd-SGPR v_cmp_neq_f32 s21 must NOT clobber heap base s22: {:?}\n{}",
        out.bindings,
        out.wgsl
    );
    assert!(
        out.bindings.iter().any(|b| matches!(b.source, Some(WgslBindingSource::TexBankSlot { .. }))),
        "expected TexBankSlot binding after odd-SGPR v_cmp_neq_f32 s21: {:?}\n{}",
        out.bindings,
        out.wgsl
    );
}

// ============================================================================
// 6. Storage format inference (SGPR 1/255, sRGB -0.055, 2-ch rg32uint, 3D d16)
// ============================================================================

fn uav_preamble() -> Vec<u32> {
    let mut w = vec![
        enc_sop1(0x03, 20, 4),    // s20 = s4 (table ptr)
        enc_sop1(0x03, 21, 0x80), // s21 = 0
    ];
    w.extend_from_slice(&enc_smem(0x03, 32, 10, NULL_SOFFSET, 0x20)); // T# in s[32:39] (srsrc = 8)
    w
}

#[test]
fn sgpr_inv255_and_srgb_neg0055_cndmask_stay_rgba8unorm_with_rmw_load() {
    // Models the 4 `live-78` `st_spill` shaders:
    //   - Same UAV slot has `image_load` (RMW) AND `image_store`
    //   - Stored value is either `v_mul_f32(s10 /* 1/255 */, v_cvt_f32_u32(...))` via `v_lshrrev_b64`
    //     pair copy OR linear-to-sRGB `v_fmaak_f32(..., -0.055f)` selected by `v_cndmask_b32`.
    // Both must be recognized as [0, 1] LDR and stay `rgba8unorm` (NOT falsely promoted to `rgba16float`).
    let mut w = uav_preamble();
    // Same-slot RMW image_load
    w.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 12, 8, 0, false));
    // s10 = 0x3B80_8081 (1.0f / 255.0f)
    w.push(enc_sop1(0x03, 10, 0xFF));
    w.push(0x3B80_8081);
    // v4 = v_cvt_f32_u32(v0); v4 = v_mul_f32(s10, v4); v5 = v4
    w.push(enc_vop1(0x06, 4, 256));
    w.push(enc_vop2(0x08, 4, 10, 4)); // v_mul_f32 v4, s10, v4
    w.push(enc_vop1(0x01, 5, 256 + 4));
    // Pair copy into v[6:7] via v_lshrrev_b64(0, v[4:5]) (VOP3 op 0x2FF)
    w.extend_from_slice(&enc_vop3(0x2FF, 6, 128, 256 + 4, 0));
    // v8 = v_fmaak_f32(v12, v13, -0.055f); v6 = v_cndmask_b32(v4, v8, vcc)
    w.push(enc_vop2(0x2D, 8, 256 + 12, 13));
    w.push(0xBD61_47AE); // -0.055f (IEC 61966-2-1 sRGB transfer constant)
    w.push(enc_vop2(0x01, 6, 256 + 4, 8));
    // Store v[4:7] into 2D storage texture
    w.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 8, 0, false));
    w.push(enc_sopp(0x01, 0));

    let out = translate_compute_full(&w, 64);
    assert!(
        has_storage_tex_decl(&out.wgsl, "2d", "rgba8unorm"),
        "SGPR 1/255 + sRGB -0.055f store with RMW load must stay rgba8unorm:\n{}",
        out.wgsl
    );
    assert!(
        !has_storage_tex_decl(&out.wgsl, "2d", "rgba16float"),
        "must NOT falsely promote LDR sRGB/1-over-255 store to rgba16float:\n{}",
        out.wgsl
    );
}

#[test]
fn padded_2ch_integer_xyzw_store_infers_rg32uint_and_const_zero_stays_rgba8unorm() {
    // 2-channel BC1/integer block store `(x, y, x, x)` where `x = v_add_nc_u32(v0, 1)`,
    // `y = v_or_b32(v0, 2)`, `z = x`, `w = x` -> must infer `rg32uint`.
    let mut w = uav_preamble();
    w.push(enc_vop2(0x25, 4, 128 + 1, 0)); // v4 = v0 + 1
    w.push(enc_vop2(0x1C, 5, 128 + 2, 0)); // v5 = v0 | 2
    w.push(enc_vop1(0x01, 6, 256 + 4));    // v6 = v4
    w.push(enc_vop1(0x01, 7, 256 + 4));    // v7 = v4
    w.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 8, 0, false));
    w.push(enc_sopp(0x01, 0));

    let out = translate_compute_full(&w, 64);
    assert!(
        has_storage_tex_decl(&out.wgsl, "2d", "rg32uint"),
        "2-channel .x-padded pure-integer store (x, y, x, x) must infer rg32uint:\n{}",
        out.wgsl
    );

    // Negative guard: const-zero `(0, y, 0, 0)` must NOT infer `rg32uint`.
    let mut neg = uav_preamble();
    neg.push(enc_vop1(0x01, 4, 128));        // v4 = 0
    neg.push(enc_vop2(0x1C, 5, 128 + 2, 0)); // v5 = v0 | 2
    neg.push(enc_vop1(0x01, 6, 128));        // v6 = 0
    neg.push(enc_vop1(0x01, 7, 128));        // v7 = 0
    neg.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 8, 0, false));
    neg.push(enc_sopp(0x01, 0));

    let out_neg = translate_compute_full(&neg, 64);
    assert!(
        !has_storage_tex_decl(&out_neg.wgsl, "2d", "rg32uint"),
        "const-zero (0, y, 0, 0) store must NOT falsely infer rg32uint:\n{}",
        out_neg.wgsl
    );
}

#[test]
fn d16_zero_only_1ch_store_promotes_2d_to_rgba16float_but_keeps_3d_rgba8unorm() {
    // 2D (`dim = 1`) zero-only `d16=true, dmask=0x1` store stays `rgba16float` (existing contract),
    // while 3D (`dim = 2`) zero-only `d16=true, dmask=0x1` store stays `rgba8unorm` (avoids false
    // `rgba16float` promotion on 3D `r32uint`/volumetric clear UAVs).
    let build = |dim: u8| {
        let mut w = uav_preamble();
        w.push(enc_vop1(0x01, 4, 128)); // v4 = 0
        w.extend_from_slice(&enc_mimg(0x08, 0x1, dim, 0, 4, 8, 0, true));
        w.push(enc_sopp(0x01, 0));
        translate_compute_full(&w, 64)
    };

    let out_2d = build(1);
    assert!(
        has_storage_tex_decl(&out_2d.wgsl, "2d", "rgba16float"),
        "2D zero-only d16 1-ch store must retain rgba16float promotion:\n{}",
        out_2d.wgsl
    );

    let out_3d = build(2);
    assert!(
        has_storage_tex_decl(&out_3d.wgsl, "3d", "rgba8unorm"),
        "3D zero-only d16 1-ch store must NOT falsely promote to rgba16float:\n{}",
        out_3d.wgsl
    );
}

#[test]
fn flattened_execnz_wave_compaction_uses_wave_ballot_for_leader_readfirstlane_and_mbcnt() {
    // Models the exact RDNA2 Wave32 compaction append sequence (e.g. volumetric cloud tile-list
    // builder `0xaa89c7542c0f2d42`) inside a flattened top-level `Execnz` block:
    //   v_and_b32 v1, 3, v0
    //   v_cmp_eq_u32 vcc_lo, 0, v1
    //   s_and_saveexec_b32 s10, vcc_lo
    //   s_cbranch_execz +skip
    //     s_bcnt1_i32_b32 s11, exec_lo
    //     s_ff1_i32_b32 s12, exec_lo
    //     s_lshl_b32 s13, 1, s12
    //     s_and_saveexec_b32 s14, s13
    //     s_cbranch_execz +2
    //       v_mov_b32 v2, s11                // leader computes base (stands in for atomicAdd)
    //     s_mov_b32 exec_lo, s14
    //     v_readfirstlane_b32 s15, v2        // broadcast leader's base to active lanes
    //     v_mbcnt_lo_u32_b32 v3, exec_lo, s15 // per-lane unique slot = base + prefix_count(exec)
    //     buffer_store_dword v3 -> uav_buf0[v3]
    //   s_mov_b32 exec_lo, s10
    //   s_endpgm
    //
    // In `WorkgroupLds` mode (no hardware subgroups):
    //   1) `s_lshl_b32 s13, 1, s_first` must mark `s13` as a wave bitmask so `s_and_saveexec_b32`
    //      slices bit `lane` (`>> (local_id & 31u)`), electing lane 4 when lane 0 is inactive.
    //   2) `v_readfirstlane_b32` must ballot `exec_mask != 0u` via `pg6_wave_lds` so it reads
    //      from the first active lane (not always lane 0).
    //   3) `v_mbcnt_lo_u32_b32 ..., exec_lo, s15` must read the 32-bit wave ballot and count
    //      lower active lanes with `countOneBits(...)` (not fall back to `+ 0` per lane).
    let mut w = Vec::new();
    // Load V# into s[8:11] from root table s[4:5] + 0x20
    w.extend_from_slice(&enc_smem(0x02, 8, 2, NULL_SOFFSET, 0x20));
    // v1 = v0 & 3
    w.push(enc_vop2(0x1B, 1, 128 + 3, 0));
    // v_cmp_eq_u32 vcc_lo, 0, v1
    w.push(enc_vopc(0xC2, 128, 1));
    // s_and_saveexec_b32 s16, vcc_lo (SOP1 0x3C)
    w.push(enc_sop1(0x3C, 16, 106));
    let br_outer = w.len();
    w.push(enc_sopp(0x08, 0)); // s_cbranch_execz -> end
    // s_bcnt1_i32_b32 s17, exec_lo (SOP1 0x0F)
    w.push(enc_sop1(0x0F, 17, 126));
    // s_ff1_i32_b32 s18, exec_lo (SOP1 0x13)
    w.push(enc_sop1(0x13, 18, 126));
    // s_lshl_b32 s19, 1, s18 (SOP2 0x1E)
    w.push(enc_sop2(0x1E, 19, 129, 18));
    // s_and_saveexec_b32 s20, s19 (SOP1 0x3C)
    w.push(enc_sop1(0x3C, 20, 19));
    let br_leader = w.len();
    w.push(enc_sopp(0x08, 0)); // s_cbranch_execz -> after_leader
    // v_mov_b32 v2, s17
    w.push(enc_vop1(0x01, 2, 17));
    let after_leader = w.len();
    w[br_leader] = enc_sopp(0x08, (after_leader - br_leader - 1) as u16);
    // s_mov_b32 exec_lo, s20
    w.push(enc_sop1(0x03, 126, 20));
    // v_readfirstlane_b32 s21, v2 (VOP1 0x02)
    w.push(enc_vop1(0x02, 21, 256 + 2));
    // v_mbcnt_lo_u32_b32 v3, exec_lo, s21 (VOP3 0x365)
    w.extend_from_slice(&enc_vop3(0x365, 3, 126, 21, 0));
    // buffer_store_dword v3, v3, s[8:11], 0 offen
    w.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 3, 3, 2, NULL_SOFFSET));
    let after_outer = w.len();
    w[br_outer] = enc_sopp(0x08, (after_outer - br_outer - 1) as u16);
    // s_mov_b32 exec_lo, s16
    w.push(enc_sop1(0x03, 126, 16));
    w.push(enc_sopp(0x01, 0)); // s_endpgm

    let mut opts = Rdna2TranslateOptions::default();
    opts.stage = Rdna2StageOverride::Compute;
    opts.workgroup_size = [8, 8, 1];
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&w), &opts)
        .expect("wave compaction compute shader must translate");
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    validate_wgsl_roundtrip(&out.wgsl);

    // 1. Must emit `countOneBits(` for BOTH `s_bcnt1` and `v_mbcnt_lo_u32_b32` (at least 2 sites).
    let popcnt_sites = out.wgsl.matches("countOneBits(").count();
    assert!(
        popcnt_sites >= 2,
        "expected >= 2 countOneBits() sites (s_bcnt1 + v_mbcnt_lo), got {popcnt_sites}:\n{}",
        out.wgsl
    );
    // 2. Must NOT have the broken `select(0u, countTrailingZeros(exec_mask)` 1-bit readfirstlane bug.
    assert!(
        !out.wgsl.contains("countTrailingZeros(exec_mask)"),
        "v_readfirstlane_b32 must ballot exec_mask via pg6_wave_lds, not ctz(1-bit exec_mask):\n{}",
        out.wgsl
    );
    // 3. `s_and_saveexec_b32` on `1u << s_first` must slice by lane (`>> (`) before `& 1u`.
    assert!(
        out.wgsl.contains("1u << ") && out.wgsl.contains("pg6_wave_lds["),
        "expected wave-mask shift + pg6_wave_lds ballot:\n{}",
        out.wgsl
    );
    // 4. Wave32 `v_mbcnt_lo_u32_b32` must use `lane & 31u` (never `>= 32u` which saturates Wave 1
    //    threads 32..63 in an 8x8 workgroup to `0xFFFF_FFFF`).
    assert!(
        !out.wgsl.contains(">= 32u"),
        "Wave32 v_mbcnt_lo must NOT clamp Wave 1 (lanes 32..63) to 0xFFFFFFFF:\n{}",
        out.wgsl
    );
}

#[test]
fn wave64_save_restore_exec_mov_b64_does_not_slice_per_lane_one_as_wave_bitmask() {
    // Regression test for Wave64 mesh/compute shaders (`0xf2aa2ba8bd4492d7`):
    // `s_mov_b64 exec, -1; s_mov_b64 s[36:37], exec; v_cmpx_gt_u32 exec, 64, v0;
    //  s_cbranch_execz +1; v_mov_b32 v1, 42; s_mov_b64 exec, s[36:37]`
    // Restoring `exec` from saved `s[36:37]` MUST restore per-lane `1u`, NEVER slice `(1u, 0u)`
    // by `lane` (`(select(1u, 0u, lane >= 32u) >> (lane & 31u)) & 1u`, which kills lanes 1..63!).
    let mut w: Vec<u32> = Vec::new();
    // s_mov_b64 exec, -1 (op=0x04, sdst=126, ssrc0=193)
    w.push(enc_sop1(0x04, 126, 193));
    // s_mov_b64 s[36:37], exec (op=0x04, sdst=36, ssrc0=126)
    w.push(enc_sop1(0x04, 36, 126));
    // v_cmpx_gt_u32 exec, 64, v0 (VOPC op=0x7C? use v_cmpx_lt_u32 op=0x79: v0 < 64)
    // VOPC: 0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
    w.push(0x7C00_0000 | (0x79u32 << 17) | (0u32 << 9) | (128 + 64));
    // s_cbranch_execz +1 (skip 1 dword)
    w.push(enc_sopp(0x08, 1));
    // v_mov_b32 v1, 42
    w.push(enc_vop1(0x01, 1, 128 + 42));
    // s_mov_b64 exec, s[36:37] (op=0x04, sdst=126, ssrc0=36)
    w.push(enc_sop1(0x04, 126, 36));
    // v_cmpx_lt_u32 exec, 32, v0 (uses restored exec!)
    w.push(0x7C00_0000 | (0x79u32 << 17) | (0u32 << 9) | (128 + 32));
    // s_cbranch_execz +1
    w.push(enc_sopp(0x08, 1));
    // v_mov_b32 v2, 7
    w.push(enc_vop1(0x01, 2, 128 + 7));
    // s_endpgm
    w.push(enc_sopp(0x01, 0));

    let mut opts = Rdna2TranslateOptions::default();
    opts.stage = Rdna2StageOverride::Compute;
    opts.workgroup_size = [128, 1, 1];

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&w), &opts)
        .expect("wave64 exec save/restore shader must translate");
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    assert!(
        !out.wgsl.contains("select(1u, 0u"),
        "s_mov_b64 exec, s[36:37] must NOT slice per-lane 1u as a 64-bit wave bitmask (kills lanes 1..63!):\n{}",
        out.wgsl
    );
}
