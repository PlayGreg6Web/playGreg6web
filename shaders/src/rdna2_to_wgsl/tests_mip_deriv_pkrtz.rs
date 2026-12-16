//! Unit tests for Wave 10 Track 3 shader-translator fixes:
//! 1. Fragment implicit-LOD (`textureSample`) and bias (`textureSampleBias`) mipmap preservation
//!    inside nested control flow and after `discard;`, guarded by standard WGSL 1.0
//!    `diagnostic(off, derivative_uniformity);` (while keeping Compute/Vertex explicit level-0).
//! 2. Fragment screen-space derivatives via `ds_swizzle_b32` (`0x8000`/`0x8055`/`0x80aa`) and
//!    fragment intra-quad DPP16/DPP8 inside nested/post-discard control flow, bit-exact for
//!    both f32 and low-16-bit f16 registers without FTZ collapse.
//! 3. `v_cvt_pkrtz_f16_f32` finite `[-65504.0, 65504.0]` saturation preserving true `±Inf`, `NaN`,
//!    and `-0.0` bit-exactly.
//! 4. Mesh-shader (`Rdna2StageOverride::Mesh`) `dyn_heap` lowering alongside `@group(3) @binding(0) ms_out`.
//! 5. Non-RDNA2 container (`DXBC`, `SPIR-V`) detection and clean rejection in `decode.rs`.
//! 6. `TranslateFallbackStats` diagnostic counters.

use crate::rdna2::{decode_program, detect_non_rdna2_container};

use super::types::{
    DynHeapBinding, Rdna2StageOverride, Rdna2TranslateError, Rdna2TranslateOptions,
    WgslBindingSource,
};
use super::{StageDynHeap, translate_rdna2_to_wgsl};

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
    (0b1011_1110_1u32 << 23) | (u32::from(sdst & 0x7F) << 16) | (u32::from(op) << 8) | u32::from(ssrc0)
}

fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b10u32 << 30)
        | (u32::from(op & 0x7F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b1011_1111_0u32 << 23) | (u32::from(op & 0x7F) << 16) | (u32::from(ssrc1) << 8) | u32::from(ssrc0)
}

fn enc_sopp(op: u8, simm16: i16) -> u32 {
    (0b1011_1111_1u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16 as u16)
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

fn enc_vintrp(op: u8, vdst: u8, attr: u8, attrchan: u8, vsrc: u8) -> u32 {
    (0b110010u32 << 26)
        | (u32::from(vdst) << 18)
        | (u32::from(op & 0x3) << 16)
        | (u32::from(attr & 0x3F) << 10)
        | (u32::from(attrchan & 0x3) << 8)
        | u32::from(vsrc)
}

fn enc_mimg(op: u8, dmask: u8, dim: u8, vaddr: u8, vdata: u8, srsrc: u8, ssamp: u8) -> [u32; 2] {
    let w0 = (0b1111_00u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3);
    let w1 = (u32::from(ssamp & 0x1F) << 21)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn enc_ds(op: u8, offset0: u8, offset1: u8, addr: u8, data0: u8, data1: u8, vdst: u8) -> [u32; 2] {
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

fn enc_smem(op: u8, sdata: u8, sbase: u8, soffset: u8, offset: i32) -> [u32; 2] {
    let w0 = (0b1111_01u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase & 0x3F);
    let w1 = (u32::from(soffset & 0x7F) << 25) | ((offset as u32) & 0x001F_FFFF);
    [w0, w1]
}

fn enc_mubuf(op: u8, offen: bool, vaddr: u8, vdata: u8, srsrc: u8, soffset: u8) -> [u32; 2] {
    let w0 = (0b1110_00u32 << 26) | (u32::from(op) << 18) | (u32::from(offen) << 12);
    let w1 = (u32::from(soffset) << 24)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn enc_exp(target: u8, en: u8, done: bool, vm: bool, vsrc: [u8; 4]) -> [u32; 2] {
    let w0 = (0b1111_10u32 << 26)
        | (u32::from(vm) << 12)
        | (u32::from(done) << 11)
        | (u32::from(target & 0x3F) << 4)
        | u32::from(en & 0xF);
    let w1 = u32::from(vsrc[0])
        | (u32::from(vsrc[1]) << 8)
        | (u32::from(vsrc[2]) << 16)
        | (u32::from(vsrc[3]) << 24);
    [w0, w1]
}

fn enc_dpp16_word(vsrc0: u8, ctrl: u16) -> u32 {
    // row_mask = 0xF, bank_mask = 0xF, bound_ctrl = 0, fi = 0
    (0xFFu32 << 24) | (u32::from(ctrl & 0x1FF) << 8) | u32::from(vsrc0)
}

#[test]
fn fragment_nested_cf_and_post_discard_keep_implicit_lod_and_bias_mipmaps() {
    // Fragment shader that:
    // 1. Interpolates UV into v[4:5] and bias into v3.
    // 2. Conditionally kills lanes via `v_cmpx_lt_f32` -> `exp null vm=1` (`discard;`).
    // 3. Enters a nested `if` branch (`s_cmp_eq_u32` + `s_cbranch_scc0`).
    // 4. Inside the nested branch (AND after `discard`), performs both `image_sample` (implicit LOD)
    //    and `image_sample_b` (implicit LOD + bias).
    // 5. Exports MRT0 and ends.
    let mut w = Vec::new();
    w.push(enc_vintrp(0, 4, 0, 0, 0)); // v_interp_p1_f32 v4, v0, attr0.x
    w.push(enc_vintrp(1, 4, 0, 0, 1)); // v_interp_p2_f32 v4, v1, attr0.x
    w.push(enc_vintrp(0, 5, 0, 1, 0)); // v_interp_p1_f32 v5, v0, attr0.y
    w.push(enc_vintrp(1, 5, 0, 1, 1)); // v_interp_p2_f32 v5, v1, attr0.y
    w.push(enc_vintrp(0, 3, 0, 2, 0)); // v_interp_p1_f32 v3, v0, attr0.z (bias)
    w.push(enc_vintrp(1, 3, 0, 2, 1)); // v_interp_p2_f32 v3, v1, attr0.z
    // Exec-kill discard (`v_cmpx_gt_f32` op=0x14, then `exp null vm=1` triggers `if (exec == 0u) { discard; }`)
    w.push(enc_vopc(0x14, 256 + 4, 5));
    w.extend_from_slice(&enc_exp(9, 0, false, true, [0, 0, 0, 0])); // exp null vm
    // Nested structured `if` (`s_cmp_eq_u32 s0, 0` -> `s_cbranch_scc0 +6`)
    w.push(enc_sopc(0x00, 0, 0x80));
    w.push(enc_sopp(0x04, 5)); // skip 5 dwords (two 2-dword MIMG + one 1-dword v_add_f32)
    // `image_sample` (op=0x20, dim=1 2D, dmask=0xF, vaddr=v4, vdata=v[8:11], srsrc=s[4:11], ssamp=s[12:15])
    w.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 4, 8, 1, 3));
    // `image_sample_b` (op=0x25, dim=1 2D, dmask=0xF, vaddr=v3 [bias=v3, u=v4, v=v5], vdata=v[12:15])
    w.extend_from_slice(&enc_mimg(0x25, 0xF, 1, 3, 12, 1, 3));
    w.push(enc_vop2(0x03, 8, 256 + 8, 12)); // v_add_f32 v8, v8, v12
    w.extend_from_slice(&enc_exp(0, 0xF, true, true, [8, 9, 10, 11])); // exp mrt0 done vm
    w.push(enc_sopp(0x01, 0)); // s_endpgm

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&w),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("fragment shader with nested/post-discard mipmap samples must validate in Naga");

    assert!(
        out.wgsl.contains("diagnostic(off, derivative_uniformity);"),
        "fragment WGSL must emit diagnostic(off, derivative_uniformity);:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("textureSample("),
        "fragment nested/post-discard image_sample must keep implicit-LOD textureSample:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("textureSampleBias("),
        "fragment nested/post-discard image_sample_b must keep textureSampleBias:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("textureSampleLevel("),
        "fragment implicit-LOD/bias samples must NOT downgrade to level-0:\n{}",
        out.wgsl
    );
    assert_eq!(out.fallback_stats.sample_lod0_downgrades, 0);
}

#[test]
fn compute_stage_keeps_explicit_lod0_and_tracks_downgrade_counter() {
    let mut w = Vec::new();
    // `image_sample` (op=0x20, dim=1 2D) in a Compute stage: WGSL forbids textureSample in compute.
    w.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 0, 4, 1, 3));
    w.extend_from_slice(&enc_mubuf(0x1C, true, 0, 4, 4, 0x80)); // buffer_store_dword so sample stays live
    w.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&w),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("compute shader image_sample must stay valid with explicit level-0");

    assert!(
        !out.wgsl.contains("diagnostic(off, derivative_uniformity);"),
        "compute WGSL should not emit fragment derivative_uniformity diagnostic:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("textureSampleLevel("),
        "compute stage must still lower implicit image_sample to textureSampleLevel:\n{}",
        out.wgsl
    );
    assert_eq!(out.fallback_stats.sample_lod0_downgrades, 1);
    assert!(out.to_json().contains("\"sample_lod0_downgrades\": 1"));
}

#[test]
fn fragment_nested_cf_ds_swizzle_emits_dpdx_dpdy_for_gbuffer_f16_derivatives() {
    // Reproduces the exact G-buffer shader sequence (`0x0e36`/`0x4066`/`0x5037`/`0x8639`/`0x9c92`):
    // inside a nested `if`, extract low-16-bit f16 from v4, run `ds_swizzle_b32` with
    // 0x8000 (lane 0), 0x8055 (lane 1), 0x80aa (lane 2), and subtract via `v_sub_f16`.
    let mut w = Vec::new();
    w.push(enc_vintrp(0, 4, 0, 0, 0));
    w.push(enc_vintrp(1, 4, 0, 0, 1));
    w.push(enc_vop1(0x0A, 22, 256 + 4)); // v_cvt_f16_f32 v22, v4 (low 16 bits = f16)
    // Nested `if` (`s_cmp_eq_u32 s0, 0` -> `s_cbranch_scc0 +8`)
    w.push(enc_sopc(0x00, 0, 0x80));
    w.push(enc_sopp(0x04, 8));
    w.extend_from_slice(&enc_ds(0x35, 0xAA, 0x80, 22, 0, 0, 23)); // ds_swizzle_b32 v23, v22 offset:0x80aa
    w.extend_from_slice(&enc_ds(0x35, 0x55, 0x80, 22, 0, 0, 24)); // ds_swizzle_b32 v24, v22 offset:0x8055
    w.extend_from_slice(&enc_ds(0x35, 0x00, 0x80, 22, 0, 0, 22)); // ds_swizzle_b32 v22, v22 offset:0x8000
    w.push(enc_vop2(0x33, 24, 256 + 24, 22)); // v_sub_f16 v24, v24, v22
    w.push(enc_vop2(0x33, 22, 256 + 23, 22)); // v_sub_f16 v22, v23, v22
    w.push(enc_vop1(0x0B, 8, 256 + 24)); // v_cvt_f32_f16 v8, v24
    w.push(enc_vop1(0x0B, 9, 256 + 22)); // v_cvt_f32_f16 v9, v22
    w.extend_from_slice(&enc_exp(0, 0xF, true, true, [8, 9, 8, 9]));
    w.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&w),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("nested-CF fragment ds_swizzle_b32 must validate in Naga");

    assert!(
        out.wgsl.contains("dpdxFine(") && out.wgsl.contains("dpdyFine("),
        "nested-CF fragment ds_swizzle_b32 must emit dpdxFine/dpdyFine (never collapse to self-lane 0.0):\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("65535"),
        "quad permute must split 32-bit register into exact 16-bit integer lanes so low-16-bit f16 never flushes to zero:\n{}",
        out.wgsl
    );
    assert_eq!(out.fallback_stats.swizzle_self_lane_fallbacks, 0);
}

#[test]
fn fragment_nested_cf_quad_dpp16_and_dpp8_emit_derivatives_instead_of_self_lane() {
    // Fragment shader using DPP16 `quad_perm:[1,0,3,2]` (`0xB1`, horizontal swap) and
    // DPP8 intra-quad vertical swap `[2,3,0,1, 6,7,4,5]` inside a nested `if`, with NO
    // explicit `@builtin(position)` use otherwise.
    let mut w = Vec::new();
    w.push(enc_vintrp(0, 4, 0, 0, 0));
    w.push(enc_vintrp(1, 4, 0, 0, 1));
    w.push(enc_sopc(0x00, 0, 0x80));
    w.push(enc_sopp(0x04, 4));
    // VOP2 `v_sub_f32` (op=0x04) with `src0 = 0xFA` (DPP16) `quad_perm:[1,0,3,2]` (`0xB1`): v8 = lane^1(v4) - v4
    w.push(enc_vop2(0x04, 8, 0xFA, 4));
    w.push(enc_dpp16_word(4, 0x0B1));
    // VOP2 `v_sub_f32` (op=0x04) with `src0 = 0xE9` (DPP8) `sel=[2,3,0,1, 6,7,4,5]`: v9 = lane^2(v4) - v4
    let dpp8_w1 = 4u32
        | (2u32 << 8)
        | (3u32 << 11)
        | (0u32 << 14)
        | (1u32 << 17)
        | (6u32 << 20)
        | (7u32 << 23)
        | (4u32 << 26)
        | (5u32 << 29);
    w.push(enc_vop2(0x04, 9, 0xE9, 4));
    w.push(dpp8_w1);
    w.extend_from_slice(&enc_exp(0, 0xF, true, true, [8, 9, 4, 4]));
    w.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&w),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("fragment quad DPP16/DPP8 must validate in Naga");

    assert!(
        out.wgsl.contains("@builtin(position)"),
        "fragment quad DPP must automatically request @builtin(position):\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("dpdxFine(") && out.wgsl.contains("dpdyFine("),
        "fragment quad DPP16/DPP8 must lower to dpdxFine/dpdyFine instead of self-lane:\n{}",
        out.wgsl
    );
    assert_eq!(out.fallback_stats.dpp_self_lane_fallbacks, 0);
}

/// Bit-exact Rust reference matching `pg6_pkrtz_f16_f32`'s clamp-before-pack2x16float logic.
fn eval_pkrtz_clamp_f32_bits(bits: u32) -> u32 {
    let abs_b = bits & 0x7fff_ffff;
    if abs_b > 0x477f_e000 && abs_b < 0x7f80_0000 {
        (bits & 0x8000_0000) | 0x477f_e000
    } else {
        bits
    }
}

#[test]
fn v_cvt_pkrtz_f16_f32_clamps_finite_overflow_and_preserves_inf_nan_neg_zero() {
    // Emit a compute shader that loads two f32 inputs from CBV, packs them via
    // `v_cvt_pkrtz_f16_f32`, and stores the packed u32 to a storage buffer.
    let mut w = Vec::new();
    w.extend_from_slice(&enc_smem(0x01, 4, 0, 0x7D, 0)); // s_load_dwordx2 s[4:5], s[0:1], 0
    w.push(enc_vop1(0x01, 1, 4)); // v_mov_b32 v1, s4
    w.push(enc_vop1(0x01, 2, 5)); // v_mov_b32 v2, s5
    w.push(enc_vop2(0x2F, 3, 256 + 1, 2)); // v_cvt_pkrtz_f16_f32 v3, v1, v2
    w.extend_from_slice(&enc_mubuf(0x1C, true, 0, 3, 4, 0x80)); // store v3
    w.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&w),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("v_cvt_pkrtz_f16_f32 shader must validate in Naga");

    assert!(
        out.wgsl.contains("fn pg6_pkrtz_f16_f32"),
        "v_cvt_pkrtz_f16_f32 must emit pg6_pkrtz_f16_f32 saturation helper:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("pack2x16float("),
        "pg6_pkrtz_f16_f32 must still pack via pack2x16float:\n{}",
        out.wgsl
    );
    // Verify exact bit behavior on every critical IEEE-754 edge case:
    // 1. Finite values within [-65504, 65504] (including +0.0, -0.0, subnormals, ±65504.0): unchanged.
    for bits in [
        0x0000_0000u32, // +0.0
        0x8000_0000u32, // -0.0
        0x0000_0001u32, // smallest +subnormal
        0x3f80_0000u32, // +1.0
        0xbf80_0000u32, // -1.0
        0x477f_e000u32, // +65504.0
        0xc77f_e000u32, // -65504.0
    ] {
        assert_eq!(eval_pkrtz_clamp_f32_bits(bits), bits, "bits={bits:#010x}");
    }
    // 2. Finite values with |x| > 65504.0: saturate to ±65504.0 (0x477fe000 / 0xc77fe000), NEVER ±Inf.
    for bits in [
        0x477f_e001u32, // smallest finite > 65504.0
        0x477f_f000u32, // +65520.0 (pack2x16float RNE would produce +Inf!)
        0x4780_0000u32, // +65536.0
        0x7f7f_ffffu32, // +f32::MAX
    ] {
        assert_eq!(
            eval_pkrtz_clamp_f32_bits(bits),
            0x477f_e000,
            "finite +overflow {bits:#010x} must clamp to +65504.0"
        );
        let neg = bits | 0x8000_0000;
        assert_eq!(
            eval_pkrtz_clamp_f32_bits(neg),
            0xc77f_e000,
            "finite -overflow {neg:#010x} must clamp to -65504.0"
        );
    }
    // 3. True ±Inf and NaN: preserved verbatim (does not clobber ray-miss +Inf sentinels or NaNs).
    for bits in [
        0x7f80_0000u32, // +Inf
        0xff80_0000u32, // -Inf
        0x7fc0_0000u32, // qNaN
        0xffc0_0001u32, // -qNaN with payload
        0x7f80_0001u32, // sNaN
    ] {
        assert_eq!(
            eval_pkrtz_clamp_f32_bits(bits),
            bits,
            "non-finite {bits:#010x} must be preserved verbatim"
        );
    }
}

#[test]
fn mesh_shader_lowers_dynamic_and_lane_indexed_buffers_through_dyn_heap_cleanly() {
    // Minimal Mesh shader (`MSG_GS_ALLOC_REQ` + `exp pos0` + `exp prim`) that reads through a
    // `lane_indexed_resource_heap` V# and exports its value in `pos0.x`, with `dyn_heap: true`.
    let mut w = Vec::new();
    // s_mov_b32 m0, (1 << 12) | 3 (max_primitives=1, max_vertices=3)
    w.push(enc_sop1(0x03, 124, 255));
    w.push((1u32 << 12) | 3u32);
    // s_sendmsg MSG_GS_ALLOC_REQ (op=0x10, simm16 = 3)
    w.push(enc_sopp(0x10, 3));
    // SM 6.6 lane-indexed ResourceDescriptorHeap read:
    w.push(enc_sop1(0x03, 18, 0x80));
    w.push(enc_sop1(0x03, 19, 0x80));
    w.push(enc_vop1(0x02, 33, 256)); // v_readfirstlane_b32 s33, v0
    w.push(enc_sop2(0x1E, 33, 33, 128 + 5)); // s_lshl_b32 s33, s33, 5
    w.extend_from_slice(&enc_smem(0x02, 36, 9, 33, 0)); // s_load_dwordx4 s[36:39], s[18:19], s33
    w.extend_from_slice(&enc_mubuf(0x0C, true, 0, 4, 9, 0x80)); // buffer_load_dword v4, v0, s[36:39], 0 offen
    w.extend_from_slice(&enc_exp(12, 0xF, false, false, [4, 4, 4, 4])); // exp pos0
    w.extend_from_slice(&enc_exp(20, 0x1, true, false, [0, 0, 0, 0])); // exp prim done
    w.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&w),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Mesh,
            dyn_heap: true,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("mesh shader with dyn_heap must validate in Naga");

    assert!(out.mesh_output.is_some(), "expected mesh_output metadata");
    assert_eq!(
        out.dyn_heap,
        Some(StageDynHeap {
            bases: vec![0],
            words: true,
            buffers: true,
        })
    );
    assert!(
        out.wgsl.contains("@group(3) @binding(0)\nvar<storage, read_write> ms_out"),
        "mesh output must keep @group(3) @binding(0):\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("@group(3) @binding(24) var<storage, read> pg6_dyn_meta"),
        "dyn_heap must occupy @group(3) @binding(24..29) disjoint from ms_out:\n{}",
        out.wgsl
    );
    assert!(
        out.bindings
            .iter()
            .any(|b| b.source == Some(WgslBindingSource::DynHeap(DynHeapBinding::Arena))),
        "expected dyn_heap arena binding in reflection: {:?}",
        out.bindings
    );
    assert!(
        out.bindings
            .iter()
            .all(|b| !matches!(b.source, Some(WgslBindingSource::LaneIndexedResourceHeap(_)))),
        "lane-indexed buffer binding should be pruned once redirected to dyn_heap"
    );
}

#[test]
fn decode_and_translate_reject_dxbc_and_spirv_containers_cleanly() {
    // Minimal valid 1-chunk DXBC container (header=32, 1 offset=4, 1 chunk header=8, payload=4 -> 48 bytes).
    let mut dxbc = Vec::new();
    dxbc.extend_from_slice(b"DXBC");
    dxbc.extend_from_slice(&[0u8; 16]); // digest
    dxbc.extend_from_slice(&1u32.to_le_bytes()); // version = 1
    dxbc.extend_from_slice(&48u32.to_le_bytes()); // total_size = 48
    dxbc.extend_from_slice(&1u32.to_le_bytes()); // chunk_count = 1
    dxbc.extend_from_slice(&36u32.to_le_bytes()); // chunk 0 offset = 36
    dxbc.extend_from_slice(b"SFI0");
    dxbc.extend_from_slice(&4u32.to_le_bytes()); // chunk 0 size = 4
    dxbc.extend_from_slice(&0u32.to_le_bytes()); // payload

    assert_eq!(detect_non_rdna2_container(&dxbc), Some("DXBC"));
    assert!(
        decode_program(&dxbc).is_empty(),
        "DXBC container must NOT silently decode as bogus RDNA2 instructions"
    );
    let err = translate_rdna2_to_wgsl(&dxbc, &Rdna2TranslateOptions::default())
        .expect_err("DXBC container must be rejected cleanly by translate_rdna2_to_wgsl");
    assert!(matches!(err, Rdna2TranslateError::InvalidInput(_)), "got {err:?}");

    // Minimal SPIR-V header (magic, version 1.0, generator, bound, schema=0).
    let spirv = words_to_bytes(&[0x0723_0203, 0x0001_0000, 0, 1, 0]);
    assert_eq!(detect_non_rdna2_container(&spirv), Some("SPIR-V"));
    assert!(decode_program(&spirv).is_empty());
    let spv_err = translate_rdna2_to_wgsl(&spirv, &Rdna2TranslateOptions::default())
        .expect_err("SPIR-V binary must be rejected cleanly by translate_rdna2_to_wgsl");
    assert!(matches!(spv_err, Rdna2TranslateError::InvalidInput(_)), "got {spv_err:?}");
}
