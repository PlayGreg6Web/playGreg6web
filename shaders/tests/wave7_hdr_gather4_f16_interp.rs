//! Wave 7 Track A regressions:
//! 1. Pre-rasterization `f16` fragment attribute unpacking (`// pg6_f16_interp: ...`):
//!    - `low`-only and `high`-only stay in-place (zero extra `@location`s).
//!    - Paired `(low, high)` packs 4-per-`vec4<f32>` into free `@location`s, preferring
//!      `max_attr + 1..15`, then gaps in `0..max_attr`, then `15`, then `16..30`.
//!    - Extra `@location`s are grouped by interpolation mode when
//!      `preserve_fragment_interpolation` is enabled.
//!    - Mixed `f32` `VINTRP` + `f16` `v_interp_*_f16` on the same channel keeps the `f32`
//!      channel untouched and places `f16` halves into extra slots.
//!    - Pack-mode WGSL minification (`tint_robust_indexing: true`) preserves
//!      `// pg6_f16_interp: ...` verbatim and passes Naga validation.
//! 2. `image_gather4` float-consumed textures reject poisoned `uint` sample-type hints
//!    (preventing R9G9B9E5 / float-twin textures from being bitcast as raw `u32` into 60k+ HDR),
//!    while genuinely integer-consumed `image_gather4` textures retain `texture_2d<u32>`.

use std::collections::BTreeMap;

use playgta6_shaders::rdna2_to_wgsl::{
    MrtOutputType, Rdna2StageOverride, Rdna2TranslateOptions, Rdna2WgslOutput,
    translate_rdna2_to_wgsl,
};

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

fn enc_vop2(op: u8, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
    (u32::from(op & 0x3F) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

#[allow(clippy::too_many_arguments)]
fn enc_vop3(
    op: u16,
    vdst: u8,
    src0: u16,
    src1: u16,
    src2: u16,
    op_sel: u8,
    clamp: bool,
    omod: u8,
) -> [u32; 2] {
    let w0 = (0b110101u32 << 26)
        | (u32::from(op & 0x3FF) << 16)
        | (u32::from(clamp) << 15)
        | (u32::from(op_sel & 0xF) << 11)
        | u32::from(vdst);
    let w1 = (u32::from(omod & 0x3) << 27)
        | (u32::from(src2 & 0x1FF) << 18)
        | (u32::from(src1 & 0x1FF) << 9)
        | u32::from(src0 & 0x1FF);
    [w0, w1]
}

fn enc_vintrp(op: u8, vdst: u8, attr: u8, attrchan: u8, vsrc: u8) -> u32 {
    (0b110010u32 << 26)
        | (u32::from(vdst) << 18)
        | (u32::from(op & 0x3) << 16)
        | (u32::from(attr & 0x3F) << 10)
        | (u32::from(attrchan & 0x3) << 8)
        | u32::from(vsrc)
}

fn enc_exp(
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

fn enc_smem(op: u8, sdata: u8, sbase: u8, offset: u32) -> [u32; 2] {
    let w0 = (0b111101u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from((sbase >> 1) & 0x3F);
    let w1 = (0x7Du32 << 25) | (offset & 0x001F_FFFF);
    [w0, w1]
}

fn enc_mimg(op: u8, dmask: u8, dim: u8, vaddr: u8, vdata: u8, srsrc: u8, ssamp: u8) -> [u32; 2] {
    let w0 = (0b111100u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3);
    let w1 = u32::from(vaddr)
        | (u32::from(vdata) << 8)
        | (u32::from(srsrc >> 2) << 16)
        | (u32::from(ssamp >> 2) << 21);
    [w0, w1]
}

fn f16_attr_src(attr: u8, chan: u8, high: bool) -> u16 {
    u16::from(attr & 0x3F) | (u16::from(chan & 0x3) << 6) | (u16::from(high) << 8)
}

fn translate_ps(words: &[u32], opts: Rdna2TranslateOptions) -> Rdna2WgslOutput {
    let bytes = words_to_bytes(words);
    translate_rdna2_to_wgsl(&bytes, &opts).expect("PS translation must succeed and pass Naga")
}

#[test]
fn f16_interp_low_only_stays_in_place_and_emits_directive() {
    let mut words = Vec::new();
    let s = f16_attr_src(0, 0, false);
    words.extend_from_slice(&enc_vop3(0x342, 4, s, 256 + 0, 0, 0, false, 0));
    words.extend_from_slice(&enc_vop3(0x35A, 5, s, 256 + 1, 256 + 4, 0, false, 0));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [5, 5, 5, 5]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_ps(
        &words,
        Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    );
    assert!(
        out.wgsl.contains("// pg6_f16_interp: 0.x=0.x.lo\n"),
        "expected in-place low directive:\n{}",
        out.wgsl
    );
    assert_eq!(out.binding_summary.fragment_input_locations, vec![0]);
    assert!(!out.wgsl.contains("unpack2x16float(bitcast<u32>(frag_in"));
}

#[test]
fn f16_interp_high_only_stays_in_place_without_extra_location() {
    let mut words = Vec::new();
    let s = f16_attr_src(0, 1, true);
    words.extend_from_slice(&enc_vop3(0x342, 4, s, 256 + 0, 0, 0, false, 0));
    words.extend_from_slice(&enc_vop3(0x35A, 5, s, 256 + 1, 256 + 4, 0, false, 0));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [5, 5, 5, 5]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_ps(
        &words,
        Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    );
    assert!(
        out.wgsl.contains("// pg6_f16_interp: 0.y=0.y.hi\n"),
        "high-only channel must unpack in-place without allocating extra location:\n{}",
        out.wgsl
    );
    assert_eq!(out.binding_summary.fragment_input_locations, vec![0]);
    assert!(out.wgsl.contains("frag_in.attr_0_.y"));
    assert!(!out.wgsl.contains("unpack2x16float(bitcast<u32>(frag_in"));
}

#[test]
fn f16_interp_many_pairs_pack_4_per_vec4_and_survive_minification() {
    let mut words = Vec::new();
    let pairs = [(0u8, 0u8), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1)];
    let mut next_vgpr = 4u8;
    let mut live_outs = Vec::new();
    for (attr, chan) in pairs {
        let lo = f16_attr_src(attr, chan, false);
        let hi = f16_attr_src(attr, chan, true);
        let v_lo = next_vgpr;
        let v_hi = next_vgpr + 1;
        let v_dst = next_vgpr + 2;
        next_vgpr += 3;
        words.extend_from_slice(&enc_vop3(0x342, v_lo, lo, 256 + 0, 0, 0, false, 0));
        words.extend_from_slice(&enc_vop3(0x342, v_hi, hi, 256 + 0, 0, 0, false, 0));
        words.extend_from_slice(&enc_vop3(
            0x35A,
            v_dst,
            lo,
            256 + 1,
            256 + u16::from(v_lo),
            0,
            false,
            0,
        ));
        words.extend_from_slice(&enc_vop3(
            0x35A,
            v_dst,
            hi,
            256 + 1,
            256 + u16::from(v_hi),
            0b1000,
            false,
            0,
        ));
        live_outs.push(v_dst);
    }
    words.extend_from_slice(&enc_exp(
        0,
        0xF,
        false,
        false,
        false,
        [live_outs[0], live_outs[1], live_outs[2], live_outs[3]],
    ));
    words.extend_from_slice(&enc_exp(
        1,
        0xF,
        false,
        true,
        true,
        [live_outs[4], live_outs[5], live_outs[0], live_outs[1]],
    ));
    words.push(enc_sopp(0x01, 0));

    let expected_directive = "// pg6_f16_interp: \
        0.x=0.x.lo,0.y=0.y.lo,0.z=0.z.lo,0.w=0.w.lo,\
        1.x=1.x.lo,1.y=1.y.lo,\
        2.x=0.x.hi,2.y=0.y.hi,2.z=0.z.hi,2.w=0.w.hi,\
        3.x=1.x.hi,3.y=1.y.hi\n";

    for minify in [false, true] {
        let out = translate_ps(
            &words,
            Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Pixel,
                tint_robust_indexing: minify,
                ..Rdna2TranslateOptions::default()
            },
        );
        assert!(
            out.wgsl.contains(expected_directive),
            "minify={minify}: expected packed directive `{expected_directive}`:\n{}",
            out.wgsl
        );
        assert_eq!(out.binding_summary.fragment_input_locations, vec![0, 1, 2, 3]);
        assert!(!out.wgsl.contains("unpack2x16float(bitcast<u32>(frag_in"));
    }
}

#[test]
fn f16_interp_groups_extra_locations_by_interpolation_mode() {
    // v0/v1 = perspective center barycentrics; v6/v7 = linear center barycentrics.
    let mut words = Vec::new();
    let a0_lo = f16_attr_src(0, 0, false);
    let a0_hi = f16_attr_src(0, 0, true);
    let a1_lo = f16_attr_src(1, 0, false);
    let a1_hi = f16_attr_src(1, 0, true);
    words.extend_from_slice(&enc_vop3(0x342, 10, a0_lo, 256 + 0, 0, 0, false, 0));
    words.extend_from_slice(&enc_vop3(0x342, 11, a0_hi, 256 + 0, 0, 0, false, 0));
    words.extend_from_slice(&enc_vop3(0x342, 12, a1_lo, 256 + 6, 0, 0, false, 0));
    words.extend_from_slice(&enc_vop3(0x342, 13, a1_hi, 256 + 6, 0, 0, false, 0));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [10, 11, 12, 13]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_ps(
        &words,
        Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            preserve_fragment_interpolation: true,
            ..Rdna2TranslateOptions::default()
        },
    );
    assert!(
        out.wgsl
            .contains("// pg6_f16_interp: 0.x=0.x.lo,1.x=1.x.lo,2.x=0.x.hi,3.x=1.x.hi\n"),
        "distinct interpolation modes must get separate extra vec4 locations:\n{}",
        out.wgsl
    );
    assert_eq!(out.binding_summary.fragment_input_locations, vec![0, 1, 2, 3]);
    assert!(
        out.wgsl.contains("@location(3) @interpolate(linear")
            || out.wgsl.contains("@interpolate(linear, center) @location(3)"),
        "extra location 3 must inherit linear interpolation from attr1:\n{}",
        out.wgsl
    );
}

#[test]
fn f16_interp_mixed_f32_and_f16_on_same_channel_preserves_f32_in_place() {
    let mut words = Vec::new();
    words.push(enc_vintrp(0, 4, 0, 0, 0));
    words.extend_from_slice(&enc_vop3(
        0x342,
        5,
        f16_attr_src(0, 0, false),
        256 + 0,
        0,
        0,
        false,
        0,
    ));
    words.extend_from_slice(&enc_vop3(
        0x342,
        6,
        f16_attr_src(0, 0, true),
        256 + 0,
        0,
        0,
        false,
        0,
    ));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 4]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_ps(
        &words,
        Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    );
    assert!(
        out.wgsl.contains("// pg6_f16_interp: 1.x=0.x.lo,1.y=0.x.hi\n"),
        "mixed f32+f16 channel must keep 0.x as f32 and unpack f16 halves into extra loc 1:\n{}",
        out.wgsl
    );
    assert_eq!(out.binding_summary.fragment_input_locations, vec![0, 1]);
}

#[test]
fn f16_interp_reuses_lower_gap_when_attr_is_near_limit() {
    let mut words = Vec::new();
    let lo = f16_attr_src(14, 0, false);
    let hi = f16_attr_src(14, 0, true);
    words.extend_from_slice(&enc_vop3(0x342, 4, lo, 256 + 0, 0, 0, false, 0));
    words.extend_from_slice(&enc_vop3(0x342, 5, hi, 256 + 0, 0, 0, false, 0));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 4, 5]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_ps(
        &words,
        Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    );
    assert!(
        out.wgsl.contains("// pg6_f16_interp: 0.x=14.x.hi,14.x=14.x.lo\n"),
        "must reuse unused lower gap @location(0) before touching @location(15):\n{}",
        out.wgsl
    );
    assert_eq!(out.binding_summary.fragment_input_locations, vec![0, 14]);
}

#[test]
fn gather4_float_consumed_rejects_poisoned_uint_hint_while_int_gather_keeps_u32() {
    // Compute shader mirroring GI history shader (0xa52ecaeafba319b7):
    // - T#0 at (user_sgpr=0, offset=0x40): float-consumed image_gather4 (dmask 0x1, 0x2 -> v_fma_f32)
    // - T#1 at (user_sgpr=0, offset=0x80): int-consumed image_gather4 (dmask 0x1 -> v_lshrrev_b32)
    // Both carry runtime sample_type_hints = Uint; T#0 MUST stay texture_2d<f32> while T#1 MUST
    // become texture_2d<u32>.
    let mut words = Vec::new();
    words.extend_from_slice(&enc_smem(0x03, 8, 4, 0x40)); // s[8:15] = T#0 (float gather, user_sgpr=4)
    words.extend_from_slice(&enc_smem(0x03, 16, 4, 0x80)); // s[16:23] = T#1 (int gather, user_sgpr=4)
    words.extend_from_slice(&enc_smem(0x02, 24, 6, 0x00)); // s[24:27] = S#0
    // Float-consumed gather4 on T#0
    words.extend_from_slice(&enc_mimg(0x40, 0x1, 1, 0, 4, 8, 24));
    words.extend_from_slice(&enc_mimg(0x40, 0x2, 1, 0, 8, 8, 24));
    words.extend_from_slice(&enc_vop3(0x34B, 12, 256 + 4, 256 + 8, 256 + 5, 0, false, 0));
    // Integer-consumed gather4 on T#1
    words.extend_from_slice(&enc_mimg(0x40, 0x1, 1, 0, 16, 16, 24));
    words.push(enc_vop2(0x16, 20, 16, 128 + 4)); // v_lshrrev_b32 v20, 4, v16
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let mut hints = BTreeMap::new();
    hints.insert((4u32, 0x40u32), MrtOutputType::Uint);
    hints.insert((4u32, 0x80u32), MrtOutputType::Uint);

    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            tex_component_types: hints,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("translation must succeed and pass Naga");

    assert!(
        out.wgsl.contains("texture_2d<f32>"),
        "float-consumed image_gather4 must reject poisoned Uint hint and stay texture_2d<f32>:\n{:?}\n{}",
        out.bindings,
        out.wgsl
    );
    assert!(
        out.wgsl.contains("texture_2d<u32>"),
        "integer-consumed image_gather4 must retain texture_2d<u32>:\n{:?}\n{}",
        out.bindings,
        out.wgsl
    );
    assert!(
        out.wgsl.contains("textureGather(0") && out.wgsl.contains("textureGather(1"),
        "float-consumed gather must emit textureGather(0/1, ...):\n{}",
        out.wgsl
    );
}
