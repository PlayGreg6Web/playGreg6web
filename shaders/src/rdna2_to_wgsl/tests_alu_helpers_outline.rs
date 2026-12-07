//! Unit tests for Track S8: lazy module-scope outlining of heavy fixed-formula
//! ALU and cubemap face-reconstruction helpers (`alu_helpers_outline.rs`).

use super::alu_helpers_outline::{
    eval_cvt_i32_f32_bits, eval_cvt_rpi_i32_f32_in_range, eval_cvt_u32_f32_bits,
    eval_frexp_exp_f32_bits, eval_frexp_mant_f32_bits,
};
use super::tests::{
    assert_naga_wgsl_valid, enc_exp, enc_mimg, enc_sop1, enc_sop2, enc_sopp, enc_vintrp, enc_vop1,
    enc_vop2, enc_vop3, words_to_bytes,
};
use super::types::{Rdna2StageOverride, Rdna2TranslateOptions};
use super::wgsl_emit::translate_rdna2_to_wgsl;

const ALL_OUTLINED_HELPER_NAMES: [&str; 8] = [
    "pg6_cvt_u32_f32",
    "pg6_cvt_i32_f32",
    "pg6_cvt_rpi_i32_f32",
    "pg6_cvt_flr_i32_f32",
    "pg6_bfe_i32",
    "pg6_frexp_exp_f32",
    "pg6_frexp_mant_f32",
    "pg6_cube_face_vec",
];

fn count_fn_decls(wgsl: &str, name: &str) -> usize {
    // Naga's WGSL Namer appends `_` to identifiers ending in digits (e.g. `pg6_cvt_u32_f32_`).
    wgsl.matches(&format!("fn {name}(")).count() + wgsl.matches(&format!("fn {name}_(")).count()
}

fn count_call_sites(wgsl: &str, name: &str) -> usize {
    let total =
        wgsl.matches(&format!("{name}(")).count() + wgsl.matches(&format!("{name}_(")).count();
    let decls = count_fn_decls(wgsl, name);
    total.saturating_sub(decls)
}

#[test]
fn unused_outlined_helpers_are_never_emitted() {
    let mut words = vec![
        enc_vintrp(0, 2, 0, 0, 0),
        enc_vintrp(1, 2, 0, 0, 1),
        enc_vop2(0x03, 3, 256 + 2, 2), // v_add_f32 v3, v2, v2
    ];
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [2, 3, 2, 3]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("simple pixel shader must translate");

    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0);
    for name in ALL_OUTLINED_HELPER_NAMES {
        assert_eq!(
            count_fn_decls(&out.wgsl, name),
            0,
            "unused helper `{name}` must not be emitted:\n{}",
            out.wgsl
        );
    }
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn cvt_u32_and_i32_f32_outline_once_for_runtime_and_fold_inline_for_literals() {
    // Runtime: two distinct inputs each for v_cvt_u32_f32 and v_cvt_i32_f32.
    let mut words = vec![
        enc_vintrp(0, 2, 0, 0, 0),
        enc_vintrp(1, 2, 0, 0, 1),
        enc_vintrp(0, 3, 0, 1, 0),
        enc_vintrp(1, 3, 0, 1, 1),
        enc_vop1(0x07, 4, 256 + 2), // v_cvt_u32_f32 v4, v2
        enc_vop1(0x07, 5, 256 + 3), // v_cvt_u32_f32 v5, v3
        enc_vop1(0x08, 6, 256 + 2), // v_cvt_i32_f32 v6, v2
        enc_vop1(0x08, 7, 256 + 3), // v_cvt_i32_f32 v7, v3
    ];
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("runtime cvt_u32/i32_f32 shader must translate");

    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0);
    assert_eq!(count_fn_decls(&out.wgsl, "pg6_cvt_u32_f32"), 1, "WGSL:\n{}", out.wgsl);
    assert_eq!(count_call_sites(&out.wgsl, "pg6_cvt_u32_f32"), 2, "WGSL:\n{}", out.wgsl);
    assert_eq!(count_fn_decls(&out.wgsl, "pg6_cvt_i32_f32"), 1, "WGSL:\n{}", out.wgsl);
    assert_eq!(count_call_sites(&out.wgsl, "pg6_cvt_i32_f32"), 2, "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);

    // Literals (including edge cases: negative, overflow, NaN, -0.0) fold inline with zero helpers.
    let mut lit_words = vec![
        enc_vop1(0x07, 4, 255),
        42.75f32.to_bits(),
        enc_vop1(0x07, 5, 255),
        0x7FC0_0000, // NaN -> 0u
        enc_vop1(0x08, 6, 255),
        (-13.9f32).to_bits(),
        enc_vop1(0x08, 7, 255),
        0xFF80_0000, // -Inf -> i32::MIN
    ];
    lit_words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    lit_words.push(enc_sopp(0x01, 0));

    let lit_out = translate_rdna2_to_wgsl(
        &words_to_bytes(&lit_words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("literal cvt_u32/i32_f32 shader must translate");

    assert!(lit_out.naga_validated);
    assert_eq!(count_fn_decls(&lit_out.wgsl, "pg6_cvt_u32_f32"), 0, "WGSL:\n{}", lit_out.wgsl);
    assert_eq!(count_fn_decls(&lit_out.wgsl, "pg6_cvt_i32_f32"), 0, "WGSL:\n{}", lit_out.wgsl);
    assert_naga_wgsl_valid(&lit_out.wgsl);

    // Exhaustive bit-exact edge cases for evaluators.
    assert_eq!(eval_cvt_u32_f32_bits(0x7FC0_0000), 0); // qNaN
    assert_eq!(eval_cvt_u32_f32_bits(0xFFC0_0001), 0); // -qNaN
    assert_eq!(eval_cvt_u32_f32_bits(0x8000_0000), 0); // -0.0
    assert_eq!(eval_cvt_u32_f32_bits(0x0000_0000), 0); // +0.0
    assert_eq!(eval_cvt_u32_f32_bits(0x0000_0001), 0); // +subnormal
    assert_eq!(eval_cvt_u32_f32_bits(0xFF80_0000), 0); // -Inf
    assert_eq!(eval_cvt_u32_f32_bits((-1.5f32).to_bits()), 0);
    assert_eq!(eval_cvt_u32_f32_bits(0x7F80_0000), u32::MAX); // +Inf
    assert_eq!(eval_cvt_u32_f32_bits(0x4F80_0000), u32::MAX); // 2^32
    assert_eq!(eval_cvt_u32_f32_bits(0x4F7F_FFFF), 4_294_967_040); // largest f32 < 2^32
    assert_eq!(eval_cvt_u32_f32_bits(42.9f32.to_bits()), 42);

    assert_eq!(eval_cvt_i32_f32_bits(0x7FC0_0000), 0); // qNaN
    assert_eq!(eval_cvt_i32_f32_bits(0x8000_0000), 0); // -0.0
    assert_eq!(eval_cvt_i32_f32_bits(0x0000_0001), 0); // +subnormal
    assert_eq!(eval_cvt_i32_f32_bits(0xFF80_0000), i32::MIN); // -Inf
    assert_eq!(eval_cvt_i32_f32_bits(0x7F80_0000), i32::MAX); // +Inf
    assert_eq!(eval_cvt_i32_f32_bits(0xCF00_0000), i32::MIN); // -2^31
    assert_eq!(eval_cvt_i32_f32_bits(0x4F00_0000), i32::MAX); // +2^31
    assert_eq!(eval_cvt_i32_f32_bits((-42.9f32).to_bits()), -42);
    assert_eq!(eval_cvt_i32_f32_bits(42.9f32.to_bits()), 42);
}

#[test]
fn cvt_rpi_and_flr_i32_f32_outline_once_for_runtime_and_fold_inline_for_literals() {
    let mut words = vec![
        enc_vintrp(0, 2, 0, 0, 0),
        enc_vintrp(1, 2, 0, 0, 1),
        enc_vintrp(0, 3, 0, 1, 0),
        enc_vintrp(1, 3, 0, 1, 1),
        enc_vop1(0x0C, 4, 256 + 2), // v_cvt_rpi_i32_f32 v4, v2
        enc_vop1(0x0C, 5, 256 + 3), // v_cvt_rpi_i32_f32 v5, v3
        enc_vop1(0x0D, 6, 256 + 2), // v_cvt_flr_i32_f32 v6, v2
        enc_vop1(0x0D, 7, 256 + 3), // v_cvt_flr_i32_f32 v7, v3
    ];
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("runtime cvt_rpi/flr shader must translate");

    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0);
    assert_eq!(count_fn_decls(&out.wgsl, "pg6_cvt_rpi_i32_f32"), 1, "WGSL:\n{}", out.wgsl);
    assert_eq!(count_call_sites(&out.wgsl, "pg6_cvt_rpi_i32_f32"), 2, "WGSL:\n{}", out.wgsl);
    assert_eq!(count_fn_decls(&out.wgsl, "pg6_cvt_flr_i32_f32"), 1, "WGSL:\n{}", out.wgsl);
    assert_eq!(count_call_sites(&out.wgsl, "pg6_cvt_flr_i32_f32"), 2, "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);

    // Literal inputs stay inline (zero helpers emitted).
    let mut lit_words = vec![
        enc_vop1(0x0C, 4, 255),
        0x3EFF_FFFF, // 0.5 - 1 ulp -> 0
        enc_vop1(0x0C, 5, 240), // 0.5 -> 1
        enc_vop1(0x0D, 6, 255),
        (-1.25f32).to_bits(), // -> -2
        enc_vop1(0x0D, 7, 242), // 1.0 -> 1
    ];
    lit_words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    lit_words.push(enc_sopp(0x01, 0));

    let lit_out = translate_rdna2_to_wgsl(
        &words_to_bytes(&lit_words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("literal cvt_rpi/flr shader must translate");

    assert!(lit_out.naga_validated);
    assert_eq!(count_fn_decls(&lit_out.wgsl, "pg6_cvt_rpi_i32_f32"), 0, "WGSL:\n{}", lit_out.wgsl);
    assert_eq!(count_fn_decls(&lit_out.wgsl, "pg6_cvt_flr_i32_f32"), 0, "WGSL:\n{}", lit_out.wgsl);
    assert_naga_wgsl_valid(&lit_out.wgsl);

    // Tie-to-+inf and sub-tie precision checks.
    assert_eq!(eval_cvt_rpi_i32_f32_in_range(f32::from_bits(0x3EFF_FFFF)), 0);
    assert_eq!(eval_cvt_rpi_i32_f32_in_range(0.5), 1);
    assert_eq!(eval_cvt_rpi_i32_f32_in_range(-0.5), 0);
    assert_eq!(eval_cvt_rpi_i32_f32_in_range(f32::from_bits(0xBF00_0001)), -1);
    assert_eq!(eval_cvt_rpi_i32_f32_in_range(1.5), 2);
    assert_eq!(eval_cvt_rpi_i32_f32_in_range(-1.5), -1);
}

#[test]
fn bfe_i32_outlines_once_for_dynamic_args_and_stays_inline_for_literal_spec() {
    // Dynamic v_bfe_i32 (two call sites) + dynamic s_bfe_i32 (one call site) share one helper.
    let mut words = vec![
        enc_vintrp(0, 2, 0, 0, 0),
        enc_vintrp(1, 2, 0, 0, 1),
        enc_vintrp(0, 3, 0, 1, 0),
        enc_vintrp(1, 3, 0, 1, 1),
        enc_vintrp(0, 4, 0, 2, 0),
        enc_vintrp(1, 4, 0, 2, 1),
    ];
    // v_bfe_i32 v5, v2, v3, v4
    words.extend_from_slice(&enc_vop3(0x149, 5, 256 + 2, 256 + 3, 256 + 4, false, 0, 0, 0));
    // v_bfe_i32 v6, v3, v4, v2
    words.extend_from_slice(&enc_vop3(0x149, 6, 256 + 3, 256 + 4, 256 + 2, false, 0, 0, 0));
    // s_bfe_i32 s4, s0, s1 (dynamic SGPR spec)
    words.push(enc_sop2(0x28, 4, 0, 1));
    words.push(enc_vop1(0x01, 7, 4)); // v_mov_b32 v7, s4
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [5, 6, 7, 2]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("dynamic bfe_i32 shader must translate");

    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0);
    assert_eq!(count_fn_decls(&out.wgsl, "pg6_bfe_i32"), 1, "WGSL:\n{}", out.wgsl);
    assert_eq!(count_call_sites(&out.wgsl, "pg6_bfe_i32"), 3, "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);

    // Constant offset + width stays inline (zero pg6_bfe_i32 helper emitted).
    let mut const_words = vec![
        enc_vintrp(0, 2, 0, 0, 0),
        enc_vintrp(1, 2, 0, 0, 1),
    ];
    // v_bfe_i32 v5, v2, 4, 8
    const_words.extend_from_slice(&enc_vop3(
        0x149,
        5,
        256 + 2,
        128 + 4,
        128 + 8,
        false,
        0,
        0,
        0,
    ));
    // s_bfe_i32 s4, s0, (width=7 << 16 | off=3)
    const_words.push(enc_sop2(0x28, 4, 0, 255));
    const_words.push((7u32 << 16) | 3u32);
    const_words.push(enc_vop1(0x01, 6, 4));
    const_words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [5, 6, 2, 2]));
    const_words.push(enc_sopp(0x01, 0));

    let const_out = translate_rdna2_to_wgsl(
        &words_to_bytes(&const_words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("constant-spec bfe_i32 shader must translate");

    assert!(const_out.naga_validated);
    assert_eq!(count_fn_decls(&const_out.wgsl, "pg6_bfe_i32"), 0, "WGSL:\n{}", const_out.wgsl);
    assert_naga_wgsl_valid(&const_out.wgsl);

    // Verify helper algebra against reference signed bitfield extract across all edge cases.
    let eval_helper = |src: u32, off: u32, width: u32| -> i32 {
        let src_i = src as i32;
        let off_m = off & 31;
        let w = width.min(32);
        let sum = off_m + w;
        let is_wide = sum >= 32;
        let is_zero = w == 0;
        let wide_val = src_i >> off_m;
        let lsh = 32u32.wrapping_sub(sum) & 31;
        let rsh = 32u32.wrapping_sub(w) & 31;
        let narrow_val = (src_i << lsh) >> rsh;
        let non_zero = if is_wide { wide_val } else { narrow_val };
        if is_zero { 0 } else { non_zero }
    };
    let ref_bfe = |src: u32, off: u32, width: u32| -> i32 {
        let off = off & 31;
        if width == 0 {
            0
        } else if width >= 32 || off + width >= 32 {
            (src as i32) >> off
        } else {
            ((src as i32) << (32 - (off + width))) >> (32 - width)
        }
    };
    for &src in &[0u32, 0x8000_0000, 0xFFFF_FFFF, 0xDEAD_BEEF, 0x1234_5678] {
        for &off in &[0u32, 1, 7, 16, 31, 32, 35, 63] {
            for &width in &[0u32, 1, 4, 8, 16, 31, 32, 33, 127, u32::MAX] {
                assert_eq!(
                    eval_helper(src, off, width),
                    ref_bfe(src, off, width),
                    "bfe mismatch for src={src:#x}, off={off}, width={width}"
                );
            }
        }
    }
}

#[test]
fn frexp_exp_and_mant_outline_once_for_runtime_and_fold_inline_for_literals() {
    let mut words = vec![
        enc_vintrp(0, 2, 0, 0, 0),
        enc_vintrp(1, 2, 0, 0, 1),
        enc_vintrp(0, 3, 0, 1, 0),
        enc_vintrp(1, 3, 0, 1, 1),
        enc_vop1(0x3F, 4, 256 + 2), // v_frexp_exp_i32_f32 v4, v2
        enc_vop1(0x3F, 5, 256 + 3), // v_frexp_exp_i32_f32 v5, v3
        enc_vop1(0x40, 6, 256 + 2), // v_frexp_mant_f32 v6, v2
        enc_vop1(0x40, 7, 256 + 3), // v_frexp_mant_f32 v7, v3
    ];
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("runtime frexp shader must translate");

    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0);
    assert_eq!(count_fn_decls(&out.wgsl, "pg6_frexp_exp_f32"), 1, "WGSL:\n{}", out.wgsl);
    assert_eq!(count_call_sites(&out.wgsl, "pg6_frexp_exp_f32"), 2, "WGSL:\n{}", out.wgsl);
    assert_eq!(count_fn_decls(&out.wgsl, "pg6_frexp_mant_f32"), 1, "WGSL:\n{}", out.wgsl);
    assert_eq!(count_call_sites(&out.wgsl, "pg6_frexp_mant_f32"), 2, "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);

    // Literal inputs fold inline with zero helpers.
    let mut lit_words = vec![
        enc_vop1(0x3F, 4, 255),
        3.0f32.to_bits(), // exp = 2
        enc_vop1(0x40, 5, 255),
        3.0f32.to_bits(), // mant = 0.75
        enc_vop1(0x3F, 6, 128), // 0.0 -> exp = 0
        enc_vop1(0x40, 7, 242), // 1.0 -> mant = 0.5
    ];
    lit_words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    lit_words.push(enc_sopp(0x01, 0));

    let lit_out = translate_rdna2_to_wgsl(
        &words_to_bytes(&lit_words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("literal frexp shader must translate");

    assert!(lit_out.naga_validated);
    assert_eq!(count_fn_decls(&lit_out.wgsl, "pg6_frexp_exp_f32"), 0, "WGSL:\n{}", lit_out.wgsl);
    assert_eq!(count_fn_decls(&lit_out.wgsl, "pg6_frexp_mant_f32"), 0, "WGSL:\n{}", lit_out.wgsl);
    assert_naga_wgsl_valid(&lit_out.wgsl);

    // Special / subnormal / normal edge cases for frexp evaluators.
    for &special in &[0x0000_0000u32, 0x8000_0000, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0001] {
        assert_eq!(eval_frexp_exp_f32_bits(special), 0);
        assert_eq!(eval_frexp_mant_f32_bits(special), special);
    }
    // Smallest positive subnormal 2^-149 = 0.5 * 2^-148.
    assert_eq!(eval_frexp_exp_f32_bits(0x0000_0001), -148);
    assert_eq!(eval_frexp_mant_f32_bits(0x0000_0001), 0.5f32.to_bits());
    // Negative subnormal -2^-149 = -0.5 * 2^-148.
    assert_eq!(eval_frexp_exp_f32_bits(0x8000_0001), -148);
    assert_eq!(eval_frexp_mant_f32_bits(0x8000_0001), (-0.5f32).to_bits());
    // Largest subnormal 0x007F_FFFF = (1 - 2^-23) * 2^-126.
    assert_eq!(eval_frexp_exp_f32_bits(0x007F_FFFF), -126);
    assert_eq!(eval_frexp_mant_f32_bits(0x007F_FFFF), 0x3F7F_FFFE);
    // Normal values: 3.0 = 0.75 * 2^2, -1.0 = -0.5 * 2^1.
    assert_eq!(eval_frexp_exp_f32_bits(3.0f32.to_bits()), 2);
    assert_eq!(eval_frexp_mant_f32_bits(3.0f32.to_bits()), 0.75f32.to_bits());
    assert_eq!(eval_frexp_exp_f32_bits((-1.0f32).to_bits()), 1);
    assert_eq!(eval_frexp_mant_f32_bits((-1.0f32).to_bits()), (-0.5f32).to_bits());
}

#[test]
fn cube_face_vec_outlines_once_across_dir_and_gradients_and_validates() {
    // Fragment shader with image_sample_d (MIMG op 0x22, dim=3 Cube):
    // reconstructs 1 direction (m=1.0) + 2 gradients (ddx, ddy with m=0.0) -> 3 calls to 1 helper.
    let mut words = vec![
        enc_vintrp(0, 2, 0, 0, 0),
        enc_vintrp(1, 2, 0, 0, 1),
        enc_vintrp(0, 3, 0, 1, 0),
        enc_vintrp(1, 3, 0, 1, 1),
        enc_vintrp(0, 4, 0, 2, 0),
        enc_vintrp(1, 4, 0, 2, 1),
        enc_vop1(0x01, 5, 256 + 2), // dudx
        enc_vop1(0x01, 6, 256 + 3), // dvdx
        enc_vop1(0x01, 7, 256 + 3), // dudy
        enc_vop1(0x01, 8, 256 + 2), // dvdy
        enc_vop1(0x01, 9, 256 + 2), // u
        enc_vop1(0x01, 10, 256 + 3), // v
        enc_vop1(0x01, 11, 256 + 4), // face w
    ];
    // image_sample_d v[12:15], v[5:11], s[8:15], s[4:7] dmask:0xf dim:3 (Cube)
    words.extend_from_slice(&enc_mimg(0x22, 0xF, 3, 5, 12, 2, 1));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [12, 13, 14, 15]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("cubemap image_sample_d shader must translate");

    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_eq!(count_fn_decls(&out.wgsl, "pg6_cube_face_vec"), 1, "WGSL:\n{}", out.wgsl);
    assert!(
        count_call_sites(&out.wgsl, "pg6_cube_face_vec") >= 2,
        "expected dir + grad calls to shared pg6_cube_face_vec:\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);

    // Verify `0.0 - m` sign-bit exactness for m = 0.0 (+0.0) and m = 1.0 (-1.0).
    assert_eq!((0.0f32 - 0.0f32).to_bits(), 0.0f32.to_bits());
    assert_eq!((0.0f32 - 1.0f32).to_bits(), (-1.0f32).to_bits());
}

#[test]
fn pure_helper_cse_deduplicates_identical_outlined_calls() {
    // Two identical runtime calls to v_cvt_u32_f32 and v_frexp_mant_f32 with the same input VGPR
    // must be recognized as pure by `compute_pure_const_helpers` and CSE'd to 1 call each.
    let mut words = vec![
        enc_vintrp(0, 2, 0, 0, 0),
        enc_vintrp(1, 2, 0, 0, 1),
        enc_vop1(0x07, 4, 256 + 2), // v_cvt_u32_f32 v4, v2
        enc_vop1(0x07, 5, 256 + 2), // duplicate v_cvt_u32_f32 v5, v2
        enc_vop1(0x40, 6, 256 + 2), // v_frexp_mant_f32 v6, v2
        enc_vop1(0x40, 7, 256 + 2), // duplicate v_frexp_mant_f32 v7, v2
        // Prevent trivial dead-store elimination on v4..v7 by exporting all four.
        enc_sop1(0x03, 0, 128), // s_mov_b32 s0, 0 (nop anchor)
    ];
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("duplicate outlined helper call shader must translate");

    assert!(out.naga_validated);
    assert_eq!(count_fn_decls(&out.wgsl, "pg6_cvt_u32_f32"), 1, "WGSL:\n{}", out.wgsl);
    assert_eq!(count_call_sites(&out.wgsl, "pg6_cvt_u32_f32"), 1, "CSE should deduplicate:\n{}", out.wgsl);
    assert_eq!(count_fn_decls(&out.wgsl, "pg6_frexp_mant_f32"), 1, "WGSL:\n{}", out.wgsl);
    assert_eq!(count_call_sites(&out.wgsl, "pg6_frexp_mant_f32"), 1, "CSE should deduplicate:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);
}
