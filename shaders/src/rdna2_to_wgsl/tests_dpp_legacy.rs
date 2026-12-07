use super::tests::{enc_ds, enc_sopp, enc_vop1, enc_vop2, enc_vop3, words_to_bytes};
use super::{Rdna2StageOverride, Rdna2TranslateOptions, WaveEmulMode, translate_rdna2_to_wgsl};

fn subgroups_compute_opts() -> Rdna2TranslateOptions {
    Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        wave_emul_mode: WaveEmulMode::Subgroups,
        workgroup_size: [64, 1, 1],
        ..Rdna2TranslateOptions::default()
    }
}

fn subgroups_fragment_opts() -> Rdna2TranslateOptions {
    Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Pixel,
        wave_emul_mode: WaveEmulMode::Subgroups,
        ..Rdna2TranslateOptions::default()
    }
}

fn enc_dpp16_word(
    vsrc0: u8,
    dpp_ctrl: u16,
    bound_ctrl: bool,
    row_mask: u8,
    bank_mask: u8,
    s0_abs: bool,
    s0_neg: bool,
) -> u32 {
    u32::from(vsrc0)
        | (u32::from(dpp_ctrl & 0x1FF) << 8)
        | (u32::from(bound_ctrl) << 19)
        | (u32::from(s0_neg) << 20)
        | (u32::from(s0_abs) << 21)
        | (u32::from(bank_mask & 0xF) << 24)
        | (u32::from(row_mask & 0xF) << 28)
}

fn enc_dpp8_word(vsrc0: u8, sel: [u8; 8]) -> u32 {
    let mut w = u32::from(vsrc0);
    for (i, &s) in sel.iter().enumerate() {
        w |= u32::from(s & 7) << (8 + i * 3);
    }
    w
}

#[test]
fn dpp16_quad_perm_and_row_mirror_emit_subgroup_shuffle_in_fragment_and_compute() {
    // Models the exact wave reduction pattern in deferred lighting fragment shaders:
    //   v_min_f32 v1, v1, v1 quad_perm:[1,0,3,2] (0xB1 -> ^ 1)
    //   v_max_f32 v2, v2, v2 quad_perm:[2,3,0,1] (0x4E -> ^ 2)
    //   v_or_b32  v3, v3, v3 row_half_mirror     (0x141 -> ^ 7)
    //   v_or_b32  v3, v3, v3 row_mirror          (0x140 -> ^ 15)
    let words = vec![
        enc_vop2(0x13, 1, 0xFA, 1),
        enc_dpp16_word(1, 0x0B1, false, 0xF, 0xF, false, false),
        enc_vop2(0x14, 2, 0xFA, 2),
        enc_dpp16_word(2, 0x04E, false, 0xF, 0xF, false, false),
        enc_vop2(0x1C, 3, 0xFA, 3),
        enc_dpp16_word(3, 0x141, false, 0xF, 0xF, false, false),
        enc_vop2(0x1C, 3, 0xFA, 3),
        enc_dpp16_word(3, 0x140, false, 0xF, 0xF, false, false),
        enc_ds(0x0D, 0, 0, 0, 1, 0, 0)[0],
        enc_ds(0x0D, 0, 0, 0, 1, 0, 0)[1],
        enc_ds(0x0D, 4, 0, 0, 2, 0, 0)[0],
        enc_ds(0x0D, 4, 0, 0, 2, 0, 0)[1],
        enc_ds(0x0D, 8, 0, 0, 3, 0, 0)[0],
        enc_ds(0x0D, 8, 0, 0, 3, 0, 0)[1],
        enc_sopp(0x01, 0),
    ];

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &subgroups_compute_opts())
        .expect("DPP16 compute reduction must translate and validate");
    assert_eq!(out.unsupported_op_count, 0);
    assert!(
        out.wgsl.contains("enable subgroups;"),
        "expected enable subgroups; in:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("subgroupShuffle("),
        "expected subgroupShuffle in:\n{}",
        out.wgsl
    );
    assert!(out.wgsl.contains("^ 1u") || out.wgsl.contains("^ 1"));
    assert!(out.wgsl.contains("^ 2u") || out.wgsl.contains("^ 2"));
    assert!(out.wgsl.contains("^ 7u") || out.wgsl.contains("^ 7"));
    assert!(out.wgsl.contains("^ 15u") || out.wgsl.contains("^ 15"));
}

#[test]
fn dpp16_row_shift_bound_ctrl_and_row_bank_masks_validate() {
    // ROW_SHL:1 with bound_ctrl=1 (zero OOB), ROW_SHR:2 with bound_ctrl=0 (preserve OOB),
    // ROW_BCAST15 with row_mask=0xA, bank_mask=0xC, plus VOP1 v_mov_b32 with abs/neg.
    let mut words = vec![
        enc_vop2(0x03, 1, 0xFA, 1),
        enc_dpp16_word(1, 0x101, true, 0xF, 0xF, false, false),
        enc_vop2(0x03, 2, 0xFA, 2),
        enc_dpp16_word(2, 0x112, false, 0xF, 0xF, false, false),
        enc_vop1(0x01, 3, 0xFA),
        enc_dpp16_word(2, 0x142, false, 0xA, 0xC, true, true),
        // DPP8 (0xE9) with reversed 8-lane permutation
        enc_vop2(0x1C, 4, 0xE9, 4),
        enc_dpp8_word(4, [7, 6, 5, 4, 3, 2, 1, 0]),
    ];
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 1, 0, 0));
    words.extend_from_slice(&enc_ds(0x0D, 4, 0, 0, 2, 0, 0));
    words.extend_from_slice(&enc_ds(0x0D, 8, 0, 0, 3, 0, 0));
    words.extend_from_slice(&enc_ds(0x0D, 12, 0, 0, 4, 0, 0));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &subgroups_compute_opts())
        .expect("DPP16 shifts/masks and DPP8 must validate");
    assert_eq!(out.unsupported_op_count, 0);
    assert!(out.wgsl.contains("subgroupShuffle("));

    // Also verify Fragment stage with subgroups enabled validates cleanly (no LDS).
    let frag_words = vec![
        enc_vop2(0x13, 1, 0xFA, 1),
        enc_dpp16_word(1, 0x0B1, false, 0xF, 0xF, false, false),
        enc_vop2(0x14, 1, 0xFA, 1),
        enc_dpp16_word(1, 0x140, false, 0xF, 0xF, false, false),
        enc_sopp(0x01, 0),
    ];
    let frag_out = translate_rdna2_to_wgsl(&words_to_bytes(&frag_words), &subgroups_fragment_opts())
        .expect("DPP16 in fragment shader must validate");
    assert_eq!(frag_out.unsupported_op_count, 0);
    assert!(frag_out.wgsl.contains("subgroupShuffle("));
}

#[test]
fn v_fmac_legacy_and_v_mad_legacy_emit_zero_times_inf_guard() {
    // v_fmac_legacy_f32 (VOP2 0x06) and v_mad_legacy_f32 (VOP3 0x140) must guard
    // `a == 0.0 || b == 0.0 -> c` so `0 * Inf + c == c` instead of NaN.
    let mut words = Vec::new();
    words.push(enc_vop2(0x06, 2, 256, 1)); // v_fmac_legacy_f32 v2, v0, v1
    words.extend_from_slice(&enc_vop3(0x140, 3, 256, 257, 258, false, 0, 0, 0)); // v_mad_legacy_f32 v3, v0, v1, v2
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 2, 0, 0));
    words.extend_from_slice(&enc_ds(0x0D, 4, 0, 0, 3, 0, 0));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &Rdna2TranslateOptions::default())
        .expect("legacy FMA/MAD shaders must validate");
    assert_eq!(out.unsupported_op_count, 0);
    let guarded_count = out.wgsl.matches("select(fma(").count();
    assert!(
        guarded_count >= 2,
        "expected >=2 legacy 0*Inf guarded fma selects, got {guarded_count} in:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("== 0f") || out.wgsl.contains("== 0.0"),
        "expected zero equality check in:\n{}",
        out.wgsl
    );
}

#[test]
fn v_mul_legacy_zero_guard_uses_non_short_circuit_or() {
    // Tint turns each WGSL `||` into an `if` plus a `bool` var (#2419); the guard must use `|`.
    let mut words = Vec::new();
    words.push(enc_vop2(0x07, 2, 256, 1)); // v_mul_legacy_f32 v2, v0, v1
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 2, 0, 0));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &Rdna2TranslateOptions::default())
        .expect("legacy MUL shader must validate");
    assert_eq!(out.unsupported_op_count, 0);
    assert!(out.wgsl.contains("== 0f) | ("), "WGSL:\n{}", out.wgsl);
    assert!(!out.wgsl.contains("||") && !out.wgsl.contains("&&"), "WGSL:\n{}", out.wgsl);
}

#[test]
fn v_madk_and_v_fmak_reuse_mandatory_literal_when_src0_is_0xff() {
    // GFX10 allows src0 == 0xFF on mandatory-literal VOP2 opcodes (v_madmk_f32 0x20,
    // v_madak_f32 0x21, v_fmamk_f32 0x2C, v_fmaak_f32 0x2D, v_fmamk_f16 0x37, v_fmaak_f16 0x38)
    // to reuse the trailing 32-bit K literal (e.g., `fma(2047.5, oct, 2047.5)` for octahedral normals).
    let k_2047_5: u32 = 2047.5f32.to_bits(); // 0x44FFF000
    let k_f16_2_0: u32 = 0x4000; // f16(2.0)
    let mut words = Vec::new();
    // v_fmaak_f32 v1, 2047.5, v0, 2047.5  -> fma(2047.5, v0, 2047.5)
    words.push(enc_vop2(0x2D, 1, 0xFF, 0));
    words.push(k_2047_5);
    // v_fmamk_f32 v2, 2047.5, 2047.5, v0  -> fma(2047.5, 2047.5, v0)
    words.push(enc_vop2(0x2C, 2, 0xFF, 0));
    words.push(k_2047_5);
    // v_madak_f32 v3, 2047.5, v0, 2047.5  -> 2047.5 * v0 + 2047.5
    words.push(enc_vop2(0x21, 3, 0xFF, 0));
    words.push(k_2047_5);
    // v_fmaak_f16 v4, 2.0h, v0, 2.0h      -> fma(2.0, v0.lo, 2.0)
    words.push(enc_vop2(0x38, 4, 0xFF, 0));
    words.push(k_f16_2_0);
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 1, 0, 0));
    words.extend_from_slice(&enc_ds(0x0D, 4, 0, 0, 2, 0, 0));
    words.extend_from_slice(&enc_ds(0x0D, 8, 0, 0, 3, 0, 0));
    words.extend_from_slice(&enc_ds(0x0D, 12, 0, 0, 4, 0, 0));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &Rdna2TranslateOptions::default())
        .expect("mandatory-literal VOP2 src0=0xFF must translate and validate");
    assert_eq!(out.unsupported_op_count, 0);
    assert!(
        !out.wgsl.contains("fma(0f,") && !out.wgsl.contains("fma(0.0,"),
        "src0 == 0xFF must read literal K, not 0.0, in:\n{}",
        out.wgsl
    );
    let k_mentions = out.wgsl.matches("2047.5").count();
    assert!(
        k_mentions >= 6,
        "expected >=6 occurrences of 2047.5 (2 per f32 instruction), got {k_mentions} in:\n{}",
        out.wgsl
    );
}
