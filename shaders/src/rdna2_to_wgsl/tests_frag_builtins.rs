//! Unit tests for RDNA2 fragment shader built-in input VGPR seeding (`@builtin(position)`,
//! `@builtin(front_facing)`, `@builtin(sample_index)`), `FSSM` `SPI_PS_INPUT_ENA` parsing,
//! `VOP_SDWA` / `VOP_SDWAB` (`src0 == 0xF9`) lowering, and `MIMG a16 == true` packed 16-bit
//! coordinates (`#663`, `#2419`).

use super::*;

#[allow(clippy::too_many_arguments)]
fn enc_sdwa_word(
    src0_raw: u8,
    s0: bool,
    src0_sel: u8,
    src0_sext: bool,
    src0_neg: bool,
    src0_abs: bool,
    src1_sel: u8,
    src1_sext: bool,
    src1_neg: bool,
    src1_abs: bool,
    s1: bool,
    dst_sel: u8,
    dst_unused: u8,
    clamp: bool,
    omod: u8,
) -> u32 {
    u32::from(src0_raw)
        | (u32::from(dst_sel & 0x7) << 8)
        | (u32::from(dst_unused & 0x3) << 11)
        | (u32::from(clamp) << 13)
        | (u32::from(omod & 0x3) << 14)
        | (u32::from(src0_sel & 0x7) << 16)
        | (u32::from(src0_sext) << 19)
        | (u32::from(src0_neg) << 20)
        | (u32::from(src0_abs) << 21)
        | (u32::from(s0) << 23)
        | (u32::from(src1_sel & 0x7) << 24)
        | (u32::from(src1_sext) << 27)
        | (u32::from(src1_neg) << 28)
        | (u32::from(src1_abs) << 29)
        | (u32::from(s1) << 31)
}

#[allow(clippy::too_many_arguments)]
fn enc_sdwab_word(
    src0_raw: u8,
    s0: bool,
    src0_sel: u8,
    src0_sext: bool,
    src0_neg: bool,
    src0_abs: bool,
    src1_sel: u8,
    src1_sext: bool,
    src1_neg: bool,
    src1_abs: bool,
    s1: bool,
    sdst: Option<u8>,
) -> u32 {
    let sd_bits = match sdst {
        Some(sd) => (1u32 << 15) | (u32::from(sd & 0x7F) << 8),
        None => 0,
    };
    u32::from(src0_raw)
        | sd_bits
        | (u32::from(src0_sel & 0x7) << 16)
        | (u32::from(src0_sext) << 19)
        | (u32::from(src0_neg) << 20)
        | (u32::from(src0_abs) << 21)
        | (u32::from(s0) << 23)
        | (u32::from(src1_sel & 0x7) << 24)
        | (u32::from(src1_sext) << 27)
        | (u32::from(src1_neg) << 28)
        | (u32::from(src1_abs) << 29)
        | (u32::from(s1) << 31)
}

#[allow(clippy::too_many_arguments)]
fn enc_mimg_a16(
    op: u8,
    dmask: u8,
    dim: u8,
    a16: bool,
    vaddr: u8,
    vdata: u8,
    srsrc: u8,
    ssamp: u8,
) -> [u32; 2] {
    let [w0, mut w1] = enc_mimg(op, dmask, dim, vaddr, vdata, srsrc, ssamp);
    if a16 {
        w1 |= 1u32 << 30;
    }
    [w0, w1]
}

fn enc_vop3p(op: u8, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    let w0 = (0b110011u32 << 26) | (u32::from(op & 0x7F) << 16) | u32::from(vdst);
    let w1 = (u32::from(src2 & 0x1FF) << 18)
        | (u32::from(src1 & 0x1FF) << 9)
        | u32::from(src0 & 0x1FF);
    [w0, w1]
}

fn build_ps_fssm_blob(ps_inputs: &[(u8, u8, u8)], ps_input_ena: u32) -> Vec<u8> {
    const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
    let mut pl = vec![0u8; 0x300];
    pl[0..8].copy_from_slice(&6u64.to_le_bytes());
    for slot_off in [0x08usize, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
        pl[slot_off..slot_off + 8].copy_from_slice(&ABSENT.to_le_bytes());
    }
    let ps_rec = 0xb0usize;
    pl[0x30..0x38].copy_from_slice(&(ps_rec as u64).to_le_bytes());
    let ext = ps_rec + 0x54;
    for (i, &(sem, mask, attr)) in ps_inputs.iter().enumerate() {
        let off = ext + 0x24 + i * 8;
        pl[off..off + 8].copy_from_slice(&[6, sem, mask, attr, 0, 0, sem, 2]);
    }
    pl[ext + 0x124..ext + 0x128].copy_from_slice(&(ps_inputs.len() as u32).to_le_bytes());
    pl[ext + 0x134..ext + 0x138].copy_from_slice(&ps_input_ena.to_le_bytes());

    let mut out = Vec::with_capacity(16 + pl.len());
    out.extend_from_slice(b"FSSM");
    out.extend_from_slice(&0x101u32.to_le_bytes());
    out.extend_from_slice(&(pl.len() as u64).to_le_bytes());
    out.extend_from_slice(&pl);
    out
}

#[test]
fn fssm_ps_input_ena_0x0302_seeds_pos_x_and_pos_y_from_builtin_position() {
    let blob = build_ps_fssm_blob(&[(0, 0x3, 0)], 0x0302);
    let meta = parse_fssm_stage_metadata(&blob).expect("FSSM blob must parse");
    assert_eq!(meta.ps_input_ena, Some(0x0302));

    // PS with PERSP_CENTER (v0, v1) + POS_X_FLOAT (v2) + POS_Y_FLOAT (v3):
    //   v_interp_p1_f32 v4, v0, attr0.x
    //   v_interp_p2_f32 v4, v1, attr0.x
    //   v_add_f32 v5, v2, v4
    //   v_add_f32 v6, v3, v4
    //   exp mrt0 v5, v6, v4, v4 done vm
    //   s_endpgm
    let mut words = vec![
        enc_vintrp(0, 4, 0, 0, 0),
        enc_vintrp(1, 4, 0, 0, 1),
        enc_vop2(0x03, 5, 256 + 2, 4),
        enc_vop2(0x03, 6, 256 + 3, 4),
    ];
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [5, 6, 4, 4]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            fssm_meta: Some(meta),
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("FSSM PS must translate");

    assert_eq!(out.unsupported_op_count, 0);
    assert!(
        out.wgsl.contains("frag_in: FragIn") && out.wgsl.contains("@builtin(position) frag_pos: vec4<f32>"),
        "expected FragIn arg 0 + standalone @builtin(position) frag_pos:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("frag_pos.x") && out.wgsl.contains("frag_pos.y"),
        "expected frag_pos.x and frag_pos.y seeding v2/v3:\n{}",
        out.wgsl
    );
    assert!(!out.wgsl.contains("@builtin(front_facing)"));
    assert!(!out.wgsl.contains("@builtin(sample_index)"));
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn deferred_rect_list_ps_seeds_pos_fixed_pt_and_lowers_mimg_a16_and_sdwa() {
    // Zero-v_interp deferred rect_list PS:
    //   v1 carries POS_FIXED_PT (packed u16 x in [15:0], u16 y in [31:16])
    //   image_load v[4:7], v1, s[8:15] dmask:0xf dim:1 a16
    //   v_cvt_f32_u32_sdwa v8, v1 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_0
    //   v_cvt_f32_u32_sdwa v9, v1 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1
    //   v_add_f32 v4, v4, v8
    //   v_add_f32 v5, v5, v9
    //   exp mrt0 v4, v5, v6, v7 done vm
    //   s_endpgm
    let mut words = Vec::new();
    words.extend_from_slice(&enc_mimg_a16(0x00, 0xF, 1, true, 1, 4, 2, 0));
    words.push(enc_vop1(0x06, 8, 0xF9));
    words.push(enc_sdwa_word(
        1, false, 4, false, false, false, 6, false, false, false, false, 6, 0, false, 0,
    ));
    words.push(enc_vop1(0x06, 9, 0xF9));
    words.push(enc_sdwa_word(
        1, false, 5, false, false, false, 6, false, false, false, false, 6, 0, false, 0,
    ));
    words.push(enc_vop2(0x03, 4, 256 + 4, 8));
    words.push(enc_vop2(0x03, 5, 256 + 5, 9));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("deferred rect_list PS must translate");

    assert_eq!(out.unsupported_op_count, 0);
    assert!(
        out.wgsl.contains("@builtin(position) frag_pos: vec4<f32>"),
        "expected @builtin(position):\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("textureLoad(")
            && out.wgsl.contains("65535u")
            && out.wgsl.contains(">> 16u"),
        "expected MIMG a16 2D coordinate unpack and SDWA WORD_0/WORD_1 extraction:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("v_2"),
        "MIMG a16 2D load must consume only 1 VGPR (v1), not v2:\n{}",
        out.wgsl
    );
    assert!(!out.wgsl.contains("@builtin(front_facing)"));
    assert!(!out.wgsl.contains("@builtin(sample_index)"));
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn visibility_fs_pattern_seeds_pos_z_and_pos_fixed_pt() {
    // Visibility FS:
    //   v0, v1 = PERSP_CENTER (v_interp)
    //   v2 = POS_Z_FLOAT (v_add_nc_u32 ULP depth bias)
    //   v3 = POS_FIXED_PT (SDWA WORD_0/WORD_1)
    let mut words = vec![
        enc_vintrp(0, 4, 0, 0, 0),
        enc_vintrp(1, 4, 0, 0, 1),
        enc_vop2(0x25, 5, 128 + 1, 2), // v_add_nc_u32 v5, 1, v2 (ULP depth bias)
        enc_vop1(0x06, 6, 0xF9),
        enc_sdwa_word(
            3, false, 4, false, false, false, 6, false, false, false, false, 6, 0, false, 0,
        ),
        enc_vop1(0x06, 7, 0xF9),
        enc_sdwa_word(
            3, false, 5, false, false, false, 6, false, false, false, false, 6, 0, false, 0,
        ),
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
    .expect("visibility FS must translate");

    assert_eq!(out.unsupported_op_count, 0);
    assert!(
        out.wgsl.contains("@builtin(position) frag_pos: vec4<f32>")
            && out.wgsl.contains("frag_pos.z")
            && out.wgsl.contains("frag_pos.x")
            && out.wgsl.contains("frag_pos.y"),
        "expected PosZ + PosFixedPt from frag_pos:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("frag_pos.w"),
        "PosZ must not use frag_pos.w:\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn mesh_fs_pattern_seeds_pos_w_as_reciprocal_of_position_w_and_pos_fixed_pt() {
    // Mesh FS:
    //   v0, v1 = PERSP_CENTER (v_interp)
    //   v2 = POS_W_FLOAT (3x v_mul_f32 scaling ray + v_subrev_f32 with s0)
    //   v3 = POS_FIXED_PT (SDWA WORD_0)
    let mut words = vec![
        enc_vintrp(0, 4, 0, 0, 0),
        enc_vintrp(1, 4, 0, 0, 1),
        enc_vop2(0x05, 5, 0, 2), // v_subrev_f32 v5, s0, v2 (POS_W evidence)
        enc_vop2(0x08, 6, 256 + 4, 2), // v_mul_f32 v6, v4, v2
        enc_vop1(0x06, 7, 0xF9),
        enc_sdwa_word(
            3, false, 4, false, false, false, 6, false, false, false, false, 6, 0, false, 0,
        ),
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
    .expect("mesh FS must translate");

    assert_eq!(out.unsupported_op_count, 0);
    assert!(
        out.wgsl.contains("@builtin(position) frag_pos: vec4<f32>")
            && (out.wgsl.contains("1f / frag_pos.w") || out.wgsl.contains("1.0 / frag_pos.w")),
        "expected Xbox D3D12 POS_W_FLOAT = 1.0 / frag_pos.w:\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn front_face_vopc_and_fma_mix_patterns_seed_front_facing_as_signed_f32() {
    // Pattern 1: v_cmp_lt_f32 vcc, 0, v2 + v_cndmask_b32
    {
        let mut words = vec![
            enc_vintrp(0, 4, 0, 0, 0),
            enc_vintrp(1, 4, 0, 0, 1),
            enc_vopc(0x01, 128, 2),          // v_cmp_lt_f32 vcc, 0, v2
            enc_vop2(0x01, 5, 243, 4),       // v_cndmask_b32 v5, -1.0, v4, vcc
        ];
        words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 4, 5]));
        words.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(
            &words_to_bytes(&words),
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Pixel,
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("FRONT_FACE v_cmp PS must translate");

        assert_eq!(out.unsupported_op_count, 0);
        assert!(
            out.wgsl.contains("@builtin(front_facing) frag_front_facing: bool")
                && (out.wgsl.contains("select(-1f, 1f, frag_front_facing)")
                    || out.wgsl.contains("select(-1.0, 1.0, frag_front_facing)")),
            "expected select(-1.0, 1.0, frag_front_facing):\n{}",
            out.wgsl
        );
        assert!(!out.wgsl.contains("@builtin(position)"));
        assert!(!out.wgsl.contains("@builtin(sample_index)"));
        assert_naga_wgsl_valid(&out.wgsl);
    }

    // Pattern 2: Vop3P v_fma_mix_f32 (0x20) with src2 == 128 (0.0)
    {
        let mut words = vec![
            enc_vintrp(0, 4, 0, 0, 0),
            enc_vintrp(1, 4, 0, 0, 1),
        ];
        words.extend_from_slice(&enc_vop3p(0x20, 5, 256 + 2, 242, 128));
        words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 4, 5]));
        words.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(
            &words_to_bytes(&words),
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Pixel,
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("FRONT_FACE v_fma_mix_f32 PS must translate");

        assert_eq!(out.unsupported_op_count, 0);
        assert!(
            out.wgsl.contains("@builtin(front_facing) frag_front_facing: bool")
                && (out.wgsl.contains("select(-1f, 1f, frag_front_facing)")
                    || out.wgsl.contains("select(-1.0, 1.0, frag_front_facing)")),
            "expected select(-1.0, 1.0, frag_front_facing) for v_fma_mix_f32:\n{}",
            out.wgsl
        );
        assert_naga_wgsl_valid(&out.wgsl);
    }
}

#[test]
fn ancillary_bfe_pattern_seeds_sample_index_in_bits_11_8() {
    // PS reading sample index via v_bfe_u32 v5, v2, 8, 4:
    let mut words = vec![
        enc_vintrp(0, 4, 0, 0, 0),
        enc_vintrp(1, 4, 0, 0, 1),
    ];
    words.extend_from_slice(&enc_vop3(0x148, 5, 256 + 2, 128 + 8, 128 + 4, false, 0, 0, 0));
    words.push(enc_vop1(0x06, 6, 256 + 5)); // v_cvt_f32_u32 v6, v5
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 6, 4, 6]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("ANCILLARY PS must translate");

    assert_eq!(out.unsupported_op_count, 0);
    assert!(
        out.wgsl.contains("@builtin(sample_index) frag_sample_index: u32"),
        "expected @builtin(sample_index):\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("frag_sample_index") && out.wgsl.contains("15u"),
        "expected (frag_sample_index & 0xFu) << 8u seeding:\n{}",
        out.wgsl
    );
    assert!(!out.wgsl.contains("@builtin(position)"));
    assert!(!out.wgsl.contains("@builtin(front_facing)"));
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn plain_fragment_shader_without_builtins_emits_zero_extra_builtin_args() {
    let mut words = vec![
        enc_vintrp(0, 2, 0, 0, 0),
        enc_vintrp(1, 2, 0, 0, 1),
        enc_vintrp(0, 3, 0, 1, 0),
        enc_vintrp(1, 3, 0, 1, 1),
        enc_vop2(0x08, 4, 256 + 2, 3), // v_mul_f32 v4, v2, v3 (both written before read)
    ];
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [2, 3, 4, 4]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("plain PS must translate");

    assert_eq!(out.unsupported_op_count, 0);
    assert!(!out.wgsl.contains("@builtin(position)"));
    assert!(!out.wgsl.contains("@builtin(front_facing)"));
    assert!(!out.wgsl.contains("@builtin(sample_index)"));
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn sdwa_vop1_vop2_vopc_byte_word_sext_and_dst_policies_validate() {
    // Exercises:
    // - VOP1 SDWA BYTE_1 + sext -> dst_sel:WORD_1 dst_unused:PRESERVE
    // - VOP2 SDWA v_add_nc_u32 with src0_sel:WORD_0, src1_sel:WORD_1, dst_sel:WORD_0 dst_unused:SEXT
    // - VOP2 SDWA v_mul_f32 with src0 abs+neg + clamp + omod:*2
    // - VOPC SDWAB v_cmp_gt_u32 s4, v1(WORD_0), v2(WORD_1) with custom sdst=4
    let mut words = vec![
        enc_vop1(0x01, 1, 255),
        0x0002_80FF, // v1 = 0x000280FF
        enc_vop1(0x01, 2, 255),
        0x0003_0005, // v2 = 0x00030005
        // v_mov_b32_sdwa v2, v1 dst_sel:WORD_1 dst_unused:PRESERVE src0_sel:BYTE_1 src0_sext:1
        enc_vop1(0x01, 2, 0xF9),
        enc_sdwa_word(
            1, false, 1, true, false, false, 6, false, false, false, false, 5, 2, false, 0,
        ),
        // v_add_nc_u32_sdwa v3, v1, v2 dst_sel:WORD_0 dst_unused:SEXT src0_sel:WORD_0 src1_sel:WORD_1
        enc_vop2(0x25, 3, 0xF9, 2),
        enc_sdwa_word(
            1, false, 4, false, false, false, 5, false, false, false, false, 4, 1, false, 0,
        ),
        // v_mul_f32_sdwa v4, -|v1|, v2 clamp mul:2 dst_sel:DWORD src0_sel:DWORD src1_sel:DWORD
        enc_vop2(0x08, 4, 0xF9, 2),
        enc_sdwa_word(
            1, false, 6, false, true, true, 6, false, false, false, false, 6, 0, true, 1,
        ),
        // v_cmp_gt_u32_sdwa s4, v1(WORD_0), v2(WORD_1)
        enc_vopc(0xC4, 0xF9, 2),
        enc_sdwab_word(
            1, false, 4, false, false, false, 5, false, false, false, false, Some(4),
        ),
        // v_cndmask_b32_e64 v5, v3, v4, s4
    ];
    words.extend_from_slice(&enc_vop3(0x100, 5, 256 + 3, 256 + 4, 4, false, 0, 0, 0));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [2, 3, 4, 5]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("SDWA VOP1/VOP2/VOPC shader must translate");

    assert_eq!(out.unsupported_op_count, 0);
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn mimg_a16_supports_1d_2d_mip_2d_array_3d_and_image_store() {
    // Compute shader exercising MIMG a16=true across:
    // - image_load_mip 2D (dim=1, op=0x01): v0=(x,y), v1.lo=mip
    // - image_load_mip 2DArray (dim=5, op=0x01): v0=(x,y), v1=(layer, mip)
    // - image_load 3D (dim=2, op=0x00): v0=(x,y), v1.lo=z
    // - image_load 1D (dim=0, op=0x00): v0.lo=x
    // - image_store 2D (dim=1, op=0x08): v0=(x,y)
    let mut words = Vec::new();
    words.extend_from_slice(&enc_mimg_a16(0x01, 0xF, 1, true, 0, 4, 2, 0));
    words.extend_from_slice(&enc_mimg_a16(0x01, 0xF, 5, true, 0, 8, 4, 0));
    words.extend_from_slice(&enc_mimg_a16(0x00, 0xF, 2, true, 0, 12, 6, 0));
    words.extend_from_slice(&enc_mimg_a16(0x00, 0xF, 0, true, 0, 16, 8, 0));
    words.push(enc_vop2(0x03, 4, 256 + 4, 8));
    words.push(enc_vop2(0x03, 4, 256 + 4, 12));
    words.push(enc_vop2(0x03, 4, 256 + 4, 16));
    words.extend_from_slice(&enc_mimg_a16(0x08, 0xF, 1, true, 0, 4, 10, 0));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("MIMG a16 compute shader must translate");

    assert_eq!(out.unsupported_op_count, 0);
    assert!(out.wgsl.contains("textureLoad("));
    assert!(out.wgsl.contains("textureStore("));
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn pos_fixed_pt_via_lshr16_and_mask_ffff_plus_full_3_slot_middle_range() {
    // v0, v1 = v_interp (bary_end = 2)
    // v2 = POS_Z_FLOAT, v3 = POS_W_FLOAT, v4 = FRONT_FACE, v5 = ANCILLARY, v6 = POS_FIXED_PT
    let mut words = vec![
        enc_vintrp(0, 8, 0, 0, 0),
        enc_vintrp(1, 8, 0, 0, 1),
        // Read v2 (PosZ), v3 (PosW), v4 (FrontFace)
        enc_vop2(0x03, 9, 256 + 2, 8),
        enc_vop2(0x08, 10, 256 + 3, 9),
        enc_vopc(0x01, 128, 4),          // v_cmp_lt_f32 vcc, 0, v4
        enc_vop2(0x01, 11, 243, 10),     // v_cndmask_b32 v11, -1.0, v10, vcc
        // v5 = ANCILLARY
    ];
    words.extend_from_slice(&enc_vop3(0x148, 12, 256 + 5, 128 + 8, 128 + 4, false, 0, 0, 0));
    // v6 = POS_FIXED_PT via v_lshrrev_b32(_, 16, v6) + v_and_b32(_, 0xFFFF, v6)
    words.push(enc_vop2(0x16, 13, 128 + 16, 6));
    words.push(enc_vop2(0x1B, 14, 255, 6));
    words.push(0x0000_FFFF);
    words.push(enc_vop2(0x25, 13, 256 + 13, 14));
    words.push(enc_vop2(0x25, 13, 256 + 13, 12));
    words.push(enc_vop1(0x06, 13, 256 + 13));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [9, 10, 11, 13]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("full 5-builtin PS must translate");

    assert_eq!(out.unsupported_op_count, 0);
    assert!(out.wgsl.contains("@builtin(position) frag_pos: vec4<f32>"));
    assert!(out.wgsl.contains("@builtin(front_facing) frag_front_facing: bool"));
    assert!(out.wgsl.contains("@builtin(sample_index) frag_sample_index: u32"));
    assert!(out.wgsl.contains("frag_pos.z"));
    assert!(out.wgsl.contains("1f / frag_pos.w") || out.wgsl.contains("1.0 / frag_pos.w"));
    assert!(
        out.wgsl.contains("select(-1f, 1f, frag_front_facing)")
            || out.wgsl.contains("select(-1.0, 1.0, frag_front_facing)")
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn pos_xy_float_pair_detected_without_pos_fixed_pt() {
    // No PosFixedPt; v0, v1 = v_interp, v2, v3 = PosX, PosY consumed by v_cvt_u32_f32
    let mut words = vec![
        enc_vintrp(0, 4, 0, 0, 0),
        enc_vintrp(1, 4, 0, 0, 1),
        enc_vop1(0x07, 5, 256 + 2), // v_cvt_u32_f32 v5, v2
        enc_vop1(0x07, 6, 256 + 3), // v_cvt_u32_f32 v6, v3
        enc_vop1(0x06, 5, 256 + 5),
        enc_vop1(0x06, 6, 256 + 6),
    ];
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 4]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("PosX/PosY float pair PS must translate");

    assert_eq!(out.unsupported_op_count, 0);
    assert!(
        out.wgsl.contains("@builtin(position) frag_pos: vec4<f32>")
            && out.wgsl.contains("frag_pos.x")
            && out.wgsl.contains("frag_pos.y"),
        "expected PosX/PosY from frag_pos:\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn fssm_ps_input_ena_bit_packing_skips_pull_model_and_filters_unused_slots() {
    // SPI_PS_INPUT_ENA = PERSP_CENTER (bit 1: +2 -> v0,v1)
    //                  | PERSP_PULL_MODEL (bit 3: +3 -> v2,v3,v4)
    //                  | POS_X_FLOAT (bit 8 -> v5, unused!)
    //                  | POS_Z_FLOAT (bit 10 -> v6, unused!)
    //                  | SAMPLE_COVERAGE (bit 14 -> v7)
    //                  | POS_FIXED_PT (bit 15 -> v8, used via SDWA!)
    let ena = (1u32 << 1) | (1u32 << 3) | (1u32 << 8) | (1u32 << 10) | (1u32 << 14) | (1u32 << 15);
    let blob = build_ps_fssm_blob(&[(0, 0x3, 0)], ena);
    let meta = parse_fssm_stage_metadata(&blob).expect("FSSM blob must parse");
    assert_eq!(meta.ps_input_ena, Some(ena));

    let mut words = vec![
        enc_vintrp(0, 9, 0, 0, 0),
        enc_vintrp(1, 9, 0, 0, 1),
        enc_vop1(0x06, 10, 0xF9),
        enc_sdwa_word(
            8, false, 4, false, false, false, 6, false, false, false, false, 6, 0, false, 0,
        ),
    ];
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [9, 10, 9, 10]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            fssm_meta: Some(meta),
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("FSSM PS with pull_model + unused slots must translate");

    assert_eq!(out.unsupported_op_count, 0);
    assert!(out.wgsl.contains("@builtin(position) frag_pos: vec4<f32>"));
    assert!(
        !out.wgsl.contains("frag_pos.z"),
        "unused POS_Z_FLOAT slot v6 must not be seeded:\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn pos_z_add_rcp_and_two_slot_middle_range_disambiguation() {
    // v0, v1 = v_interp, v2 = POS_Z (v_add_f32(v2, s0) -> v_rcp_f32), v3 = FRONT_FACE, v4 = POS_FIXED_PT
    let mut words = vec![
        enc_vintrp(0, 5, 0, 0, 0),
        enc_vintrp(1, 5, 0, 0, 1),
        enc_vop2(0x03, 6, 0, 2),          // v_add_f32 v6, s0, v2
        enc_vop1(0x2A, 6, 256 + 6),       // v_rcp_f32 v6, v6 (linearizes PosZ!)
        enc_vopc(0x01, 128, 3),           // v_cmp_lt_f32 vcc, 0, v3 (FrontFace!)
        enc_vop2(0x01, 7, 243, 6),        // v_cndmask_b32 v7, -1.0, v6, vcc
        enc_vop1(0x06, 8, 0xF9),
        enc_sdwa_word(
            4, false, 4, false, false, false, 6, false, false, false, false, 6, 0, false, 0,
        ),
    ];
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [5, 6, 7, 8]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("2-slot PosZ + FrontFace PS must translate");

    assert_eq!(out.unsupported_op_count, 0);
    assert!(out.wgsl.contains("@builtin(position) frag_pos: vec4<f32>"));
    assert!(out.wgsl.contains("@builtin(front_facing) frag_front_facing: bool"));
    assert!(out.wgsl.contains("frag_pos.z"));
    assert!(!out.wgsl.contains("frag_pos.w"));
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn sdwa_sgpr_source_flags_s0_and_s1_validate() {
    // Exercises SDWA with s0=1 (SGPR s0) and s1=1 (SGPR s1) on VOP2 v_add_nc_u32
    let mut words = vec![
        enc_sop1(0x03, 0, 255),
        0x0004_0002, // s0 = 0x00040002
        enc_sop1(0x03, 1, 255),
        0x0008_0001, // s1 = 0x00080001
        // v_add_nc_u32_sdwa v2, s0(WORD_0), s1(WORD_1)
        enc_vop2(0x25, 2, 0xF9, 1),
        enc_sdwa_word(
            0, true, 4, false, false, false, 5, false, false, false, true, 6, 0, false, 0,
        ),
        enc_vop1(0x06, 2, 256 + 2),
    ];
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [2, 2, 2, 2]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("SDWA s0/s1 SGPR shader must translate");

    assert_eq!(out.unsupported_op_count, 0);
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn stale_fssm_ps_input_ena_falls_back_to_static_pos_fixed_pt_when_live_vgpr_unseeded() {
    // Regression: PSO-specialized native PS reads packed integer coords from `v1` via
    // `image_load v0, v1, s[8:15] dmask:0x7 dim:1 unorm a16`, while paired pre-PSO DXBC FSSM
    // reports `SPI_PS_INPUT_ENA = 0x0302` (PERSP_CENTER v0/v1 + POS_X_FLOAT v2 + POS_Y_FLOAT v3).
    // Path 1 must not leave live-in non-barycentric `v1` unseeded (`0u`).
    let mut words = Vec::new();
    // s_load_dwordx8 s[8:15], s[8:9], 0x40
    words.extend_from_slice(&[0xF40C_0204, 0xFA00_0040]);
    // image_load v0, v1, s[8:15] dmask:0x7 dim:1 unorm a16
    words.extend_from_slice(&[0xF000_1708, 0x4002_0001]);
    // exp mrt0 v0, v1, v2, v2 done vm
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 1, 2, 2]));
    words.push(enc_sopp(0x01, 0));

    let fssm_blob = build_ps_fssm_blob(&[], 0x0302);
    let fssm_meta = parse_fssm_stage_metadata(&fssm_blob).expect("FSSM blob must parse");
    assert_eq!(fssm_meta.ps_input_ena, Some(0x0302));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            fssm_meta: Some(fssm_meta),
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("PSO-specialized a16 PS with stale FSSM must translate");

    assert_eq!(out.unsupported_op_count, 0);
    assert!(
        out.wgsl.contains("@builtin(position) frag_pos: vec4<f32>")
            && out.wgsl.contains("frag_pos.x")
            && out.wgsl.contains("frag_pos.y"),
        "must fall back to static PosFixedPt seeding for live-in v1:\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn stale_fssm_pos_xy_float_overridden_when_binary_unpacks_pos_fixed_pt_and_pos_z() {
    // Regression (#3380): pre-PSO DXBC FSSM reports `SPI_PS_INPUT_ENA = 0x0302`
    // (PERSP_CENTER v0/v1, POS_X_FLOAT v2, POS_Y_FLOAT v3), while the actual PSO-specialized
    // native RDNA2 binary receives `v2 = POS_Z_FLOAT` and `v3 = POS_FIXED_PT` (unpacked via
    // SDWA WORD_0 / WORD_1). Previously `unseeded_live == 0` kept the stale FSSM seeds,
    // turning pixel coords into `bitcast<u32>(frag_pos.y)` (~16k-32k garbage) and depth
    // comparisons into `frag_pos.x` (0..1280).
    let mut words = Vec::new();
    // v_interp_p1_f32 v4, v0, attr0.x; v_interp_p2_f32 v4, v1, attr0.x (barycentrics in v0,v1)
    words.push(enc_vintrp(0, 4, 0, 0, 0));
    words.push(enc_vintrp(1, 4, 0, 0, 1));
    // v_cvt_f32_u32 v5, v3 sdwa(src0_sel=WORD_0=4) -> x = f32(v3 & 0xFFFF)
    words.push(enc_vop1(0x06, 5, 0xF9));
    words.push(3u32 | (4u32 << 16));
    // v_cvt_f32_u32 v6, v3 sdwa(src0_sel=WORD_1=5) -> y = f32(v3 >> 16)
    words.push(enc_vop1(0x06, 6, 0xF9));
    words.push(3u32 | (5u32 << 16));
    // v_add_f32 v2, v2, 0 clamp -> depth clamp on v2 (POS_Z_FLOAT)
    words.extend_from_slice(&enc_vop3(0x103, 2, 256 + 2, 128, 0, true, 0, 0, 0));
    // exp mrt0 v5, v6, v2, v4 done vm
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [5, 6, 2, 4]));
    words.push(enc_sopp(0x01, 0));

    let fssm_blob = build_ps_fssm_blob(&[(0, 0x1, 0)], 0x0302);
    let fssm_meta = parse_fssm_stage_metadata(&fssm_blob).expect("FSSM blob must parse");
    assert_eq!(fssm_meta.ps_input_ena, Some(0x0302));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            fssm_meta: Some(fssm_meta),
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("PSO-specialized PosZ+PosFixedPt PS with stale FSSM must translate");

    assert_eq!(out.unsupported_op_count, 0);
    assert!(
        !out.wgsl.contains("bitcast<u32>(frag_pos.x)")
            && !out.wgsl.contains("bitcast<u32>(frag_pos.y)"),
        "must NEVER bitcast float frag_pos.x/y as packed POS_FIXED_PT:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("frag_pos.z"),
        "v2 must be seeded as frag_pos.z (POS_Z_FLOAT), not frag_pos.x:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("<< 16u") && out.wgsl.contains("& 65535u"),
        "v3 must be seeded as packed POS_FIXED_PT ((u16(x) | (u16(y) << 16u))):\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);
}
