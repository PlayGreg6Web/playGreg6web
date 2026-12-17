use naga::StorageFormat;
use playgta6_shaders::rdna2_to_wgsl::{
    MrtOutputType, Rdna2StageOverride, Rdna2TranslateOptions, WgslBindingSource,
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
    (0b1_0111_1111_u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
}

fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b011_1111_u32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_vop2(op: u8, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
    (u32::from(op & 0x3F) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    let w0 = (0b110101u32 << 26) | (u32::from(op & 0x3FF) << 16) | u32::from(vdst);
    let w1 = (u32::from(src2 & 0x1FF) << 18)
        | (u32::from(src1 & 0x1FF) << 9)
        | u32::from(src0 & 0x1FF);
    [w0, w1]
}

fn enc_smem_load_x8(sdata: u8, sbase_pair: u8, offset: u32) -> [u32; 2] {
    let w0 = (0b111101u32 << 26)
        | (0x03u32 << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase_pair & 0x3F);
    let w1 = (125u32 << 25) | (offset & 0x001F_FFFF);
    [w0, w1]
}

fn enc_smem_load_x4(sdata: u8, sbase_pair: u8, offset: u32) -> [u32; 2] {
    let w0 = (0b111101u32 << 26)
        | (0x02u32 << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase_pair & 0x3F);
    let w1 = (125u32 << 25) | (offset & 0x001F_FFFF);
    [w0, w1]
}

fn enc_mimg(op: u8, dim: u8, dmask: u8, unorm: bool, vdata: u8, vaddr: u8, srsrc: u8, ssamp: u8) -> [u32; 2] {
    let w0 = (0x3Cu32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(unorm) << 13)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3);
    let w1 = (u32::from(ssamp & 0x1F) << 21)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

const S_ENDPGM: u32 = 0xBF81_0000;

#[test]
fn hinted_uint_rejected_when_image_sample_3d_consumed_only_as_v_fmac_f32_vdst() {
    // Models volumetric fog/cloud raymarchers sampling a 3D RGB9E5 float-twin volume via
    // `image_sample_lz v[8:10], v[0:2], s[40:47], s[48:51] dmask:0x7 dim:2` and immediately
    // consuming `v8..v10` ONLY as the implicit accumulator `vdst` of `v_fmac_f32` (op 0x2B).
    // A stale `uint` sample-type hint must be rejected so the shader keeps `texture_3d<f32>`
    // with `textureSampleLevel` instead of `texture_3d<u32>` + `bitcast<vec4<f32>>(textureLoad)`.
    let smem_t = enc_smem_load_x8(40, 2, 0x40); // s[40:47] from s[4:5] + 0x40
    let smem_s = enc_smem_load_x4(48, 2, 0x80); // s[48:51] from s[4:5] + 0x80
    let sample_3d = enc_mimg(0x27, 2, 0x7, false, 8, 0, 10, 12); // image_sample_lz dim:2 dmask:0x7
    let fmac_r = enc_vop2(0x2B, 8, 5, 256 + 4); // v_fmac_f32 v8, v4, v5
    let fmac_g = enc_vop2(0x2B, 9, 5, 256 + 4); // v_fmac_f32 v9, v4, v5
    let fmac_b = enc_vop2(0x2B, 10, 5, 256 + 4); // v_fmac_f32 v10, v4, v5
    let smem_uav = enc_smem_load_x8(56, 2, 0xC0); // s[56:63] storage texture
    let store_out = enc_mimg(0x08, 1, 0x7, true, 8, 0, 14, 0); // image_store v[8:10]
    let bytes = words_to_bytes(&[
        smem_t[0], smem_t[1], smem_s[0], smem_s[1], smem_uav[0], smem_uav[1],
        sample_3d[0], sample_3d[1], fmac_r, fmac_g, fmac_b,
        store_out[0], store_out[1], S_ENDPGM,
    ]);

    let mut opts = Rdna2TranslateOptions::default();
    opts.stage = Rdna2StageOverride::Compute;
    opts.tex_component_types.insert((4, 0x40), MrtOutputType::Uint);

    let out = translate_rdna2_to_wgsl(&bytes, &opts).expect("translate");
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    let tex = out
        .bindings
        .iter()
        .find(|b| b.kind == "texture_3d")
        .expect("texture_3d binding");
    assert_eq!(
        tex.source,
        Some(WgslBindingSource::Table { user_sgpr: 4, table_byte_offset: 0x40 })
    );
    assert!(
        out.wgsl.contains("texture_3d<f32>"),
        "v_fmac_f32 vdst accumulator must reject stale uint hint on 3D RGB9E5 sample:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("textureSampleLevel("),
        "expected hardware textureSampleLevel:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("texture_3d<u32>"),
        "stale uint hint leaked into WGSL:\n{}",
        out.wgsl
    );
}

#[test]
fn hinted_uint_rejected_for_vop3_promoted_and_f16_accumulating_vdst_ops() {
    // Verify VOP3-promoted `v_fmac_f32` (0x12B) as well as VOP2 `v_fmac_f16` (0x36),
    // `v_pk_fmac_f16` (0x3C), and `v_dot2c_f32_f16` (0x02) all record float evidence when
    // the sampled VGPR appears solely in `vdst`.
    let cases: &[(&str, Vec<u32>)] = &[
        ("vop3_v_fmac_f32", enc_vop3(0x12B, 8, 256 + 4, 256 + 5, 0).to_vec()),
        ("vop2_v_fmac_f16", vec![enc_vop2(0x36, 8, 5, 256 + 4)]),
        ("vop2_v_pk_fmac_f16", vec![enc_vop2(0x3C, 8, 5, 256 + 4)]),
        ("vop2_v_dot2c_f32_f16", vec![enc_vop2(0x02, 8, 5, 256 + 4)]),
    ];
    for (label, accum_words) in cases {
        let smem_t = enc_smem_load_x8(40, 2, 0x40);
        let smem_s = enc_smem_load_x4(48, 2, 0x80);
        let sample_2d = enc_mimg(0x27, 1, 0x1, false, 8, 0, 10, 12);
        let mut words = vec![
            smem_t[0], smem_t[1], smem_s[0], smem_s[1], sample_2d[0], sample_2d[1],
        ];
        words.extend_from_slice(accum_words);
        words.push(S_ENDPGM);
        let bytes = words_to_bytes(&words);

        let mut opts = Rdna2TranslateOptions::default();
        opts.stage = Rdna2StageOverride::Compute;
        opts.tex_component_types.insert((4, 0x40), MrtOutputType::Uint);
        let out = translate_rdna2_to_wgsl(&bytes, &opts).expect(label);
        assert!(out.naga_validated, "{label} WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("texture_2d<f32>"),
            "{label} must reject stale uint hint via vdst float accumulator:\n{}",
            out.wgsl
        );
    }
}

#[test]
fn load_only_int_srv_inferred_from_v_dot4c_i32_i8_vdst_accumulator() {
    // Integer accumulator `v_dot4c_i32_i8` (op 0x0D) reading a loaded VGPR solely via `vdst`
    // must record signed-integer evidence and infer `texture_2d<i32>` without false float evidence.
    let smem_t = enc_smem_load_x8(40, 2, 0x40);
    let load_2d = enc_mimg(0x00, 1, 0x1, true, 8, 0, 10, 0); // image_load v8
    let dot4c = enc_vop2(0x0D, 8, 5, 256 + 4); // v_dot4c_i32_i8 v8, v4, v5
    let bytes = words_to_bytes(&[
        smem_t[0], smem_t[1], load_2d[0], load_2d[1], dot4c, S_ENDPGM,
    ]);

    let mut opts = Rdna2TranslateOptions::default();
    opts.stage = Rdna2StageOverride::Compute;
    let out = translate_rdna2_to_wgsl(&bytes, &opts).expect("translate");
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("texture_2d<i32>"),
        "v_dot4c_i32_i8 vdst accumulator should infer texture_2d<i32>:\n{}",
        out.wgsl
    );
}

#[test]
fn hinted_uint_rejected_when_image_sample_consumed_via_dpp16_src0() {
    // `v_add_f32 v12, dpp16(v8), v4` reads sampled VGPR `v8` only through the DPP16 `src0`
    // extension dword (`w1 & 0xFF == 8`). The stale `uint` hint must still be rejected.
    let smem_t = enc_smem_load_x8(40, 2, 0x40);
    let smem_s = enc_smem_load_x4(48, 2, 0x80);
    let sample_2d = enc_mimg(0x27, 1, 0x1, false, 8, 0, 10, 12);
    let dpp_add_w0 = enc_vop2(0x03, 12, 4, 0xFA); // v_add_f32 v12, dpp16, v4
    let dpp_add_w1 = (0xFu32 << 28) | (0xFu32 << 24) | (0x0101u32 << 8) | 8u32; // quad_perm src0=v8
    let bytes = words_to_bytes(&[
        smem_t[0], smem_t[1], smem_s[0], smem_s[1],
        sample_2d[0], sample_2d[1], dpp_add_w0, dpp_add_w1, S_ENDPGM,
    ]);

    let mut opts = Rdna2TranslateOptions::default();
    opts.stage = Rdna2StageOverride::Compute;
    opts.tex_component_types.insert((4, 0x40), MrtOutputType::Uint);
    let out = translate_rdna2_to_wgsl(&bytes, &opts).expect("translate");
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("texture_2d<f32>"),
        "DPP16 src0 float use must reject stale uint hint:\n{}",
        out.wgsl
    );
}

#[test]
fn storage_format_load_fallback_tracks_v_fmac_f32_vdst() {
    // Untyped copy `image_load v8 -> image_store v8` on the same storage slot has zero direct
    // scalar-class evidence on the store; the same-slot `image_load` consumer fallback must
    // see `v_fmac_f32 v8, v4, v5` reading `v8` as a float accumulator and infer `r32float`.
    let smem_uav = enc_smem_load_x8(40, 2, 0x40);
    let load_uav = enc_mimg(0x00, 1, 0x1, true, 8, 0, 10, 0); // image_load v8
    let mov_copy = enc_vop1(0x01, 9, 256 + 8); // v_mov_b32 v9, v8 (untyped copy for store)
    let fmac_use = enc_vop2(0x2B, 8, 5, 256 + 4); // v_fmac_f32 v8, v4, v5 (float consumer via vdst)
    let store_uav = enc_mimg(0x08, 1, 0x1, true, 9, 0, 10, 0); // image_store v9 (untyped)
    let bytes = words_to_bytes(&[
        smem_uav[0], smem_uav[1], load_uav[0], load_uav[1], mov_copy, fmac_use,
        store_uav[0], store_uav[1], S_ENDPGM,
    ]);

    let mut opts = Rdna2TranslateOptions::default();
    opts.stage = Rdna2StageOverride::Compute;
    let out = translate_rdna2_to_wgsl(&bytes, &opts).expect("translate");
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("texture_storage_2d<r32float,write>")
            || out.wgsl.contains("texture_storage_2d<r32float, write>"),
        "expected storage load-consumer fallback to infer r32float via v_fmac_f32 vdst:\n{}",
        out.wgsl
    );
    let st_fmt = out
        .bindings
        .iter()
        .find(|b| b.kind == "storage-texture")
        .and_then(|b| b.storage_format);
    assert_eq!(
        st_fmt,
        Some(playgta6_shaders::binding_pack::naga_storage_format_to_wgpu_code(
            StorageFormat::R32Float
        ))
    );
}

#[test]
fn hinted_uint_rejected_across_deep_cfg_beyond_32_blocks() {
    // 40 unconditional branch blocks between `image_sample_lz` and its first `v_mul_f32`
    // consumer exceed the old `MAX_BLOCKS_PER_LOAD = 32` budget; the updated budget must still
    // reach the float consumer and reject the stale `uint` hint.
    let smem_t = enc_smem_load_x8(40, 2, 0x40);
    let smem_s = enc_smem_load_x4(48, 2, 0x80);
    let sample_2d = enc_mimg(0x27, 1, 0x1, false, 8, 0, 10, 12);
    let mut words = vec![
        smem_t[0], smem_t[1], smem_s[0], smem_s[1], sample_2d[0], sample_2d[1],
    ];
    for _ in 0..40 {
        words.push(enc_sopp(0x02, 0)); // s_branch +0 (creates a new CFG block boundary)
        words.push(enc_sopp(0x00, 0)); // s_nop 0
    }
    words.push(enc_vop2(0x08, 8, 8, 256 + 8)); // v_mul_f32 v8, v8, v8
    words.push(S_ENDPGM);
    let bytes = words_to_bytes(&words);

    let mut opts = Rdna2TranslateOptions::default();
    opts.stage = Rdna2StageOverride::Compute;
    opts.tex_component_types.insert((4, 0x40), MrtOutputType::Uint);
    let out = translate_rdna2_to_wgsl(&bytes, &opts).expect("translate");
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("texture_2d<f32>"),
        "deep CFG (>32 blocks) must still reject stale uint hint on float-consumed sample:\n{}",
        out.wgsl
    );
}
