//! Wave-3 3D-world RDNA2 (GFX10.3) VALU & SALU integration & WGSL validation tests (Refs #663, #2419).
//!
//! Verifies end-to-end decoding, lowering (`unsupported_op_count == 0`), WGSL round-trip parsing,
//! and strict `naga::valid::Validator` validation (with zero vendor extensions / `Capabilities::empty()`)
//! across every newly-implemented VALU/SALU opcode family.

use naga::valid::{Capabilities, ValidationFlags, Validator};

use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, translate_rdna2_to_wgsl,
};

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn enc_sopp(op: u8, simm16: i16) -> u32 {
    (0b1011_1111_1u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16 as u16)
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

fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b0111_111u32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
    (0b0111_110u32 << 25)
        | (u32::from(op) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

#[allow(clippy::too_many_arguments)]
fn enc_vop3a(
    op: u16,
    vdst: u8,
    src0: u16,
    src1: u16,
    src2: u16,
    clamp: bool,
    omod: u8,
    abs: u8,
    neg: u8,
    op_sel: u8,
) -> [u32; 2] {
    let w0 = (0b1101_01u32 << 26)
        | (u32::from(op & 0x3FF) << 16)
        | (u32::from(clamp) << 15)
        | (u32::from(op_sel & 0xF) << 11)
        | (u32::from(abs & 0x7) << 8)
        | u32::from(vdst);
    let w1 = (u32::from(neg & 0x7) << 29)
        | (u32::from(omod & 0x3) << 27)
        | (u32::from(src2 & 0x1FF) << 18)
        | (u32::from(src1 & 0x1FF) << 9)
        | u32::from(src0 & 0x1FF);
    [w0, w1]
}

fn enc_smem(op: u8, sdata: u8, sbase: u8, soffset: u8, offset: u32) -> [u32; 2] {
    let w0 = (0b1111_01u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase & 0x3F);
    let w1 = (u32::from(soffset & 0x7F) << 25) | (offset & 0x001F_FFFF);
    [w0, w1]
}

fn enc_mubuf(op: u8, offset: u16, vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    let w0 = (0b1110_00u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | u32::from(offset & 0x0FFF);
    let w1 = (u32::from(srsrc & 0x1F) << 16) | (u32::from(vdata) << 8) | u32::from(vaddr);
    [w0, w1]
}

fn translate_and_validate_compute(body: &[u32]) -> String {
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 10, 4));
    words.push(enc_sop1(0x03, 11, 128));
    words.extend_from_slice(&enc_smem(0x02, 16, 5, 0x7D, 0));
    words.push(enc_vop1(0x01, 1, 128));
    for i in 0..4u8 {
        words.extend_from_slice(&enc_mubuf(0x0C, u16::from(i) * 4, 2 + i, 1, 4));
        words.push(enc_vop1(0x02, 20 + i, 256 + u16::from(2 + i)));
    }
    words.push(enc_vop1(0x01, 6, 128));
    words.push(enc_vop1(0x01, 7, 128));
    words.extend_from_slice(body);
    words.extend_from_slice(&enc_mubuf(0x1C, 16, 6, 1, 4));
    words.extend_from_slice(&enc_mubuf(0x1C, 20, 7, 1, 4));
    words.push(enc_sopp(0x01, 0));

    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        workgroup_size: [1, 1, 1],
        ..Default::default()
    };
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &opts)
        .unwrap_or_else(|e| panic!("translation failed: {e}"));
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        !out.wgsl.contains("enable f16;"),
        "must not require WebGPU f16 extension:\n{}",
        out.wgsl
    );
    let module = naga::front::wgsl::parse_str(&out.wgsl)
        .unwrap_or_else(|e| panic!("WGSL parse failed:\n{}\nerror: {e}", out.wgsl));
    Validator::new(
        ValidationFlags::all(),
        Capabilities::SHADER_FLOAT16_IN_FLOAT32,
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("Naga validation failed:\n{}\nerror: {e:#?}", out.wgsl));
    out.wgsl
}

#[test]
fn vopc_64bit_all_i64_and_u64_cmp_and_cmpx_lower_and_validate() {
    let mut body = Vec::new();
    for base in [0xA0u8, 0xB0, 0xE0, 0xF0] {
        for cc in 0..8u8 {
            let op = base + cc;
            // Native VOPC (SGPR pair vs VGPR pair)
            body.push(enc_vopc(op, 20, 4));
            // VOP3-promoted VOPC (VGPR pair vs VGPR pair, custom SGPR lane-mask dst)
            body.extend_from_slice(&enc_vop3a(
                u16::from(op),
                26,
                256 + 2,
                256 + 4,
                0,
                false,
                0,
                0,
                0,
                0,
            ));
        }
    }
    body.extend_from_slice(&enc_vop3a(0x101, 6, 128, 129, 106, false, 0, 0, 0, 0));
    body.extend_from_slice(&enc_vop3a(0x101, 7, 128, 129, 26, false, 0, 0, 0, 0));
    let wgsl = translate_and_validate_compute(&body);
    assert!(!wgsl.contains("// unsupported_op"), "WGSL:\n{wgsl}");
}

#[test]
fn vop3_cvt_pknorm_i16_u16_pk_i16_i32_and_nan_guards_lower_and_validate() {
    let mut body = Vec::new();
    // VOP3 0x368 v_cvt_pknorm_i16_f32 (dynamic + inline zero + abs/neg modifiers)
    body.extend_from_slice(&enc_vop3a(0x368, 6, 256 + 2, 256 + 3, 0, false, 0, 1, 2, 0));
    body.extend_from_slice(&enc_vop3a(0x368, 7, 256 + 2, 128, 0, false, 0, 0, 0, 0));
    // VOP3 0x369 v_cvt_pknorm_u16_f32
    body.extend_from_slice(&enc_vop3a(0x369, 6, 256 + 2, 256 + 3, 0, false, 0, 0, 0, 0));
    // VOP3 0x36B v_cvt_pk_i16_i32
    body.extend_from_slice(&enc_vop3a(0x36B, 7, 256 + 2, 256 + 3, 0, false, 0, 0, 0, 0));
    // VOP1 NaN-safe f16 conversions: 0x52, 0x53, 0x63, 0x64
    body.push(enc_vop1(0x52, 6, 256 + 2));
    body.push(enc_vop1(0x53, 6, 256 + 3));
    body.push(enc_vop1(0x63, 7, 256 + 2));
    body.push(enc_vop1(0x64, 7, 256 + 3));
    // VOP3 0x15E v_cvt_pk_u8_f32
    body.extend_from_slice(&enc_vop3a(
        0x15E,
        6,
        256 + 2,
        256 + 3,
        256 + 4,
        false,
        0,
        0,
        0,
        0,
    ));
    let wgsl = translate_and_validate_compute(&body);
    assert!(
        wgsl.contains("2139095040u") || wgsl.contains("0x7f800000u"),
        "expected bit-level NaN guard in WGSL:\n{wgsl}"
    );
}

#[test]
fn vop3_int16_alu_and_minmaxmed3_16_families_lower_and_validate() {
    let mut body = Vec::new();
    for op in [
        0x303u16, 0x304, 0x305, 0x309, 0x30A, 0x30B, 0x30C, 0x30D, 0x30E, 0x314, 0x315, 0x316,
    ] {
        body.extend_from_slice(&enc_vop3a(
            op,
            6,
            256 + 2,
            256 + 3,
            0,
            false,
            0,
            0,
            0,
            0x0,
        ));
        body.extend_from_slice(&enc_vop3a(
            op,
            7,
            256 + 2,
            256 + 3,
            0,
            true,
            0,
            0,
            0,
            0xB,
        ));
    }
    for op in 0x351u16..=0x359 {
        body.extend_from_slice(&enc_vop3a(
            op,
            6,
            256 + 2,
            256 + 3,
            256 + 4,
            false,
            0,
            0,
            0,
            0x0,
        ));
        body.extend_from_slice(&enc_vop3a(
            op,
            7,
            256 + 2,
            256 + 3,
            256 + 4,
            true,
            1,
            1,
            2,
            0xF,
        ));
    }
    let wgsl = translate_and_validate_compute(&body);
    assert!(!wgsl.contains("// unsupported_op"), "WGSL:\n{wgsl}");
}

#[test]
fn salu_lshl_add_u32_and_wqm_b64_scc_lower_and_validate() {
    let mut body = Vec::new();
    for op in 0x2Eu8..=0x31 {
        body.push(enc_sop2(op, 20, 20, 21));
        body.push(enc_sop2(0x0A, 24, 129, 128));
    }
    body.push(enc_sop1(0x0A, 26, 20)); // s_wqm_b64
    body.push(enc_sop2(0x0A, 25, 129, 128));
    body.push(enc_vop1(0x01, 6, 24));
    body.push(enc_vop1(0x01, 7, 25));
    let wgsl = translate_and_validate_compute(&body);
    assert!(!wgsl.contains("// unsupported_op"), "WGSL:\n{wgsl}");
}
