use std::collections::BTreeMap;

use naga::StorageFormat;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::binding_pack::naga_storage_format_to_wgpu_code;
use playgta6_shaders::rdna2_pack::parse_storage_format_hints;
use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, WGPU_STORAGE_FORMAT_RGBA8_UNORM,
    translate_rdna2_to_wgsl,
};

fn enc_sopp(op: u8, simm16: u16) -> u32 {
    (0b1_0111_1111_u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
}

fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b1_0111_1110_u32 << 23)
        | (u32::from(op & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
    (0b1_0111_1101_u32 << 23)
        | (u32::from(sdst) << 16)
        | (u32::from(op) << 8)
        | u32::from(ssrc0)
}

fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b10_u32 << 30)
        | (u32::from(op & 0x7F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_sopk(op: u8, sdst: u8, simm16: u16) -> u32 {
    (0b1011_u32 << 28)
        | (u32::from(op & 0x1F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | u32::from(simm16)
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

fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b011_1111_u32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (u32::from(op & 0x3F) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    enc_vop3_mod(op, vdst, src0, src1, src2, false, 0)
}

fn enc_vop3_mod(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16, clamp: bool, neg: u8) -> [u32; 2] {
    let w0 = (0b110101u32 << 26)
        | (u32::from(op & 0x3FF) << 16)
        | (u32::from(clamp) << 15)
        | u32::from(vdst);
    let w1 = (u32::from(neg & 0x7) << 29)
        | (u32::from(src2 & 0x1FF) << 18)
        | (u32::from(src1 & 0x1FF) << 9)
        | u32::from(src0 & 0x1FF);
    [w0, w1]
}

fn enc_smem(op: u8, sdata: u8, sbase_pair: u8, soffset: u8, offset: i32) -> [u32; 2] {
    let w0 = (0b111101u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase_pair & 0x3F);
    let w1 = (u32::from(soffset & 0x7F) << 25) | ((offset as u32) & 0x001F_FFFF);
    [w0, w1]
}

fn enc_mubuf(op: u8, offset: u16, offen: bool, idxen: bool, vaddr: u8, vdata: u8, srsrc: u8) -> [u32; 2] {
    let w0 = (0b111000u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(idxen) << 13)
        | (u32::from(offen) << 12)
        | u32::from(offset & 0xFFF);
    let w1 = (128u32 << 24)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

#[allow(clippy::too_many_arguments)]
fn enc_mimg(op: u8, dmask: u8, dim: u8, vaddr: u8, vdata: u8, srsrc: u8, ssamp: u8, d16: bool) -> [u32; 2] {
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

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn assert_wgsl_roundtrip_valid(wgsl: &str) {
    let module = naga::front::wgsl::parse_str(wgsl).unwrap_or_else(|err| {
        panic!("WGSL failed Naga parse:\n{}\n\nWGSL:\n{wgsl}", err.emit_to_string(wgsl))
    });
    Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16_IN_FLOAT32)
        .validate(&module)
        .unwrap_or_else(|err| {
            panic!(
                "WGSL failed Naga validation:\n{}\n\nWGSL:\n{wgsl}",
                err.emit_to_string(wgsl)
            )
        });
}

fn has_storage_tex_decl(wgsl: &str, dim_suffix: &str, fmt_name: &str) -> bool {
    wgsl.contains(&format!("texture_storage_{dim_suffix}<{fmt_name},write>"))
        || wgsl.contains(&format!("texture_storage_{dim_suffix}<{fmt_name}, write>"))
}

fn uav_preamble() -> Vec<u32> {
    let mut words = vec![
        enc_sop1(0x03, 20, 4),    // s20 = s4 (descriptor table ptr)
        enc_sop1(0x03, 21, 0x80), // s21 = 0
    ];
    // Load 8-dword T# into s[32:39] (srsrc = 8) from table s[20:21] + 0x20.
    words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, 0x20));
    words
}

fn translate_and_expect_uav(
    words: &[u32],
    storage_tex_formats: BTreeMap<(u32, u32), StorageFormat>,
    expected_fmt: StorageFormat,
    expected_name: &str,
) -> String {
    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            storage_tex_formats,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("shader must translate");
    assert!(out.naga_validated, "expected naga_validated:\n{}", out.wgsl);
    assert_wgsl_roundtrip_valid(&out.wgsl);
    assert!(
        has_storage_tex_decl(&out.wgsl, "2d", expected_name),
        "expected texture_storage_2d<{expected_name}, write>:\n{}",
        out.wgsl
    );
    let uav = out
        .bindings
        .iter()
        .find(|b| b.kind == "storage-texture")
        .expect("expected storage-texture binding");
    assert_eq!(
        uav.storage_format,
        Some(naga_storage_format_to_wgpu_code(expected_fmt)),
        "storage_format code mismatch for {expected_name}"
    );
    out.wgsl
}

#[test]
fn infers_1ch_dmask_0x1_uint_sint_and_float_and_validates() {
    // 1-ch uint via v_add_nc_u32 -> r32uint
    let mut uint_words = uav_preamble();
    uint_words.push(enc_vop2(0x25, 8, 128 + 7, 0)); // v_add_nc_u32 v8, 7, v0
    uint_words.extend_from_slice(&enc_mimg(0x08, 0x1, 1, 0, 8, 8, 0, false));
    uint_words.push(enc_sopp(0x01, 0));
    let wgsl = translate_and_expect_uav(&uint_words, BTreeMap::new(), StorageFormat::R32Uint, "r32uint");
    assert!(wgsl.contains("vec4<u32>("), "WGSL:\n{wgsl}");

    // 1-ch sint via v_cvt_i32_f32 followed by signless v_add_nc_u32 (+1) -> r32sint
    let mut sint_words = uav_preamble();
    sint_words.push(enc_vop1(0x06, 9, 256)); // v_cvt_f32_u32 v9, v0
    sint_words.push(enc_vop1(0x08, 8, 256 + 9)); // v_cvt_i32_f32 v8, v9
    sint_words.push(enc_vop2(0x25, 8, 128 + 1, 8)); // v_add_nc_u32 v8, 1, v8 (preserves Sint)
    sint_words.extend_from_slice(&enc_mimg(0x08, 0x1, 1, 0, 8, 8, 0, false));
    sint_words.push(enc_sopp(0x01, 0));
    let wgsl = translate_and_expect_uav(&sint_words, BTreeMap::new(), StorageFormat::R32Sint, "r32sint");
    assert!(wgsl.contains("vec4<i32>("), "WGSL:\n{wgsl}");

    // 1-ch float via v_cvt_f32_u32 + v_mul_f32 -> r32float
    let mut float_words = uav_preamble();
    float_words.push(enc_vop1(0x06, 8, 256)); // v_cvt_f32_u32 v8, v0
    float_words.push(enc_vop2(0x08, 8, 240, 8)); // v_mul_f32 v8, 0.5, v8
    float_words.extend_from_slice(&enc_mimg(0x08, 0x1, 1, 0, 8, 8, 0, false));
    float_words.push(enc_sopp(0x01, 0));
    let wgsl = translate_and_expect_uav(&float_words, BTreeMap::new(), StorageFormat::R32Float, "r32float");
    assert!(wgsl.contains("vec4<f32>("), "WGSL:\n{wgsl}");
}

#[test]
fn infers_2ch_dmask_0x3_uint_sint_and_float_including_image_store_mip() {
    // 2-ch uint via v_or_b32 / v_lshlrev_b32 -> rg32uint
    let mut uint_words = uav_preamble();
    uint_words.push(enc_vop2(0x1A, 8, 128 + 2, 0)); // v_lshlrev_b32 v8, 2, v0
    uint_words.push(enc_vop2(0x1C, 9, 128 + 1, 1)); // v_or_b32 v9, 1, v1
    uint_words.extend_from_slice(&enc_mimg(0x08, 0x3, 1, 0, 8, 8, 0, false));
    uint_words.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&uint_words, BTreeMap::new(), StorageFormat::Rg32Uint, "rg32uint");

    // 2-ch sint via v_ashrrev_i32 / v_max_i32 -> rg32sint
    let mut sint_words = uav_preamble();
    sint_words.push(enc_vop2(0x18, 8, 128 + 1, 0)); // v_ashrrev_i32 v8, 1, v0
    sint_words.push(enc_vop2(0x12, 9, 194, 1)); // v_max_i32 v9, -2, v1
    sint_words.extend_from_slice(&enc_mimg(0x08, 0x3, 1, 0, 8, 8, 0, false));
    sint_words.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&sint_words, BTreeMap::new(), StorageFormat::Rg32Sint, "rg32sint");

    // 2-ch float via image_store_mip (op=0x09) + v_add_f32 -> rg32float
    let mut float_words = uav_preamble();
    float_words.push(enc_vop1(0x06, 8, 256)); // v_cvt_f32_u32 v8, v0
    float_words.push(enc_vop2(0x03, 9, 242, 8)); // v_add_f32 v9, 1.0, v8
    float_words.extend_from_slice(&enc_mimg(0x09, 0x3, 1, 0, 8, 8, 0, false));
    float_words.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&float_words, BTreeMap::new(), StorageFormat::Rg32Float, "rg32float");
}

#[test]
fn infers_4ch_d16_rgba16_formats_and_keeps_d32_float_ambiguous() {
    // 4-ch d16=true + v_cvt_pkrtz_f16_f32 / v_pack_b32_f16 -> rgba16float
    let mut f16_words = uav_preamble();
    f16_words.push(enc_vop1(0x06, 6, 256)); // v_cvt_f32_u32 v6, v0
    f16_words.push(enc_vop2(0x2F, 8, 256 + 6, 6)); // v_cvt_pkrtz_f16_f32 v8, v6, v6
    f16_words.push(enc_vop1(0x0A, 7, 256 + 6)); // v_cvt_f16_f32 v7, v6
    f16_words.extend_from_slice(&enc_vop3(0x311, 9, 256 + 7, 256 + 7, 0)); // v_pack_b32_f16 v9, v7, v7
    f16_words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 8, 8, 0, true));
    f16_words.push(enc_sopp(0x01, 0));
    let wgsl = translate_and_expect_uav(&f16_words, BTreeMap::new(), StorageFormat::Rgba16Float, "rgba16float");
    assert!(wgsl.contains("unpack2x16float("), "WGSL:\n{wgsl}");

    // 4-ch d16=true + uint -> NEVER statically inferred as rgba16uint; stays rgba8unorm unless hinted!
    let mut u16_words = uav_preamble();
    u16_words.push(enc_vop2(0x25, 8, 128 + 3, 0));
    u16_words.push(enc_vop2(0x1C, 9, 128 + 5, 1));
    u16_words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 8, 8, 0, true));
    u16_words.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&u16_words, BTreeMap::new(), StorageFormat::Rgba8Unorm, "rgba8unorm");
    let mut u16_hint = BTreeMap::new();
    u16_hint.insert((4, 0x20), StorageFormat::Rgba16Uint);
    translate_and_expect_uav(&u16_words, u16_hint, StorageFormat::Rgba16Uint, "rgba16uint");

    // 4-ch d16=true + sint -> NEVER statically inferred as rgba16sint; stays rgba8unorm unless hinted!
    let mut i16_words = uav_preamble();
    i16_words.push(enc_vop1(0x53, 8, 256)); // v_cvt_i16_f16 v8, v0
    i16_words.push(enc_vop1(0x53, 9, 256 + 1));
    i16_words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 8, 8, 0, true));
    i16_words.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&i16_words, BTreeMap::new(), StorageFormat::Rgba8Unorm, "rgba8unorm");
    let mut i16_hint = BTreeMap::new();
    i16_hint.insert((4, 0x20), StorageFormat::Rgba16Sint);
    translate_and_expect_uav(&i16_words, i16_hint, StorageFormat::Rgba16Sint, "rgba16sint");

    // 4-ch d16=false + float -> fallback rgba8unorm (22)
    let mut f32_words = uav_preamble();
    f32_words.push(enc_vop1(0x06, 8, 256));
    f32_words.push(enc_vop2(0x03, 9, 242, 8));
    f32_words.push(enc_vop2(0x08, 10, 240, 8));
    f32_words.push(enc_vop1(0x01, 11, 242));
    f32_words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 8, 8, 0, false));
    f32_words.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&f32_words, BTreeMap::new(), StorageFormat::Rgba8Unorm, "rgba8unorm");

    // 4-ch d16=false + uint -> NEVER statically inferred as rgba32uint; stays rgba8unorm unless hinted!
    let mut u32_words = uav_preamble();
    u32_words.push(enc_vop2(0x25, 8, 128 + 1, 0));
    u32_words.push(enc_vop2(0x1C, 9, 128 + 2, 1));
    u32_words.push(enc_vop2(0x1A, 10, 128 + 3, 0));
    u32_words.push(enc_vop2(0x1B, 11, 128 + 7, 1));
    u32_words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 8, 8, 0, false));
    u32_words.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&u32_words, BTreeMap::new(), StorageFormat::Rgba8Unorm, "rgba8unorm");
    let mut u32_hint = BTreeMap::new();
    u32_hint.insert((4, 0x20), StorageFormat::Rgba32Uint);
    translate_and_expect_uav(&u32_words, u32_hint, StorageFormat::Rgba32Uint, "rgba32uint");
}

#[test]
fn literal_zero_and_float_signbit_idioms_do_not_misclassify_float_as_uint() {
    // 1) Pure literal 0 (`v_mov_b32 v8, 0`) stays ambiguous -> fallback rgba8unorm (never forced uint).
    let mut zero_only = uav_preamble();
    zero_only.push(enc_vop1(0x01, 8, 128)); // v_mov_b32 v8, 0
    zero_only.extend_from_slice(&enc_mimg(0x08, 0x1, 1, 0, 8, 8, 0, false));
    zero_only.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&zero_only, BTreeMap::new(), StorageFormat::Rgba8Unorm, "rgba8unorm");

    // 2) CFG diamond: one branch writes literal `0`, other branch writes `v_add_f32` -> r32float!
    let mut diamond = uav_preamble();
    diamond.push(enc_sopc(0x06, 0, 128)); // s_cmp_eq_u32 s0, 0
    let cbr_idx = diamond.len();
    diamond.push(0); // s_cbranch_scc0 ELSE
    diamond.push(enc_vop1(0x01, 8, 128)); // arm 0: v8 = 0
    let br_idx = diamond.len();
    diamond.push(0); // s_branch JOIN
    let else_idx = diamond.len();
    diamond.push(enc_vop1(0x06, 9, 256)); // arm 1: v9 = f32(v0)
    diamond.push(enc_vop2(0x03, 8, 242, 9)); // v8 = 1.0 + v9
    let join_idx = diamond.len();
    diamond[cbr_idx] = enc_sopp(0x04, ((else_idx as isize - cbr_idx as isize - 1) as i16) as u16);
    diamond[br_idx] = enc_sopp(0x02, ((join_idx as isize - br_idx as isize - 1) as i16) as u16);
    diamond.extend_from_slice(&enc_mimg(0x08, 0x1, 1, 0, 8, 8, 0, false));
    diamond.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&diamond, BTreeMap::new(), StorageFormat::R32Float, "r32float");

    // 3) `v_cndmask_b32 v8, 0, 1.0, vcc` -> r32float (0 is Zero, 1.0 is Float)
    let mut cnd_f = uav_preamble();
    cnd_f.push(enc_vop2(0x00, 8, 128, 9)); // seed v9 = 1.0 first:
    cnd_f.pop();
    cnd_f.push(enc_vop1(0x01, 9, 242)); // v9 = 1.0
    cnd_f.push(enc_vop2(0x01, 8, 128, 9)); // v_cndmask_b32 v8, 0, v9, vcc
    cnd_f.extend_from_slice(&enc_mimg(0x08, 0x1, 1, 0, 8, 8, 0, false));
    cnd_f.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&cnd_f, BTreeMap::new(), StorageFormat::R32Float, "r32float");

    // 4) Float sign-bit idioms: `v_and_b32 v8, 0x7fffffff, vF` (fabs) and `v_xor_b32 v8, 0x80000000, v8` (-f) -> r32float!
    let mut signbit = uav_preamble();
    signbit.push(enc_vop1(0x06, 9, 256)); // v9 = f32(v0)
    signbit.push(enc_vop2(0x1B, 8, 0xFF, 9)); // v_and_b32 v8, 0x7fffffff, v9
    signbit.push(0x7FFF_FFFF);
    signbit.push(enc_vop2(0x1D, 8, 0xFF, 8)); // v_xor_b32 v8, 0x80000000, v8
    signbit.push(0x8000_0000);
    signbit.extend_from_slice(&enc_mimg(0x08, 0x1, 1, 0, 8, 8, 0, false));
    signbit.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&signbit, BTreeMap::new(), StorageFormat::R32Float, "r32float");

    // 5) SGPR float literal propagated via `s_mov_b32 s12, 0x3f800000; v_mov_b32 v8, s12` -> r32float!
    let mut sgpr_lit = uav_preamble();
    sgpr_lit.push(enc_sop1(0x03, 12, 0xFF)); // s_mov_b32 s12, 0x3f800000
    sgpr_lit.push(0x3F80_0000);
    sgpr_lit.push(enc_vop1(0x01, 8, 12)); // v_mov_b32 v8, s12
    sgpr_lit.extend_from_slice(&enc_mimg(0x08, 0x1, 1, 0, 8, 8, 0, false));
    sgpr_lit.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&sgpr_lit, BTreeMap::new(), StorageFormat::R32Float, "r32float");
}

#[test]
fn explicit_storage_format_hints_always_override_static_inference() {
    // Program that statically infers `r32uint` (dmask=0x1, v_add_nc_u32)
    let mut words = uav_preamble();
    words.push(enc_vop2(0x25, 8, 128 + 7, 0));
    words.extend_from_slice(&enc_mimg(0x08, 0x1, 1, 0, 8, 8, 0, false));
    words.push(enc_sopp(0x01, 0));

    // Without hints: static inference -> r32uint
    translate_and_expect_uav(&words, BTreeMap::new(), StorageFormat::R32Uint, "r32uint");

    // With explicit hints: overrides static inference to r32float, r32sint, AND rgba8unorm!
    for (hint_fmt, hint_name) in [
        (StorageFormat::R32Float, "r32float"),
        (StorageFormat::R32Sint, "r32sint"),
        (StorageFormat::Rgba8Unorm, "rgba8unorm"),
    ] {
        let mut hints = BTreeMap::new();
        hints.insert((4, 0x20), hint_fmt);
        translate_and_expect_uav(&words, hints, hint_fmt, hint_name);
    }

    // Also verify sub-32-bit integer hints JSON (`r8uint`, `r16uint`, `rg16uint`, `r16sint`) parse cleanly
    let json = r#"{
      "version": 1,
      "hints": [
        { "hash": "0x0123456789abcdef", "stage": "compute", "group": 0, "binding": 1, "format": "r8uint" },
        { "hash": "0x0123456789abcdef", "stage": "compute", "group": 0, "binding": 2, "format": "r16uint" },
        { "hash": "0x0123456789abcdef", "stage": "compute", "group": 0, "binding": 3, "format": "rg16uint" },
        { "hash": "0x0123456789abcdef", "stage": "compute", "group": 0, "binding": 4, "format": "r8sint" },
        { "hash": "0x0123456789abcdef", "stage": "compute", "group": 0, "binding": 5, "format": "r16sint" },
        { "hash": "0x0123456789abcdef", "stage": "compute", "group": 0, "binding": 6, "format": "rg16sint" }
      ]
    }"#;
    let parsed = parse_storage_format_hints(json).expect("sub-32-bit integer hints must parse");
    let slots = parsed.for_hash(0x0123_4567_89ab_cdef).expect("hash present");
    assert_eq!(slots.get(&(0, 1)), Some(&StorageFormat::R32Uint));
    assert_eq!(slots.get(&(0, 2)), Some(&StorageFormat::R32Uint));
    assert_eq!(slots.get(&(0, 3)), Some(&StorageFormat::Rg32Uint));
    assert_eq!(slots.get(&(0, 4)), Some(&StorageFormat::R32Sint));
    assert_eq!(slots.get(&(0, 5)), Some(&StorageFormat::R32Sint));
    assert_eq!(slots.get(&(0, 6)), Some(&StorageFormat::Rg32Sint));
}

#[test]
fn same_slot_image_load_consumer_resolves_untyped_store_and_conflicts_stay_conservative() {
    // 1) Same UAV slot (s4+0x20) is read with `image_load`, consumed by unambiguous integer ALU
    //    (`v_add_nc_u32`), and written with an untyped `buffer_load_dword` -> resolves `r32uint`!
    let mut words = uav_preamble();
    words.extend_from_slice(&enc_smem(0x02, 40, 10, 0x7D, 0x60)); // buffer V# in s[40:43] (srsrc=10)
    words.extend_from_slice(&enc_mimg(0x00, 0x1, 1, 0, 6, 8, 0, false)); // image_load v6 from same UAV T# (srsrc=8)
    words.push(enc_vop2(0x25, 7, 128 + 3, 6)); // v_add_nc_u32 v7, 3, v6 (consumes v6 as Int)
    words.extend_from_slice(&enc_mubuf(0x0C, 0, false, true, 0, 8, 10)); // buffer_load_dword v8 (Unknown)
    words.extend_from_slice(&enc_mimg(0x08, 0x1, 1, 0, 8, 8, 0, false)); // image_store v8 to UAV T# (srsrc=8)
    words.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&words, BTreeMap::new(), StorageFormat::R32Uint, "r32uint");

    // 1b) Untyped bitwise `v_or_b32` consumer on same-slot `image_load` does NOT infer `r32uint`.
    let mut bit_words = uav_preamble();
    bit_words.extend_from_slice(&enc_smem(0x02, 40, 10, 0x7D, 0x60));
    bit_words.extend_from_slice(&enc_mimg(0x00, 0x1, 1, 0, 6, 8, 0, false));
    bit_words.push(enc_vop2(0x1C, 7, 128 + 3, 6)); // v_or_b32 v7, 3, v6 (ambiguous bit op)
    bit_words.extend_from_slice(&enc_mubuf(0x0C, 0, false, true, 0, 8, 10));
    bit_words.extend_from_slice(&enc_mimg(0x08, 0x1, 1, 0, 8, 8, 0, false));
    bit_words.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&bit_words, BTreeMap::new(), StorageFormat::Rgba8Unorm, "rgba8unorm");

    // 2) Exact 1-vs-1 Float/Uint tie on 1-ch UAV -> conservative fallback rgba8unorm (22)
    let mut tie_words = uav_preamble();
    tie_words.push(enc_vop1(0x06, 8, 256)); // Float
    tie_words.extend_from_slice(&enc_mimg(0x08, 0x1, 1, 0, 8, 8, 0, false));
    tie_words.push(enc_vop2(0x25, 9, 128 + 1, 0)); // Int
    tie_words.extend_from_slice(&enc_mimg(0x08, 0x1, 1, 0, 9, 8, 0, false));
    tie_words.push(enc_sopp(0x01, 0));
    let tie_out = translate_rdna2_to_wgsl(
        &words_to_bytes(&tie_words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("tie translates");
    let tie_uav = tie_out
        .bindings
        .iter()
        .find(|b| b.kind == "storage-texture")
        .expect("storage-texture");
    assert_eq!(tie_uav.storage_format, Some(WGPU_STORAGE_FORMAT_RGBA8_UNORM));

    // 3) 2-Float vs 1-Uint dominance on 1-ch UAV -> deterministic r32float (16)
    let mut dom_words = uav_preamble();
    dom_words.push(enc_vop1(0x06, 8, 256)); // Float
    dom_words.extend_from_slice(&enc_mimg(0x08, 0x1, 1, 0, 8, 8, 0, false));
    dom_words.push(enc_vop2(0x03, 10, 242, 8)); // Float
    dom_words.extend_from_slice(&enc_mimg(0x08, 0x1, 1, 0, 10, 8, 0, false));
    dom_words.push(enc_vop2(0x25, 9, 128 + 1, 0)); // Int
    dom_words.extend_from_slice(&enc_mimg(0x08, 0x1, 1, 0, 9, 8, 0, false));
    dom_words.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&dom_words, BTreeMap::new(), StorageFormat::R32Float, "r32float");
}

#[test]
fn bitwise_pack_f16_pknorm_and_unknown_inputs_never_infer_r32uint() {
    // Helper: run `body` followed by `image_store v8, v[0:1], s[32:39]` with `(dmask, d16)` and
    // assert the storage format is NOT `r32uint` / `rg32uint` / `r32sint` / `rg32sint` (stays
    // `rgba8unorm` fallback).
    let assert_fallback = |label: &str, body: &[u32], dmask: u8, d16: bool| {
        let mut words = uav_preamble();
        words.extend_from_slice(body);
        words.extend_from_slice(&enc_mimg(0x08, dmask, 1, 0, 8, 8, 0, d16));
        words.push(enc_sopp(0x01, 0));
        let wgsl = translate_and_expect_uav(
            &words,
            BTreeMap::new(),
            StorageFormat::Rgba8Unorm,
            "rgba8unorm",
        );
        assert!(
            !wgsl.contains("r32uint") && !wgsl.contains("rg32uint"),
            "{label} must not infer integer UAV:\n{wgsl}"
        );
    };

    // 1) `d16=true` with `dmask=0x1` or `0x3`: explicit f16 half-float packs infer lossless
    //    `rgba16float` (never `r32uint` / `rg32uint`), while integer ALU stays `rgba8unorm`.
    for (label, body, dmask) in [
        (
            "d16=true dmask=0x1 v_cvt_pkrtz_f16_f32",
            vec![
                enc_vop1(0x06, 6, 256),        // v_cvt_f32_u32 v6, v0
                enc_vop2(0x2F, 8, 256 + 6, 6), // v_cvt_pkrtz_f16_f32 v8, v6, v6
            ],
            0x1u8,
        ),
        (
            "d16=true dmask=0x3 v_pack_b32_f16",
            vec![
                enc_vop1(0x06, 6, 256),     // v_cvt_f32_u32 v6, v0
                enc_vop1(0x0A, 7, 256 + 6), // v_cvt_f16_f32 v7, v6
                enc_vop3(0x311, 8, 256 + 7, 256 + 7, 0)[0],
                enc_vop3(0x311, 8, 256 + 7, 256 + 7, 0)[1],
            ],
            0x3u8,
        ),
    ] {
        let mut words = uav_preamble();
        words.extend_from_slice(&body);
        words.extend_from_slice(&enc_mimg(0x08, dmask, 1, 0, 8, 8, 0, true));
        words.push(enc_sopp(0x01, 0));
        let wgsl = translate_and_expect_uav(
            &words,
            BTreeMap::new(),
            StorageFormat::Rgba16Float,
            "rgba16float",
        );
        assert!(
            !wgsl.contains("r32uint") && !wgsl.contains("rg32uint"),
            "{label} must not infer integer UAV:\n{wgsl}"
        );
    }
    assert_fallback(
        "d16=true dmask=0x1 integer ALU",
        &[enc_vop2(0x25, 8, 128 + 3, 0)],
        0x1,
        true,
    );

    // 2) `v_cvt_pknorm_u16_f32` (0x369), `v_cvt_pknorm_i16_f32` (0x368), `v_cvt_pk_u8_f32` (0x15E)
    for (label, op) in [
        ("v_cvt_pknorm_u16_f32", 0x369u16),
        ("v_cvt_pknorm_i16_f32", 0x368u16),
        ("v_cvt_pk_u8_f32", 0x15Eu16),
    ] {
        let mut body = vec![enc_vop1(0x06, 6, 256)];
        body.extend_from_slice(&enc_vop3(op, 8, 256 + 6, 256 + 6, 128));
        assert_fallback(label, &body, 0x1, false);
    }

    // 3) Bitwise / bitfield / unsigned-minmax / shift ops on Float values -> never `r32uint`!
    let f_seed = enc_vop1(0x06, 6, 256); // v6 = f32(v0)
    assert_fallback(
        "v_and_b32 on Float",
        &[f_seed, enc_vop2(0x1B, 8, 256 + 6, 0)],
        0x1,
        false,
    );
    assert_fallback(
        "v_or_b32 on Float",
        &[f_seed, enc_vop2(0x1C, 8, 256 + 6, 0)],
        0x1,
        false,
    );
    let lshl_or_f = enc_vop3(0x36F, 8, 256 + 6, 128 + 11, 256 + 6);
    assert_fallback("v_lshl_or_b32 on Float (shift 11)", &[f_seed, lshl_or_f[0], lshl_or_f[1]], 0x1, false);
    let and_or_f = enc_vop3(0x371, 8, 256 + 6, 256, 256 + 6);
    assert_fallback("v_and_or_b32 on Float", &[f_seed, and_or_f[0], and_or_f[1]], 0x1, false);
    let bfi_f = enc_vop3(0x14A, 8, 256, 256 + 6, 256 + 6);
    assert_fallback("v_bfi_b32 on Float", &[f_seed, bfi_f[0], bfi_f[1]], 0x1, false);
    assert_fallback(
        "v_min_u32 on Float",
        &[f_seed, enc_vop2(0x13, 8, 256 + 6, 0)],
        0x1,
        false,
    );
    assert_fallback(
        "v_max_u32 on Float",
        &[f_seed, enc_vop2(0x14, 8, 256 + 6, 0)],
        0x1,
        false,
    );
    let med3_f = enc_vop3(0x159, 8, 256 + 6, 128, 256);
    assert_fallback("v_med3_u32 on Float", &[f_seed, med3_f[0], med3_f[1]], 0x1, false);
    assert_fallback(
        "v_lshrrev_b32 on Float",
        &[f_seed, enc_vop2(0x16, 8, 128 + 16, 6)],
        0x1,
        false,
    );

    // 4) Bitwise / select / minmax / shift ops on Unknown loaded values -> never `r32uint`!
    let mut load_v6 = Vec::new();
    load_v6.extend_from_slice(&enc_smem(0x02, 40, 10, 0x7D, 0x60)); // buffer V# srsrc=10
    load_v6.extend_from_slice(&enc_mubuf(0x0C, 0, false, true, 0, 6, 10)); // buffer_load_dword v6 (Unknown)
    for (label, extra) in [
        ("v_and_b32 on Unknown", vec![enc_vop2(0x1B, 8, 128 + 7, 6)]),
        ("v_or_b32 on Unknown", vec![enc_vop2(0x1C, 8, 128 + 1, 6)]),
        ("v_cndmask_b32 Unknown vs Uint", vec![enc_vop2(0x01, 8, 256 + 6, 0)]),
        ("v_min_u32 on Unknown", vec![enc_vop2(0x13, 8, 128 + 10, 6)]),
        ("v_lshrrev_b32 on Unknown", vec![enc_vop2(0x16, 8, 128 + 16, 6)]),
        ("v_lshl_or_b32 on Unknown", enc_vop3(0x36F, 8, 256 + 6, 128 + 16, 256 + 6).to_vec()),
        ("v_bfi_b32 on Unknown", enc_vop3(0x14A, 8, 256, 256 + 6, 256 + 6).to_vec()),
    ] {
        let mut body = load_v6.clone();
        body.extend_from_slice(&extra);
        assert_fallback(label, &body, 0x1, false);
    }

    // 5) `s_movk_i32 s12, 0x3c00` (f16 1.0), `v_mov_b32 v8, -1`, `buffer_load_ushort`, `ds_read_u16`
    assert_fallback(
        "s_movk_i32 f16 1.0 (0x3c00)",
        &[enc_sopk(0x00, 12, 0x3C00), enc_vop1(0x01, 8, 12)],
        0x1,
        false,
    );
    assert_fallback("v_mov_b32 -1 (0xFFFF_FFFF)", &[enc_vop1(0x01, 8, 193)], 0x1, false);
    let mut ushort_body = Vec::new();
    ushort_body.extend_from_slice(&enc_smem(0x02, 40, 10, 0x7D, 0x60));
    ushort_body.extend_from_slice(&enc_mubuf(0x0A, 0, false, true, 0, 8, 10)); // buffer_load_ushort
    assert_fallback("buffer_load_ushort (f16 payload)", &ushort_body, 0x1, false);
    assert_fallback(
        "ds_read_u16 (f16 LDS payload)",
        &enc_ds(0x3C, 0, 0, 0, 0, 0, 8),
        0x1,
        false,
    );
}

#[test]
fn clean_integer_arithmetic_on_1ch_d32_still_infers_r32uint() {
    let assert_r32uint = |label: &str, body: &[u32]| {
        let mut words = uav_preamble();
        words.extend_from_slice(body);
        words.extend_from_slice(&enc_mimg(0x08, 0x1, 1, 0, 8, 8, 0, false));
        words.push(enc_sopp(0x01, 0));
        let wgsl = translate_and_expect_uav(
            &words,
            BTreeMap::new(),
            StorageFormat::R32Uint,
            "r32uint",
        );
        assert!(wgsl.contains("vec4<u32>("), "{label}:\n{wgsl}");
    };

    assert_r32uint("v_add_nc_u32", &[enc_vop2(0x25, 8, 128 + 7, 0)]);
    assert_r32uint("v_sub_nc_u32", &[enc_vop2(0x26, 8, 256, 1)]);
    assert_r32uint("v_mul_lo_u32", &enc_vop3(0x169, 8, 256, 128 + 3, 0));
    assert_r32uint("v_mad_u32_u24", &enc_vop3(0x143, 8, 256, 128 + 4, 256 + 1));
    assert_r32uint(
        "v_cvt_u32_f32",
        &[enc_vop1(0x06, 6, 256), enc_vop1(0x07, 8, 256 + 6)],
    );
    assert_r32uint(
        "v_lshlrev_b32 + v_and_b32 bitmask from thread-id v0",
        &[
            enc_vop2(0x1A, 8, 128 + 2, 0),    // v_lshlrev_b32 v8, 2, v0 (v0 is Uint tid)
            enc_vop2(0x1B, 8, 0xFF, 8),       // v_and_b32 v8, 0xFFFF_0000, v8
            0xFFFF_0000,
        ],
    );
    assert_r32uint(
        "v_lshrrev_b32 from thread-id v0",
        &[enc_vop2(0x16, 8, 128 + 3, 0)],
    );
    assert_r32uint(
        "v_mbcnt_lo_u32_b32",
        &enc_vop3(0x365, 8, 193, 128, 0),
    );
}

#[test]
fn splatted_4ch_int_store_infers_r32_while_float_splat_stays_rgba8unorm() {
    // 1) AMD DXC lowers `RWTexture2D<uint>` stores as `v_mov_b32 v9..v11, v8; image_store v[8:11], ..., dmask:0xf`.
    let mut u32_splat = uav_preamble();
    u32_splat.push(enc_vop2(0x25, 8, 128 + 5, 0)); // v_add_nc_u32 v8, 5, v0
    u32_splat.push(enc_vop1(0x01, 9, 256 + 8));    // v_mov_b32 v9, v8
    u32_splat.push(enc_vop1(0x01, 10, 256 + 8));   // v_mov_b32 v10, v8
    u32_splat.push(enc_vop1(0x01, 11, 256 + 8));   // v_mov_b32 v11, v8
    u32_splat.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 8, 8, 0, false));
    u32_splat.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&u32_splat, BTreeMap::new(), StorageFormat::R32Uint, "r32uint");

    // 2) Signed integer splat (`v_cvt_i32_f32` -> splatted v8..v11) infers `r32sint`.
    let mut i32_splat = uav_preamble();
    i32_splat.push(enc_vop1(0x06, 6, 256));        // v_cvt_f32_u32 v6, v0
    i32_splat.push(enc_vop1(0x08, 8, 256 + 6));    // v_cvt_i32_f32 v8, v6
    i32_splat.push(enc_vop1(0x01, 9, 256 + 8));
    i32_splat.push(enc_vop1(0x01, 10, 256 + 8));
    i32_splat.push(enc_vop1(0x01, 11, 256 + 8));
    i32_splat.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 8, 8, 0, false));
    i32_splat.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&i32_splat, BTreeMap::new(), StorageFormat::R32Sint, "r32sint");

    // 3) Float splat (`v_cvt_f32_u32` -> splatted v8..v11) must stay `rgba8unorm` (never forced R32*).
    let mut f32_splat = uav_preamble();
    f32_splat.push(enc_vop1(0x06, 8, 256));        // v_cvt_f32_u32 v8, v0
    f32_splat.push(enc_vop1(0x01, 9, 256 + 8));
    f32_splat.push(enc_vop1(0x01, 10, 256 + 8));
    f32_splat.push(enc_vop1(0x01, 11, 256 + 8));
    f32_splat.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 8, 8, 0, false));
    f32_splat.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&f32_splat, BTreeMap::new(), StorageFormat::Rgba8Unorm, "rgba8unorm");
}

#[test]
fn hdr_rgb_dmask_0x7_and_3d_float_stores_infer_rgba16float() {
    // 1) 3-channel RGB float store (`dmask:0x7`, `d16:false` — e.g. HDR `rg11b10ufloat` bloom/sky)
    // must infer `rgba16float` instead of clamping HDR values > 1.0 to 8-bit `rgba8unorm`.
    let mut rgb_f32 = uav_preamble();
    rgb_f32.push(enc_vop1(0x06, 8, 256)); // v_cvt_f32_u32 v8, v0
    rgb_f32.push(enc_vop1(0x06, 9, 257)); // v_cvt_f32_u32 v9, v1
    rgb_f32.push(enc_vop1(0x06, 10, 258)); // v_cvt_f32_u32 v10, v2
    rgb_f32.extend_from_slice(&enc_mimg(0x08, 0x7, 1, 0, 8, 8, 0, false));
    rgb_f32.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&rgb_f32, BTreeMap::new(), StorageFormat::Rgba16Float, "rgba16float");

    // 2) 3D float volume store (`dim:2` = 3D, `dmask:0xf`, `d16:false` — e.g. 33x33x33 3D LUT /
    // volumetric clouds) must infer `rgba16float` to preserve full HDR range.
    let mut vol_f32 = uav_preamble();
    vol_f32.push(enc_vop1(0x06, 8, 256));
    vol_f32.push(enc_vop1(0x06, 9, 257));
    vol_f32.push(enc_vop1(0x06, 10, 258));
    vol_f32.push(enc_vop1(0x06, 11, 256));
    vol_f32.extend_from_slice(&enc_mimg(0x08, 0xF, 2, 0, 8, 8, 0, false));
    vol_f32.push(enc_sopp(0x01, 0));
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&vol_f32), &Rdna2TranslateOptions::default())
        .expect("3D float UAV should translate");
    assert!(
        out.wgsl.contains("texture_storage_3d<rgba16float,write>")
            || out.wgsl.contains("texture_storage_3d<rgba16float, write>"),
        "expected 3D rgba16float storage texture:\n{}",
        out.wgsl
    );
}

#[test]
fn mixed_d16_and_f32_single_channel_float_stores_infer_r32float() {
    // Mirrors RDNA2 visibility/material-ID depth UAVs (`R16_UNORM_X8_TYPELESS`) that write a
    // `d16=1` sky sentinel (`f16(1.0)`) on one branch and a `d16=0` `f32` normalized material ID
    // (`class_id * (1.0 / 65535.0)`) on another branch to the same `dmask=0x1` UAV slot.
    let mut words = uav_preamble();
    // Store 1: d16=1 single-channel store (v8 = 0x3c00)
    words.push(enc_vop1(0x01, 8, 0xFF)); // v_mov_b32 v8, 0x3c00
    words.push(0x0000_3C00);
    words.extend_from_slice(&enc_mimg(0x08, 0x1, 1, 0, 8, 8, 0, true));
    // Store 2: d16=0 single-channel float store (v9 = f32(v0))
    words.push(enc_vop1(0x06, 9, 256)); // v_cvt_f32_u32 v9, v0
    words.extend_from_slice(&enc_mimg(0x08, 0x1, 1, 0, 9, 8, 0, false));
    words.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&words, BTreeMap::new(), StorageFormat::R32Float, "r32float");
}

#[test]
fn s_mul_i32_by_scc_is_type_preserving_zero_select() {
    // 1) Mirrors `0x74361887d0ae5965`: untyped `image_load` -> `v_readfirstlane_b32 s24, v4` ->
    // `s_mul_i32 s24, s24, src_scc` (branchless `scc ? s24 : 0` on a float depth/distance) ->
    // 1-ch splat `image_store dmask:0xf`. Must NOT false-positive as `r32uint`!
    let mut untyped_splat = uav_preamble();
    untyped_splat.extend_from_slice(&enc_smem(0x03, 16, 4, 0x7C, 0x20)); // s[16:23] SRV
    untyped_splat.extend_from_slice(&enc_mimg(0x00, 0x1, 1, 0, 4, 16, 0, false)); // image_load v4
    untyped_splat.push(enc_vop1(0x02, 24, 256 + 4)); // v_readfirstlane_b32 s24, v4
    untyped_splat.push(enc_sop2(0x26, 24, 24, 0xFD)); // s_mul_i32 s24, s24, src_scc
    untyped_splat.push(enc_vop1(0x01, 8, 24));
    untyped_splat.push(enc_vop1(0x01, 9, 24));
    untyped_splat.push(enc_vop1(0x01, 10, 24));
    untyped_splat.push(enc_vop1(0x01, 11, 24));
    untyped_splat.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 8, 8, 0, false));
    untyped_splat.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&untyped_splat, BTreeMap::new(), StorageFormat::Rgba8Unorm, "rgba8unorm");

    // 2) Known Float value masked with `s_mul_i32 s24, s24, src_scc` preserves Float (not Conflict)
    // and infers `r32float` on a 1-channel `dmask:0x1` store.
    let mut float_mask = uav_preamble();
    float_mask.push(enc_vop1(0x06, 4, 256)); // v_cvt_f32_u32 v4, v0 (Float)
    float_mask.push(enc_vop1(0x02, 24, 256 + 4)); // v_readfirstlane_b32 s24, v4
    float_mask.push(enc_sop2(0x26, 24, 24, 0xFD)); // s_mul_i32 s24, s24, src_scc
    float_mask.push(enc_vop1(0x01, 8, 24));
    float_mask.extend_from_slice(&enc_mimg(0x08, 0x1, 1, 0, 8, 8, 0, false));
    float_mask.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&float_mask, BTreeMap::new(), StorageFormat::R32Float, "r32float");

    // 3) `v_mul_lo_u32 v8, v4, src_scc` similarly preserves Float without producing Conflict.
    let mut vmul_mask = uav_preamble();
    vmul_mask.push(enc_vop1(0x06, 4, 256)); // v_cvt_f32_u32 v4, v0 (Float)
    vmul_mask.extend_from_slice(&enc_vop3(0x169, 8, 256 + 4, 0xFD, 0)); // v_mul_lo_u32 v8, v4, src_scc
    vmul_mask.extend_from_slice(&enc_mimg(0x08, 0x1, 1, 0, 8, 8, 0, false));
    vmul_mask.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&vmul_mask, BTreeMap::new(), StorageFormat::R32Float, "r32float");
}

#[test]
fn cross_block_sw_rgb9e5_pack_splat_infers_r32uint() {
    // Mirrors `0x01374d484f41b57a`: block 1 packs RGB9E5 into v8 via
    // `v_lshl_or_b32(_, 18, _) -> v_lshl_or_b32(_, 9, _) -> v_and_or_b32`, splats v8..v11,
    // emits `image_store dmask:0xf`, and branches to a border-texel block that re-stores v8..v11
    // without repeating the `v_mov_b32` splat. Must still infer `r32uint`.
    let mut words = uav_preamble();
    words.push(enc_vop1(0x06, 4, 256)); // v_cvt_f32_u32 v4, v0 (Float input)
    words.extend_from_slice(&enc_vop3(0x36F, 5, 256 + 4, 128 + 18, 256 + 4)); // v_lshl_or_b32 v5, v4, 18, v4
    words.extend_from_slice(&enc_vop3(0x36F, 6, 256 + 4, 128 + 9, 256 + 5));  // v_lshl_or_b32 v6, v4, 9, v5
    words.extend_from_slice(&enc_vop3(0x371, 8, 128 + 1, 256 + 4, 256 + 6));  // v_and_or_b32 v8, 1, v4, v6
    words.push(enc_vop1(0x01, 9, 256 + 8));
    words.push(enc_vop1(0x01, 10, 256 + 8));
    words.push(enc_vop1(0x01, 11, 256 + 8));
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 8, 8, 0, false));
    // Branch over a second basic block that reuses v8..v11 for a border texel store.
    words.push(enc_sopc(0x00, 2, 128)); // s_cmp_eq_i32 s2, 0
    words.push(enc_sopp(0x04, 2)); // s_cbranch_scc0 +2 (skip 2-word image_store)
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 8, 8, 0, false));
    words.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&words, BTreeMap::new(), StorageFormat::R32Uint, "r32uint");
}

#[test]
fn mixed_d32_uint_splat_and_d16_const_clear_infers_r32uint_while_d16_only_stays_conservative() {
    // Mirrors `0x15f60c5d90b7fed2` (SSR ray-metadata `r16uint` UAV): one branch stores a
    // `d16=false` pure-Uint splatted index (`v8..v11 = v_add_nc_u32`), while an early-out
    // clear path stores a `d16=true` constant sentinel (`v_mov_b32 -1` / `0xFFFF_FFFF`) with
    // `dmask=0xF`. Because at least one store is `d16=false`, every store is a 1-channel splat,
    // and there are zero float/conflict votes, static inference resolves `r32uint` losslessly.
    let mut mixed = uav_preamble();
    mixed.push(enc_sopc(0x06, 0, 128)); // s_cmp_eq_u32 s0, 0
    let cbr_idx = mixed.len();
    mixed.push(0); // s_cbranch_scc0 CLEAR
    // Branch 1: d16=false pure-Uint splat store
    mixed.push(enc_vop2(0x25, 8, 128 + 5, 0)); // v_add_nc_u32 v8, 5, v0
    mixed.push(enc_vop1(0x01, 9, 256 + 8));
    mixed.push(enc_vop1(0x01, 10, 256 + 8));
    mixed.push(enc_vop1(0x01, 11, 256 + 8));
    mixed.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 8, 8, 0, false));
    let br_idx = mixed.len();
    mixed.push(0); // s_branch END
    // Branch 2: d16=true constant splat clear (0xFFFF_FFFF)
    let clear_idx = mixed.len();
    mixed.push(enc_vop1(0x01, 8, 193)); // v_mov_b32 v8, -1
    mixed.push(enc_vop1(0x01, 9, 256 + 8));
    mixed.push(enc_vop1(0x01, 10, 256 + 8));
    mixed.push(enc_vop1(0x01, 11, 256 + 8));
    mixed.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 8, 8, 0, true));
    let end_idx = mixed.len();
    mixed[cbr_idx] = enc_sopp(0x04, ((clear_idx as isize - cbr_idx as isize - 1) as i16) as u16);
    mixed[br_idx] = enc_sopp(0x02, ((end_idx as isize - br_idx as isize - 1) as i16) as u16);
    mixed.push(enc_sopp(0x01, 0));
    let wgsl = translate_and_expect_uav(&mixed, BTreeMap::new(), StorageFormat::R32Uint, "r32uint");
    assert!(wgsl.contains("vec4<u32>("), "WGSL:\n{wgsl}");

    // Pure `d16=true` splat (no `d16=false` store at all) must stay conservative `rgba8unorm`
    // because packed 16-bit splats could be half-float/unorm without a `d16=false` integer witness.
    let mut d16_only = uav_preamble();
    d16_only.push(enc_vop2(0x25, 8, 128 + 5, 0));
    d16_only.push(enc_vop1(0x01, 9, 256 + 8));
    d16_only.push(enc_vop1(0x01, 10, 256 + 8));
    d16_only.push(enc_vop1(0x01, 11, 256 + 8));
    d16_only.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 8, 8, 0, true));
    d16_only.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&d16_only, BTreeMap::new(), StorageFormat::Rgba8Unorm, "rgba8unorm");
}

#[test]
fn hdr_2d_dmask_0xf_unclamped_fma_sub_max_and_rmw_infer_rgba16float() {
    // 1) Unclamped 4-channel float store with `v_fmac_f32` / negated `v_fma_f32` (motion vectors
    //    and HDR lighting outputs) -> `rgba16float` so HDR / signed values are never clamped.
    let mut hdr_fma = uav_preamble();
    hdr_fma.push(enc_vop1(0x06, 8, 256)); // v_cvt_f32_u32 v8, v0
    hdr_fma.push(enc_vop1(0x06, 9, 257)); // v_cvt_f32_u32 v9, v1
    hdr_fma.push(enc_vop2(0x2B, 8, 240, 9)); // v_fmac_f32 v8, 0.5, v9 (unclamped)
    hdr_fma.extend_from_slice(&enc_vop3_mod(0x14B, 9, 256 + 8, 242, 256 + 9, false, 0x1)); // v_fma_f32 v9, -v8, 1.0, v9
    hdr_fma.push(enc_vop2(0x08, 10, 240, 8)); // v_mul_f32 v10, 0.5, v8
    hdr_fma.push(enc_vop1(0x2A, 11, 256 + 9)); // v_rcp_f32 v11, v9
    hdr_fma.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 8, 8, 0, false));
    hdr_fma.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&hdr_fma, BTreeMap::new(), StorageFormat::Rgba16Float, "rgba16float");

    // 2) Same-slot Read-Modify-Write (`image_load dmask=0xF` -> `v_fmac_f32` -> `image_store dmask=0xF`)
    //    targeting an `r16float` / `rgba16float` HDR accumulation UAV -> `rgba16float`.
    let mut rmw_accum = uav_preamble();
    rmw_accum.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 8, 8, 0, false)); // image_load v[8:11]
    rmw_accum.push(enc_vop1(0x06, 12, 256)); // v12 = f32(v0)
    rmw_accum.push(enc_vop2(0x2B, 12, 256 + 8, 12)); // v_fmac_f32 v12, v8, v12
    rmw_accum.push(enc_vop1(0x01, 8, 256 + 12)); // v_mov_b32 v8, v12
    rmw_accum.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 8, 8, 0, false)); // image_store v[8:11]
    rmw_accum.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&rmw_accum, BTreeMap::new(), StorageFormat::Rgba16Float, "rgba16float");

    // 3) Partial same-slot RMW (`image_load dmask=0xE` GBA -> unclamped `v_max_f32` R -> `image_store dmask=0xF`)
    //    -> `rgba16float`.
    let mut rmw_partial = uav_preamble();
    rmw_partial.extend_from_slice(&enc_mimg(0x00, 0xE, 1, 0, 9, 8, 0, false)); // image_load v[9:11]
    rmw_partial.push(enc_vop1(0x06, 12, 256)); // v12 = f32(v0)
    rmw_partial.push(enc_vop2(0x10, 8, 0xFF, 12)); // v_max_f32 v8, 1e-6, v12
    rmw_partial.push(0x3586_37BD);
    rmw_partial.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 8, 8, 0, false)); // image_store v[8:11]
    rmw_partial.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&rmw_partial, BTreeMap::new(), StorageFormat::Rgba16Float, "rgba16float");

    // 4) Negative guard: clamped VOP3 `v_fma_f32 ... clamp` (explicit `[0, 1]` saturation) stays `rgba8unorm`.
    let mut clamped_sdr = uav_preamble();
    clamped_sdr.push(enc_vop1(0x06, 6, 256));
    clamped_sdr.extend_from_slice(&enc_vop3_mod(0x14B, 8, 256 + 6, 240, 240, true, 0));
    clamped_sdr.extend_from_slice(&enc_vop3_mod(0x14B, 9, 256 + 6, 240, 240, true, 0));
    clamped_sdr.extend_from_slice(&enc_vop3_mod(0x14B, 10, 256 + 6, 240, 240, true, 0));
    clamped_sdr.push(enc_vop1(0x01, 11, 242));
    clamped_sdr.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 8, 8, 0, false));
    clamped_sdr.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&clamped_sdr, BTreeMap::new(), StorageFormat::Rgba8Unorm, "rgba8unorm");

    // 5) Negative guard: SDR 8-bit unorm pack multiplying a channel by `1.0 / 255.0` (`0x3B80_8081`)
    //    stays `rgba8unorm` even when other channels use FMA (e.g. sRGB OETF).
    let mut sdr_unorm8 = uav_preamble();
    sdr_unorm8.push(enc_vop1(0x06, 8, 256));
    sdr_unorm8.push(enc_vop2(0x2B, 8, 240, 8)); // v_fmac_f32 v8, 0.5, v8
    sdr_unorm8.push(enc_vop1(0x06, 9, 257));
    sdr_unorm8.push(enc_vop1(0x06, 10, 258));
    sdr_unorm8.push(enc_vop2(0x08, 11, 0xFF, 10)); // v_mul_f32 v11, (1/255), v10
    sdr_unorm8.push(0x3B80_8081);
    sdr_unorm8.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 8, 8, 0, false));
    sdr_unorm8.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&sdr_unorm8, BTreeMap::new(), StorageFormat::Rgba8Unorm, "rgba8unorm");
}

#[test]
fn d16_narrow_1ch_and_2ch_float_and_zero_clear_infer_rgba16float() {
    // 1) `d16=true`, `dmask=0x1` zero-clear (`v_lshrrev_b64 v8, 0, 0`) infers `rgba16float`
    //    and emits Naga-valid `unpack2x16float(` without clamping HDR textures to `rgba8unorm`.
    let mut d16_zero = uav_preamble();
    d16_zero.extend_from_slice(&enc_vop3(0x300, 8, 128, 128, 0)); // v_lshrrev_b64 v8, 0, 0
    d16_zero.extend_from_slice(&enc_mimg(0x08, 0x1, 1, 0, 8, 8, 0, true));
    d16_zero.push(enc_sopp(0x01, 0));
    let wgsl = translate_and_expect_uav(&d16_zero, BTreeMap::new(), StorageFormat::Rgba16Float, "rgba16float");
    assert!(wgsl.contains("unpack2x16float("), "WGSL:\n{wgsl}");

    // 2) Explicit hint still overrides `d16=true, dmask=0x1` zero-clear (e.g. `r16uint` -> `r32uint`).
    let mut r32u_hint = BTreeMap::new();
    r32u_hint.insert((4, 0x20), StorageFormat::R32Uint);
    translate_and_expect_uav(&d16_zero, r32u_hint, StorageFormat::R32Uint, "r32uint");

    // 3) Negative guard: `d16=false`, `dmask=0x1` zero-only store stays conservative `rgba8unorm`.
    let mut d32_zero = uav_preamble();
    d32_zero.extend_from_slice(&enc_vop3(0x300, 8, 128, 128, 0));
    d32_zero.extend_from_slice(&enc_mimg(0x08, 0x1, 1, 0, 8, 8, 0, false));
    d32_zero.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&d32_zero, BTreeMap::new(), StorageFormat::Rgba8Unorm, "rgba8unorm");

    // 4) Negative guard: `d16=true`, `dmask=0x1` with untyped `buffer_load_ushort` stays `rgba8unorm`.
    let mut d16_unk = uav_preamble();
    d16_unk.extend_from_slice(&enc_smem(0x02, 40, 10, 0x7D, 0x60));
    d16_unk.extend_from_slice(&enc_mubuf(0x0A, 0, false, true, 0, 8, 10)); // buffer_load_ushort
    d16_unk.extend_from_slice(&enc_mimg(0x08, 0x1, 1, 0, 8, 8, 0, true));
    d16_unk.push(enc_sopp(0x01, 0));
    translate_and_expect_uav(&d16_unk, BTreeMap::new(), StorageFormat::Rgba8Unorm, "rgba8unorm");
}
