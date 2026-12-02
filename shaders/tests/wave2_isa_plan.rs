//! Wave-2 RDNA2 shader decoder, ISA-helper, and planner integration tests (Refs #663, #2419):
//! - `VOP3 0x373` (`v_mad_u32_u16`) `src2` `ReadKind::Uint` + register planning
//! - Signed vs unsigned DS min/max atomics (`0x05`/`0x06`/`0x25`/`0x26` vs `0x07`/`0x08`/`0x27`/`0x28`)
//! - Remaining GFX10.3 DS opcodes (`0x4E`, `0x4F`, `0x3E`, `0x3F`, `0x77`, `0x78`, `0xA0..=0xA7`, `0xB0`, `0xB1`)
//! - Vertex `MUBUF` `buffer_store_dwordx3` (`0x1F`) & `MTBUF` store storage-buffer planning

use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::rdna2::decode_program;
use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, translate_rdna2_to_wgsl,
};

const BASELINE_WEBGPU_CAPABILITIES: Capabilities =
    Capabilities::SHADER_FLOAT16_IN_FLOAT32.union(Capabilities::CUBE_ARRAY_TEXTURES);

fn validate_wgsl_roundtrip(wgsl: &str) {
    let module = naga::front::wgsl::parse_str(wgsl).unwrap_or_else(|e| {
        panic!(
            "WGSL parse failed:\n{}\n\nWGSL:\n{wgsl}",
            e.emit_to_string(wgsl)
        )
    });
    let mut validator = Validator::new(ValidationFlags::all(), BASELINE_WEBGPU_CAPABILITIES);
    validator.validate(&module).unwrap_or_else(|e| {
        panic!(
            "Naga validation failed:\n{}\n\nWGSL:\n{wgsl}",
            e.emit_to_string(wgsl)
        )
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

fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b0111_111u32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    let w0 = (0b1101_01u32 << 26) | (u32::from(op & 0x3FF) << 16) | u32::from(vdst);
    let w1 = u32::from(src0 & 0x1FF)
        | (u32::from(src1 & 0x1FF) << 9)
        | (u32::from(src2 & 0x1FF) << 18);
    [w0, w1]
}

fn enc_smem(op: u8, sdata: u8, sbase_pair: u8, soffset: u8, offset: i32) -> [u32; 2] {
    let w0 = (0b1111_01u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase_pair & 0x3F);
    let w1 = (u32::from(soffset & 0x7F) << 25) | ((offset as u32) & 0x1F_FFFF);
    [w0, w1]
}

fn enc_ds(
    op: u8,
    offset0: u8,
    offset1: u8,
    addr: u8,
    data0: u8,
    data1: u8,
    vdst: u8,
) -> [u32; 2] {
    let w0 = (0b1101_10u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(offset1) << 8)
        | u32::from(offset0);
    let w1 = (u32::from(vdst) << 24)
        | (u32::from(data1) << 16)
        | (u32::from(data0) << 8)
        | u32::from(addr);
    [w0, w1]
}

fn enc_mubuf(
    op: u8,
    offset: u16,
    offen: bool,
    idxen: bool,
    vaddr: u8,
    vdata: u8,
    srsrc: u8,
    soffset: u8,
) -> [u32; 2] {
    let w0 = (0b1110_00u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(idxen) << 13)
        | (u32::from(offen) << 12)
        | u32::from(offset & 0xFFF);
    let w1 = (u32::from(soffset) << 24)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn enc_exp_pos0(v0: u8, v1: u8, v2: u8, v3: u8) -> [u32; 2] {
    let w0 = (0b1111_10u32 << 26) | (1u32 << 11) | (12u32 << 4) | 0xF;
    let w1 = (u32::from(v3) << 24)
        | (u32::from(v2) << 16)
        | (u32::from(v1) << 8)
        | u32::from(v0);
    [w0, w1]
}

#[test]
fn vop3_0x373_swappc_src2_infers_uint_vertex_attr_and_validates() {
    // Unlinked Xbox FSSM vertex shader (`s_swappc_b64`) where `v4` (`@location(0)`) is read
    // exclusively via `src2` of `v_mad_u32_u16` (`0x373`).
    let mut words = Vec::new();
    words.push(enc_sop1(0x21, 4, 4)); // s_swappc_b64 s[4:5], s[4:5]
    words.extend_from_slice(&enc_vop3(0x373, 1, 129, 130, 256 + 4)); // v_mad_u32_u16 v1, 1, 2, v4
    words.push(enc_vop1(0x06, 2, 256 + 1)); // v_cvt_f32_u32 v2, v1
    words.extend_from_slice(&enc_exp_pos0(2, 2, 2, 2));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Vertex,
            ..Default::default()
        },
    )
    .expect("translation must succeed");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0);
    validate_wgsl_roundtrip(&out.wgsl);

    assert_eq!(
        out.vertex_inputs.len(),
        1,
        "expected v4 from 0x373 src2 to synthesize 1 vertex input: {:?}",
        out.vertex_inputs
    );
    assert_eq!(out.vertex_inputs[0].location, 0);
    assert_eq!(out.vertex_inputs[0].component_type, "u32");
    assert!(out.vertex_inputs[0].positional);
}

#[test]
fn vop3_0x373_compute_src2_vgpr_and_sgpr_translate_and_validate() {
    // Compute shader where v11 and s7 are only read through `src2` of `v_mad_u32_u16` (0x373).
    let mut words = Vec::new();
    words.extend_from_slice(&enc_vop3(0x373, 1, 129, 130, 256 + 11)); // v_mad_u32_u16 v1, 1, 2, v11
    words.extend_from_slice(&enc_vop3(0x373, 2, 129, 130, 7)); // v_mad_u32_u16 v2, 1, 2, s7
    words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 1, 2, 0x7D)); // buffer_store_dword
    words.extend_from_slice(&enc_mubuf(0x1C, 4, true, false, 0, 2, 2, 0x7D)); // buffer_store_dword
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Default::default()
        },
    )
    .expect("translation must succeed");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0);
    validate_wgsl_roundtrip(&out.wgsl);
}

#[test]
fn ds_signed_min_max_atomics_do_not_mislower_as_unsigned_while_unsigned_lower_cleanly() {
    // Unsigned min/max atomics (0x07/0x08/0x27/0x28) must lower cleanly to atomicMin/atomicMax.
    let mut unsigned_words = Vec::new();
    unsigned_words.push(enc_vop1(0x01, 1, 128 + 4)); // v1 = 4
    unsigned_words.push(enc_vop1(0x01, 2, 128 + 9)); // v2 = 9
    unsigned_words.extend_from_slice(&enc_ds(0x07, 0, 0, 1, 2, 0, 0)); // ds_min_u32
    unsigned_words.extend_from_slice(&enc_ds(0x08, 4, 0, 1, 2, 0, 0)); // ds_max_u32
    unsigned_words.extend_from_slice(&enc_ds(0x27, 8, 0, 1, 2, 0, 3)); // ds_min_rtn_u32
    unsigned_words.extend_from_slice(&enc_ds(0x28, 12, 0, 1, 2, 0, 4)); // ds_max_rtn_u32
    unsigned_words.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 3, 2, 0x7D));
    unsigned_words.extend_from_slice(&enc_mubuf(0x1C, 4, true, false, 0, 4, 2, 0x7D));
    unsigned_words.push(enc_sopp(0x01, 0));

    let unsigned_out = translate_rdna2_to_wgsl(
        &words_to_bytes(&unsigned_words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Default::default()
        },
    )
    .expect("unsigned DS min/max translation must succeed");
    assert!(unsigned_out.naga_validated);
    assert_eq!(unsigned_out.unsupported_op_count, 0);
    assert!(unsigned_out.binding_summary.has_lds);
    assert!(unsigned_out.wgsl.contains("atomicMin"));
    assert!(unsigned_out.wgsl.contains("atomicMax"));
    validate_wgsl_roundtrip(&unsigned_out.wgsl);

    // Signed min/max atomics (0x05/0x06/0x25/0x26) must NOT silently lower to unsigned
    // `atomicMin`/`atomicMax` on `array<atomic<u32>>`; they lower via bit-exact signed
    // `atomicCompareExchangeWeak` CAS loops comparing `bitcast<i32>` while planning atomic LDS.
    let mut signed_words = Vec::new();
    signed_words.push(enc_vop1(0x01, 1, 128 + 4));
    signed_words.push(enc_vop1(0x01, 2, 193)); // -1i32
    signed_words.extend_from_slice(&enc_ds(0x05, 0, 0, 1, 2, 0, 0)); // ds_min_i32
    signed_words.extend_from_slice(&enc_ds(0x06, 4, 0, 1, 2, 0, 0)); // ds_max_i32
    signed_words.extend_from_slice(&enc_ds(0x25, 8, 0, 1, 2, 0, 3)); // ds_min_rtn_i32
    signed_words.extend_from_slice(&enc_ds(0x26, 12, 0, 1, 2, 0, 4)); // ds_max_rtn_i32
    signed_words.push(enc_sopp(0x01, 0));

    let signed_out = translate_rdna2_to_wgsl(
        &words_to_bytes(&signed_words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Default::default()
        },
    )
    .expect("signed DS min/max translation must validate");
    assert!(signed_out.naga_validated);
    assert!(signed_out.binding_summary.has_lds, "signed DS atomics must still plan LDS");
    assert_eq!(
        signed_out.unsupported_op_count, 0,
        "all 4 signed DS min/max ops must lower via signed CAS:\n{}",
        signed_out.wgsl
    );
    assert_eq!(
        signed_out.wgsl.matches("atomicCompareExchangeWeak(").count(),
        4,
        "expected 4 signed CAS loops for 0x05/0x06/0x25/0x26:\n{}",
        signed_out.wgsl
    );
    assert!(
        signed_out.wgsl.contains("bitcast<i32>("),
        "signed DS min/max CAS must compare bitcast<i32>:\n{}",
        signed_out.wgsl
    );
    assert!(
        !signed_out.wgsl.contains("atomicMin") && !signed_out.wgsl.contains("atomicMax"),
        "signed DS min/max must not emit unsigned atomicMin/atomicMax:\n{}",
        signed_out.wgsl
    );
    validate_wgsl_roundtrip(&signed_out.wgsl);
}

#[test]
fn wave2_ds_opcodes_decode_plan_lds_and_validate() {
    let mut words = Vec::new();
    words.extend_from_slice(&enc_ds(0x4E, 0, 1, 1, 4, 6, 0)); // ds_write2_b64
    words.extend_from_slice(&enc_ds(0x4F, 0, 1, 1, 8, 10, 0)); // ds_write2st64_b64
    words.extend_from_slice(&enc_ds(0x3E, 0, 0, 0, 0, 0, 12)); // ds_append
    words.extend_from_slice(&enc_ds(0xA1, 0, 0, 1, 13, 0, 0)); // ds_write_b16_d16_hi
    words.extend_from_slice(&enc_ds(0xA6, 0, 0, 1, 0, 0, 14)); // ds_read_u16_d16
    words.extend_from_slice(&enc_ds(0xA7, 2, 0, 1, 0, 0, 15)); // ds_read_u16_d16_hi
    words.extend_from_slice(&enc_ds(0x77, 0, 1, 1, 0, 0, 16)); // ds_read2_b64
    words.extend_from_slice(&enc_ds(0x78, 0, 1, 1, 0, 0, 20)); // ds_read2st64_b64
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let insts = decode_program(&bytes);
    let mnemonics: Vec<&str> = insts.iter().map(|i| i.mnemonic.as_str()).collect();
    assert_eq!(
        mnemonics,
        vec![
            "ds_write2_b64",
            "ds_write2st64_b64",
            "ds_append",
            "ds_write_b16_d16_hi",
            "ds_read_u16_d16",
            "ds_read_u16_d16_hi",
            "ds_read2_b64",
            "ds_read2st64_b64",
            "s_endpgm",
        ]
    );

    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Default::default()
        },
    )
    .expect("translation must succeed and validate");
    assert!(out.naga_validated);
    assert!(out.binding_summary.has_lds, "Wave-2 DS ops must flag has_lds");
    validate_wgsl_roundtrip(&out.wgsl);
}

#[test]
fn vertex_mubuf_buffer_store_dwordx3_plans_cleanly_without_illegal_writable_binding() {
    // Vertex shader that loads a descriptor from graphics table s8 (+0x20), reads via
    // buffer_load_dword, and also issues both a resolved-table and raw-slot
    // `buffer_store_dwordx3` (0x1F).
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 20, 8)); // s_mov_b32 s20, s8 (graphics descriptor table ptr lo)
    words.push(enc_sop1(0x03, 21, 0x80)); // s_mov_b32 s21, 0 (table ptr hi)
    // s_load_dwordx4 s[8:11], s[20:21], 0x20 (table V# for storage buffer)
    words.extend_from_slice(&enc_smem(0x02, 8, 10, 0x7D, 0x20));
    // buffer_load_dword v4, v0, s[8:11], 0 offen
    words.extend_from_slice(&enc_mubuf(0x0C, 0, true, false, 0, 4, 2, 0x7D));
    // buffer_store_dwordx3 v[4:6], v3, s[8:11], 0 offen (resolved TableDesc)
    words.extend_from_slice(&enc_mubuf(0x1F, 0, true, false, 3, 4, 2, 0x7D));
    // buffer_store_dwordx3 v[4:6], v0, s[12:15], 16 offen (raw/unresolved slot 3)
    words.extend_from_slice(&enc_mubuf(0x1F, 16, true, false, 0, 4, 3, 0x7D));
    words.extend_from_slice(&enc_exp_pos0(4, 4, 4, 4));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let insts = decode_program(&bytes);
    assert_eq!(insts[4].mnemonic, "buffer_store_dwordx3");
    assert_eq!(insts[5].mnemonic, "buffer_store_dwordx3");

    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Vertex,
            ..Default::default()
        },
    )
    .expect("vertex shader with buffer_store_dwordx3 must validate cleanly");
    assert!(out.naga_validated);
    validate_wgsl_roundtrip(&out.wgsl);

    // Must never declare illegal writable `"storage"` in Vertex stage.
    assert!(
        out.bindings.iter().all(|b| b.kind != "storage"),
        "vertex shader must never emit writable storage binding: {:?}",
        out.bindings
    );
    // Resolved table buffer used by `buffer_load_dword` remains `"read-only-storage"`.
    assert!(
        out.bindings.iter().any(|b| b.kind == "read-only-storage"),
        "expected read-only-storage binding for resolved vertex storage buffer: {:?}",
        out.bindings
    );
    // Vertex shader must NOT hallucinate IA vertex attributes from `buffer_store_dwordx3`.
    assert_eq!(out.binding_summary.vertex_input_mode, "vertex_index");
    assert!(out.vertex_inputs.is_empty());
}
