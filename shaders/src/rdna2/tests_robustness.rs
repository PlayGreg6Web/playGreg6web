//! Xbox Series preamble, S38/S39 ISA coverage, S58 fuzz/truncation robustness, and mesh tests.

use crate::convert::fnv1a_64;

use super::*;
use super::decode::{
    XBOX_PREAMBLE_RECORD_W0_MASK, XBOX_PREAMBLE_RECORD_W1_MASK, XBOX_SHADER_PREAMBLE_TAIL,
};
use super::operands::{checked_step_offset, read_inst_word};
use super::tests::{
    enc_exp, enc_mimg, enc_smem, enc_sop1, enc_sop2, enc_sopc, enc_sopk, enc_sopp, enc_vintrp,
    enc_vop1, enc_vop2, enc_vop3, enc_vop3p, enc_vopc, words_to_bytes,
};

/// Synthetic Xbox Series preamble: 6 arbitrary header dwords + the fixed 3-dword tail.
fn xbox_preamble_words() -> Vec<u32> {
    vec![
        0x0000_0001,
        0x0000_0024,
        0x1234_5678,
        0x0000_0000,
        0xCAFE_F00D,
        0x0000_0100,
        0xd580_0000,
        0x03fe_0100,
        0x0000_0ac0,
    ]
}

#[test]
fn detects_and_skips_xbox_preamble_but_hashes_full_blob() {
    let mut words = xbox_preamble_words();
    words.push(0xbfa0_0003); // s_inst_prefetch 0x3 (real entry point)
    words.push(0xBF81_0000); // s_endpgm
    let bytes = words_to_bytes(&words);

    assert_eq!(rdna2_code_start_offset(&bytes), XBOX_SHADER_PREAMBLE_LEN);
    let insts = decode_program(&bytes);
    assert_eq!(insts.len(), 2);
    assert_eq!(insts[0].offset, 0x24);
    assert_eq!(insts[0].mnemonic, "s_inst_prefetch");
    assert_eq!(insts[1].offset, 0x28);
    assert_eq!(insts[1].mnemonic, "s_endpgm");
    assert!(insts.iter().all(|i| i.mnemonic != "v_cndmask_b32"));

    let summary = analyze_program(&bytes);
    assert_eq!(summary.fnv1a_hash, fnv1a_64(&bytes));
    assert_ne!(
        summary.fnv1a_hash,
        fnv1a_64(&bytes[XBOX_SHADER_PREAMBLE_LEN..])
    );
    assert_eq!(summary.byte_len, bytes.len());
    assert_eq!(summary.code_start_offset, 0x24);
    assert_eq!(summary.unknown_instructions, 0);
    assert_eq!(
        summary.max_vgpr, None,
        "preamble must not fabricate v0/v5 usage"
    );
    assert!(format_disasm(&bytes, None).contains("; code start:   0x0024"));
    assert!(summary.to_json().contains("\"code_start_offset\": 36,"));
}

#[test]
fn near_miss_preambles_and_bare_programs_decode_from_offset_zero() {
    let mut good = xbox_preamble_words();
    good.push(0xbfa0_0003);
    good.push(0xBF81_0000);

    // Each tail dword or the entry instruction differing disables the skip.
    for idx in [6usize, 7, 8, 9] {
        let mut words = good.clone();
        words[idx] ^= 0x1;
        let bytes = words_to_bytes(&words);
        assert_eq!(rdna2_code_start_offset(&bytes), 0, "dword {idx} mutated");
        let insts = decode_program(&bytes);
        assert_eq!(insts[0].offset, 0);
        assert_eq!(analyze_program(&bytes).code_start_offset, 0);
    }

    // Exactly the 36-byte header plus a partial entry word is too short (< 40 bytes).
    let full = words_to_bytes(&good);
    assert_eq!(rdna2_code_start_offset(&full[..39]), 0);
    assert_eq!(rdna2_code_start_offset(&full[..40]), 0x24);

    // Bare synthetic program without a preamble is unchanged.
    let bare = words_to_bytes(&[0xbfa0_0003, 0xBF81_0000]);
    assert_eq!(rdna2_code_start_offset(&bare), 0);
    let insts = decode_program(&bare);
    assert_eq!(insts.len(), 2);
    assert_eq!(insts[0].offset, 0);
    assert!(!format_disasm(&bare, None).contains("code start"));
    assert!(
        analyze_program(&bare)
            .to_json()
            .contains("\"code_start_offset\": 0,")
    );
}

/// Synthetic 24-byte (2-record) Xbox Series preamble with non-zero payload bits in
/// both `v_nop_e64` metadata carrier records.
fn xbox_short_preamble_words() -> Vec<u32> {
    vec![
        0xd580_1234, // record 0 w0: fixed 0xd580_0000 | payload 0x1234
        0x03ff_57a9, // record 0 w1: fixed 0x03fe_0100 | payload in bits [16:9] & [7:0]
        0xCAFE_BABE, // record 0 w2: arbitrary 32-bit literal payload
        0xd580_ABCD, // record 1 w0: fixed 0xd580_0000 | payload 0xABCD
        0x03fe_0142, // record 1 w1: fixed 0x03fe_0100 | payload in bits [16:9] & [7:0]
        0x0000_0ac0, // record 1 w2: payload that would decode as v_cndmask_b32 if not skipped
    ]
}

#[test]
fn detects_and_skips_xbox_24byte_preamble_and_hashes_full_blob() {
    let mut words = xbox_short_preamble_words();
    words.push(0xbfa0_0003); // s_inst_prefetch 0x3 at 0x18
    words.push(0xBF81_0000); // s_endpgm at 0x1c
    let bytes = words_to_bytes(&words);

    assert_eq!(
        rdna2_code_start_offset(&bytes),
        XBOX_SHADER_SHORT_PREAMBLE_LEN
    );
    let insts = decode_program(&bytes);
    assert_eq!(insts.len(), 2);
    assert_eq!(insts[0].offset, 0x18);
    assert_eq!(insts[0].mnemonic, "s_inst_prefetch");
    assert_eq!(insts[1].offset, 0x1c);
    assert_eq!(insts[1].mnemonic, "s_endpgm");

    let summary = analyze_program(&bytes);
    assert_eq!(summary.fnv1a_hash, fnv1a_64(&bytes));
    assert_ne!(
        summary.fnv1a_hash,
        fnv1a_64(&bytes[XBOX_SHADER_SHORT_PREAMBLE_LEN..])
    );
    assert_eq!(summary.byte_len, bytes.len());
    assert_eq!(summary.code_start_offset, 0x18);
    assert_eq!(summary.unknown_instructions, 0);
    assert_eq!(
        summary.max_vgpr, None,
        "24-byte preamble must not fabricate VGPR usage"
    );
    assert_eq!(
        summary.max_sgpr, None,
        "24-byte preamble must not fabricate SGPR usage"
    );
    assert!(format_disasm(&bytes, None).contains("; code start:   0x0018"));
    assert!(summary.to_json().contains("\"code_start_offset\": 24,"));

    // Flipping every non-fixed payload bit across both records still matches 0x18.
    let mut toggled = words.clone();
    toggled[0] ^= !XBOX_PREAMBLE_RECORD_W0_MASK;
    toggled[1] ^= !XBOX_PREAMBLE_RECORD_W1_MASK;
    toggled[2] ^= 0xFFFF_FFFF;
    toggled[3] ^= !XBOX_PREAMBLE_RECORD_W0_MASK;
    toggled[4] ^= !XBOX_PREAMBLE_RECORD_W1_MASK;
    toggled[5] ^= 0xFFFF_FFFF;
    assert_eq!(
        rdna2_code_start_offset(&words_to_bytes(&toggled)),
        XBOX_SHADER_SHORT_PREAMBLE_LEN
    );

    // Real 36-byte preamble whose first two records also match the 12-byte record
    // shape must still resolve to 0x24 (not 0x18).
    let mut full36 = xbox_short_preamble_words();
    full36.extend_from_slice(&XBOX_SHADER_PREAMBLE_TAIL);
    full36.push(0xbfa0_0003);
    full36.push(0xBF81_0000);
    assert_eq!(
        rdna2_code_start_offset(&words_to_bytes(&full36)),
        XBOX_SHADER_PREAMBLE_LEN
    );
}

#[test]
fn near_miss_24byte_preambles_decode_from_offset_zero() {
    let mut good = xbox_short_preamble_words();
    good.push(0xbfa0_0003);
    good.push(0xBF81_0000);

    // Mutating any fixed bit in record 0 (w0/w1), record 1 (w3/w4), or the entry word
    // at 0x18 (w6) must disable skipping.
    let fixed_mutations: [(usize, u32); 13] = [
        (0, 0x0001_0000), // w0 low fixed bit
        (0, 0x8000_0000), // w0 top fixed bit
        (1, 0x0000_0100), // w1 src0[8] VGPR bit
        (1, 0x0002_0000), // w1 src1[8] VGPR bit
        (1, 0x0004_0000), // w1 src2 literal bit
        (1, 0x8000_0000), // w1 neg bit
        (3, 0x0001_0000), // w3 low fixed bit
        (3, 0x4000_0000), // w3 prefix bit
        (4, 0x0000_0100), // w4 src0[8] VGPR bit
        (4, 0x0002_0000), // w4 src1[8] VGPR bit
        (4, 0x0200_0000), // w4 src2 literal bit
        (4, 0x0800_0000), // w4 omod bit
        (6, 0x0000_0001), // entry inst s_inst_prefetch imm
    ];
    for (idx, mask) in fixed_mutations {
        let mut words = good.clone();
        words[idx] ^= mask;
        let bytes = words_to_bytes(&words);
        assert_eq!(
            rdna2_code_start_offset(&bytes),
            0,
            "dword {idx} fixed bit {mask:#010x} mutated"
        );
        let insts = decode_program(&bytes);
        assert_eq!(insts[0].offset, 0);
        assert_eq!(analyze_program(&bytes).code_start_offset, 0);
    }

    // Exact length boundary: 27 bytes (truncated entry word) returns 0; 28 bytes returns 0x18.
    let full = words_to_bytes(&good);
    assert_eq!(rdna2_code_start_offset(&full[..27]), 0);
    assert_eq!(rdna2_code_start_offset(&full[..28]), 0x18);

    // Single 12-byte record followed by s_inst_prefetch 0x3 must NOT be skipped.
    let one_record = words_to_bytes(&[0xd580_1234, 0x03fe_0100, 0x1122_3344, 0xbfa0_0003, 0xBF81_0000]);
    assert_eq!(rdna2_code_start_offset(&one_record), 0);

    // Two arbitrary non-carrier dwords before s_inst_prefetch 0x3 must NOT be skipped.
    let non_carrier = words_to_bytes(&[
        0x0000_0001,
        0x0000_0018,
        0x1234_5678,
        0x0000_0000,
        0xCAFE_F00D,
        0x0000_0100,
        0xbfa0_0003,
        0xBF81_0000,
    ]);
    assert_eq!(rdna2_code_start_offset(&non_carrier), 0);
}

#[allow(clippy::too_many_arguments)]
fn enc_vop3_opsel(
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

#[test]
fn decodes_vop3_f16_interp_opcodes_and_infers_pixel_stage() {
    let mut words = Vec::new();
    // Real GFX10.3 pattern: src0 = (high=1 << 8) | (chan=0 << 6) | (attr=1) = 0x101
    let attr1_x_hi: u16 = (1 << 8) | (0 << 6) | 1;
    // v_interp_p1ll_f16 v15, v0, attr1.x high (op 0x342)
    words.extend_from_slice(&enc_vop3_opsel(
        0x342,
        15,
        attr1_x_hi,
        256 + 0,
        0,
        0,
        false,
        0,
    ));
    // v_interp_p2_f16 v16, v1, attr1.x, v15 high (op 0x35a, op_sel=0 -> lo half)
    words.extend_from_slice(&enc_vop3_opsel(
        0x35A,
        16,
        attr1_x_hi,
        256 + 1,
        256 + 15,
        0,
        false,
        0,
    ));
    // v_interp_p2_f16 v16, v1, attr2.z, v15 op_sel:[0,0,0,1] clamp (high dst half)
    let attr2_z_lo: u16 = (2 << 6) | 2;
    words.extend_from_slice(&enc_vop3_opsel(
        0x35A,
        16,
        attr2_z_lo,
        256 + 1,
        256 + 15,
        0b1000,
        true,
        0,
    ));
    // Edge case: attr=63, chan=3 (.w), high=0 => src0 = 0xFF MUST NOT consume a literal word!
    let attr63_w_lo: u16 = (3 << 6) | 63;
    assert_eq!(attr63_w_lo, 0xFF);
    words.extend_from_slice(&enc_vop3_opsel(
        0x343,
        17,
        attr63_w_lo,
        256 + 0,
        256 + 2,
        0,
        false,
        0,
    ));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let insts = decode_program(&bytes);
    assert_eq!(insts.len(), 5);
    assert_eq!(insts[0].size, 8);
    assert_eq!(insts[0].mnemonic, "v_interp_p1ll_f16");
    assert_eq!(insts[0].format_text(), "v_interp_p1ll_f16 v15, v0, attr1.x high");
    assert_eq!(insts[1].size, 8);
    assert_eq!(insts[1].mnemonic, "v_interp_p2_f16");
    assert_eq!(
        insts[1].format_text(),
        "v_interp_p2_f16 v16, v1, attr1.x, v15 high"
    );
    assert_eq!(insts[2].size, 8);
    assert_eq!(
        insts[2].format_text(),
        "v_interp_p2_f16 v16, v1, attr2.z, v15 op_sel:[0,0,0,1] clamp"
    );
    assert_eq!(insts[3].size, 8, "src0 == 0xFF in interp must not consume literal");
    assert!(!insts[3].truncated);
    assert_eq!(insts[3].mnemonic, "v_interp_p1lv_f16");
    assert_eq!(
        insts[3].format_text(),
        "v_interp_p1lv_f16 v17, v0, attr63.w, v2"
    );
    assert_eq!(insts[4].mnemonic, "s_endpgm");

    let summary = analyze_program(&bytes);
    assert!(summary.has_vintrp);
    assert_eq!(summary.inferred_stage, Rdna2InferredStage::Pixel);
    assert_eq!(summary.max_sgpr, None, "attr in src0 must not fabricate SGPR usage");
    assert_eq!(summary.max_vgpr, Some(17));
    assert_eq!(summary.truncated_instructions, 0);
}

#[test]
fn decodes_s38_cmpx_ieee_compares_round_mode_get_lod_and_alu_ops() {
    let mut words = Vec::new();
    words.push(enc_sopp(0x24, 0x0000)); // s_round_mode
    words.push(enc_vopc(0x0E, 256 + 1, 2)); // v_cmp_nlt_f32 vcc, v1, v2
    words.push(enc_vopc(0x1E, 256 + 1, 2)); // v_cmpx_nlt_f32 exec, v1, v2
    words.push(enc_vopc(0x19, 256 + 1, 2)); // v_cmpx_nge_f32 exec, v1, v2
    words.push(enc_vopc(0x1B, 256 + 1, 2)); // v_cmpx_ngt_f32 exec, v1, v2
    words.push(enc_vopc(0x1A, 256 + 1, 2)); // v_cmpx_nlg_f32 exec, v1, v2
    words.extend_from_slice(&enc_vop3(0x01E, 126, 256 + 1, 256 + 2, 0, false, 0, 0, 0)); // v_cmpx_nlt_f32 exec_lo, v1, v2
    words.extend_from_slice(&enc_mimg(0x60, 0x3, 1, 2, 4, 2, 1)); // image_get_lod
    words.extend_from_slice(&enc_vop3(0x364, 10, 256 + 4, 256 + 6, 0, false, 0, 0, 0)); // v_add_f64 v10..11
    words.push(enc_sop1(0x15, 2, 3)); // s_flbit_i32_b32 s2, s3
    words.push(enc_sop1(0x1D, 4, 128 + 5)); // s_bitset1_b32 s4, 5
    words.push(enc_sopk(0x03, 4, 32)); // s_cmpk_eq_i32 s4, 32
    words.extend_from_slice(&enc_vop3(0x15E, 8, 256 + 1, 128 + 2, 256 + 3, false, 0, 0, 0)); // v_cvt_pk_u8_f32
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let insts = decode_program(&bytes);
    assert_eq!(insts.len(), 14);
    assert_eq!(insts[0].mnemonic, "s_round_mode");
    assert_eq!(insts[1].format_text(), "v_cmp_nlt_f32 vcc, v1, v2");
    assert_eq!(insts[2].format_text(), "v_cmpx_nlt_f32 exec, v1, v2");
    assert_eq!(insts[3].format_text(), "v_cmpx_nge_f32 exec, v1, v2");
    assert_eq!(insts[4].format_text(), "v_cmpx_ngt_f32 exec, v1, v2");
    assert_eq!(insts[5].format_text(), "v_cmpx_nlg_f32 exec, v1, v2");
    assert_eq!(insts[6].format_text(), "v_cmpx_nlt_f32 exec_lo, v1, v2");
    assert_eq!(insts[7].mnemonic, "image_get_lod");
    assert_eq!(insts[8].mnemonic, "v_add_f64");
    assert_eq!(insts[9].format_text(), "s_flbit_i32_b32 s2, s3");
    assert_eq!(insts[10].format_text(), "s_bitset1_b32 s4, 5");
    assert_eq!(insts[11].format_text(), "s_cmpk_eq_i32 s4, 32");
    assert_eq!(insts[12].format_text(), "v_cvt_pk_u8_f32 v8, v1, 2, v3");

    let summary = analyze_program(&bytes);
    assert_eq!(summary.max_vgpr, Some(11), "v_add_f64 writes v[10:11]");
    assert_eq!(summary.truncated_instructions, 0);
}

#[test]
fn decodes_s39_swap_readlane_writelane_not64_ff1_class_f16_xad_or3_xor3_cube_and_16bit_vopc() {
    let mut words = Vec::new();
    // VOP1: v_swap_b32 v3, v7
    words.push(enc_vop1(0x65, 3, 256 + 7));
    // VOP3: v_writelane_b32 v40, s8, 0 & lane 1
    words.extend_from_slice(&enc_vop3(0x361, 40, 8, 128 + 0, 0, false, 0, 0, 0));
    words.extend_from_slice(&enc_vop3(0x361, 40, 9, 128 + 1, 0, false, 0, 0, 0));
    // VOP3: v_readlane_b32 s10, v40, 0 & s11, v40, 1
    words.extend_from_slice(&enc_vop3(0x360, 10, 256 + 40, 128 + 0, 0, false, 0, 0, 0));
    words.extend_from_slice(&enc_vop3(0x360, 11, 256 + 40, 128 + 1, 0, false, 0, 0, 0));
    // SOP1: s_not_b64 s[12:13], s8  &  s_ff1_i32_b32 s14, s12
    words.push(enc_sop1(0x08, 12, 8));
    words.push(enc_sop1(0x13, 14, 12));
    // VOP3: v_cmp_class_f16 s6, v1, 0x3ff & VOPC v_cmpx_class_f16
    words.extend_from_slice(&enc_vop3(0x08F, 6, 256 + 1, 0xFF, 0, false, 0, 0, 0));
    words.push(0x0000_03FF);
    words.push(enc_vopc(0x9F, 256 + 1, 2));
    // VOP3: v_xad_u32 (0x345), v_or3_b32 (0x372), v_xor3_b32 (0x178), v_permlanex16_b32 (0x378)
    words.extend_from_slice(&enc_vop3(0x345, 5, 256 + 1, 256 + 2, 256 + 3, false, 0, 0, 0));
    words.extend_from_slice(&enc_vop3(0x372, 6, 256 + 1, 256 + 2, 256 + 3, false, 0, 0, 0));
    words.extend_from_slice(&enc_vop3(0x178, 7, 256 + 1, 256 + 2, 256 + 3, false, 0, 0, 0));
    words.extend_from_slice(&enc_vop3(0x378, 8, 256 + 1, 2, 3, false, 0, 0, 0));
    // VOP3: cubemap ops v_cubeid_f32 (0x144), v_cubesc_f32 (0x145), v_cubetc_f32 (0x146), v_cubema_f32 (0x147)
    words.extend_from_slice(&enc_vop3(0x144, 10, 256 + 1, 256 + 2, 256 + 3, false, 0, 0, 0));
    words.extend_from_slice(&enc_vop3(0x145, 11, 256 + 1, 256 + 2, 256 + 3, false, 0, 0, 0));
    words.extend_from_slice(&enc_vop3(0x146, 12, 256 + 1, 256 + 2, 256 + 3, false, 0, 0, 0));
    words.extend_from_slice(&enc_vop3(0x147, 13, 256 + 1, 256 + 2, 256 + 3, false, 0, 0, 0));
    // GFX10.3 VOPC 16-bit compares: 0xC9/0xCA/0xCC/0xCE/0xD9/0xE8 (f16), 0x89 (i16), 0xA9 (u16)
    words.push(enc_vopc(0xC9, 256 + 1, 2)); // v_cmp_lt_f16
    words.push(enc_vopc(0xCA, 256 + 1, 2)); // v_cmp_eq_f16
    words.push(enc_vopc(0xCC, 256 + 1, 2)); // v_cmp_gt_f16
    words.push(enc_vopc(0xCE, 256 + 1, 2)); // v_cmp_ge_f16
    words.push(enc_vopc(0xD9, 256 + 1, 2)); // v_cmpx_lt_f16
    words.push(enc_vopc(0xE8, 256 + 1, 2)); // v_cmp_u_f16
    words.push(enc_vopc(0x89, 256 + 1, 2)); // v_cmp_lt_i16
    words.push(enc_vopc(0xA9, 256 + 1, 2)); // v_cmp_lt_u16
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let insts = decode_program(&bytes);
    assert_eq!(insts.len(), 26);
    assert_eq!(insts[0].format_text(), "v_swap_b32 v3, v7");
    assert_eq!(insts[1].format_text(), "v_writelane_b32 v40, s8, 0");
    assert_eq!(insts[2].format_text(), "v_writelane_b32 v40, s9, 1");
    assert_eq!(insts[3].format_text(), "v_readlane_b32 s10, v40, 0");
    assert_eq!(insts[4].format_text(), "v_readlane_b32 s11, v40, 1");
    assert_eq!(insts[5].format_text(), "s_not_b64 s[12:13], s8");
    assert_eq!(insts[6].format_text(), "s_ff1_i32_b32 s14, s12");
    assert_eq!(insts[7].format_text(), "v_cmp_class_f16 s6, v1, 0x000003ff");
    assert_eq!(insts[7].size, 12);
    assert_eq!(insts[8].format_text(), "v_cmpx_class_f16 exec, v1, v2");
    assert_eq!(insts[9].format_text(), "v_xad_u32 v5, v1, v2, v3");
    assert_eq!(insts[10].format_text(), "v_or3_b32 v6, v1, v2, v3");
    assert_eq!(insts[11].format_text(), "v_xor3_b32 v7, v1, v2, v3");
    assert_eq!(insts[12].format_text(), "v_permlanex16_b32 v8, v1, s2, s3");
    assert_eq!(insts[13].format_text(), "v_cubeid_f32 v10, v1, v2, v3");
    assert_eq!(insts[14].format_text(), "v_cubesc_f32 v11, v1, v2, v3");
    assert_eq!(insts[15].format_text(), "v_cubetc_f32 v12, v1, v2, v3");
    assert_eq!(insts[16].format_text(), "v_cubema_f32 v13, v1, v2, v3");
    assert_eq!(insts[17].format_text(), "v_cmp_lt_f16 vcc, v1, v2");
    assert_eq!(insts[18].format_text(), "v_cmp_eq_f16 vcc, v1, v2");
    assert_eq!(insts[19].format_text(), "v_cmp_gt_f16 vcc, v1, v2");
    assert_eq!(insts[20].format_text(), "v_cmp_ge_f16 vcc, v1, v2");
    assert_eq!(insts[21].format_text(), "v_cmpx_lt_f16 exec, v1, v2");
    assert_eq!(insts[22].format_text(), "v_cmp_u_f16 vcc, v1, v2");
    assert_eq!(insts[23].format_text(), "v_cmp_lt_i16 vcc, v1, v2");
    assert_eq!(insts[24].format_text(), "v_cmp_lt_u16 vcc, v1, v2");

    let summary = analyze_program(&bytes);
    assert_eq!(summary.max_vgpr, Some(40));
    assert_eq!(summary.max_sgpr, Some(14));
    assert_eq!(summary.truncated_instructions, 0);
}

#[test]
fn s58_empty_odd_length_and_truncated_buffers_never_panic() {
    // Empty and sub-dword buffers (0..=3 bytes)
    for len in 0..=3 {
        let buf = vec![0xFFu8; len];
        assert!(decode_instruction(&buf, 0).is_none());
        assert!(decode_program(&buf).is_empty());
        let summary = analyze_program(&buf);
        assert_eq!(summary.byte_len, len);
        assert_eq!(summary.trailing_bytes, len);
        assert_eq!(summary.instruction_count, 0);
        assert_eq!(summary.truncated_instructions, 0);
        assert_eq!(summary.unknown_instructions, 0);
        assert_eq!(summary.inferred_stage, Rdna2InferredStage::Unknown);
        assert!(!format_disasm(&buf, None).is_empty());
        assert!(summary.to_json().contains("\"instruction_count\": 0"));
    }

    // Overflow and out-of-bounds offsets passed directly to decode_instruction / read_inst_word
    let single_nop = words_to_bytes(&[enc_sopp(0x00, 0)]);
    for bad_off in [
        1usize,
        2,
        3,
        4,
        1024,
        usize::MAX - 3,
        usize::MAX - 1,
        usize::MAX,
    ] {
        assert!(
            decode_instruction(&single_nop, bad_off).is_none(),
            "offset {bad_off} must return None"
        );
        assert!(read_inst_word(&single_nop, bad_off, 0).is_none());
        assert!(read_inst_word(&single_nop, bad_off, 1).is_none());
    }
    assert!(read_inst_word(&single_nop, 0, usize::MAX).is_none());

    // Truncated SOPK s_setreg_imm32_b32 (op 0x15) with odd trailing bytes
    let mut trunc_sopk = enc_sopk(0x15, 0, 0x0042).to_le_bytes().to_vec();
    trunc_sopk.extend_from_slice(&[0xDE, 0xAD, 0xBE]); // 7 bytes total (3 odd trailing)
    let insts = decode_program(&trunc_sopk);
    assert_eq!(insts.len(), 1);
    assert!(insts[0].truncated);
    assert_eq!(insts[0].size, 4);
    assert_eq!(
        insts[0].format_text(),
        "s_setreg_imm32_b32 hwreg(0x0042), <lit> ; <truncated>"
    );
    let summary = analyze_program(&trunc_sopk);
    assert_eq!(summary.truncated_instructions, 1);
    assert_eq!(summary.trailing_bytes, 3);

    // Odd-length buffer with valid 32-bit instruction + 1..=3 trailing bytes
    for tail in 1..=3 {
        let mut buf = words_to_bytes(&[enc_vop1(0x01, 2, 128 + 7), enc_sopp(0x01, 0)]);
        buf.extend(std::iter::repeat_n(0xCCu8, tail));
        let insts = decode_program(&buf);
        assert_eq!(insts.len(), 2);
        assert!(!insts[0].truncated);
        assert!(!insts[1].truncated);
        let summary = analyze_program(&buf);
        assert_eq!(summary.trailing_bytes, tail);
        assert_eq!(summary.truncated_instructions, 0);
        assert_eq!(summary.endpgm_count, 1);
    }
}

#[test]
fn s58_checked_word_stepping_32bit_64bit_and_literal_boundaries() {
    // Construct a stream exercising every instruction-length class:
    //   4 bytes:  SOPP, VINTRP, VOP1, VOP2
    //   8 bytes:  SOP1+lit, SOP2+dual-0xFF(shared single lit!), SOPC+lit, SOPK imm32,
    //             VOP1 SDWA (0xF9), VOP1 DPP16 (0xFA), VOP1 DPP8 (0xE9), VOP1 DPP8FI (0xEA),
    //             VOP2 *mk* (0x2C), SMEM, VOP3 (no lit), VOP3P (no lit), EXP
    //   12 bytes: VOP3+lit, VOP3P+lit, MIMG(nsize=1)
    //   16 bytes: MIMG(nsize=2)
    //   20 bytes: MIMG(nsize=3)
    let mut words: Vec<u32> = Vec::new();
    let mut expected_sizes: Vec<usize> = Vec::new();

    // 4-byte instructions
    words.push(enc_sopp(0x00, 0));
    expected_sizes.push(4);
    words.push(enc_vintrp(0, 1, 0, 0, 0));
    expected_sizes.push(4);

    // 8-byte literal / extra-word encodings
    words.push(enc_sop1(0x03, 1, 0xFF));
    words.push(0x1111_2222);
    expected_sizes.push(8);

    // Both ssrc0 and ssrc1 == 0xFF share ONE 32-bit literal word in RDNA2 -> 8 bytes!
    words.push(enc_sop2(0x00, 2, 0xFF, 0xFF));
    words.push(0x3333_4444);
    expected_sizes.push(8);

    words.push(enc_sopc(0x06, 0xFF, 2));
    words.push(0x5555_6666);
    expected_sizes.push(8);

    words.push(enc_sopk(0x15, 0, 0x0010));
    words.push(0x7777_8888);
    expected_sizes.push(8);

    for extra_src in [0xF9u16, 0xFA, 0xE9, 0xEA] {
        words.push(enc_vop1(0x01, 3, extra_src));
        words.push(0x0000_0001);
        expected_sizes.push(8);
    }

    words.push(enc_vop2(0x2C, 4, 256 + 1, 2)); // v_fmamk_f32
    words.push(0x3F80_0000);
    expected_sizes.push(8);

    words.extend_from_slice(&enc_smem(0x00, 4, 0, 0x7D, 0x10, false, false));
    expected_sizes.push(8);

    // 12-byte VOP3 + literal
    words.extend_from_slice(&enc_vop3(0x14B, 5, 256 + 1, 0xFF, 256 + 2, false, 0, 0, 0));
    words.push(0x4000_0000);
    expected_sizes.push(12);

    // 12-byte VOP3P + literal
    words.extend_from_slice(&enc_vop3p(0x0E, 6, 256 + 1, 256 + 2, 0xFF, false, 0, 0b111, 0, 0));
    words.push(0x3C00_3C00);
    expected_sizes.push(12);

    // 12/16/20-byte MIMG with NSA nsize=1, 2, 3
    for nsize in 1u32..=3 {
        let mut mimg = enc_mimg(0x20, 0xF, 1, 2, 8, 2, 1);
        mimg[0] |= (nsize & 0x3) << 1;
        words.extend_from_slice(&mimg);
        for k in 0..nsize {
            words.push(0x0403_0201 + k);
        }
        expected_sizes.push(8 + (nsize as usize) * 4);
    }

    words.push(enc_sopp(0x01, 0));
    expected_sizes.push(4);

    let bytes = words_to_bytes(&words);
    let insts = decode_program(&bytes);
    assert_eq!(insts.len(), expected_sizes.len());

    let mut expected_off = 0usize;
    for (inst, &exp_size) in insts.iter().zip(expected_sizes.iter()) {
        assert_eq!(inst.offset, expected_off, "offset mismatch for {}", inst.mnemonic);
        assert_eq!(inst.size, exp_size, "size mismatch for {}", inst.mnemonic);
        assert!(!inst.truncated, "unexpected truncation for {}", inst.mnemonic);
        expected_off += exp_size;
    }
    assert_eq!(expected_off, bytes.len());
    assert_eq!(
        insts[3].format_text(),
        "s_add_u32 s2, 0x33334444, 0x33334444"
    );

    // Prefix-sweep: slicing at EVERY byte boundary 0..=bytes.len() must never panic
    // and must preserve strict monotonic offset + size <= prefix.len().
    for prefix_len in 0..=bytes.len() {
        let prefix = &bytes[..prefix_len];
        let decoded = decode_program(prefix);
        let mut prev_end = 0usize;
        for (idx, inst) in decoded.iter().enumerate() {
            assert!(inst.offset >= prev_end);
            assert!(inst.size >= MIN_RDNA2_INST_BYTES);
            assert!(inst.size <= MAX_RDNA2_INST_BYTES);
            assert_eq!(inst.size % 4, 0);
            let end = inst.offset.checked_add(inst.size).expect("no overflow");
            assert!(end <= prefix_len);
            if inst.truncated {
                assert_eq!(idx + 1, decoded.len(), "truncated inst must be last");
            }
            prev_end = end;
        }
    }
}

#[test]
fn s58_mimg_nsa_and_vop3_literal_partial_truncation_boundaries() {
    // MIMG with nsize=3 requires 20 bytes (w0, w1, nsa0, nsa1, nsa2).
    let mut mimg = enc_mimg(0x20, 0xF, 1, 2, 4, 2, 1);
    mimg[0] |= 3u32 << 1; // nsize = 3
    let full_mimg = words_to_bytes(&[mimg[0], mimg[1], 0x0102_0304, 0x0506_0708, 0x090A_0B0C]);
    assert_eq!(full_mimg.len(), 20);

    let expected_mimg: [(usize, usize, bool); 9] = [
        (4, 4, true),
        (7, 4, true),
        (8, 8, true),
        (11, 8, true),
        (12, 12, true),
        (15, 12, true),
        (16, 16, true),
        (19, 16, true),
        (20, 20, false),
    ];
    for (len, exp_size, exp_trunc) in expected_mimg {
        let insts = decode_program(&full_mimg[..len]);
        assert_eq!(insts.len(), 1, "mimg len {len}");
        assert_eq!(insts[0].encoding, Rdna2Encoding::Mimg);
        assert_eq!(insts[0].size, exp_size, "mimg len {len}");
        assert_eq!(insts[0].truncated, exp_trunc, "mimg len {len}");
    }

    // VOP3 with literal requires 12 bytes (w0, w1, lit).
    let vop3 = enc_vop3(0x14B, 1, 0xFF, 256 + 2, 256 + 3, false, 0, 0, 0);
    let full_vop3 = words_to_bytes(&[vop3[0], vop3[1], 0x3F80_0000]);
    for (len, exp_size, exp_trunc) in [(4, 4, true), (7, 4, true), (8, 8, true), (11, 8, true), (12, 12, false)] {
        let insts = decode_program(&full_vop3[..len]);
        assert_eq!(insts.len(), 1, "vop3 len {len}");
        assert_eq!(insts[0].size, exp_size, "vop3 len {len}");
        assert_eq!(insts[0].truncated, exp_trunc, "vop3 len {len}");
    }

    // VOP3P with literal requires 12 bytes (w0, w1, lit).
    let vop3p = enc_vop3p(0x0E, 1, 256 + 2, 0xFF, 256 + 3, false, 0, 0b111, 0, 0);
    let full_vop3p = words_to_bytes(&[vop3p[0], vop3p[1], 0x3C00_3C00]);
    for (len, exp_size, exp_trunc) in [(4, 4, true), (8, 8, true), (10, 8, true), (12, 12, false)] {
        let insts = decode_program(&full_vop3p[..len]);
        assert_eq!(insts.len(), 1, "vop3p len {len}");
        assert_eq!(insts[0].size, exp_size, "vop3p len {len}");
        assert_eq!(insts[0].truncated, exp_trunc, "vop3p len {len}");
    }
}

#[test]
fn s58_malformed_and_unknown_opcodes_make_strict_forward_progress() {
    let mut words = Vec::new();
    // All unassigned 6-bit 0b11xxxx prefixes -> Rdna2Encoding::Unknown (4 bytes each)
    let unknown_prefixes: [u32; 6] = [
        0b110000, 0b110001, 0b110100, 0b111001, 0b111011, 0b111111,
    ];
    for p in unknown_prefixes {
        words.push((p << 26) | 0x00AA_55FF);
    }
    // Unassigned opcodes within known encoding families
    words.push(enc_sopp(0x7F, 0xBEEF));
    words.push(enc_sopc(0x7F, 1, 2));
    words.push(enc_sop1(0xFF, 1, 2));
    words.push(enc_sopk(0x13, 1, 0x1234));
    words.push(enc_sop2(0x5F, 1, 2, 3));
    words.push(enc_vop1(0xFF, 1, 256 + 2));
    words.push(enc_vopc(0xAF, 256 + 1, 2));
    words.push(enc_vop2(0x3D, 1, 256 + 2, 3));
    words.push(enc_vintrp(3, 1, 2, 3, 4));
    words.extend_from_slice(&enc_vop3(0x3FF, 1, 256 + 2, 256 + 3, 256 + 4, false, 0, 0, 0));
    words.extend_from_slice(&enc_vop3p(0x7F, 1, 256 + 2, 256 + 3, 256 + 4, false, 0, 0, 0, 0));
    words.extend_from_slice(&enc_smem(0xFF, 2, 0, 0x7D, 0, false, false));
    // Extreme all-zeros and all-ones words
    words.push(0x0000_0000);
    words.push(0xFFFF_FFFF);

    let bytes = words_to_bytes(&words);
    let insts = decode_program(&bytes);
    assert_eq!(insts.len(), 20);
    for pair in insts.windows(2) {
        assert!(
            pair[1].offset > pair[0].offset,
            "decoder must strictly advance offset"
        );
        assert_eq!(pair[0].offset + pair[0].size, pair[1].offset);
    }

    let summary = analyze_program(&bytes);
    // 6 unknown prefixes + trailing 0xFFFF_FFFF (prefix 0b111111) = 7 Unknown encodings
    assert_eq!(summary.unknown_instructions, 7);
    assert_eq!(summary.truncated_instructions, 0);
    assert!(insts[0].mnemonic.starts_with("unknown_enc_"));
    assert!(insts[6].mnemonic.starts_with("sopp_op_"));
    assert!(insts[7].mnemonic.starts_with("sopc_op_"));
    assert!(insts[8].mnemonic.starts_with("sop1_op_"));
    assert!(insts[9].mnemonic.starts_with("sopk_op_"));
    assert!(insts[10].mnemonic.starts_with("sop2_op_"));
    assert!(insts[11].mnemonic.starts_with("vop1_op_"));
    assert!(insts[12].mnemonic.starts_with("vopc_op_"));
    assert!(insts[13].mnemonic.starts_with("vop2_op_"));
    assert!(insts[14].mnemonic.starts_with("vintrp_op_"));
    assert!(insts[15].mnemonic.starts_with("vop3_op_"));
    assert!(insts[16].mnemonic.starts_with("vop3p_op_"));
    assert!(insts[17].mnemonic.starts_with("smem_op_"));
}

#[test]
fn s58_max_instruction_guard_and_checked_step_offset_invariants() {
    // checked_step_offset guards against zero/unaligned/oversized steps, overflow, and OOB
    assert_eq!(checked_step_offset(0, 0, 16), Some(4));
    assert_eq!(checked_step_offset(0, 3, 16), Some(4));
    assert_eq!(checked_step_offset(0, 5, 16), Some(4));
    assert_eq!(checked_step_offset(0, MAX_RDNA2_INST_BYTES + 4, 64), Some(4));
    assert_eq!(checked_step_offset(0, 4, 16), Some(4));
    assert_eq!(checked_step_offset(0, 8, 16), Some(8));
    assert_eq!(checked_step_offset(0, 12, 16), Some(12));
    assert_eq!(checked_step_offset(0, 20, 20), Some(20));
    assert_eq!(checked_step_offset(16, 4, 19), None);
    assert_eq!(checked_step_offset(usize::MAX - 2, 4, usize::MAX), None);
    assert_eq!(checked_step_offset(usize::MAX, 4, usize::MAX), None);

    // decode_program_limited enforces exact instruction caps (0, partial, full, >len)
    let words: Vec<u32> = (0..32).map(|i| enc_sopp(0x00, i)).collect();
    let bytes = words_to_bytes(&words);
    assert!(decode_program_limited(&bytes, Some(0)).is_empty());
    assert_eq!(decode_program_limited(&bytes, Some(1)).len(), 1);
    assert_eq!(decode_program_limited(&bytes, Some(7)).len(), 7);
    assert_eq!(decode_program_limited(&bytes, Some(32)).len(), 32);
    assert_eq!(decode_program_limited(&bytes, Some(10_000)).len(), 32);
    assert_eq!(decode_program_limited(&bytes, Some(usize::MAX)).len(), 32);
    assert_eq!(decode_program(&bytes).len(), 32);

    // Disassembly & JSON max_instructions truncation notice
    let limited_text = format_disasm(&bytes, Some(5));
    assert!(limited_text.contains("27 more instruction(s) omitted"));
    let summary = analyze_program(&bytes);
    let all_insts = decode_program(&bytes);
    let limited_json = to_json_with_disasm(&summary, &all_insts, Some(5));
    assert!(limited_json.contains("\"shown_instructions\": 5,"));
}

#[test]
fn s58_repeated_run_determinism_and_canonical_summary_ordering() {
    // Deliberately emit SMEM base SGPRs out of ascending order with duplicates
    // (s[16:17], s[4:5], s[0:1], s[4:5]) alongside exports, resources, branches,
    // and unknown opcodes to verify canonical BTreeMap/BTreeSet summary ordering.
    let mut words = Vec::new();
    words.extend_from_slice(&enc_smem(0x02, 20, 8, 0x7D, 0x40, false, false)); // sbase=16
    words.extend_from_slice(&enc_smem(0x01, 10, 2, 0x7D, 0x20, true, false)); // sbase=4
    words.extend_from_slice(&enc_smem(0x00, 6, 0, 0x7D, 0x00, false, true)); // sbase=0
    words.extend_from_slice(&enc_smem(0x00, 7, 2, 0x7D, 0x04, false, false)); // dup sbase=4
    words.push(enc_sopp(0x05, 2)); // conditional branch
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 2, 4, 2, 1));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    words.push(0xFFFF_FFFF); // Unknown prefix
    words.push(enc_sopp(0x01, 0)); // s_endpgm #1
    words.push(enc_sopp(0x01, 0)); // s_endpgm #2

    let bytes = words_to_bytes(&words);
    let baseline_insts = decode_program(&bytes);
    let baseline_summary = analyze_program(&bytes);
    let baseline_disasm = format_disasm(&bytes, None);
    let baseline_json = to_json_with_disasm(&baseline_summary, &baseline_insts, None);

    // Canonical ascending deduplicated SMEM base SGPR list (from BTreeSet)
    assert_eq!(baseline_summary.smem_base_sgprs, vec![0, 4, 16]);
    // Canonical BTreeMap ordering for encoding_counts
    let enc_keys: Vec<Rdna2Encoding> =
        baseline_summary.encoding_counts.keys().copied().collect();
    let mut sorted_keys = enc_keys.clone();
    sorted_keys.sort();
    assert_eq!(enc_keys, sorted_keys);

    // Repeated runs must produce identical structs, disassembly, and JSON
    for _ in 0..16 {
        let insts = decode_program(&bytes);
        let summary = analyze_program(&bytes);
        let disasm = format_disasm(&bytes, None);
        let json = to_json_with_disasm(&summary, &insts, None);
        assert_eq!(insts, baseline_insts);
        assert_eq!(summary, baseline_summary);
        assert_eq!(disasm, baseline_disasm);
        assert_eq!(json, baseline_json);
    }

    // Reversed instruction input to analyze_instructions must still produce
    // byte-for-byte identical canonical summary and JSON.
    let mut reversed_insts = baseline_insts.clone();
    reversed_insts.reverse();
    let reversed_summary = analyze_instructions(&bytes, &reversed_insts);
    assert_eq!(reversed_summary, baseline_summary);
    assert_eq!(reversed_summary.to_json(), baseline_summary.to_json());
}

#[test]
fn decodes_mesh_exp_prim_and_s_sendmsg_gs_alloc_req_and_done() {
    let mut words = Vec::new();
    words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_ALLOC_REQ))); // s_sendmsg MSG_GS_ALLOC_REQ
    words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [0, 1, 2, 3])); // exp pos0
    words.extend_from_slice(&enc_exp(32, 0xF, false, false, false, [4, 5, 6, 7])); // exp param0
    words.extend_from_slice(&enc_exp(20, 0x1, false, true, false, [8, 0, 0, 0])); // exp prim done
    words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_DONE))); // s_sendmsg MSG_GS_DONE
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let bytes = words_to_bytes(&words);
    let insts = decode_program(&bytes);
    let summary = analyze_instructions(&bytes, &insts);

    assert_eq!(insts.len(), 6);
    assert_eq!(insts[0].mnemonic, "s_sendmsg");
    assert_eq!(insts[0].format_text(), "s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)");
    assert_eq!(sendmsg_id(u16::from(SENDMSG_ID_GS_ALLOC_REQ)), 9);

    assert_eq!(insts[3].mnemonic, "exp");
    assert_eq!(insts[3].format_text(), "exp prim v8, off, off, off done");
    assert!(matches!(
        insts[3].detail,
        Rdna2Detail::Exp {
            target: Rdna2ExportTarget::Prim,
            en: 0x1,
            done: true,
            vsrc: [8, 0, 0, 0],
            ..
        }
    ));

    assert_eq!(insts[4].mnemonic, "s_sendmsg");
    assert_eq!(
        insts[4].format_text(),
        "s_sendmsg sendmsg(MSG_GS_DONE, GS_OP_NOP)"
    );
    assert_eq!(sendmsg_id(u16::from(SENDMSG_ID_GS_DONE)), 3);

    assert_eq!(summary.exports.len(), 3);
    assert_eq!(summary.exports[0].target, Rdna2ExportTarget::Pos(0));
    assert_eq!(summary.exports[1].target, Rdna2ExportTarget::Param(0));
    assert_eq!(summary.exports[2].target, Rdna2ExportTarget::Prim);
    assert_eq!(summary.inferred_stage, Rdna2InferredStage::Mesh);
}

#[test]
fn mesh_stage_inference_covers_all_rdna2_signals_without_misclassifying_vs_ps_cs() {
    // 1) exp prim WITHOUT GS_ALLOC_REQ -> Mesh
    let mut prim_only = Vec::new();
    prim_only.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [0, 1, 2, 3]));
    prim_only.extend_from_slice(&enc_exp(20, 0x1, false, true, false, [4, 0, 0, 0]));
    prim_only.push(enc_sopp(0x01, 0));
    let prim_only_bytes = words_to_bytes(&prim_only);
    assert_eq!(
        analyze_program(&prim_only_bytes).inferred_stage,
        Rdna2InferredStage::Mesh
    );
    assert!(extract_mesh_metadata(&decode_program(&prim_only_bytes)).is_mesh_shader);

    // 2) s_sendmsg(GS_ALLOC_REQ) WITHOUT exp prim (e.g. 0-prim culled mesh shader) -> Mesh
    let alloc_only = words_to_bytes(&[
        enc_sopp(0x10, u16::from(SENDMSG_ID_GS_ALLOC_REQ)),
        enc_sopp(0x01, 0),
    ]);
    assert_eq!(
        analyze_program(&alloc_only).inferred_stage,
        Rdna2InferredStage::Mesh
    );
    assert!(extract_mesh_metadata(&decode_program(&alloc_only)).is_mesh_shader);

    // 3) s_sendmsghalt(GS_ALLOC_REQ) -> Mesh
    let alloc_halt = words_to_bytes(&[
        enc_sopp(0x11, u16::from(SENDMSG_ID_GS_ALLOC_REQ)),
        enc_sopp(0x01, 0),
    ]);
    assert_eq!(
        analyze_program(&alloc_halt).inferred_stage,
        Rdna2InferredStage::Mesh
    );

    // 4) s_sendmsg(MSG_GS, GS_OP_EMIT) + exp pos0 -> Mesh
    let mut gs_emit = Vec::new();
    gs_emit.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [0, 1, 2, 3]));
    gs_emit.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS) | (2 << 4)));
    gs_emit.push(enc_sopp(0x01, 0));
    let gs_emit_bytes = words_to_bytes(&gs_emit);
    assert_eq!(
        analyze_program(&gs_emit_bytes).inferred_stage,
        Rdna2InferredStage::Mesh
    );
    assert!(extract_mesh_metadata(&decode_program(&gs_emit_bytes)).is_mesh_shader);

    // 5) s_sendmsg(MSG_GS_DONE) + exp pos0 -> Mesh
    let mut gs_done = Vec::new();
    gs_done.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [0, 1, 2, 3]));
    gs_done.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_DONE)));
    gs_done.push(enc_sopp(0x01, 0));
    let gs_done_bytes = words_to_bytes(&gs_done);
    assert_eq!(
        analyze_program(&gs_done_bytes).inferred_stage,
        Rdna2InferredStage::Mesh
    );
    assert!(extract_mesh_metadata(&decode_program(&gs_done_bytes)).is_mesh_shader);

    // 6) 3-record Xbox Scarlett preamble with non-standard record-2 metadata literal + mesh body
    let mut preambled_mesh = vec![
        0xd580_0001, 0x03fe_0100, 0x1122_3344, // record 0
        0xd580_0002, 0x03fe_0100, 0x5566_7788, // record 1
        0xd580_0003, 0x03fe_0100, 0x99aa_bbcc, // record 2 (custom payload)
        0xbfa0_0003, // s_inst_prefetch 0x3 at +0x24
        enc_sopp(0x10, u16::from(SENDMSG_ID_GS_ALLOC_REQ)),
    ];
    preambled_mesh.extend_from_slice(&enc_exp(20, 0x1, false, true, false, [4, 0, 0, 0]));
    preambled_mesh.push(enc_sopp(0x01, 0));
    let preambled_bytes = words_to_bytes(&preambled_mesh);
    assert_eq!(rdna2_code_start_offset(&preambled_bytes), XBOX_SHADER_PREAMBLE_LEN);
    assert_eq!(
        analyze_program(&preambled_bytes).inferred_stage,
        Rdna2InferredStage::Mesh
    );

    // Negative 1: Plain VS (pos0 + param0) must remain Vertex, never Mesh.
    let mut plain_vs = Vec::new();
    plain_vs.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [0, 1, 2, 3]));
    plain_vs.extend_from_slice(&enc_exp(32, 0xF, false, true, false, [4, 5, 6, 7]));
    plain_vs.push(enc_sopp(0x01, 0));
    let plain_vs_bytes = words_to_bytes(&plain_vs);
    assert_eq!(
        analyze_program(&plain_vs_bytes).inferred_stage,
        Rdna2InferredStage::Vertex
    );
    assert!(!extract_mesh_metadata(&decode_program(&plain_vs_bytes)).is_mesh_shader);

    // Negative 2: SM 6.0 VS using DS wave swizzle + exp pos0 must remain Vertex.
    let mut wave_vs = vec![
        (0b110110u32 << 26) | (0x35u32 << 18) | 0x801B, // ds_swizzle_b32 w0
        (1u32 << 24),                                    // ds_swizzle_b32 w1
    ];
    wave_vs.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [0, 1, 2, 3]));
    wave_vs.push(enc_sopp(0x01, 0));
    let wave_vs_bytes = words_to_bytes(&wave_vs);
    assert_eq!(
        analyze_program(&wave_vs_bytes).inferred_stage,
        Rdna2InferredStage::Vertex
    );
    assert!(!extract_mesh_metadata(&decode_program(&wave_vs_bytes)).is_mesh_shader);

    // Negative 3: Plain PS (v_interp + exp mrt0 + s_sendmsg(INTERRUPT)) must remain Pixel.
    let mut plain_ps = vec![
        enc_vintrp(0, 2, 0, 0, 0),
        enc_sopp(0x10, u16::from(SENDMSG_ID_INTERRUPT)),
    ];
    plain_ps.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [2, 2, 2, 2]));
    plain_ps.push(enc_sopp(0x01, 0));
    let plain_ps_bytes = words_to_bytes(&plain_ps);
    assert_eq!(
        analyze_program(&plain_ps_bytes).inferred_stage,
        Rdna2InferredStage::Pixel
    );
    assert!(!extract_mesh_metadata(&decode_program(&plain_ps_bytes)).is_mesh_shader);

    // Negative 4: Plain CS (smem + barrier + s_sendmsg(GET_DOORBELL)) must remain Compute.
    let mut plain_cs = Vec::new();
    plain_cs.extend_from_slice(&enc_smem(0x00, 4, 0, 0x7D, 0, false, false));
    plain_cs.push(enc_sopp(0x0A, 0));
    plain_cs.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GET_DOORBELL)));
    plain_cs.push(enc_sopp(0x01, 0));
    let plain_cs_bytes = words_to_bytes(&plain_cs);
    assert_eq!(
        analyze_program(&plain_cs_bytes).inferred_stage,
        Rdna2InferredStage::Compute
    );
    assert!(!extract_mesh_metadata(&decode_program(&plain_cs_bytes)).is_mesh_shader);
}
