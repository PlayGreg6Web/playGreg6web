//! Core RDNA2 ISA decoder, stage inference, and summary unit tests.

use crate::convert::fnv1a_64;

use super::*;

pub(super) fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

// Synthetic RDNA2 (GFX10.3) instruction encoders for unit tests:
pub(super) fn enc_sopp(op: u8, simm16: u16) -> u32 {
    (0b1011_1111_1u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
}

pub(super) fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
    (0b1011_1110_1u32 << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(op) << 8)
        | u32::from(ssrc0)
}

pub(super) fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b10u32 << 30)
        | (u32::from(op & 0x7F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

pub(super) fn enc_sopk(op: u8, sdst: u8, simm16: u16) -> u32 {
    (0b1011u32 << 28)
        | (u32::from(op & 0x1F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | u32::from(simm16)
}

pub(super) fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b1011_1111_0u32 << 23)
        | (u32::from(op & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

pub(super) fn enc_smem(op: u8, sdata: u8, sbase_pair: u8, soffset: u8, offset: i32, glc: bool, dlc: bool) -> [u32; 2] {
    let w0 = (0b111101u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(glc) << 16)
        | (u32::from(dlc) << 14)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase_pair & 0x3F);
    let w1 = (u32::from(soffset & 0x7F) << 25) | ((offset as u32) & 0x001F_FFFF);
    [w0, w1]
}

pub(super) fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b0111_111u32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op) << 9)
        | u32::from(src0 & 0x1FF)
}

pub(super) fn enc_vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
    (0b0111_110u32 << 25)
        | (u32::from(op) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

pub(super) fn enc_vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (u32::from(op & 0x3F) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn enc_vop3(
    op: u16,
    vdst: u8,
    src0: u16,
    src1: u16,
    src2: u16,
    clamp: bool,
    omod: u8,
    abs: u8,
    neg: u8,
) -> [u32; 2] {
    let w0 = (0b110101u32 << 26)
        | (u32::from(op & 0x3FF) << 16)
        | (u32::from(clamp) << 15)
        | (u32::from(abs & 0x7) << 8)
        | u32::from(vdst);
    let w1 = (u32::from(neg & 0x7) << 29)
        | (u32::from(omod & 0x3) << 27)
        | (u32::from(src2 & 0x1FF) << 18)
        | (u32::from(src1 & 0x1FF) << 9)
        | u32::from(src0 & 0x1FF);
    [w0, w1]
}

pub(super) fn enc_vintrp(op: u8, vdst: u8, attr: u8, attrchan: u8, vsrc: u8) -> u32 {
    (0b110010u32 << 26)
        | (u32::from(vdst) << 18)
        | (u32::from(op & 0x3) << 16)
        | (u32::from(attr & 0x3F) << 10)
        | (u32::from(attrchan & 0x3) << 8)
        | u32::from(vsrc)
}

pub(super) fn enc_exp(target: u8, en: u8, compr: bool, done: bool, vm: bool, vsrc: [u8; 4]) -> [u32; 2] {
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

#[allow(clippy::too_many_arguments)]
pub(super) fn enc_mimg(op: u8, dmask: u8, dim: u8, vaddr: u8, vdata: u8, srsrc: u8, ssamp: u8) -> [u32; 2] {
    let w0 = (0b111100u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3)
        | u32::from((op >> 7) & 0x1);
    let w1 = (u32::from(ssamp & 0x1F) << 21)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

#[test]
fn decodes_synthetic_vs_fullscreen_triangle_program() {
    // Synthetic fullscreen-triangle VS:
    //   v_mov_b32 v1, 0.0 (inline 0 -> 128)
    //   v_mov_b32 v2, 1.0 (inline 1.0 -> 242)
    //   v_add_f32 v3, v0, v1
    //   exp pos0 v0, v1, v2, v3 done
    //   exp param0 v0, v1, off, off
    //   s_endpgm
    let mut words = Vec::new();
    words.push(enc_vop1(0x01, 1, 128)); // v_mov_b32 v1, 0
    words.push(enc_vop1(0x01, 2, 242)); // v_mov_b32 v2, 1.0
    words.push(enc_vop2(0x03, 3, 256 + 0, 1)); // v_add_f32 v3, v0, v1
    words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [0, 1, 2, 3])); // pos0
    words.extend_from_slice(&enc_exp(32, 0x3, false, true, false, [0, 1, 0, 0])); // param0 done
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let bytes = words_to_bytes(&words);
    let insts = decode_program(&bytes);
    assert_eq!(insts.len(), 6);
    assert_eq!(insts[0].format_text(), "v_mov_b32 v1, 0");
    assert_eq!(insts[1].format_text(), "v_mov_b32 v2, 1.0");
    assert_eq!(insts[2].format_text(), "v_add_f32 v3, v0, v1");
    assert_eq!(insts[3].format_text(), "exp pos0 v0, v1, v2, v3");
    assert_eq!(insts[4].format_text(), "exp param0 v0, v1, off, off done");
    assert_eq!(insts[5].format_text(), "s_endpgm");

    let summary = analyze_program(&bytes);
    assert_eq!(summary.inferred_stage, Rdna2InferredStage::Vertex);
    assert_eq!(summary.instruction_count, 6);
    assert_eq!(summary.endpgm_count, 1);
    assert_eq!(summary.first_endpgm_offset, Some(28));
    assert_eq!(summary.exports.len(), 2);
    assert_eq!(summary.exports[0].target, Rdna2ExportTarget::Pos(0));
    assert_eq!(summary.exports[1].target, Rdna2ExportTarget::Param(0));
    assert!(summary.exports[1].done);
    assert_eq!(summary.max_vgpr, Some(3));
    assert_eq!(summary.max_sgpr, None);
    assert_eq!(summary.fnv1a_hash, fnv1a_64(&bytes));

    let disasm = format_disasm(&bytes, None);
    assert!(disasm.contains("; stage:        vertex"));
    assert!(disasm.contains("exp pos0 v0, v1, v2, v3"));
    assert!(disasm.contains("exp param0 v0, v1, off, off done"));

    let json = summary.to_json();
    assert!(json.contains("\"inferred_stage\": \"vertex\""));
    assert!(json.contains("\"target\": \"pos0\""));
    assert!(json.contains("\"target\": \"param0\""));
}

#[test]
fn decodes_synthetic_ps_splash_blit_program() {
    // Synthetic splash-blit PS:
    //   v_interp_p1_f32 v2, v0, attr0.x
    //   v_interp_p2_f32 v2, v1, attr0.x
    //   v_interp_p1_f32 v3, v0, attr0.y
    //   v_interp_p2_f32 v3, v1, attr0.y
    //   s_load_dwordx4 s[4:7], s[0:1], 0x10 glc
    //   s_waitcnt lgkmcnt(0)
    //   image_sample v4, v2, s[8:15], s[4:7] dmask:0xf dim:1
    //   s_waitcnt vmcnt(0)
    //   exp mrt0 v4, v5, v6, v7 done vm
    //   s_endpgm
    let mut words = Vec::new();
    words.push(enc_vintrp(0, 2, 0, 0, 0));
    words.push(enc_vintrp(1, 2, 0, 0, 1));
    words.push(enc_vintrp(0, 3, 0, 1, 0));
    words.push(enc_vintrp(1, 3, 0, 1, 1));
    words.extend_from_slice(&enc_smem(0x02, 4, 0, 0x7D, 0x10, true, false)); // s_load_dwordx4 s[4:7], s[0:1], 0x10 glc
    // waitcnt lgkmcnt(0): vmcnt=0x3F (bits 3:0=0xF, bits 15:14=0x3), expcnt=7 (bits 6:4=7), lgkmcnt=0 (bits 13:8=0)
    let wait_lgkm0: u16 = 0xC07F;
    words.push(enc_sopp(0x0C, wait_lgkm0));
    // image_sample op=0x20, dmask=0xF, dim=1 (2D), vaddr=v2, vdata=v4, srsrc=2 (s[8:15]), ssamp=1 (s[4:7])
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 2, 4, 2, 1));
    // waitcnt vmcnt(0): vmcnt=0, expcnt=7, lgkmcnt=0x3F
    let wait_vm0: u16 = 0x3F70;
    words.push(enc_sopp(0x0C, wait_vm0));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7])); // mrt0 done vm
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let bytes = words_to_bytes(&words);
    let insts = decode_program(&bytes);
    assert_eq!(insts.len(), 10);
    assert_eq!(insts[0].format_text(), "v_interp_p1_f32 v2, v0, attr0.x");
    assert_eq!(insts[1].format_text(), "v_interp_p2_f32 v2, v1, attr0.x");
    assert_eq!(
        insts[4].format_text(),
        "s_load_dwordx4 s[4:7], s[0:1], 0x10 glc"
    );
    assert_eq!(insts[5].format_text(), "s_waitcnt lgkmcnt(0)");
    assert_eq!(
        insts[6].format_text(),
        "image_sample v4, v2, s[8:15], s[4:7] dmask:0xf dim:1"
    );
    assert_eq!(insts[7].format_text(), "s_waitcnt vmcnt(0)");
    assert_eq!(insts[8].format_text(), "exp mrt0 v4, v5, v6, v7 done vm");
    assert_eq!(insts[9].format_text(), "s_endpgm");

    let summary = analyze_program(&bytes);
    assert_eq!(summary.inferred_stage, Rdna2InferredStage::Pixel);
    assert!(summary.has_vintrp);
    assert_eq!(summary.exports.len(), 1);
    assert_eq!(summary.exports[0].target, Rdna2ExportTarget::Mrt(0));
    assert!(summary.exports[0].done);
    assert!(summary.exports[0].vm);
    assert_eq!(summary.smem_base_sgprs, vec![0]);
    assert_eq!(summary.smem_refs.len(), 1);
    assert_eq!(summary.smem_refs[0].byte_offset, 0x10);
    assert!(summary.smem_refs[0].glc);
    assert_eq!(summary.resource_refs.len(), 1);
    assert_eq!(summary.resource_refs[0].encoding, Rdna2Encoding::Mimg);
    assert_eq!(summary.resource_refs[0].srsrc_sgpr, 8);
    assert_eq!(summary.resource_refs[0].ssamp_sgpr, Some(4));
    assert_eq!(summary.resource_refs[0].dmask, Some(0xF));
    assert_eq!(summary.max_sgpr, Some(15));
    assert_eq!(summary.max_vgpr, Some(7));

    let json = to_json_with_disasm(&summary, &insts, Some(4));
    assert!(json.contains("\"inferred_stage\": \"pixel\""));
    assert!(json.contains("\"srsrc_sgpr\": 8, \"ssamp_sgpr\": 4"));
    assert!(json.contains("\"shown_instructions\": 4"));
}

#[test]
fn decodes_64bit_literals_vop3_branches_and_compute_stage() {
    let mut words = Vec::new();
    // 0x00: s_mov_b32 s2, 0xdeadbeef (SOP1 with src0 == 0xFF literal -> 8 bytes)
    words.push(enc_sop1(0x03, 2, 0xFF));
    words.push(0xDEAD_BEEF);
    // 0x08: s_add_u32 s3, s2, 0x00000100 (SOP2 with src1 == 0xFF literal -> 8 bytes)
    words.push(enc_sop2(0x00, 3, 2, 0xFF));
    words.push(0x0000_0100);
    // 0x10: s_cmp_eq_u32 s3, 0x00000042 (SOPC with src1 == 0xFF literal -> 8 bytes)
    words.push(enc_sopc(0x06, 3, 0xFF));
    words.push(0x0000_0042);
    // 0x18: s_cbranch_scc1 +4 dwords -> target = 0x18 + 4 + 16 = 0x2c
    words.push(enc_sopp(0x05, 4u16));
    // 0x1c: v_fmamk_f32 v0, v1, 0x3f000000, v2 (always 64-bit!)
    words.push(enc_vop2(0x2C, 0, 256 + 1, 2));
    words.push(0x3F00_0000);
    // 0x24: v_fma_f32 v4, |v0|, -v1, v2 clamp mul:2 (VOP3 -> 8 bytes)
    words.extend_from_slice(&enc_vop3(0x14B, 4, 256 + 0, 256 + 1, 256 + 2, true, 1, 0b001, 0b010));
    // 0x2c: s_load_dword s8, s[0:1], 0x0 (SMEM -> 8 bytes)
    words.extend_from_slice(&enc_smem(0x00, 8, 0, 0x7D, 0, false, true));
    // 0x34: s_setreg_imm32_b32 hwreg(0x0001), 0x12345678 (SOPK 64-bit!)
    words.push(enc_sopk(0x15, 0, 0x0001));
    words.push(0x1234_5678);
    // 0x3c: s_branch -2 dwords -> target = 0x3c + 4 - 8 = 0x38
    words.push(enc_sopp(0x02, (-2i16) as u16));
    // 0x40: v_cmp_lt_f32 vcc, 0x40000000, v4 (VOPC with literal -> 8 bytes)
    words.push(enc_vopc(0x01, 0xFF, 4));
    words.push(0x4000_0000);
    // 0x48: s_waitcnt_vscnt null, 0x0000 (SOPK 0x17)
    words.push(enc_sopk(0x17, 125, 0));
    // 0x4c: s_endpgm
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let insts = decode_program(&bytes);
    assert_eq!(insts.len(), 12);

    assert_eq!(insts[0].size, 8);
    assert_eq!(insts[0].format_text(), "s_mov_b32 s2, 0xdeadbeef");
    assert_eq!(insts[1].size, 8);
    assert_eq!(insts[1].format_text(), "s_add_u32 s3, s2, 0x00000100");
    assert_eq!(insts[2].size, 8);
    assert_eq!(insts[2].format_text(), "s_cmp_eq_u32 s3, 0x00000042");
    assert_eq!(insts[3].offset, 0x18);
    assert_eq!(
        insts[3].detail,
        Rdna2Detail::Sopp {
            op: 0x05,
            simm16: 4,
            branch_target: Some(0x2C),
        }
    );
    assert_eq!(insts[4].size, 8);
    assert_eq!(insts[4].format_text(), "v_fmamk_f32 v0, v1, 0x3f000000, v2");
    assert_eq!(insts[5].size, 8);
    assert_eq!(
        insts[5].format_text(),
        "v_fma_f32 v4, |v0|, -v1, v2 clamp mul:2"
    );
    assert_eq!(insts[6].offset, 0x2C);
    assert_eq!(insts[6].format_text(), "s_load_dword s8, s[0:1], 0x0 dlc");
    assert_eq!(insts[7].size, 8);
    assert_eq!(
        insts[7].format_text(),
        "s_setreg_imm32_b32 hwreg(0x0001), 0x12345678"
    );
    assert_eq!(insts[8].offset, 0x3C);
    assert_eq!(
        insts[8].detail,
        Rdna2Detail::Sopp {
            op: 0x02,
            simm16: (-2i16) as u16,
            branch_target: Some(0x38),
        }
    );
    assert_eq!(insts[9].size, 8);
    assert_eq!(insts[9].format_text(), "v_cmp_lt_f32 vcc, 0x40000000, v4");
    assert_eq!(insts[10].format_text(), "s_waitcnt_vscnt null, 0x0000");
    assert_eq!(insts[11].format_text(), "s_endpgm");

    let summary = analyze_program(&bytes);
    assert_eq!(summary.inferred_stage, Rdna2InferredStage::Compute);
    assert_eq!(summary.branches.len(), 2);
    assert_eq!(summary.branches[0].target_offset, 0x2C);
    assert!(summary.branches[0].conditional);
    assert_eq!(summary.branches[1].target_offset, 0x38);
    assert!(!summary.branches[1].conditional);
    assert_eq!(summary.truncated_instructions, 0);
}

#[test]
fn decodes_mubuf_mtbuf_flat_ds_and_unknown_encodings() {
    let mut words = Vec::new();
    // MUBUF buffer_load_dword v0, v1, s[4:7], s0 offen offset:16 glc
    let mubuf_w0 = (0b111000u32 << 26) | (0x0Cu32 << 18) | (1 << 14) | (1 << 12) | 16;
    let mubuf_w1 = (1u32 << 16) | 1; // srsrc=1 (s[4:7]), vdata=0, vaddr=1, soffset=s0
    words.extend_from_slice(&[mubuf_w0, mubuf_w1]);

    // MTBUF tbuffer_load_format_xyzw v2, off, s[8:11], 0 format:4
    let mtbuf_w0 = (0b111010u32 << 26) | (4u32 << 19) | (3u32 << 16);
    let mtbuf_w1 = (128u32 << 24) | (2u32 << 16) | (2u32 << 8);
    words.extend_from_slice(&[mtbuf_w0, mtbuf_w1]);

    // FLAT global_load_dword v3, v4, s[12:13] offset:-4
    let flat_w0 = (0b110111u32 << 26) | (0x0Cu32 << 18) | (2u32 << 14) | ((-4i16 as u16 as u32) & 0xFFF);
    let flat_w1 = (3u32 << 24) | (12u32 << 16) | 4;
    words.extend_from_slice(&[flat_w0, flat_w1]);

    // DS ds_read_b32 v5, v6, v0 offset0:8
    let ds_w0 = (0b110110u32 << 26) | (0x36u32 << 18) | 8;
    let ds_w1 = (5u32 << 24) | 6;
    words.extend_from_slice(&[ds_w0, ds_w1]);

    // Unknown 6-bit prefix 0b111111 (0x3F)
    words.push(0xFFFF_FFFF);

    let bytes = words_to_bytes(&words);
    let insts = decode_program(&bytes);
    assert_eq!(insts.len(), 5);
    assert_eq!(insts[0].encoding, Rdna2Encoding::Mubuf);
    assert_eq!(
        insts[0].format_text(),
        "buffer_load_dword v0, v1, s[4:7], s0 offen offset:16 glc"
    );
    assert_eq!(insts[1].encoding, Rdna2Encoding::Mtbuf);
    assert_eq!(
        insts[1].format_text(),
        "tbuffer_load_format_xyzw v2, off, s[8:11], 0 format:4"
    );
    assert_eq!(insts[2].encoding, Rdna2Encoding::Flat);
    assert_eq!(
        insts[2].format_text(),
        "global_load_dword v3, v4, s[12:13] offset:-4"
    );
    assert_eq!(insts[3].encoding, Rdna2Encoding::Ds);
    assert_eq!(insts[3].format_text(), "ds_read_b32 v5, v6, v0 offset0:8");
    assert_eq!(insts[4].encoding, Rdna2Encoding::Unknown);

    let summary = analyze_program(&bytes);
    assert!(summary.has_lds);
    assert_eq!(summary.unknown_instructions, 1);
    assert_eq!(summary.resource_refs.len(), 2);
    assert_eq!(summary.resource_refs[0].srsrc_sgpr, 4);
    assert_eq!(summary.resource_refs[1].srsrc_sgpr, 8);
}

#[test]
fn handles_empty_misaligned_truncated_and_arbitrary_buffers_without_panicking() {
    // Empty and sub-word buffers
    for len in 0..=3 {
        let buf = vec![0xAAu8; len];
        let summary = analyze_program(&buf);
        assert_eq!(summary.instruction_count, 0);
        assert_eq!(summary.trailing_bytes, len);
        assert_eq!(summary.inferred_stage, Rdna2InferredStage::Unknown);
        let _ = format_disasm(&buf, None);
        let _ = summary.to_json();
    }

    // Truncated 64-bit instructions (only first 4 bytes present)
    let truncated_words = [
        enc_smem(0x02, 0, 0, 0x7D, 0, false, false)[0], // SMEM missing w1
        enc_exp(12, 0xF, false, true, false, [0, 1, 2, 3])[0], // EXP missing w1
        enc_vop3(0x14B, 0, 0, 0, 0, false, 0, 0, 0)[0], // VOP3 missing w1
        enc_vop2(0x2C, 0, 256, 1),                      // v_fmamk_f32 missing literal
        enc_sop1(0x03, 0, 0xFF),                        // s_mov_b32 literal missing
        enc_sopk(0x15, 0, 0x0001),                      // s_setreg_imm32_b32 missing literal
        enc_mimg(0x20, 0xF, 1, 0, 0, 0, 0)[0],          // MIMG missing w1
    ];
    for w0 in truncated_words {
        let mut buf = w0.to_le_bytes().to_vec();
        buf.push(0x99); // misaligned +1 byte
        let insts = decode_program(&buf);
        assert_eq!(insts.len(), 1);
        assert!(insts[0].truncated);
        assert_eq!(insts[0].size, 4);
        let summary = analyze_program(&buf);
        assert_eq!(summary.truncated_instructions, 1);
        assert_eq!(summary.trailing_bytes, 1);
    }

    // Sweep pseudo-random deterministic byte streams of varying lengths
    let mut state: u64 = 0x1234_5678_9ABC_DEF0;
    let mut fuzz_buf = Vec::with_capacity(515);
    for _ in 0..515 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        fuzz_buf.push((state & 0xFF) as u8);
    }
    let summary = analyze_program(&fuzz_buf);
    assert_eq!(summary.byte_len, 515);
    assert_eq!(summary.trailing_bytes, 3);
    let _ = format_disasm(&fuzz_buf, Some(32));
    let _ = summary.to_json();
}

#[test]
fn decodes_v_cndmask_b32_gfx10_vop2_0x00_and_vop3_0x100_encodings() {
    let mut words = Vec::new();
    words.push(enc_vop2(0x00, 3, 256 + 1, 2)); // v_cndmask_b32 v3, v1, v2, vcc
    words.extend_from_slice(&enc_vop3(0x100, 4, 256 + 1, 256 + 2, 10, false, 0, 0, 0)); // v_cndmask_b32 v4, v1, v2, s10
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let insts = decode_program(&bytes);
    assert_eq!(insts.len(), 3);
    assert_eq!(insts[0].mnemonic, "v_cndmask_b32");
    assert_eq!(insts[0].format_text(), "v_cndmask_b32 v3, v1, v2, vcc");
    assert_eq!(insts[1].mnemonic, "v_cndmask_b32");
    assert_eq!(insts[1].format_text(), "v_cndmask_b32 v4, v1, v2, s10");
}

#[test]
fn decodes_gfx10_vop2_opcode_slots_with_madk_literal_words() {
    // (VOP2 opcode, expected GFX10.3 mnemonic) â€” slots verified against the RDNA2 ISA table.
    let table: [(u8, &str); 27] = [
        (0x01, "v_cndmask_b32"),
        (0x02, "v_dot2c_f32_f16"),
        (0x0A, "v_mul_hi_i32_i24"),
        (0x0C, "v_mul_hi_u32_u24"),
        (0x16, "v_lshrrev_b32"),
        (0x18, "v_ashrrev_i32"),
        (0x1A, "v_lshlrev_b32"),
        (0x1B, "v_and_b32"),
        (0x1C, "v_or_b32"),
        (0x1D, "v_xor_b32"),
        (0x1E, "v_xnor_b32"),
        (0x1F, "v_mac_f32"),
        (0x25, "v_add_nc_u32"),
        (0x26, "v_sub_nc_u32"),
        (0x27, "v_subrev_nc_u32"),
        (0x28, "v_add_co_ci_u32"),
        (0x29, "v_sub_co_ci_u32"),
        (0x2A, "v_subrev_co_ci_u32"),
        (0x2B, "v_fmac_f32"),
        (0x2F, "v_cvt_pkrtz_f16_f32"),
        (0x32, "v_add_f16"),
        (0x36, "v_fmac_f16"),
        (0x39, "v_max_f16"),
        (0x3A, "v_min_f16"),
        (0x3B, "v_ldexp_f16"),
        (0x3C, "v_pk_fmac_f16"),
        (0x17, "vop2_op_0x17"),
    ];
    for (op, name) in table {
        let bytes = words_to_bytes(&[enc_vop2(op, 1, 256 + 2, 3)]);
        let inst = decode_instruction(&bytes, 0).expect("decodes");
        assert_eq!(inst.encoding, Rdna2Encoding::Vop2);
        assert_eq!(inst.mnemonic, name, "VOP2 op {op:#04x}");
        assert_eq!(inst.size, 4, "{name} must not consume a literal");
        assert!(!inst.truncated);
    }

    // *mk*/*ak* forms always carry a trailing K dword, even with a non-literal src0.
    let words = [
        enc_vop2(0x20, 4, 256 + 5, 6), // v_madmk_f32 v4, v5, K, v6
        0x4000_0000,
        enc_vop2(0x21, 4, 128 + 1, 6), // v_madak_f32 v4, 1, v6, K
        0x3F80_0000,
        enc_vop2(0x2C, 7, 256 + 8, 9), // v_fmamk_f32 v7, v8, K, v9
        0x4040_0000,
        enc_vop2(0x2D, 7, 242, 9), // v_fmaak_f32 v7, 1.0, v9, K
        0x4080_0000,
        enc_vop2(0x28, 1, 256 + 2, 3), // v_add_co_ci_u32 v1, vcc, v2, v3, vcc
        enc_sopp(0x01, 0),
    ];
    let insts = decode_program(&words_to_bytes(&words));
    let summary: Vec<(usize, usize, String)> = insts
        .iter()
        .map(|i| (i.offset, i.size, i.format_text()))
        .collect();
    assert_eq!(
        summary,
        vec![
            (0, 8, "v_madmk_f32 v4, v5, 0x40000000, v6".to_string()),
            (8, 8, "v_madak_f32 v4, 1, v6, 0x3f800000".to_string()),
            (16, 8, "v_fmamk_f32 v7, v8, 0x40400000, v9".to_string()),
            (24, 8, "v_fmaak_f32 v7, 1.0, v9, 0x40800000".to_string()),
            (32, 4, "v_add_co_ci_u32 v1, vcc, v2, v3, vcc".to_string()),
            (36, 4, "s_endpgm".to_string()),
        ]
    );

    // A *mk* form at the end of the buffer without its K dword is reported truncated.
    let truncated = decode_program(&words_to_bytes(&[enc_vop2(0x20, 4, 256 + 5, 6)]));
    assert_eq!(truncated.len(), 1);
    assert!(truncated[0].truncated);
}

#[test]
fn decodes_vop3b_co_ci_sdst_and_64bit_vop3_ops() {
    // v_add_co_ci_u32_e64 v7, s[4:5], v1, v2, vcc (VOP3B: sdst in bits [14:8], carry-in src2)
    let w0 = (0b110101u32 << 26) | (0x128u32 << 16) | (4u32 << 8) | 7;
    let w1 = (106u32 << 18) | ((256u32 + 2) << 9) | (256 + 1);
    let mut words = vec![w0, w1];
    words.extend_from_slice(&enc_vop3(0x300, 2, 128 + 4, 256 + 6, 0, false, 0, 0, 0)); // v_lshrrev_b64
    words.extend_from_slice(&enc_vop3(0x16A, 3, 256 + 1, 256 + 2, 0, false, 0, 0, 0)); // v_mul_hi_u32
    words.extend_from_slice(&enc_vop3(0x088, 106, 256 + 1, 0xFF, 0, false, 0, 0, 0)); // v_cmp_class_f32
    words.push(0x3FF);
    let insts = decode_program(&words_to_bytes(&words));
    assert_eq!(insts.len(), 4);
    assert_eq!(insts[0].mnemonic, "v_add_co_ci_u32");
    assert_eq!(
        insts[0].format_text(),
        "v_add_co_ci_u32 v7, s4, v1, v2, vcc_lo"
    );
    match insts[0].detail {
        Rdna2Detail::Vop3 { sdst, src2, .. } => {
            assert_eq!(sdst, Some(4));
            assert_eq!(src2, 106);
        }
        ref other => panic!("unexpected detail {other:?}"),
    }
    assert_eq!(insts[1].mnemonic, "v_lshrrev_b64");
    assert_eq!(insts[2].mnemonic, "v_mul_hi_u32");
    assert_eq!(insts[3].mnemonic, "v_cmp_class_f32");
    assert_eq!(insts[3].size, 12);
    assert_eq!(
        insts[3].format_text(),
        "v_cmp_class_f32 vcc_lo, v1, 0x000003ff"
    );
}

#[test]
fn decodes_sopc_bitcmp_and_gfx10_64bit_compare_slots_with_pair_operands() {
    let words = [
        enc_sopc(0x0C, 3, 128 + 5),   // s_bitcmp0_b32 s3, 5
        enc_sopc(0x0D, 3, 128 + 31),  // s_bitcmp1_b32 s3, 31
        enc_sopc(0x0E, 4, 128 + 33),  // s_bitcmp0_b64 s[4:5], 33
        enc_sopc(0x0F, 106, 128 + 1), // s_bitcmp1_b64 vcc, 1
        enc_sopc(0x12, 4, 6),         // s_cmp_eq_u64 s[4:5], s[6:7]
        enc_sopc(0x13, 106, 126),     // s_cmp_lg_u64 vcc, exec
        enc_sopc(0x13, 4, 0xFF),      // s_cmp_lg_u64 s[4:5], lit
        0x1234_5678,
        enc_sopc(0x10, 4, 6), // GFX9-only s_setvskip slot: unknown on GFX10
        enc_sopc(0x11, 4, 6), // GFX9-only s_set_gpr_idx_on slot: unknown on GFX10
    ];
    let texts: Vec<String> = decode_program(&words_to_bytes(&words))
        .iter()
        .map(Rdna2Instruction::format_text)
        .collect();
    assert_eq!(
        texts,
        vec![
            "s_bitcmp0_b32 s3, 5",
            "s_bitcmp1_b32 s3, 31",
            "s_bitcmp0_b64 s[4:5], 33",
            "s_bitcmp1_b64 vcc, 1",
            "s_cmp_eq_u64 s[4:5], s[6:7]",
            "s_cmp_lg_u64 vcc, exec",
            "s_cmp_lg_u64 s[4:5], 0x12345678",
            "sopc_op_0x10 s4, s6",
            "sopc_op_0x11 s4, s6",
        ]
    );
}

#[test]
fn decodes_64bit_sop2_ops_with_sgpr_pair_operands() {
    let words = [
        enc_sop2(0x0F, 8, 4, 6),         // s_and_b64 s[8:9], s[4:5], s[6:7]
        enc_sop2(0x15, 106, 126, 106),   // s_andn2_b64 vcc, exec, vcc
        enc_sop2(0x11, 126, 126, 0),     // s_or_b64 exec, exec, s[0:1]
        enc_sop2(0x13, 10, 4, 193),      // s_xor_b64 s[10:11], s[4:5], -1
        enc_sop2(0x0B, 12, 128 + 1, 4),  // s_cselect_b64 s[12:13], 1, s[4:5]
        enc_sop2(0x21, 14, 4, 128 + 36), // s_lshr_b64 s[14:15], s[4:5], 36
        enc_sop2(0x35, 16, 3, 0xFF),     // s_mul_hi_u32 s16, s3, lit
        0xDEAD_BEEF,
        enc_sop2(0x36, 17, 3, 4), // s_mul_hi_i32 s17, s3, s4
    ];
    let texts: Vec<String> = decode_program(&words_to_bytes(&words))
        .iter()
        .map(Rdna2Instruction::format_text)
        .collect();
    assert_eq!(
        texts,
        vec![
            "s_and_b64 s[8:9], s[4:5], s[6:7]",
            "s_andn2_b64 vcc, exec, vcc",
            "s_or_b64 exec, exec, s[0:1]",
            "s_xor_b64 s[10:11], s[4:5], -1",
            "s_cselect_b64 s[12:13], 1, s[4:5]",
            "s_lshr_b64 s[14:15], s[4:5], 36",
            "s_mul_hi_u32 s16, s3, 0xdeadbeef",
            "s_mul_hi_i32 s17, s3, s4",
        ]
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn enc_vop3p(
    op: u8,
    vdst: u8,
    src0: u16,
    src1: u16,
    src2: u16,
    clamp: bool,
    op_sel: u8,
    op_sel_hi: u8,
    neg_lo: u8,
    neg_hi: u8,
) -> [u32; 2] {
    let w0 = (0b110011u32 << 26)
        | (u32::from(op & 0x7F) << 16)
        | (u32::from(clamp) << 15)
        | (u32::from((op_sel_hi >> 2) & 0x1) << 14)
        | (u32::from(op_sel & 0x7) << 11)
        | (u32::from(neg_hi & 0x7) << 8)
        | u32::from(vdst);
    let w1 = (u32::from(neg_lo & 0x7) << 29)
        | (u32::from(op_sel_hi & 0x3) << 27)
        | (u32::from(src2 & 0x1FF) << 18)
        | (u32::from(src1 & 0x1FF) << 9)
        | u32::from(src0 & 0x1FF);
    [w0, w1]
}

#[test]
fn decodes_vop3p_packed_f16_s_buffer_load_and_mimg_sample_variants() {
    let mut words = Vec::new();
    // v_pk_fma_f16 v4, v1, v2, v3 op_sel:[1,0,0] op_sel_hi:[1,0,1] neg_lo:[1,0,0] neg_hi:[0,1,0] clamp
    words.extend_from_slice(&enc_vop3p(
        0x0E,
        4,
        256 + 1,
        256 + 2,
        256 + 3,
        true,
        0b001,
        0b101,
        0b001,
        0b010,
    ));
    // v_pk_mul_f16 v5, v1, v2 (2-source VOP3P with default op_sel_hi=0b11; unused src2=0xFF must NOT trigger literal!)
    words.extend_from_slice(&enc_vop3p(
        0x10,
        5,
        256 + 1,
        256 + 2,
        0xFF,
        false,
        0,
        0b011,
        0,
        0,
    ));
    // v_pk_add_f16 v6, v4, v5
    words.extend_from_slice(&enc_vop3p(
        0x0F,
        6,
        256 + 4,
        256 + 5,
        0,
        false,
        0,
        0b011,
        0,
        0,
    ));
    // v_pk_min_f16 / v_pk_max_f16
    words.extend_from_slice(&enc_vop3p(0x11, 7, 256 + 4, 256 + 5, 0, false, 0, 0b011, 0, 0));
    words.extend_from_slice(&enc_vop3p(0x12, 8, 256 + 6, 256 + 7, 0, false, 0, 0b011, 0, 0));
    // v_cvt_pkrtz_f16_f32 (VOP2 0x2F and VOP3 0x12F)
    words.push(enc_vop2(0x2F, 9, 256 + 1, 2));
    words.extend_from_slice(&enc_vop3(0x12F, 10, 256 + 3, 256 + 4, 0, true, 0, 0, 0));
    // s_buffer_load_dword / x2 / x4 / x8 / x16
    words.extend_from_slice(&enc_smem(0x08, 4, 0, 0x7D, 0x0, false, false));
    words.extend_from_slice(&enc_smem(0x09, 6, 0, 0x7D, 0x10, false, false));
    words.extend_from_slice(&enc_smem(0x0A, 8, 0, 0x7D, 0x20, false, false));
    words.extend_from_slice(&enc_smem(0x0B, 16, 0, 0x7D, 0x40, false, false));
    words.extend_from_slice(&enc_smem(0x0C, 32, 0, 0x7D, 0x80, false, false));
    // MIMG variants: image_sample_lz (0x27), image_sample_l (0x24), image_sample_b (0x25),
    // image_sample_c (0x28), image_load (0x00), image_load_mip (0x01)
    words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 2, 12, 2, 1));
    words.extend_from_slice(&enc_mimg(0x24, 0x7, 1, 2, 16, 2, 1));
    words.extend_from_slice(&enc_mimg(0x25, 0xF, 1, 2, 20, 2, 1));
    words.extend_from_slice(&enc_mimg(0x28, 0x1, 1, 2, 24, 2, 1));
    words.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 2, 25, 2, 0));
    words.extend_from_slice(&enc_mimg(0x01, 0x3, 1, 2, 29, 2, 0));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let insts = decode_program(&bytes);
    assert_eq!(insts.len(), 19);
    assert_eq!(
        insts[0].format_text(),
        "v_pk_fma_f16 v4, v1, v2, v3 op_sel:[1,0,0] op_sel_hi:[1,0,1] neg_lo:[1,0,0] neg_hi:[0,1,0] clamp"
    );
    assert_eq!(insts[1].size, 8);
    assert_eq!(insts[1].format_text(), "v_pk_mul_f16 v5, v1, v2");
    assert_eq!(insts[2].format_text(), "v_pk_add_f16 v6, v4, v5");
    assert_eq!(insts[3].format_text(), "v_pk_min_f16 v7, v4, v5");
    assert_eq!(insts[4].format_text(), "v_pk_max_f16 v8, v6, v7");
    assert_eq!(insts[5].format_text(), "v_cvt_pkrtz_f16_f32 v9, v1, v2");
    assert_eq!(
        insts[6].format_text(),
        "v_cvt_pkrtz_f16_f32 v10, v3, v4 clamp"
    );
    assert_eq!(
        insts[7].format_text(),
        "s_buffer_load_dword s4, s[0:3], 0x0"
    );
    assert_eq!(
        insts[8].format_text(),
        "s_buffer_load_dwordx2 s[6:7], s[0:3], 0x10"
    );
    assert_eq!(
        insts[9].format_text(),
        "s_buffer_load_dwordx4 s[8:11], s[0:3], 0x20"
    );
    assert_eq!(
        insts[10].format_text(),
        "s_buffer_load_dwordx8 s[16:23], s[0:3], 0x40"
    );
    assert_eq!(
        insts[11].format_text(),
        "s_buffer_load_dwordx16 s[32:47], s[0:3], 0x80"
    );
    assert_eq!(insts[12].mnemonic, "image_sample_lz");
    assert_eq!(insts[13].mnemonic, "image_sample_l");
    assert_eq!(insts[14].mnemonic, "image_sample_b");
    assert_eq!(insts[15].mnemonic, "image_sample_c");
    assert_eq!(insts[16].mnemonic, "image_load");
    assert_eq!(insts[17].mnemonic, "image_load_mip");
    assert_eq!(insts[18].mnemonic, "s_endpgm");

    let summary = analyze_program(&bytes);
    assert_eq!(summary.truncated_instructions, 0);
    assert_eq!(summary.smem_refs.len(), 5);
    assert!(summary.smem_refs.iter().all(|r| r.is_buffer));
    assert_eq!(summary.resource_refs.len(), 6);
}

#[test]
fn decodes_compute_storage_buffer_image_store_lds_and_barrier_ops() {
    let mut words = Vec::new();
    // buffer_load_dwordx4 v4, v0, s[4:7], 0 offen offset:16
    let bld_w0 = (0b111000u32 << 26) | (0x0Eu32 << 18) | (1 << 12) | 16;
    let bld_w1 = (128u32 << 24) | (1u32 << 16) | (4u32 << 8) | 0;
    words.extend_from_slice(&[bld_w0, bld_w1]);
    // buffer_load_ubyte v8, v0, s[4:7], 0 offen
    let bub_w0 = (0b111000u32 << 26) | (0x08u32 << 18) | (1 << 12);
    let bub_w1 = (128u32 << 24) | (1u32 << 16) | (8u32 << 8) | 0;
    words.extend_from_slice(&[bub_w0, bub_w1]);
    // buffer_load_ushort v9, v0, s[4:7], 0 offen
    let bus_w0 = (0b111000u32 << 26) | (0x0Au32 << 18) | (1 << 12);
    let bus_w1 = (128u32 << 24) | (1u32 << 16) | (9u32 << 8) | 0;
    words.extend_from_slice(&[bus_w0, bus_w1]);
    // ds_write2_b32 v0, v1, v4, v5 offset0:0 offset1:4
    let dsw2_w0 = (0b110110u32 << 26) | (0x0Eu32 << 18) | (4u32 << 8);
    let dsw2_w1 = (5u32 << 16) | (4u32 << 8) | 1;
    words.extend_from_slice(&[dsw2_w0, dsw2_w1]);
    // s_barrier
    words.push(enc_sopp(0x0A, 0));
    // ds_read_b128 v10, v1, v0 offset0:0
    let dsr128_w0 = (0b110110u32 << 26) | (0xFFu32 << 18);
    let dsr128_w1 = (10u32 << 24) | 1;
    words.extend_from_slice(&[dsr128_w0, dsr128_w1]);
    // buffer_store_dwordx4 v10, v0, s[8:11], 0 offen
    let bst_w0 = (0b111000u32 << 26) | (0x1Eu32 << 18) | (1 << 12);
    let bst_w1 = (128u32 << 24) | (2u32 << 16) | (10u32 << 8) | 0;
    words.extend_from_slice(&[bst_w0, bst_w1]);
    // image_store v10, v0, s[12:19] dmask:0xf dim:1
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 10, 3, 0));
    // image_store_mip v10, v0, s[12:19] dmask:0xf dim:1
    words.extend_from_slice(&enc_mimg(0x09, 0xF, 1, 0, 10, 3, 0));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let insts = decode_program(&bytes);
    assert_eq!(insts.len(), 10);
    assert_eq!(insts[0].mnemonic, "buffer_load_dwordx4");
    assert_eq!(insts[1].mnemonic, "buffer_load_ubyte");
    assert_eq!(insts[2].mnemonic, "buffer_load_ushort");
    assert_eq!(insts[3].mnemonic, "ds_write2_b32");
    assert!(insts[3].format_text().contains("v4, v5"));
    assert_eq!(insts[4].mnemonic, "s_barrier");
    assert_eq!(insts[5].mnemonic, "ds_read_b128");
    assert_eq!(insts[6].mnemonic, "buffer_store_dwordx4");
    assert_eq!(insts[7].mnemonic, "image_store");
    assert_eq!(insts[8].mnemonic, "image_store_mip");

    let summary = analyze_program(&bytes);
    assert_eq!(summary.inferred_stage, Rdna2InferredStage::Compute);
    assert!(summary.has_barriers);
    assert!(summary.has_lds);
    assert_eq!(summary.truncated_instructions, 0);

    // Standalone image_store-only program must also infer Compute stage.
    let mut img_only = Vec::new();
    img_only.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 2, 0));
    img_only.push(enc_sopp(0x01, 0));
    let img_summary = analyze_program(&words_to_bytes(&img_only));
    assert_eq!(img_summary.inferred_stage, Rdna2InferredStage::Compute);
}
