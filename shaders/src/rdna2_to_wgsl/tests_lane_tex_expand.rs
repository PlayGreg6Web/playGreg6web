//! Unit tests for bounded `lane_indexed_resource_heap` -> WebGPU 1.0 `BoundedIndexed` expansion.

use super::types::{Rdna2StageOverride, Rdna2TranslateOptions, WgslBindingSource};
use super::wgsl_emit::translate_rdna2_to_wgsl;

fn push_u32(buf: &mut Vec<u8>, w: u32) {
    buf.extend_from_slice(&w.to_le_bytes());
}

fn push_s_mov_b32(buf: &mut Vec<u8>, sdst: u8, ssrc0: u8) {
    push_u32(
        buf,
        (0b1011_1110_1u32 << 23) | (u32::from(sdst) << 16) | (0x03u32 << 8) | u32::from(ssrc0),
    );
}

fn push_s_load_dwordx4(buf: &mut Vec<u8>, sdata: u8, sbase_pair: u8, offset: u32) {
    let w0 = (0b1111_01u32 << 26)
        | (0x02u32 << 18)
        | (u32::from(sdata) << 6)
        | u32::from(sbase_pair);
    let w1 = (0x7Du32 << 25) | (offset & 0x001F_FFFF);
    push_u32(buf, w0);
    push_u32(buf, w1);
}

fn push_s_load_dwordx8_soff(buf: &mut Vec<u8>, sdata: u8, sbase_pair: u8, soffset: u8) {
    let w0 = (0b1111_01u32 << 26)
        | (0x03u32 << 18)
        | (u32::from(sdata) << 6)
        | u32::from(sbase_pair);
    let w1 = u32::from(soffset) << 25;
    push_u32(buf, w0);
    push_u32(buf, w1);
}

fn push_s_buffer_load_dword(buf: &mut Vec<u8>, sdata: u8, sbase_pair: u8, offset: u32) {
    let w0 = (0b1111_01u32 << 26)
        | (0x08u32 << 18)
        | (u32::from(sdata) << 6)
        | u32::from(sbase_pair);
    let w1 = (0x7Du32 << 25) | (offset & 0x001F_FFFF);
    push_u32(buf, w0);
    push_u32(buf, w1);
}

fn push_vop2(buf: &mut Vec<u8>, op: u8, vdst: u8, vsrc1: u8, src0: u16) {
    let w = (u32::from(op) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF);
    push_u32(buf, w);
}

fn push_vop1(buf: &mut Vec<u8>, op: u8, vdst: u8, src0: u16) {
    let w = (0b0111_111u32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op) << 9)
        | u32::from(src0 & 0x1FF);
    push_u32(buf, w);
}

fn push_vop3(buf: &mut Vec<u8>, op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) {
    let w0 = (0b1101_01u32 << 26) | (u32::from(op) << 16) | u32::from(vdst);
    let w1 = u32::from(src0 & 0x1FF)
        | (u32::from(src1 & 0x1FF) << 9)
        | (u32::from(src2 & 0x1FF) << 18);
    push_u32(buf, w0);
    push_u32(buf, w1);
}

fn push_buffer_load_dword_offen(
    buf: &mut Vec<u8>,
    vdata: u8,
    vaddr: u8,
    srsrc_grp: u8,
    offset: u16,
) {
    let w0 = (0b1110_00u32 << 26)
        | (0x0Cu32 << 18)
        | (1u32 << 12) // offen
        | u32::from(offset & 0x0FFF);
    let w1 = (0x80u32 << 24)
        | (u32::from(srsrc_grp) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    push_u32(buf, w0);
    push_u32(buf, w1);
}

fn push_image_sample_2d(
    buf: &mut Vec<u8>,
    vdata: u8,
    vaddr: u8,
    srsrc_grp: u8,
    ssamp_grp: u8,
) {
    let w0 = (0b1111_00u32 << 26)
        | (0x20u32 << 18) // image_sample
        | (0xFu32 << 8)   // dmask=0xF
        | (1u32 << 3);    // dim=1 (2D)
    let w1 = (u32::from(ssamp_grp) << 21)
        | (u32::from(srsrc_grp) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    push_u32(buf, w0);
    push_u32(buf, w1);
}

fn push_exp_mrt0_done(buf: &mut Vec<u8>, v0: u8, v1: u8, v2: u8, v3: u8) {
    let w0 = (0b1111_10u32 << 26) | (1u32 << 11) | 0xFu32;
    let w1 = u32::from(v0)
        | (u32::from(v1) << 8)
        | (u32::from(v2) << 16)
        | (u32::from(v3) << 24);
    push_u32(buf, w0);
    push_u32(buf, w1);
}

fn push_endpgm(buf: &mut Vec<u8>) {
    push_u32(buf, 0xBF81_0000);
}

fn opts_ps() -> Rdna2TranslateOptions {
    Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Pixel,
        ..Default::default()
    }
}

#[test]
fn expands_bounded_cbv_table_lane_indexed_texture_to_index_chains() {
    let mut bytes = Vec::new();
    // s[8:9] = table ptr, s[14:15] = resource heap ptr (s14 = lo, s15 = 0)
    push_s_mov_b32(&mut bytes, 9, 128); // s9 = 0
    push_s_mov_b32(&mut bytes, 15, 128); // s15 = 0
    // s[20:23] = CBV V# from table s[8:9] + 0x280
    push_s_load_dwordx4(&mut bytes, 20, 4, 0x280);
    // s[24:27] = CBV V# from table s[8:9] + 0x40; s19 = cbv[0x1c]
    push_s_load_dwordx4(&mut bytes, 24, 4, 0x40);
    push_s_buffer_load_dword(&mut bytes, 19, 12, 0x1C);
    // s[28:31] = static sampler from table s[8:9] + 0x100
    push_s_load_dwordx4(&mut bytes, 28, 4, 0x100);
    // v8 = min(3, v2) -> bounded 0..4; v10 = v8 << 4; v9 = (v10 | 4) + s19
    push_vop2(&mut bytes, 0x13, 8, 2, 128 + 3); // v_min_u32 v8, 3, v2
    push_vop2(&mut bytes, 0x1A, 10, 8, 128 + 4); // v_lshlrev_b32 v10, 4, v8
    push_vop2(&mut bytes, 0x1C, 9, 10, 128 + 4); // v_or_b32 v9, 4, v10
    push_vop2(&mut bytes, 0x25, 9, 9, 19); // v_add_nc_u32 v9, s19, v9
    // Overwrites v9 in-place (`buffer_load_dword v9, v9, ...`): selector must capture before load!
    push_buffer_load_dword_offen(&mut bytes, 9, 9, 5, 1936);
    push_vop2(&mut bytes, 0x1A, 11, 9, 128 + 5); // v_lshlrev_b32 v11, 5, v9
    push_vop1(&mut bytes, 0x02, 46, 256 + 11); // v_readfirstlane_b32 s46, v11
    push_s_load_dwordx8_soff(&mut bytes, 32, 7, 46); // s[32:39] from heap s[14:15] + s46
    push_image_sample_2d(&mut bytes, 4, 0, 8, 7); // srsrc=s[32:39], ssamp=s[28:31]
    push_exp_mrt0_done(&mut bytes, 4, 5, 6, 7);
    push_endpgm(&mut bytes);

    let out = translate_rdna2_to_wgsl(&bytes, &opts_ps()).expect("must validate under Naga");
    let tex_bindings: Vec<_> = out
        .bindings
        .iter()
        .filter(|b| b.kind.starts_with("texture"))
        .collect();
    assert_eq!(tex_bindings.len(), 4, "expected 4 expanded texture bindings, got {tex_bindings:?}");
    assert!(
        tex_bindings
            .iter()
            .all(|b| matches!(b.source, Some(WgslBindingSource::IndexChain(_)))),
        "every expanded texture binding must be IndexChain, got {tex_bindings:?}"
    );
    assert!(out.wgsl.contains("switch"), "expected switch dispatch in WGSL:\n{}", out.wgsl);
    assert!(
        !out.wgsl.contains("lane_indexed_resource_heap"),
        "lane_indexed_resource_heap should be eliminated"
    );
}

#[test]
fn expands_cndmask_sgpr_ladder_lane_indexed_texture() {
    let mut bytes = Vec::new();
    push_s_mov_b32(&mut bytes, 9, 128);
    push_s_mov_b32(&mut bytes, 15, 128);
    push_s_load_dwordx4(&mut bytes, 20, 4, 0x280); // CBV V#
    push_s_load_dwordx4(&mut bytes, 28, 4, 0x100); // static sampler
    // Load 3 texture heap indices from CBV into s30, s31, s32
    push_s_buffer_load_dword(&mut bytes, 30, 10, 0x10);
    push_s_buffer_load_dword(&mut bytes, 31, 10, 0x20);
    push_s_buffer_load_dword(&mut bytes, 32, 10, 0x30);
    // v_cmp_eq_u32 s4, 1, v2; v_cmp_eq_u32 s6, 2, v2
    push_vop3(&mut bytes, 0x0C2, 4, 128 + 1, 256 + 2, 0);
    push_vop3(&mut bytes, 0x0C2, 6, 128 + 2, 256 + 2, 0);
    // v_mov_b32 v12, s31; v_cndmask_b32 v12, s30, v12, s4; v_cndmask_b32 v12, v12, s32, s6
    push_vop1(&mut bytes, 0x01, 12, 31);
    push_vop3(&mut bytes, 0x101, 12, 30, 256 + 12, 4);
    push_vop3(&mut bytes, 0x101, 12, 256 + 12, 32, 6);
    push_vop2(&mut bytes, 0x1A, 12, 12, 128 + 5); // v12 <<= 5
    push_vop1(&mut bytes, 0x02, 46, 256 + 12); // v_readfirstlane_b32 s46, v12
    push_s_load_dwordx8_soff(&mut bytes, 32, 7, 46);
    push_image_sample_2d(&mut bytes, 4, 0, 8, 7);
    push_exp_mrt0_done(&mut bytes, 4, 5, 6, 7);
    push_endpgm(&mut bytes);

    let out = translate_rdna2_to_wgsl(&bytes, &opts_ps()).expect("must validate under Naga");
    let tex_bindings: Vec<_> = out
        .bindings
        .iter()
        .filter(|b| b.kind.starts_with("texture"))
        .collect();
    assert_eq!(tex_bindings.len(), 3, "expected 3 expanded cndmask bindings, got {tex_bindings:?}");
    assert!(
        tex_bindings
            .iter()
            .all(|b| matches!(b.source, Some(WgslBindingSource::IndexChain(_)))),
        "every expanded texture binding must be IndexChain, got {tex_bindings:?}"
    );
    assert!(out.wgsl.contains("switch"), "expected switch dispatch in WGSL");
}

#[test]
fn keeps_unbounded_lane_indexed_texture_unexpanded() {
    let mut bytes = Vec::new();
    push_s_mov_b32(&mut bytes, 9, 128);
    push_s_mov_b32(&mut bytes, 15, 128);
    push_s_load_dwordx4(&mut bytes, 20, 4, 0x280);
    push_s_load_dwordx4(&mut bytes, 28, 4, 0x100);
    // Unbounded v2 (no min/and/cmp ladder)
    push_vop2(&mut bytes, 0x1A, 10, 2, 128 + 4); // v10 = v2 << 4
    push_buffer_load_dword_offen(&mut bytes, 9, 10, 5, 1936);
    push_vop2(&mut bytes, 0x1A, 11, 9, 128 + 5);
    push_vop1(&mut bytes, 0x02, 46, 256 + 11);
    push_s_load_dwordx8_soff(&mut bytes, 32, 7, 46);
    push_image_sample_2d(&mut bytes, 4, 0, 8, 7);
    push_exp_mrt0_done(&mut bytes, 4, 5, 6, 7);
    push_endpgm(&mut bytes);

    let out = translate_rdna2_to_wgsl(&bytes, &opts_ps()).expect("must validate under Naga");
    let tex_bindings: Vec<_> = out
        .bindings
        .iter()
        .filter(|b| b.kind.starts_with("texture"))
        .collect();
    assert!(
        !tex_bindings
            .iter()
            .any(|b| matches!(b.source, Some(WgslBindingSource::IndexChain(_)))),
        "unbounded texture must NOT be lane_tex_expand IndexChain-expanded, got {:?}",
        tex_bindings
    );
    assert!(
        out.bindings.iter().any(|b| {
            b.source == Some(WgslBindingSource::TexBankLut(crate::reflect::TexBankKind::Tex2d))
        }),
        "unbounded lane-indexed 2D texture lowers via TexBankLut(Tex2d): {:?}",
        out.bindings
    );
}

#[test]
fn expands_cmp_ladder_and_dwordx4_cbv_table_sharing_choice_id() {
    let mut bytes = Vec::new();
    push_s_mov_b32(&mut bytes, 9, 128);
    push_s_mov_b32(&mut bytes, 15, 128);
    push_s_load_dwordx4(&mut bytes, 20, 4, 0x280); // CBV V#
    push_s_load_dwordx4(&mut bytes, 28, 4, 0x100); // static sampler
    // Contiguous v_cmp_eq_u32 ladder (1, 2, 3) on v2 -> proves N=4 without v_min_u32
    push_vop2(&mut bytes, 0x1A, 10, 2, 128 + 4); // v10 = v2 << 4
    push_vop3(&mut bytes, 0x0C2, 4, 128 + 1, 256 + 2, 0);
    push_vop3(&mut bytes, 0x0C2, 6, 128 + 2, 256 + 2, 0);
    // buffer_load_dwordx4 (op 0x0E) v[12:15], v10, s[20:23], 0 offen offset:2064
    let w0 = (0b1110_00u32 << 26) | (0x0Eu32 << 18) | (1u32 << 12) | 2064u32;
    let w1 = (0x80u32 << 24) | (5u32 << 16) | (12u32 << 8) | 10u32;
    push_u32(&mut bytes, w0);
    push_u32(&mut bytes, w1);
    // Finish ladder after the buffer_load (same block, v2 still unwritten)
    push_vop3(&mut bytes, 0x0C2, 8, 128 + 3, 256 + 2, 0);
    // Sample component 0 (v12, +2064) and component 1 (v13, +2068)
    push_vop2(&mut bytes, 0x1A, 16, 12, 128 + 5);
    push_vop1(&mut bytes, 0x02, 46, 256 + 16);
    push_s_load_dwordx8_soff(&mut bytes, 32, 7, 46);
    push_image_sample_2d(&mut bytes, 4, 0, 8, 7);
    push_vop2(&mut bytes, 0x1A, 17, 13, 128 + 5);
    push_vop1(&mut bytes, 0x02, 47, 256 + 17);
    push_s_load_dwordx8_soff(&mut bytes, 32, 7, 47);
    push_image_sample_2d(&mut bytes, 8, 0, 8, 7);
    push_vop2(&mut bytes, 0x03, 4, 4, 256 + 8); // v_add_f32 v4, v8, v4
    push_exp_mrt0_done(&mut bytes, 4, 5, 6, 7);
    push_endpgm(&mut bytes);

    let out = translate_rdna2_to_wgsl(&bytes, &opts_ps()).expect("must validate under Naga");
    let tex_bindings: Vec<_> = out
        .bindings
        .iter()
        .filter(|b| b.kind.starts_with("texture"))
        .collect();
    assert_eq!(tex_bindings.len(), 8, "expected 2x4=8 expanded texture bindings, got {tex_bindings:?}");
    assert!(
        tex_bindings
            .iter()
            .all(|b| matches!(b.source, Some(WgslBindingSource::IndexChain(_)))),
        "all 8 texture bindings must be IndexChain"
    );
    assert_eq!(out.wgsl.matches("switch").count(), 2, "expected 2 switches in WGSL");
}
