//! Wave 16 integration tests for `tex_bank_helpers.rs`:
//! - CPU-resolvable `IndexChain` textures stay directly bound when within the 48 sampled-texture
//!   stage budget (even alongside an active `Tex2d` lane bank or when > 12 chains exist).
//! - GPU-written (writable storage buffer) `IndexChain` textures still route through `TexBank`.
//! - Budget-overflowing stages (> 48 sampled textures) still divert `IndexChain` into `TexBank`
//!   so Dawn's `maxSampledTexturesPerShaderStage = 48` limit is strictly respected.

use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, WgslBindingSource, translate_rdna2_to_wgsl,
};
use playgta6_shaders::reflect::TexBankKind;

fn push_u32(buf: &mut Vec<u8>, w: u32) {
    buf.extend_from_slice(&w.to_le_bytes());
}

fn push_sop2(buf: &mut Vec<u8>, op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) {
    let w = (0b10u32 << 30)
        | (u32::from(op) << 23)
        | (u32::from(sdst) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0);
    push_u32(buf, w);
}

fn push_vop1(buf: &mut Vec<u8>, op: u8, vdst: u8, src0: u16) {
    let w = (0b0111_111u32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op) << 9)
        | u32::from(src0 & 0x1FF);
    push_u32(buf, w);
}

fn push_v_readfirstlane(buf: &mut Vec<u8>, sdst: u8, vsrc: u8) {
    push_vop1(buf, 0x02, sdst, 256 + u16::from(vsrc));
}

fn push_v_add_f32(buf: &mut Vec<u8>, vdst: u8, vsrc0: u8, vsrc1: u8) {
    // VOP2 op 0x03 = v_add_f32; src0 = 256 + vsrc0.
    let w = (0x03u32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | (256 + u32::from(vsrc0));
    push_u32(buf, w);
}

fn push_s_load_dwordx4_imm(buf: &mut Vec<u8>, sdata: u8, sbase_pair: u8, offset: u32) {
    let w0 = (0b1111_01u32 << 26)
        | (0x02u32 << 18)
        | (u32::from(sdata) << 6)
        | u32::from(sbase_pair);
    let w1 = (0x7Du32 << 25) | (offset & 0x001F_FFFF);
    push_u32(buf, w0);
    push_u32(buf, w1);
}

fn push_s_load_dwordx8_imm(buf: &mut Vec<u8>, sdata: u8, sbase_pair: u8, offset: u32) {
    let w0 = (0b1111_01u32 << 26)
        | (0x03u32 << 18)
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

fn push_s_buffer_load_dword_imm(buf: &mut Vec<u8>, sdata: u8, sbase_pair: u8, offset: u32) {
    let w0 = (0b1111_01u32 << 26)
        | (0x08u32 << 18)
        | (u32::from(sdata) << 6)
        | u32::from(sbase_pair);
    let w1 = (0x7Du32 << 25) | (offset & 0x001F_FFFF);
    push_u32(buf, w0);
    push_u32(buf, w1);
}

fn push_s_buffer_load_dword_soff(buf: &mut Vec<u8>, sdata: u8, sbase_pair: u8, soffset: u8) {
    let w0 = (0b1111_01u32 << 26)
        | (0x08u32 << 18)
        | (u32::from(sdata) << 6)
        | u32::from(sbase_pair);
    let w1 = u32::from(soffset) << 25;
    push_u32(buf, w0);
    push_u32(buf, w1);
}

fn push_mubuf_store_dword(buf: &mut Vec<u8>, vdata: u8, vaddr: u8, srsrc_grp: u8) {
    // MUBUF op 0x1C = buffer_store_dword; offen=1, soffset=0x80 (0).
    let w0 = (0b1110_00u32 << 26) | (0x1Cu32 << 18) | (1u32 << 12);
    let w1 = (0x80u32 << 24)
        | (u32::from(srsrc_grp) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    push_u32(buf, w0);
    push_u32(buf, w1);
}

fn push_mimg(
    buf: &mut Vec<u8>,
    op: u8,
    dmask: u8,
    dim: u8,
    vdata: u8,
    vaddr: u8,
    srsrc_grp: u8,
    ssamp_grp: u8,
) {
    let w0 = (0b1111_00u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3);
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

fn frag_opts() -> Rdna2TranslateOptions {
    Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Pixel,
        ..Rdna2TranslateOptions::default()
    }
}

fn assert_wgsl_roundtrips(wgsl: &str) {
    let parsed = naga::front::wgsl::parse_str(wgsl)
        .unwrap_or_else(|e| panic!("WGSL failed Naga parse:\n{}\n---\n{wgsl}", e.emit_to_string(wgsl)));
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::CUBE_ARRAY_TEXTURES,
    );
    validator
        .validate(&parsed)
        .unwrap_or_else(|e| panic!("Parsed WGSL failed Naga validation: {e:?}\n---\n{wgsl}"));
}

/// Emits one distinct `ResourceKey::IndexChain` 2D texture lookup using CB0 (`sbase=12`) ->
/// CB1 (`sbase=14`) -> `(val + add_const) << 5` -> `s_load_dwordx8 s[32:39], heap(s[14:15]), s1`
/// -> `image_sample_l`, accumulating `.x` into `v4`.
fn emit_index_chain_sample(buf: &mut Vec<u8>, cb0_off: u32, add_inline: u8, accum_init: bool) {
    push_s_buffer_load_dword_imm(buf, 0, 12, cb0_off);
    push_s_buffer_load_dword_soff(buf, 1, 14, 0);
    push_sop2(buf, 0x00, 1, 1, add_inline); // s_add_u32 s1, s1, add_const
    push_sop2(buf, 0x1E, 1, 1, 0x85); // s_lshl_b32 s1, s1, 5
    push_s_load_dwordx8_soff(buf, 32, 7, 1); // s[14:15] = resource heap (>= user_sgpr_base 8)
    let dst = if accum_init { 4 } else { 8 };
    push_mimg(buf, 0x24, 0xF, 1, dst, 0, 8, 5);
    if !accum_init {
        push_v_add_f32(buf, 4, 4, 8);
    }
}

#[test]
fn wave16_index_chain_stays_direct_alongside_active_tex2d_bank() {
    // 6 CPU-resolvable IndexChain textures + 1 lane-indexed Tex2d texture:
    // All 6 IndexChain textures fit comfortably alongside a full 16-slot Tex2d bank (6 + 16 = 22 <= 48)
    // and must NOT be diverted into TexBank merely because `shares_lane_bank` is true.
    let mut code = Vec::new();
    push_s_load_dwordx4_imm(&mut code, 20, 4, 0x80); // sampler s[20:23] (ssamp=5)
    push_s_load_dwordx4_imm(&mut code, 24, 4, 0x40); // CB0 s[24:27] (sbase=12)
    push_s_load_dwordx4_imm(&mut code, 28, 4, 0x60); // CB1 s[28:31] (sbase=14)
    for i in 0..6u32 {
        emit_index_chain_sample(&mut code, 0x10 + i * 4, 0x81 + (i as u8), i == 0);
    }
    // Lane-indexed 2D texture in s[40:47] (srsrc=10) from resource heap s[14:15].
    push_v_readfirstlane(&mut code, 2, 0);
    push_sop2(&mut code, 0x00, 2, 2, 0);
    push_sop2(&mut code, 0x1E, 3, 2, 0x85);
    push_s_load_dwordx8_soff(&mut code, 40, 7, 3);
    push_mimg(&mut code, 0x24, 0xF, 1, 12, 0, 10, 5);
    push_v_add_f32(&mut code, 4, 4, 12);
    push_exp_mrt0_done(&mut code, 4, 5, 6, 7);
    push_endpgm(&mut code);

    let out = translate_rdna2_to_wgsl(&code, &frag_opts()).expect("translate 6 IC + lane bank");
    assert!(out.naga_validated);
    assert_wgsl_roundtrips(&out.wgsl);

    let ic_count = out
        .bindings
        .iter()
        .filter(|b| matches!(b.source, Some(WgslBindingSource::IndexChain(_))))
        .count();
    assert_eq!(
        ic_count, 6,
        "all 6 CPU-resolvable IndexChain textures must stay directly bound: {:?}",
        out.bindings
    );
    let bank_slots = out
        .bindings
        .iter()
        .filter(|b| {
            matches!(
                b.source,
                Some(WgslBindingSource::TexBankSlot {
                    kind: TexBankKind::Tex2d,
                    ..
                })
            )
        })
        .count();
    assert_eq!(bank_slots, 16, "Tex2d lane bank should still get full K = 16");
    let total_tex = out
        .bindings
        .iter()
        .filter(|b| b.kind.starts_with("texture_"))
        .count();
    assert!(total_tex <= 48, "total textures {total_tex} must stay <= 48");
    // 1 helper def (`fn pg6_tb_2d_sl(`) + 1 call site (lane-indexed srsrc 10 only).
    assert_eq!(out.wgsl.matches("pg6_tb_2d_sl(").count(), 2);
}

#[test]
fn wave16_over_12_index_chains_stay_direct_when_within_48_budget() {
    // 14 CPU-resolvable IndexChain textures with no lane bank (previously over-banked by `total_ic_tex > 12`).
    let mut code = Vec::new();
    push_s_load_dwordx4_imm(&mut code, 20, 4, 0x80);
    push_s_load_dwordx4_imm(&mut code, 24, 4, 0x40);
    push_s_load_dwordx4_imm(&mut code, 28, 4, 0x60);
    for i in 0..14u32 {
        emit_index_chain_sample(&mut code, 0x10 + i * 4, 0x81 + (i as u8), i == 0);
    }
    push_exp_mrt0_done(&mut code, 4, 5, 6, 7);
    push_endpgm(&mut code);

    let out = translate_rdna2_to_wgsl(&code, &frag_opts()).expect("translate 14 IC direct");
    assert!(out.naga_validated);
    assert_wgsl_roundtrips(&out.wgsl);

    let ic_count = out
        .bindings
        .iter()
        .filter(|b| matches!(b.source, Some(WgslBindingSource::IndexChain(_))))
        .count();
    assert_eq!(ic_count, 14, "all 14 IndexChain textures must stay directly bound");
    assert!(
        !out.bindings
            .iter()
            .any(|b| matches!(b.source, Some(WgslBindingSource::TexBankLut(_)))),
        "no TexBank should be emitted when 14 IndexChain textures fit within budget"
    );
}

#[test]
fn wave16_writable_sbuf_index_chain_still_routes_through_tex_bank() {
    // Compute stage where CB1 (`s[28:31]`, srsrc=7) is ALSO written by `buffer_store_dword`:
    // CPU cannot evaluate GPU-written indices, so this IndexChain MUST route through TexBank.
    let mut code = Vec::new();
    push_s_load_dwordx4_imm(&mut code, 20, 4, 0x80); // sampler s[20:23]
    push_s_load_dwordx4_imm(&mut code, 24, 4, 0x40); // CB0 s[24:27]
    push_s_load_dwordx4_imm(&mut code, 28, 4, 0x60); // writable sbuf s[28:31] (srsrc=7)
    // Write to s[28:31] so it is marked writable in `plan.storage_buf_slots`.
    push_mubuf_store_dword(&mut code, 4, 0, 7);
    emit_index_chain_sample(&mut code, 0x10, 0x83, true);
    // Keep sample live by storing v4 back to writable sbuf.
    push_mubuf_store_dword(&mut code, 4, 0, 7);
    push_endpgm(&mut code);

    let cs_opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&code, &cs_opts).expect("translate writable-sbuf IC");
    assert!(out.naga_validated);
    assert_wgsl_roundtrips(&out.wgsl);
    assert!(
        !out.bindings
            .iter()
            .any(|b| matches!(b.source, Some(WgslBindingSource::IndexChain(_)))),
        "GPU-written IndexChain must route through TexBank: {:?}",
        out.bindings
    );
    assert!(out.bindings.iter().any(|b| {
        b.source == Some(WgslBindingSource::TexBankLut(TexBankKind::Tex2d))
    }));
}

#[test]
fn wave16_budget_overflow_diverts_index_chains_into_tex_bank() {
    // 40 static table textures + 12 IndexChain textures = 52 > 48 Dawn sampled-texture limit.
    // IndexChain textures must fall back to TexBank so total sampled textures stay <= 48.
    let mut code = Vec::new();
    push_s_load_dwordx4_imm(&mut code, 20, 4, 0x00); // sampler s[20:23] (ssamp=5)
    push_s_load_dwordx4_imm(&mut code, 24, 4, 0x20); // CB0 s[24:27] (sbase=12)
    push_s_load_dwordx4_imm(&mut code, 28, 4, 0x40); // CB1 s[28:31] (sbase=14)
    for i in 0..40u32 {
        push_s_load_dwordx8_imm(&mut code, 32, 4, 0x80 + i * 32);
        let dst = if i == 0 { 4 } else { 8 };
        push_mimg(&mut code, 0x24, 0xF, 1, dst, 0, 8, 5);
        if i > 0 {
            push_v_add_f32(&mut code, 4, 4, 8);
        }
    }
    for i in 0..12u32 {
        emit_index_chain_sample(&mut code, 0x10 + i * 4, 0x81 + (i as u8), false);
    }
    push_exp_mrt0_done(&mut code, 4, 5, 6, 7);
    push_endpgm(&mut code);

    let out = translate_rdna2_to_wgsl(&code, &frag_opts()).expect("translate 40 static + 12 IC");
    assert!(out.naga_validated);
    assert_wgsl_roundtrips(&out.wgsl);

    let total_tex = out
        .bindings
        .iter()
        .filter(|b| b.kind.starts_with("texture_"))
        .count();
    assert!(
        total_tex <= 48,
        "overflowing shader must stay <= 48 sampled textures, got {total_tex}"
    );
    assert!(out.bindings.iter().any(|b| {
        b.source == Some(WgslBindingSource::TexBankLut(TexBankKind::Tex2d))
    }));
}
