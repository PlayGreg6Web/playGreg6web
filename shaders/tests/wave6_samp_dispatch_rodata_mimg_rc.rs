//! Wave 6 synthetic RDNA2 + Naga validation tests covering:
//! 1. 2-arm runtime sampler dispatch (`inst_samp_dispatches`) — compute `image_sample_lz`,
//!    fragment implicit-derivative `image_sample` (pre-branch `dpdx`/`dpdy` + `textureSampleGrad`),
//!    combined 2x2 texture + sampler dispatch, and `<= 16` WebGPU sampler cap enforcement.
//! 2. Dynamic `s_getpc_b64` `.rodata` LUT resolution across VGPR lane spills (`v_writelane_b32` /
//!    `v_readlane_b32`), plus negative soundness check when the spilled VGPR is clobbered.
//! 3. Samplerless `Mimg` (`image_load`) `ssamp` not poisoning `scalar_root_constants` (regression
//!    for `0xe8dbaad58f7f0ace` `s9..s12` depth-dimension folding to `0u`), plus negative check that
//!    actual `image_sample` `ssamp` continues to exclude descriptor SGPRs from `RootConstants`.

use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, Rdna2WgslOutput, WgslBindingSource,
    translate_rdna2_to_wgsl,
};

const BASELINE_WEBGPU_CAPABILITIES: Capabilities = Capabilities::SHADER_FLOAT16_IN_FLOAT32
    .union(Capabilities::CUBE_ARRAY_TEXTURES)
    .union(Capabilities::MULTISAMPLED_SHADING);

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn branch_simm(branch_byte_off: usize, target_byte_off: usize) -> u16 {
    let delta_bytes = target_byte_off as isize - (branch_byte_off as isize + 4);
    assert_eq!(delta_bytes % 4, 0, "branch target must be dword-aligned");
    ((delta_bytes / 4) as i16) as u16
}

fn enc_sopp(op: u8, simm16: u16) -> u32 {
    (0b1011_1111_1u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
}

fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b1011_1111_0u32 << 23)
        | (u32::from(op & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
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

fn enc_vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    let w0 = (0b110101u32 << 26) | (u32::from(op & 0x3FF) << 16) | u32::from(vdst);
    let w1 = (u32::from(src2 & 0x1FF) << 18)
        | (u32::from(src1 & 0x1FF) << 9)
        | u32::from(src0 & 0x1FF);
    [w0, w1]
}

fn enc_smem(
    op: u8,
    sdata: u8,
    sbase_pair: u8,
    soffset: u8,
    offset: i32,
    glc: bool,
    dlc: bool,
) -> [u32; 2] {
    let w0 = (0b111101u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(glc) << 16)
        | (u32::from(dlc) << 14)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase_pair & 0x3F);
    let w1 = (u32::from(soffset & 0x7F) << 25) | ((offset as u32) & 0x001F_FFFF);
    [w0, w1]
}

#[allow(clippy::too_many_arguments)]
fn enc_mimg(op: u8, dmask: u8, dim: u8, vaddr: u8, vdata: u8, srsrc: u8, ssamp: u8) -> [u32; 2] {
    let w0 = (0b111100u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3);
    let w1 = (u32::from(ssamp & 0x1F) << 21)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

#[allow(clippy::too_many_arguments)]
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
    let w0 = (0b111000u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(idxen) << 13)
        | (u32::from(offen) << 12)
        | u32::from(offset & 0x0FFF);
    let w1 = (u32::from(soffset) << 24)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn enc_exp(target: u8, en: u8, done: bool, vsrc: [u8; 4]) -> [u32; 2] {
    let w0 = (0b111110u32 << 26)
        | (u32::from(done) << 12)
        | (u32::from(done) << 11)
        | (u32::from(target & 0x3F) << 4)
        | u32::from(en & 0xF);
    let w1 = u32::from(vsrc[0])
        | (u32::from(vsrc[1]) << 8)
        | (u32::from(vsrc[2]) << 16)
        | (u32::from(vsrc[3]) << 24);
    [w0, w1]
}

fn translate_validated(stage: Rdna2StageOverride, words: &[u32]) -> Rdna2WgslOutput {
    let bytes = words_to_bytes(words);
    let opts = Rdna2TranslateOptions {
        stage,
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&bytes, &opts).expect("translation must succeed");
    assert!(
        out.naga_validated,
        "expected naga_validated=true:\n{}",
        out.wgsl
    );
    let module = naga::front::wgsl::parse_str(&out.wgsl).unwrap_or_else(|e| {
        panic!("WGSL parse failed: {}\n{}", e.emit_to_string(&out.wgsl), out.wgsl)
    });
    Validator::new(ValidationFlags::all(), BASELINE_WEBGPU_CAPABILITIES)
        .validate(&module)
        .unwrap_or_else(|e| {
            panic!("Naga validation failed: {e}\n{}", out.wgsl)
        });
    out
}

fn has_binding(out: &Rdna2WgslOutput, kind: &str, src: WgslBindingSource) -> bool {
    out.bindings
        .iter()
        .any(|b| b.kind == kind && b.source == Some(src))
}

// ---------------------------------------------------------------------------
// 1. Two-arm runtime sampler dispatch (inst_samp_dispatches)
// ---------------------------------------------------------------------------

#[test]
fn two_way_sampler_table_desc_compute_resolves_both_16b_aligned_samplers() {
    let mut w = Vec::new();
    // Static texture T# from s[4:5]+0x20 into s[16:23]
    w.extend_from_slice(&enc_smem(0x03, 16, 4 / 2, 0x7D, 0x20, false, false));
    // if (s6 == 0) S# = s[4:5]+0x400 else S# = s[4:5]+0x430 (16B-aligned, non-32B-aligned!)
    w.push(enc_sopc(0x06, 6, 128)); // s_cmp_eq_u32 s6, 0
    let cbr = w.len();
    w.push(0);
    w.extend_from_slice(&enc_smem(0x02, 40, 4 / 2, 0x7D, 0x400, false, false));
    let br = w.len();
    w.push(0);
    let else_off = w.len() * 4;
    w.extend_from_slice(&enc_smem(0x02, 40, 4 / 2, 0x7D, 0x430, false, false));
    let merge_off = w.len() * 4;
    w[cbr] = enc_sopp(0x04, branch_simm(cbr * 4, else_off)); // s_cbranch_scc0
    w[br] = enc_sopp(0x02, branch_simm(br * 4, merge_off)); // s_branch
    // image_sample_lz v[4:7], v[0:1], s[16:23], s[40:43]
    w.extend_from_slice(&enc_mimg(0x25, 0xF, 1, 0, 4, 16 / 4, 40 / 4));
    w.push(enc_sopp(0x01, 0));

    let out = translate_validated(Rdna2StageOverride::Compute, &w);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "expected 0 unresolved bindings, got: {:?}",
        out.bindings
    );
    assert!(
        has_binding(
            &out,
            "sampler",
            WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0x400
            }
        ),
        "expected sampler Table(4, 0x400), got: {:?}",
        out.bindings
    );
    assert!(
        has_binding(
            &out,
            "sampler",
            WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0x430
            }
        ),
        "expected sampler Table(4, 0x430), got: {:?}",
        out.bindings
    );
    assert!(
        out.wgsl.contains("_pg6_desc_sel") && out.wgsl.contains("if ("),
        "expected 2-way runtime sampler dispatch in WGSL:\n{}",
        out.wgsl
    );
}

#[test]
fn two_way_sampler_fragment_implicit_sample_uses_prebranch_grad() {
    let mut w = Vec::new();
    // Graphics (Pixel) user data starts at s8..s31:
    // Static texture T# from s[8:9]+0x20 into s[16:23]
    w.extend_from_slice(&enc_smem(0x03, 16, 8 / 2, 0x7D, 0x20, false, false));
    // if (s10 == 0) S# = s[8:9]+0x110 else S# = s[8:9]+0x120
    w.push(enc_sopc(0x06, 10, 128));
    let cbr = w.len();
    w.push(0);
    w.extend_from_slice(&enc_smem(0x02, 40, 8 / 2, 0x7D, 0x110, false, false));
    let br = w.len();
    w.push(0);
    let else_off = w.len() * 4;
    w.extend_from_slice(&enc_smem(0x02, 40, 8 / 2, 0x7D, 0x120, false, false));
    let merge_off = w.len() * 4;
    w[cbr] = enc_sopp(0x04, branch_simm(cbr * 4, else_off));
    w[br] = enc_sopp(0x02, branch_simm(br * 4, merge_off));
    // image_sample (op=0x20, implicit derivatives) v[4:7], v[0:1], s[16:23], s[40:43]
    w.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 0, 4, 16 / 4, 40 / 4));
    w.extend_from_slice(&enc_exp(0, 0xF, true, [4, 5, 6, 7]));
    w.push(enc_sopp(0x01, 0));

    let out = translate_validated(Rdna2StageOverride::Pixel, &w);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "expected 0 unresolved bindings, got: {:?}",
        out.bindings
    );
    assert!(has_binding(
        &out,
        "sampler",
        WgslBindingSource::Table {
            user_sgpr: 8,
            table_byte_offset: 0x110
        }
    ));
    assert!(has_binding(
        &out,
        "sampler",
        WgslBindingSource::Table {
            user_sgpr: 8,
            table_byte_offset: 0x120
        }
    ));
    assert!(
        out.wgsl.contains("textureSampleGrad(")
            && out.wgsl.contains("dpdx(")
            && out.wgsl.contains("dpdy("),
        "expected pre-branch dpdx/dpdy + textureSampleGrad for fragment 2-way sampler:\n{}",
        out.wgsl
    );
}

#[test]
fn combined_two_way_texture_and_two_way_sampler_dispatch() {
    let mut w = Vec::new();
    // 2-way texture T# into s[16:23]: s[4:5]+0x20 vs +0x40
    w.push(enc_sopc(0x06, 6, 128));
    let cbr_t = w.len();
    w.push(0);
    w.extend_from_slice(&enc_smem(0x03, 16, 4 / 2, 0x7D, 0x20, false, false));
    let br_t = w.len();
    w.push(0);
    let else_t = w.len() * 4;
    w.extend_from_slice(&enc_smem(0x03, 16, 4 / 2, 0x7D, 0x40, false, false));
    let merge_t = w.len() * 4;
    w[cbr_t] = enc_sopp(0x04, branch_simm(cbr_t * 4, else_t));
    w[br_t] = enc_sopp(0x02, branch_simm(br_t * 4, merge_t));

    // 2-way sampler S# into s[40:43]: s[4:5]+0x200 vs +0x210
    w.push(enc_sopc(0x06, 7, 128));
    let cbr_s = w.len();
    w.push(0);
    w.extend_from_slice(&enc_smem(0x02, 40, 4 / 2, 0x7D, 0x200, false, false));
    let br_s = w.len();
    w.push(0);
    let else_s = w.len() * 4;
    w.extend_from_slice(&enc_smem(0x02, 40, 4 / 2, 0x7D, 0x210, false, false));
    let merge_s = w.len() * 4;
    w[cbr_s] = enc_sopp(0x04, branch_simm(cbr_s * 4, else_s));
    w[br_s] = enc_sopp(0x02, branch_simm(br_s * 4, merge_s));

    // image_sample_lz v[4:7], v[0:1], s[16:23], s[40:43]
    w.extend_from_slice(&enc_mimg(0x25, 0xF, 1, 0, 4, 16 / 4, 40 / 4));
    w.push(enc_sopp(0x01, 0));

    let out = translate_validated(Rdna2StageOverride::Compute, &w);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "expected 0 unresolved bindings, got: {:?}",
        out.bindings
    );
    assert!(has_binding(
        &out,
        "texture_2d",
        WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 0x20
        }
    ));
    assert!(has_binding(
        &out,
        "texture_2d",
        WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 0x40
        }
    ));
    assert!(has_binding(
        &out,
        "sampler",
        WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 0x200
        }
    ));
    assert!(has_binding(
        &out,
        "sampler",
        WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 0x210
        }
    ));
}

#[test]
fn two_way_sampler_dispatch_respects_webgpu_16_sampler_limit() {
    let mut w = Vec::new();
    // Static texture T# from s[4:5]+0x20 into s[16:23]
    w.extend_from_slice(&enc_smem(0x03, 16, 4 / 2, 0x7D, 0x20, false, false));
    // Emit 15 distinct static non-inline samplers from s[4:5] at offsets 0x100..0x1E0
    for i in 0..15i32 {
        w.extend_from_slice(&enc_smem(0x02, 40, 4 / 2, 0x7D, 0x100 + i * 0x10, false, false));
        w.extend_from_slice(&enc_mimg(0x25, 0x1, 1, 0, 4, 16 / 4, 40 / 4));
    }
    // Now add a 2-way sampler choice between two BRAND-NEW samplers (0x300 vs 0x310).
    // Adding both would require 17 samplers (> 16 WebGPU limit), so the 2-way sampler
    // dispatch must be dropped rather than exceeding 16 samplers.
    w.push(enc_sopc(0x06, 6, 128));
    let cbr = w.len();
    w.push(0);
    w.extend_from_slice(&enc_smem(0x02, 40, 4 / 2, 0x7D, 0x300, false, false));
    let br = w.len();
    w.push(0);
    let else_off = w.len() * 4;
    w.extend_from_slice(&enc_smem(0x02, 40, 4 / 2, 0x7D, 0x310, false, false));
    let merge_off = w.len() * 4;
    w[cbr] = enc_sopp(0x04, branch_simm(cbr * 4, else_off));
    w[br] = enc_sopp(0x02, branch_simm(br * 4, merge_off));
    w.extend_from_slice(&enc_mimg(0x25, 0x1, 1, 0, 4, 16 / 4, 40 / 4));
    w.push(enc_sopp(0x01, 0));

    let out = translate_validated(Rdna2StageOverride::Compute, &w);
    let sampler_count = out
        .bindings
        .iter()
        .filter(|b| b.kind == "sampler" || b.kind == "sampler_comparison")
        .count();
    assert!(
        sampler_count <= 16,
        "sampler count {sampler_count} exceeded WebGPU 16-sampler limit: {:?}",
        out.bindings
    );
}

// ---------------------------------------------------------------------------
// 2. Dynamic s_getpc_b64 .rodata LUT across v_writelane_b32 / v_readlane_b32
// ---------------------------------------------------------------------------

#[test]
fn dynamic_rodata_lut_survives_vgpr_writelane_readlane_spill() {
    // Build a compute shader that:
    //   1. Computes dynamic PC-relative address = rodata_base + (s4 & 3) * 4 into s[10:11]
    //   2. Spills s10 -> v10 lane 0 and s11 -> v10 lane 1 via v_writelane_b32
    //   3. Reloads v10 lane 0 -> s12 and v10 lane 1 -> s13 via v_readlane_b32
    //   4. Loads LUT word via s_load_dword s14, s[12:13], 0x0
    //   5. Stores s14 into a UAV buffer (s[0:3]) so it is live.
    //   6. Appends 4 distinctive .rodata dwords after s_endpgm.
    let mut w = Vec::new();
    // s_getpc_b64 s[10:11]  (GFX10.3 SOP1 op=0x1F)
    w.push(enc_sop1(0x1F, 10, 0));
    let getpc_next_byte_off = w.len() * 4;
    // s_add_u32 s10, s10, literal_delta  (SOP2 op=0x00, src1=0xFF literal)
    w.push(enc_sop2(0x00, 10, 10, 0xFF));
    let delta_lit_idx = w.len();
    w.push(0); // patched once we know rodata_byte_off
    // s_addc_u32 s11, s11, 0  (SOP2 op=0x04, src1=128 inline 0)
    w.push(enc_sop2(0x04, 11, 11, 128));
    // s_and_b32 s7, s6, 3  (SOP2 op=0x0E, src1=128+3; s6 = user root constant)
    w.push(enc_sop2(0x0E, 7, 6, 128 + 3));
    // s_lshl_b32 s7, s7, 2  (SOP2 op=0x1C, src1=128+2)
    w.push(enc_sop2(0x1C, 7, 7, 128 + 2));
    // s_add_u32 s10, s10, s7
    w.push(enc_sop2(0x00, 10, 10, 7));
    // s_addc_u32 s11, s11, 0
    w.push(enc_sop2(0x04, 11, 11, 128));

    // Spill s10 -> v10 lane 0, s11 -> v10 lane 1 via v_writelane_b32 (VOP3 op=0x361)
    w.extend_from_slice(&enc_vop3(0x361, 10, 10, 128, 0));
    w.extend_from_slice(&enc_vop3(0x361, 10, 11, 128 + 1, 0));

    // Reload v10 lane 0 -> s12, v10 lane 1 -> s13 via v_readlane_b32 (VOP3 op=0x360)
    // src0 = VGPR 10 (256 + 10), src1 = lane index inline int (128 + lane)
    w.extend_from_slice(&enc_vop3(0x360, 12, 256 + 10, 128, 0));
    w.extend_from_slice(&enc_vop3(0x360, 13, 256 + 10, 128 + 1, 0));

    // s_load_dword s14, s[12:13], 0x0
    w.extend_from_slice(&enc_smem(0x00, 14, 12 / 2, 0x7D, 0, false, false));
    // Load UAV V# into s[16:19] from compute user table s[4:5]+0x20 and store s14 to it
    w.extend_from_slice(&enc_smem(0x02, 16, 4 / 2, 0x7D, 0x20, false, false));
    // v_mov_b32 v2, s14  (VOP1 op=0x01)
    w.push(enc_vop1(0x01, 2, 14));
    // buffer_store_dword v2, v0, s[16:19], 0 offen
    w.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 2, 16 / 4, 128));
    w.push(enc_sopp(0x01, 0)); // s_endpgm

    let rodata_byte_off = w.len() * 4;
    w[delta_lit_idx] = (rodata_byte_off - getpc_next_byte_off) as u32;
    // Append 4 distinctive rodata words (including -0.0 and INT_MIN)
    w.extend_from_slice(&[0x3F80_0000u32, 0x8000_0000u32, 0xDEAD_BEEFu32, 0x4049_0FDBu32]);

    let out = translate_validated(Rdna2StageOverride::Compute, &w);
    let unresolved: Vec<_> = out.bindings.iter().filter(|b| b.source.is_none()).collect();
    assert!(
        unresolved.is_empty(),
        "expected 0 unresolved bindings after VGPR spill rodata resolution, got: {unresolved:?}\nWGSL:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("pg6_rodata_lut_") && out.wgsl.contains("3735928559u"),
        "expected embedded rodata LUT containing 0xDEADBEEF (3735928559u):\n{}",
        out.wgsl
    );
}

#[test]
fn dynamic_rodata_lut_vgpr_spill_clobbered_by_valu_does_not_falsely_resolve() {
    // Negative soundness test: same sequence as above, EXCEPT v10 is overwritten by
    // `v_mov_b32 v10, v0` between `v_writelane_b32` and `v_readlane_b32`.
    // The rodata tracker must kill v10's spill lanes and NOT emit a bogus rodata LUT!
    let mut w = Vec::new();
    w.push(enc_sop1(0x1F, 10, 0)); // s_getpc_b64 s[10:11]
    let getpc_next_byte_off = w.len() * 4;
    w.push(enc_sop2(0x00, 10, 10, 0xFF));
    let delta_lit_idx = w.len();
    w.push(0);
    w.push(enc_sop2(0x04, 11, 11, 128));
    w.push(enc_sop2(0x0E, 7, 6, 128 + 3));
    w.push(enc_sop2(0x1C, 7, 7, 128 + 2));
    w.push(enc_sop2(0x00, 10, 10, 7));
    w.push(enc_sop2(0x04, 11, 11, 128));

    // Spill s10/s11 into v10 lanes 0/1
    w.extend_from_slice(&enc_vop3(0x361, 10, 10, 128, 0));
    w.extend_from_slice(&enc_vop3(0x361, 10, 11, 128 + 1, 0));
    // CLOBBER v10 with unrelated vector value v0!
    w.push(enc_vop1(0x01, 10, 256)); // v_mov_b32 v10, v0
    // Reload clobbered v10 lanes -> s[12:13]
    w.extend_from_slice(&enc_vop3(0x360, 12, 256 + 10, 128, 0));
    w.extend_from_slice(&enc_vop3(0x360, 13, 256 + 10, 128 + 1, 0));

    w.extend_from_slice(&enc_smem(0x00, 14, 12 / 2, 0x7D, 0, false, false));
    w.extend_from_slice(&enc_smem(0x02, 16, 4 / 2, 0x7D, 0x20, false, false));
    w.push(enc_vop1(0x01, 2, 14));
    w.extend_from_slice(&enc_mubuf(0x1C, 0, true, false, 0, 2, 16 / 4, 128));
    w.push(enc_sopp(0x01, 0));

    let rodata_byte_off = w.len() * 4;
    w[delta_lit_idx] = (rodata_byte_off - getpc_next_byte_off) as u32;
    w.extend_from_slice(&[0x3F80_0000u32, 0x8000_0000u32, 0xDEAD_BEEFu32, 0x4049_0FDBu32]);

    let out = translate_validated(Rdna2StageOverride::Compute, &w);
    assert!(
        !out.wgsl.contains("pg6_rodata_lut_"),
        "clobbered VGPR spill must NOT falsely resolve as a .rodata LUT:\n{}",
        out.wgsl
    );
}

// ---------------------------------------------------------------------------
// 3. Samplerless Mimg `ssamp` must not poison scalar_root_constants
// ---------------------------------------------------------------------------

#[test]
fn samplerless_image_load_ssamp0_does_not_poison_root_constants_s9_s12() {
    // Regression for 0xe8dbaad58f7f0ace (depth/stencil edge pass horizontal line at y=66.7%):
    // Fragment shader unpacks packed dimensions from user SGPR s12 and float param from s9 into
    // s0, s2, s3, then executes `image_load` (op=0x00, samplerless, hardware encodes ssamp=0 ->
    // s[0:3]). `scalar_root_constants` must NOT mark s[0:3] as pointer SGPRs on samplerless MIMG,
    // so s9 and s12 remain intact RootConstants (never folded to 0u).
    let mut w = Vec::new();
    // Load T# from table s[4:5]+0x20 into s[16:23]
    w.extend_from_slice(&enc_smem(0x03, 16, 4 / 2, 0x7D, 0x20, false, false));
    // s_and_b32 s0, s12, 0xFFFF  (width in low 16 bits of root constant s12)
    w.push(enc_sop2(0x0E, 0, 12, 0xFF));
    w.push(0x0000_FFFFu32);
    // s_lshr_b32 s3, s12, 16     (height in high 16 bits of root constant s12)
    w.push(enc_sop2(0x1E, 3, 12, 128 + 16));
    // s_mov_b32 s2, s9           (float param in root constant s9)
    w.push(enc_sop1(0x03, 2, 9));
    // Convert s0, s3, s2 to VGPRs so they are live in exports & image_load coords
    w.push(enc_vop1(0x01, 0, 0)); // v0 = s0 (x)
    w.push(enc_vop1(0x01, 1, 3)); // v1 = s3 (y)
    // image_load (op=0x00, samplerless, ssamp=0 -> s[0:3]!) v[4:7], v[0:1], s[16:23]
    w.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 4, 16 / 4, 0));
    // Copy s2 into v7 so s9 is live at export
    w.push(enc_vop1(0x01, 7, 2));
    w.extend_from_slice(&enc_exp(0, 0xF, true, [4, 5, 6, 7]));
    w.push(enc_sopp(0x01, 0));

    let out = translate_validated(Rdna2StageOverride::Pixel, &w);
    let rc_binding = out
        .bindings
        .iter()
        .find(|b| matches!(b.source, Some(WgslBindingSource::RootConstants { .. })))
        .unwrap_or_else(|| {
            panic!(
                "expected RootConstants binding covering s9..s12, got: {:?}\nWGSL:\n{}",
                out.bindings, out.wgsl
            )
        });
    let Some(WgslBindingSource::RootConstants { user_sgpr }) = rc_binding.source else {
        unreachable!();
    };
    assert_eq!(
        user_sgpr, 9,
        "expected RootConstants to start at user_sgpr=9 (covering s9..s12), got {user_sgpr}\nWGSL:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("rc0_.data[0]") && out.wgsl.contains("65535u"),
        "expected live root constant reads from rc0_.data[0] (s9 and s12 & 0xFFFF):\n{}",
        out.wgsl
    );
}

#[test]
fn image_sample_ssamp0_still_excludes_sampler_descriptor_sgprs_from_root_constants() {
    // Negative counterpart: when an actual sampled `image_sample_lz` uses ssamp=0 (s[0:3])
    // loaded from root descriptor/user SGPRs, s[0:3] MUST still be treated as descriptor words
    // and excluded from RootConstants.
    let mut w = Vec::new();
    // Load T# from s[4:5]+0x20 into s[16:23]
    w.extend_from_slice(&enc_smem(0x03, 16, 4 / 2, 0x7D, 0x20, false, false));
    // Copy incoming user SGPRs s8..s11 into s0..s3 and pass s[0:3] as ssamp=0 to image_sample_lz
    w.push(enc_sop1(0x03, 0, 8));
    w.push(enc_sop1(0x03, 1, 9));
    w.push(enc_sop1(0x03, 2, 10));
    w.push(enc_sop1(0x03, 3, 11));
    // image_sample_lz (op=0x25, HAS sampler, ssamp=0 -> s[0:3])
    w.extend_from_slice(&enc_mimg(0x25, 0xF, 1, 0, 4, 16 / 4, 0));
    w.extend_from_slice(&enc_exp(0, 0xF, true, [4, 5, 6, 7]));
    w.push(enc_sopp(0x01, 0));

    let out = translate_validated(Rdna2StageOverride::Pixel, &w);
    let rc_covers_s8_to_s11 = out.bindings.iter().any(|b| {
        matches!(
            b.source,
            Some(WgslBindingSource::RootConstants { user_sgpr }) if (8..=11).contains(&user_sgpr)
        )
    });
    assert!(
        !rc_covers_s8_to_s11,
        "sampler descriptor SGPRs s8..s11 used via image_sample ssamp=0 must NOT be promoted to RootConstants: {:?}\nWGSL:\n{}",
        out.bindings, out.wgsl
    );
}
