use crate::convert::ShaderStage;
use crate::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, WaveEmulMode, translate_rdna2_to_wgsl,
};

fn enc_ds(op: u8, off0: u8, off1: u8, addr: u8, data0: u8, data1: u8, vdst: u8) -> [u8; 8] {
    let w0: u32 = (0x36u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(off1) << 8)
        | u32::from(off0);
    let w1: u32 = (u32::from(vdst) << 24)
        | (u32::from(data1) << 16)
        | (u32::from(data0) << 8)
        | u32::from(addr);
    let mut out = [0u8; 8];
    out[0..4].copy_from_slice(&w0.to_le_bytes());
    out[4..8].copy_from_slice(&w1.to_le_bytes());
    out
}

fn enc_s_mov_m0_imm(imm_lit: u32) -> [u8; 8] {
    // SOP1: s_mov_b32 m0 (124), lit (255)
    let w0: u32 = (0b1011_1110_1u32 << 23) | (124u32 << 16) | (0x03u32 << 8) | 255u32;
    let mut out = [0u8; 8];
    out[0..4].copy_from_slice(&w0.to_le_bytes());
    out[4..8].copy_from_slice(&imm_lit.to_le_bytes());
    out
}

fn enc_v_mov_b32_imm(vdst: u8, imm: u32) -> [u8; 8] {
    // VOP1: v_mov_b32 vdst, literal(255)
    let w0: u32 = (0b0111_111u32 << 25) | (u32::from(vdst) << 17) | (0x01u32 << 9) | 255u32;
    let mut out = [0u8; 8];
    out[0..4].copy_from_slice(&w0.to_le_bytes());
    out[4..8].copy_from_slice(&imm.to_le_bytes());
    out
}

fn enc_s_endpgm() -> [u8; 4] {
    ((0b1011_1111_1u32 << 23) | (0x01u32 << 16)).to_le_bytes()
}

fn compute_opts(wave_mode: WaveEmulMode) -> Rdna2TranslateOptions {
    Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        wave_emul_mode: wave_mode,
        ..Rdna2TranslateOptions::default()
    }
}

fn verify_wgsl_roundtrip(wgsl: &str) {
    // Strip `enable subgroups;` / `diagnostic(off, subgroup_uniformity);` for Naga's WGSL front-end
    // parser (Naga validates the IR module directly with Capabilities::SUBGROUP inside
    // translate_rdna2_to_wgsl, while its WGSL text parser rejects the `enable subgroups;` directive).
    let stripped: String = wgsl
        .lines()
        .filter(|l| {
            let t = l.trim();
            !t.starts_with("enable subgroups") && !t.starts_with("diagnostic(off, subgroup")
        })
        .collect::<Vec<_>>()
        .join("\n");
    let mut frontend = naga::front::wgsl::Frontend::new_with_options(
        naga::front::wgsl::Options {
            parse_doc_comments: false,
            capabilities: naga::valid::Capabilities::SUBGROUP,
        },
    );
    let module = frontend
        .parse(&stripped)
        .expect("WGSL must round-trip parse");
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::SUBGROUP,
    );
    validator
        .validate(&module)
        .expect("WGSL must validate with Naga");
}

#[test]
fn ds_cmpst_rtn_b32_lowers_to_atomic_cas_and_handles_vdst_data1_alias() {
    let mut code = Vec::new();
    code.extend_from_slice(&enc_v_mov_b32_imm(10, 16)); // addr = 16
    code.extend_from_slice(&enc_v_mov_b32_imm(14, 0xAAAA)); // cmp = data0
    code.extend_from_slice(&enc_v_mov_b32_imm(7, 0xBBBB)); // val = data1 == vdst!
    // ds_cmpst_rtn_b32 v7, v10, v14, v7 offset0:12 offset1:0
    code.extend_from_slice(&enc_ds(0x30, 12, 0, 10, 14, 7, 7));
    code.extend_from_slice(&enc_s_endpgm());

    let out = translate_rdna2_to_wgsl(&code, &compute_opts(WaveEmulMode::Subgroups))
        .expect("ds_cmpst_rtn_b32 should translate");
    assert_eq!(out.stage, ShaderStage::Compute);
    assert_eq!(out.unsupported_op_count, 0, "wgsl:\n{}", out.wgsl);
    assert!(out.wgsl.contains("atomicCompareExchangeWeak"), "{}", out.wgsl);
    assert!(out.wgsl.contains("array<atomic<u32>, 4096>"), "{}", out.wgsl);
    verify_wgsl_roundtrip(&out.wgsl);
}

#[test]
fn ds_cmpst_b32_non_returning_lowers_cleanly() {
    let mut code = Vec::new();
    code.extend_from_slice(&enc_v_mov_b32_imm(2, 8));
    code.extend_from_slice(&enc_v_mov_b32_imm(3, 1));
    code.extend_from_slice(&enc_v_mov_b32_imm(4, 2));
    code.extend_from_slice(&enc_ds(0x10, 4, 0, 2, 3, 4, 0));
    code.extend_from_slice(&enc_s_endpgm());

    let out = translate_rdna2_to_wgsl(&code, &compute_opts(WaveEmulMode::Subgroups))
        .expect("ds_cmpst_b32 should translate");
    assert_eq!(out.unsupported_op_count, 0, "wgsl:\n{}", out.wgsl);
    assert!(out.wgsl.contains("atomicCompareExchangeWeak"), "{}", out.wgsl);
    verify_wgsl_roundtrip(&out.wgsl);
}

#[test]
fn ds_append_subgroups_mode_uses_m0_and_uniform_subgroup_add() {
    let mut code = Vec::new();
    code.extend_from_slice(&enc_s_mov_m0_imm(0x0020));
    code.extend_from_slice(&enc_ds(0x3E, 8, 0, 0, 0, 0, 8));
    code.extend_from_slice(&enc_s_endpgm());

    let out = translate_rdna2_to_wgsl(&code, &compute_opts(WaveEmulMode::Subgroups))
        .expect("ds_append subgroups should translate");
    assert_eq!(out.unsupported_op_count, 0, "wgsl:\n{}", out.wgsl);
    assert!(out.uses_subgroups);
    assert!(out.wgsl.contains("subgroupAdd"), "{}", out.wgsl);
    assert!(out.wgsl.contains("subgroupMin"), "{}", out.wgsl);
    assert!(out.wgsl.contains("atomicAdd"), "{}", out.wgsl);
    verify_wgsl_roundtrip(&out.wgsl);
}

#[test]
fn ds_append_lds_emul_mode_lowers_without_subgroups() {
    let mut code = Vec::new();
    code.extend_from_slice(&enc_s_mov_m0_imm(0x0010));
    code.extend_from_slice(&enc_ds(0x3E, 4, 0, 0, 0, 0, 6));
    code.extend_from_slice(&enc_s_endpgm());

    let out = translate_rdna2_to_wgsl(&code, &compute_opts(WaveEmulMode::WorkgroupLds))
        .expect("ds_append lds mode should translate");
    assert_eq!(out.unsupported_op_count, 0, "wgsl:\n{}", out.wgsl);
    assert!(!out.uses_subgroups);
    assert!(out.wgsl.contains("atomicAdd"), "{}", out.wgsl);
    verify_wgsl_roundtrip(&out.wgsl);
}

#[test]
fn dynamic_lds_sizing_expands_to_32kib_only_when_offset_exceeds_16kib() {
    // 16 KiB shader stays at 4096 dwords (use dynamic v0 = local_id.x so index mask is preserved).
    let mut small = Vec::new();
    small.extend_from_slice(&enc_v_mov_b32_imm(2, 42));
    small.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 2, 0, 0)); // ds_write_b32 v0, v2 offset 0
    small.extend_from_slice(&enc_s_endpgm());
    let out_small = translate_rdna2_to_wgsl(&small, &compute_opts(WaveEmulMode::Subgroups))
        .expect("small lds should translate");
    assert!(out_small.wgsl.contains("array<u32, 4096>"), "{}", out_small.wgsl);
    assert!(out_small.wgsl.contains("4095u"), "{}", out_small.wgsl);

    // >16 KiB shader (`offset: 16400` = `0x4010`, as in ds_write_b128) upgrades to 8192 dwords (32 KiB).
    let mut large = Vec::new();
    large.extend_from_slice(&enc_v_mov_b32_imm(8, 1));
    large.extend_from_slice(&enc_v_mov_b32_imm(9, 2));
    large.extend_from_slice(&enc_v_mov_b32_imm(10, 3));
    large.extend_from_slice(&enc_v_mov_b32_imm(11, 4));
    // ds_write_b128 (0xDF) offset0=0x10, offset1=0x40 -> imm16 = 0x4010 = 16400
    large.extend_from_slice(&enc_ds(0xDF, 0x10, 0x40, 0, 8, 0, 0));
    large.extend_from_slice(&enc_s_endpgm());
    let out_large = translate_rdna2_to_wgsl(&large, &compute_opts(WaveEmulMode::Subgroups))
        .expect("large lds should translate");
    assert_eq!(out_large.unsupported_op_count, 0, "wgsl:\n{}", out_large.wgsl);
    assert!(out_large.wgsl.contains("array<u32, 8192>"), "{}", out_large.wgsl);
    assert!(out_large.wgsl.contains("8191u"), "{}", out_large.wgsl);
    verify_wgsl_roundtrip(&out_large.wgsl);
}
