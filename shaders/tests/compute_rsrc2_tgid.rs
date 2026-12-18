//! Compute stages with native register metadata (#2419): the FSSM compute record's
//! `COMPUTE_PGM_RSRC2` places the workgroup-ID SGPRs (`TGID_*_EN` after `USER_SGPR` user-data
//! SGPRs) and its `COMPUTE_NUM_THREAD_*` sets `@workgroup_size`, instead of the heuristics.

use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::rdna2_to_wgsl::{
    FssmStageMetadata, Rdna2StageOverride, Rdna2TranslateOptions, Rdna2WgslOutput,
    parse_fssm_stage_metadata, translate_rdna2_to_wgsl,
};

const BASELINE_WEBGPU_CAPABILITIES: Capabilities =
    Capabilities::SHADER_FLOAT16_IN_FLOAT32.union(Capabilities::CUBE_ARRAY_TEXTURES);

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn enc_sopp(op: u8, simm16: u16) -> u32 {
    (0b1011_1111_1u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
}

fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b10u32 << 30)
        | (u32::from(op & 0x7F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b0111_111u32 << 25) | (u32::from(vdst) << 17) | (u32::from(op) << 9) | u32::from(src0 & 0x1FF)
}

fn enc_vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (u32::from(op & 0x3F) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_smem(op: u8, sdata: u8, sbase_pair: u8, soffset: u8, offset: i32) -> [u32; 2] {
    let w0 = (0b111101u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase_pair & 0x3F);
    let w1 = (u32::from(soffset & 0x7F) << 25) | ((offset as u32) & 0x001F_FFFF);
    [w0, w1]
}

/// `buffer_store_dword v<vdata>, v<vaddr>, s[srsrc*4:+3], 0 offen`
fn enc_buffer_store_offen(vaddr: u8, vdata: u8, srsrc: u8) -> [u32; 2] {
    let w0 = (0b111000u32 << 26) | (0x1Cu32 << 18) | (1 << 12);
    let w1 = (128u32 << 24)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

/// FSSM v0x101 blob with only a compute record: `COMPUTE_PGM_RSRC2` at `ext + 0x24`,
/// `COMPUTE_NUM_THREAD_X/Y/Z` at `ext + 0x28..0x34`.
fn build_cs_fssm_blob(rsrc2: u32, num_threads: [u32; 3]) -> Vec<u8> {
    const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
    let mut pl = vec![0u8; 0x200];
    pl[0..8].copy_from_slice(&6u64.to_le_bytes());
    for slot_off in [0x08usize, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
        pl[slot_off..slot_off + 8].copy_from_slice(&ABSENT.to_le_bytes());
    }
    let cs_rec = 0xb0usize;
    pl[0x60..0x68].copy_from_slice(&(cs_rec as u64).to_le_bytes());
    let ext = cs_rec + 0x54;
    pl[ext + 0x24..ext + 0x28].copy_from_slice(&rsrc2.to_le_bytes());
    for (i, t) in num_threads.iter().enumerate() {
        let off = ext + 0x28 + 4 * i;
        pl[off..off + 4].copy_from_slice(&t.to_le_bytes());
    }
    let mut out = b"FSSM".to_vec();
    out.extend_from_slice(&0x101u32.to_le_bytes());
    out.extend_from_slice(&(pl.len() as u64).to_le_bytes());
    out.extend_from_slice(&pl);
    out
}

/// `USER_SGPR` (bits 1..5) and `TGID_{X,Y,Z}_EN` (bits 7..9), `TIDIG_COMP_CNT` 1.
fn rsrc2(user_sgprs: u32, tgid_en: [bool; 3]) -> u32 {
    let en = tgid_en
        .iter()
        .enumerate()
        .fold(0, |m, (c, &e)| m | (u32::from(e) << (7 + c)));
    (user_sgprs << 1) | en | (1 << 11)
}

fn translate(words: &[u32], meta: Option<FssmStageMetadata>) -> Rdna2WgslOutput {
    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        fssm_meta: meta,
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&words_to_bytes(words), &opts)
        .expect("compute shader should translate");
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    let module =
        naga::front::wgsl::parse_str(&out.wgsl).unwrap_or_else(|e| panic!("{e}\n{}", out.wgsl));
    Validator::new(ValidationFlags::all(), BASELINE_WEBGPU_CAPABILITIES)
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}\n{}", out.wgsl));
    out
}

fn meta(rsrc2: u32, num_threads: [u32; 3]) -> Option<FssmStageMetadata> {
    Some(
        parse_fssm_stage_metadata(&build_cs_fssm_blob(rsrc2, num_threads))
            .expect("FSSM blob must parse"),
    )
}

/// s[4:5] table pointer, s6..s8 one-dword user data, s9 (first system SGPR) used as a plain tile
/// index without a `(sN << k) + v0` pattern.
fn tile_index_shader() -> Vec<u32> {
    let mut words = Vec::new();
    words.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 0x20)); // s_load_dwordx4 s[16:19], s[4:5], 0x20
    words.push(enc_sop2(0x00, 12, 6, 7)); // s_add_u32 s12, s6, s7
    words.push(enc_sop2(0x00, 12, 12, 8)); // s_add_u32 s12, s12, s8
    words.push(enc_vop1(0x01, 4, 12)); // v_mov_b32 v4, s12
    words.push(enc_vop1(0x01, 3, 9)); // v_mov_b32 v3, s9
    words.push(enc_vop2(0x1A, 3, 128 + 2, 3)); // v_lshlrev_b32 v3, 2, v3
    words.extend_from_slice(&enc_buffer_store_offen(3, 4, 4));
    words.push(enc_sopp(0x01, 0)); // s_endpgm
    words
}

#[test]
fn parses_compute_rsrc2_and_num_threads() {
    let m = meta(0x138a, [8, 8, 1]).unwrap();
    assert_eq!(m.cs_pgm_rsrc2, Some(0x138a));
    assert_eq!(m.cs_num_threads, Some([8, 8, 1]));
    assert!(m.ps_inputs.is_empty() && m.ps_input_ena.is_none());
}

#[test]
fn rsrc2_places_tgid_x_after_user_sgprs() {
    let words = tile_index_shader();
    // USER_SGPR 9, TGID X+Y enabled: s9 = TGID.x, s10 = TGID.y.
    let out = translate(&words, meta(rsrc2(9, [true, true, false]), [64, 1, 1]));
    assert!(
        out.wgsl.contains("wg_id.x"),
        "s9 must be wg_id.x:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("wg_id.y") && !out.wgsl.contains("wg_id.z"),
        "user data s6..s8 must not be seeded with workgroup ids:\n{}",
        out.wgsl
    );
    // The heuristic alone places the workgroup ids elsewhere for this shader.
    assert_ne!(translate(&words, None).wgsl, out.wgsl);
}

#[test]
fn rsrc2_skips_disabled_tgid_components() {
    // USER_SGPR 9 with only TGID_Y_EN: the first system SGPR s9 carries TGID.y.
    let out = translate(
        &tile_index_shader(),
        meta(rsrc2(9, [false, true, false]), [64, 1, 1]),
    );
    assert!(
        out.wgsl.contains("wg_id.y"),
        "s9 must be wg_id.y:\n{}",
        out.wgsl
    );
    assert!(!out.wgsl.contains("wg_id.x"), "{}", out.wgsl);
}

#[test]
fn rsrc2_leaves_user_sgprs_alone_when_tgid_follows_later() {
    // USER_SGPR 10: s9 is user data, TGID.x would be s10 (unused).
    let out = translate(
        &tile_index_shader(),
        meta(rsrc2(10, [true, true, true]), [64, 1, 1]),
    );
    assert!(
        !out.wgsl.contains("wg_id."),
        "s9 is user data here:\n{}",
        out.wgsl
    );
}

#[test]
fn num_threads_sets_workgroup_size_within_webgpu_limits() {
    let words = tile_index_shader();
    let r2 = rsrc2(9, [true, true, false]);
    let out = translate(&words, meta(r2, [8, 8, 1]));
    assert!(
        out.wgsl.contains("@workgroup_size(8, 8, 1)"),
        "{}",
        out.wgsl
    );
    let out = translate(&words, meta(r2, [32, 1, 1]));
    assert!(
        out.wgsl.contains("@workgroup_size(32, 1, 1)"),
        "{}",
        out.wgsl
    );
    // Up to WebGPU's negotiated 1024 invocations: preserve native shape.
    let out = translate(&words, meta(r2, [32, 32, 1]));
    assert!(
        out.wgsl.contains("@workgroup_size(32, 32, 1)"),
        "{}",
        out.wgsl
    );
    // Over 1024 invocations: keep the default shape.
    let out = translate(&words, meta(r2, [32, 64, 1]));
    assert!(
        out.wgsl.contains("@workgroup_size(64, 1, 1)"),
        "{}",
        out.wgsl
    );
    // No compute record: unchanged default.
    let out = translate(&words, None);
    assert!(
        out.wgsl.contains("@workgroup_size(64, 1, 1)"),
        "{}",
        out.wgsl
    );
}
