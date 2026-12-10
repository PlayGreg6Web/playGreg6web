//! Integration tests for Wave 7A-2 RDNA2 Mesh-as-Compute fixes (Refs #2419):
//! 1. R21 P0 #2: Seed `s3` (`merged_wave_info`: `wave_id_in_tg << 24 | num_waves << 28`)
//!    for Wave64 and Wave32 mesh shaders, and preserve WGSL/Tint barrier uniformity when `s3`
//!    gates Wave-0-only work before `workgroupBarrier()`.
//! 2. R21 P1 #6: Zero `ms_out` triangle indices per lane in the prologue (`local_idx < max_primitives`)
//!    so early-exit/culled lanes never leave stale indices, and guard `Param(>=15)` so `Param(15)`
//!    never wraps onto `Param(0)` or inflates `vertex_words`.
//! 3. R21 P0 #1 Default: Dynamic mesh shaders reading `s3` or `v5` without an explicit FSSM or
//!    caller workgroup size default to `@workgroup_size(128, 1, 1)` (`D3D_MAX_MESH_THREADS`).

use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::convert::ShaderStage;
use playgta6_shaders::rdna2::{SENDMSG_ID_GS_ALLOC_REQ, SENDMSG_ID_GS_DONE};
use playgta6_shaders::rdna2_to_wgsl::{
    FssmStageMetadata, MAX_MESH_PRIMITIVES, MAX_MESH_VERTICES, MeshOutputLayout,
    Rdna2StageOverride, Rdna2TranslateOptions, translate_rdna2_to_wgsl,
};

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

fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b10u32 << 30)
        | (u32::from(op & 0x7F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b1011_1111_0u32 << 23)
        | (u32::from(op & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b0111_111u32 << 25)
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

fn enc_exp(target: u8, en: u8, compr: bool, done: bool, vm: bool, vsrc: [u8; 4]) -> [u32; 2] {
    let w0 = (0b111110u32 << 26)
        | (u32::from(vm) << 12)
        | (u32::from(done) << 11)
        | (u32::from(compr) << 10)
        | (u32::from(target & 0x3F) << 4)
        | u32::from(en & 0xF);
    let w1 = (u32::from(vsrc[3]) << 24)
        | (u32::from(vsrc[2]) << 16)
        | (u32::from(vsrc[1]) << 8)
        | u32::from(vsrc[0]);
    [w0, w1]
}

fn assert_wgsl_roundtrip_valid(wgsl: &str) -> naga::Module {
    let module = naga::front::wgsl::parse_str(wgsl)
        .unwrap_or_else(|e| panic!("WGSL parse failed:\n{}\nWGSL:\n{wgsl}", e.emit_to_string(wgsl)));
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    let info = validator.validate(&module).unwrap_or_else(|e| {
        panic!("Naga validation failed:\n{}\nWGSL:\n{wgsl}", e.emit_to_string(wgsl))
    });
    let re_emitted = naga::back::wgsl::write_string(
        &module,
        &info,
        naga::back::wgsl::WriterFlags::empty(),
    )
    .unwrap_or_else(|e| panic!("WGSL re-emit failed: {e}\nWGSL:\n{wgsl}"));
    let reparsed = naga::front::wgsl::parse_str(&re_emitted).unwrap_or_else(|e| {
        panic!(
            "WGSL round-trip reparse failed:\n{}\nWGSL:\n{re_emitted}",
            e.emit_to_string(&re_emitted)
        )
    });
    validator.validate(&reparsed).unwrap_or_else(|e| {
        panic!(
            "WGSL round-trip Naga validation failed:\n{}\nWGSL:\n{re_emitted}",
            e.emit_to_string(&re_emitted)
        )
    });
    module
}

// ---------------------------------------------------------------------------
// 1. R21 P0 #2: `s3` (`merged_wave_info`) prologue seeding (Wave64 & Wave32)
// ---------------------------------------------------------------------------

#[test]
fn mesh_s3_seeded_wave64_and_extracted_via_s_bfe_u32() {
    // Dynamic Wave64 mesh shader reading `s3`:
    //   s_bfe_u32 s8, s3, 0x0004_0018   -> wave_id_in_tg = (s3 >> 24) & 0xF
    //   s_bfe_u32 s9, s3, 0x0004_001C   -> num_waves     = (s3 >> 28) & 0xF
    //   v_mov_b32 v1, s3                -> raw merged_wave_info
    //   v_mov_b32 v2, s8                -> wave_id_in_tg
    //   v_mov_b32 v3, s9                -> num_waves
    //   v_mov_b32 v4, 1.0
    //   exp pos0 v1, v2, v3, v4
    //   exp prim v8
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 124, 0)); // s_mov_b32 m0, s0 (dynamic counts)
    words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_ALLOC_REQ)));
    words.push(enc_sop2(0x27, 8, 3, 0xFF)); // s_bfe_u32 s8, s3, 0x0004_0018
    words.push(0x0004_0018u32);
    words.push(enc_sop2(0x27, 9, 3, 0xFF)); // s_bfe_u32 s9, s3, 0x0004_001C
    words.push(0x0004_001Cu32);
    words.push(enc_vop1(0x01, 1, 3)); // v1 = s3
    words.push(enc_vop1(0x01, 2, 8)); // v2 = s8
    words.push(enc_vop1(0x01, 3, 9)); // v3 = s9
    words.push(enc_vop1(0x01, 4, 242)); // v4 = 1.0
    words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [1, 2, 3, 4]));
    words.push(enc_vop1(0x01, 8, 0xFF));
    words.push((2u32 << 20) | (1u32 << 10));
    words.extend_from_slice(&enc_exp(20, 0x1, false, true, false, [8, 0, 0, 0]));
    words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_DONE)));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Mesh,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("Wave64 mesh shader reading s3 must translate");

    assert!(out.naga_validated);
    assert_eq!(out.stage, ShaderStage::Compute);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("@compute @workgroup_size(128, 1, 1)"),
        "dynamic mesh reading s3 must default to 128 threads:\n{}",
        out.wgsl
    );
    // Wave64 (shift 6) + 128 threads => num_waves = 2 => (2 << 28) = 536870912u
    assert!(
        out.wgsl.contains("local_idx >> 6u") && out.wgsl.contains("<< 24u") && out.wgsl.contains("536870912u"),
        "expected Wave64 merged_wave_info seed `(((local_idx >> 6u) & 15u) << 24u) | (2u << 28u)`:\n{}",
        out.wgsl
    );
    assert_wgsl_roundtrip_valid(&out.wgsl);
}

#[test]
fn mesh_s3_seeded_wave32_and_extracted_via_s_bfe_u32() {
    // Dynamic Wave32 mesh shader (`s_and_saveexec_b32 s22, -1` triggers Wave32 detection while keeping
    // all lanes active in EXEC):
    //   128 threads / 32 = 4 waves => wave_shift = 5, num_waves = 4 => (4 << 28) = 1073741824u.
    let mut words = Vec::new();
    words.push(enc_sop1(0x3C, 22, 193)); // s_and_saveexec_b32 s22, -1 (Wave32 marker, exec stays 1)
    words.push(enc_sop1(0x03, 124, 0)); // s_mov_b32 m0, s0 (dynamic counts)
    words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_ALLOC_REQ)));
    words.push(enc_sop2(0x27, 8, 3, 0xFF)); // s_bfe_u32 s8, s3, 0x0004_0018
    words.push(0x0004_0018u32);
    words.push(enc_vop1(0x01, 1, 3)); // v1 = s3
    words.push(enc_vop1(0x01, 2, 8)); // v2 = s8
    words.push(enc_vop1(0x01, 3, 128)); // v3 = 0
    words.push(enc_vop1(0x01, 4, 242)); // v4 = 1.0
    words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [1, 2, 3, 4]));
    words.push(enc_vop1(0x01, 8, 0xFF));
    words.push((2u32 << 20) | (1u32 << 10));
    words.extend_from_slice(&enc_exp(20, 0x1, false, true, false, [8, 0, 0, 0]));
    words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_DONE)));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let out_128 = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Mesh,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("Wave32 mesh shader reading s3 must translate");

    assert!(out_128.naga_validated);
    assert_eq!(out_128.unsupported_op_count, 0, "WGSL:\n{}", out_128.wgsl);
    assert!(
        out_128.wgsl.contains("@compute @workgroup_size(128, 1, 1)"),
        "dynamic Wave32 mesh reading s3 must default to 128 threads:\n{}",
        out_128.wgsl
    );
    assert!(
        out_128.wgsl.contains("local_idx >> 5u")
            && out_128.wgsl.contains("<< 24u")
            && out_128.wgsl.contains("1073741824u"),
        "expected Wave32 merged_wave_info seed with shift 5 and num_waves=4 (1073741824u):\n{}",
        out_128.wgsl
    );
    assert_wgsl_roundtrip_valid(&out_128.wgsl);

    // With explicit FSSM 64 threads, Wave32 num_waves = 64 / 32 = 2 (536870912u).
    let out_64 = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Mesh,
            fssm_meta: Some(FssmStageMetadata {
                cs_num_threads: Some([64, 1, 1]),
                ..FssmStageMetadata::default()
            }),
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("Wave32 64-thread mesh shader reading s3 must translate");

    assert!(out_64.naga_validated);
    assert!(
        out_64.wgsl.contains("@compute @workgroup_size(64, 1, 1)"),
        "FSSM cs_num_threads=[64,1,1] must be honored:\n{}",
        out_64.wgsl
    );
    assert!(
        out_64.wgsl.contains("local_idx >> 5u") && out_64.wgsl.contains("536870912u"),
        "expected Wave32 64-thread num_waves=2 (536870912u):\n{}",
        out_64.wgsl
    );
    assert_wgsl_roundtrip_valid(&out_64.wgsl);
}

#[test]
fn mesh_s3_wave0_branch_with_lds_and_workgroup_barrier_preserves_uniformity() {
    // Realistic GFX10.3 multi-wave mesh shader pattern:
    //   s_bfe_u32 s8, s3, 0x0004_0018   (wave_id_in_tg)
    //   s_cmp_eq_u32 s8, 0              (scc = wave_id == 0)
    //   s_cbranch_scc0 +3               (Wave 1 skips Wave-0 LDS init, reconverges before barrier)
    //   v_mov_b32 v4, 42
    //   ds_write_b32 v0, v4             (Wave 0 writes LDS; 2 dwords)
    //   s_barrier                       (uniform workgroupBarrier() after reconvergence!)
    //   ds_read_b32 v1, v0              (Wave 0 & Wave 1 both read LDS)
    //   exp pos0 v1, v1, v1, v1
    //   exp prim v8
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 124, 0)); // s_mov_b32 m0, s0
    words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_ALLOC_REQ)));
    words.push(enc_sop2(0x27, 8, 3, 0xFF)); // s_bfe_u32 s8, s3, 0x0004_0018
    words.push(0x0004_0018u32);
    words.push(enc_sopc(0x00, 8, 128)); // s_cmp_eq_i32 s8, 0
    words.push(enc_sopp(0x04, 3)); // s_cbranch_scc0 +3 dwords (skips 1 + 2 = 3 dwords)
    words.push(enc_vop1(0x01, 4, 128 + 42)); // v4 = 42
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 4, 0, 0)); // ds_write_b32 v0, v4
    words.push(enc_sopp(0x0A, 0)); // s_barrier (reconverged!)
    words.extend_from_slice(&enc_ds(0x36, 0, 0, 0, 0, 0, 1)); // ds_read_b32 v1, v0
    words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [1, 1, 1, 1]));
    words.push(enc_vop1(0x01, 8, 0xFF));
    words.push((2u32 << 20) | (1u32 << 10));
    words.extend_from_slice(&enc_exp(20, 0x1, false, true, false, [8, 0, 0, 0]));
    words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_DONE)));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Mesh,
            strict_barrier_uniformity: true,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("s3-gated Wave-0 branch reconverging before s_barrier must pass strict barrier uniformity");

    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.barriers_dropped, 0, "reconverged barrier must not be dropped:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("workgroupBarrier()"),
        "expected preserved workgroupBarrier() after Wave-0 branch:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("@compute @workgroup_size(128, 1, 1)"),
        "expected 128-thread workgroup:\n{}",
        out.wgsl
    );
    assert_wgsl_roundtrip_valid(&out.wgsl);

    // Also verify that an `s_barrier` *inside* an `s3`-gated (non-uniform across waves) branch
    // stays Tint-safe under default `strict_barrier_uniformity: false` and passes Naga round-trip.
    let mut div_words = Vec::new();
    div_words.push(enc_sop1(0x03, 124, 0)); // s_mov_b32 m0, s0
    div_words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_ALLOC_REQ)));
    div_words.push(enc_sop2(0x27, 8, 3, 0xFF)); // s_bfe_u32 s8, s3, 0x0004_0018
    div_words.push(0x0004_0018u32);
    div_words.push(enc_sopc(0x00, 8, 128)); // s_cmp_eq_i32 s8, 0
    div_words.push(enc_sopp(0x04, 4)); // s_cbranch_scc0 +4 dwords (skips v_mov + ds_write + s_barrier!)
    div_words.push(enc_vop1(0x01, 4, 128 + 42));
    div_words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 4, 0, 0));
    div_words.push(enc_sopp(0x0A, 0)); // s_barrier inside wave-0-only branch!
    div_words.extend_from_slice(&enc_ds(0x36, 0, 0, 0, 0, 0, 1));
    div_words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [1, 1, 1, 1]));
    div_words.push(enc_vop1(0x01, 8, 0xFF));
    div_words.push((2u32 << 20) | (1u32 << 10));
    div_words.extend_from_slice(&enc_exp(20, 0x1, false, true, false, [8, 0, 0, 0]));
    div_words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_DONE)));
    div_words.push(enc_sopp(0x01, 0));

    let out_div = translate_rdna2_to_wgsl(
        &words_to_bytes(&div_words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Mesh,
            strict_barrier_uniformity: true,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("one-armed s3-gated s_barrier must be hoisted to uniform control flow");
    assert!(out_div.naga_validated);
    assert_eq!(out_div.barriers_dropped, 0, "WGSL:\n{}", out_div.wgsl);
    assert!(
        out_div.barriers_split >= 1 && out_div.wgsl.contains("workgroupBarrier()"),
        "one-armed s3-gated s_barrier must be hoisted cleanly:\n{}",
        out_div.wgsl
    );
    assert_wgsl_roundtrip_valid(&out_div.wgsl);
}

// ---------------------------------------------------------------------------
// 2. R21 P1 #6: Per-lane `ms_out` index zeroing in prologue + `Param(15)` guard
// ---------------------------------------------------------------------------

#[test]
fn mesh_prologue_zeroes_ms_out_indices_per_lane_before_body() {
    // Static mesh shader with 4 vertices, 4 primitives (vertex_words = 4 -> index_base = 20)
    // where `exp prim` is skipped on an early-exit branch. Prologue must zero both:
    //   - lane-0 4-word header (`ms_out[rec + 0..3] = 0u`)
    //   - every lane's 3-word index triple (`local_idx < 4u && rec_ok` -> `ms_out[rec + 20 + local_idx*3 + 0..2] = 0u`)
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 124, 0xFF)); // m0 = (4 << 12) | 4
    words.push((4u32 << 12) | 4u32);
    words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_ALLOC_REQ)));
    words.push(enc_sopc(0x00, 0, 128)); // s_cmp_eq_i32 s0, 0
    words.push(enc_sopp(0x05, 6)); // s_cbranch_scc1 +6 dwords (skip pos0 + prim when s0 == 0)
    words.push(enc_vop1(0x01, 1, 242)); // v1 = 1.0
    words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [1, 1, 1, 1]));
    words.push(enc_vop1(0x01, 8, 0xFF));
    words.push((2u32 << 20) | (1u32 << 10));
    words.extend_from_slice(&enc_exp(20, 0x1, false, true, false, [8, 0, 0, 0]));
    words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_DONE)));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Mesh,
            workgroup_size: [4, 1, 1],
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("mesh shader with conditional exp prim must translate");

    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    let layout = out.mesh_output.expect("mesh_output layout");
    assert_eq!(
        layout,
        MeshOutputLayout {
            max_vertices: 4,
            max_primitives: 4,
            vertex_words: 4,
            root_len_phase: false,
        }
    );
    assert_eq!(layout.index_base_words(), 20);

    // Prologue must contain both lane-0 header zeroing and per-lane index zeroing BEFORE GS_ALLOC_REQ (`= 4u;`).
    let alloc_pos = out
        .wgsl
        .find("= 4u;")
        .unwrap_or_else(|| panic!("expected GS_ALLOC_REQ header store `= 4u;`:\n{}", out.wgsl));
    let prologue = &out.wgsl[..alloc_pos];
    assert!(
        prologue.contains("local_idx == 0u"),
        "expected lane-0 header zeroing in prologue:\n{prologue}"
    );
    assert!(
        prologue.contains("local_idx < 4u"),
        "expected per-lane `local_idx < max_primitives` index zeroing guard in prologue:\n{prologue}"
    );
    assert!(
        prologue.contains("+ 20u") && prologue.contains("local_idx * 3u"),
        "expected `rec + index_base (20u) + local_idx * 3u` index zeroing in prologue:\n{prologue}"
    );
    let zero_stores_in_prologue = prologue.matches("] = 0u;").count();
    assert_eq!(
        zero_stores_in_prologue, 7,
        "prologue must emit 4 header zero stores + 3 per-lane index zero stores (7 total):\n{prologue}"
    );
    assert_wgsl_roundtrip_valid(&out.wgsl);
}

#[test]
fn mesh_param15_does_not_overwrite_param0_or_wrap_in_plan() {
    // Case A: Exports Pos(0), Param(0) = 1.0 (0x3f800000 = 1065353216u), and Param(15) = 2.0
    // (0x40000000 = 1073741824u). Param(15) must be dropped cleanly without overwriting Param(0).
    let mut words_a = Vec::new();
    words_a.push(enc_sop1(0x03, 124, 0xFF));
    words_a.push((1u32 << 12) | 3u32);
    words_a.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_ALLOC_REQ)));
    words_a.push(enc_vop1(0x01, 1, 242)); // v1 = 1.0 (0x3f80_0000)
    words_a.push(enc_vop1(0x01, 2, 244)); // v2 = 2.0 (0x4000_0000)
    words_a.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [1, 1, 1, 1])); // Pos(0)
    words_a.extend_from_slice(&enc_exp(32, 0xF, false, false, false, [1, 1, 1, 1])); // Param(0)
    words_a.extend_from_slice(&enc_exp(47, 0xF, false, false, false, [2, 2, 2, 2])); // Param(15)
    words_a.push(enc_vop1(0x01, 8, 0xFF));
    words_a.push((2u32 << 20) | (1u32 << 10));
    words_a.extend_from_slice(&enc_exp(20, 0x1, false, true, false, [8, 0, 0, 0])); // Prim
    words_a.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_DONE)));
    words_a.push(enc_sopp(0x01, 0));

    let out_a = translate_rdna2_to_wgsl(
        &words_to_bytes(&words_a),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Mesh,
            workgroup_size: [4, 1, 1],
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("mesh shader exporting Param(0) + Param(15) must translate");

    assert!(out_a.naga_validated);
    assert_eq!(out_a.unsupported_op_count, 0, "WGSL:\n{}", out_a.wgsl);
    assert_eq!(
        out_a.mesh_output,
        Some(MeshOutputLayout {
            max_vertices: 3,
            max_primitives: 1,
            vertex_words: 8, // Pos(0) + Param(0) only
            root_len_phase: false,
        })
    );
    assert_eq!(out_a.binding_summary.output_locations, vec![0]);
    // 1.0f bits (1065353216u) must be written for Pos(0) and Param(0), while 2.0f bits (1073741824u)
    // from Param(15) must NOT appear in any ms_out store!
    assert!(
        out_a.wgsl.contains("1065353216u") || out_a.wgsl.contains("bitcast<u32>(1.0"),
        "expected Param(0) value 1.0 to be emitted:\n{}",
        out_a.wgsl
    );
    assert!(
        !out_a.wgsl.contains("1073741824u") && !out_a.wgsl.contains("2.0"),
        "Param(15) must NOT overwrite Param(0) or write 2.0 into ms_out:\n{}",
        out_a.wgsl
    );
    assert_wgsl_roundtrip_valid(&out_a.wgsl);

    // Case B: Exports ONLY Pos(0) and Param(15) (no Param(0..=14)).
    // `plan.rs` must NOT wrap Param(15) onto 0, so `vertex_words` stays 4 and `output_locations` is empty.
    let mut words_b = Vec::new();
    words_b.push(enc_sop1(0x03, 124, 0xFF));
    words_b.push((1u32 << 12) | 3u32);
    words_b.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_ALLOC_REQ)));
    words_b.push(enc_vop1(0x01, 1, 242)); // v1 = 1.0
    words_b.push(enc_vop1(0x01, 2, 244)); // v2 = 2.0
    words_b.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [1, 1, 1, 1])); // Pos(0)
    words_b.extend_from_slice(&enc_exp(47, 0xF, false, false, false, [2, 2, 2, 2])); // Param(15)
    words_b.push(enc_vop1(0x01, 8, 0xFF));
    words_b.push((2u32 << 20) | (1u32 << 10));
    words_b.extend_from_slice(&enc_exp(20, 0x1, false, true, false, [8, 0, 0, 0])); // Prim
    words_b.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_DONE)));
    words_b.push(enc_sopp(0x01, 0));

    let out_b = translate_rdna2_to_wgsl(
        &words_to_bytes(&words_b),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Mesh,
            workgroup_size: [4, 1, 1],
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("mesh shader exporting only Pos(0) + Param(15) must translate");

    assert!(out_b.naga_validated);
    assert_eq!(out_b.unsupported_op_count, 0, "WGSL:\n{}", out_b.wgsl);
    assert_eq!(
        out_b.mesh_output,
        Some(MeshOutputLayout {
            max_vertices: 3,
            max_primitives: 1,
            vertex_words: 4, // Pos(0) only; Param(15) must NOT allocate Param(0)
            root_len_phase: false,
        })
    );
    assert!(
        out_b.binding_summary.output_locations.is_empty(),
        "Param(15) alone must not populate output_locations: {:?}",
        out_b.binding_summary.output_locations
    );
    assert!(
        !out_b.wgsl.contains("1073741824u") && !out_b.wgsl.contains("2.0"),
        "Param(15) must be ignored cleanly:\n{}",
        out_b.wgsl
    );
    assert_wgsl_roundtrip_valid(&out_b.wgsl);

    // Case C: Saturated 15-attribute mesh shader (`Param(0)`, `Param(14)`, and `Param(15)`).
    // Layout reaches the 15-attribute cap (`vertex_words == 64`), and `Param(15)` still must NOT
    // wrap onto `Param(0)`.
    let mut words_c = Vec::new();
    words_c.push(enc_sop1(0x03, 124, 0xFF));
    words_c.push((1u32 << 12) | 3u32);
    words_c.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_ALLOC_REQ)));
    words_c.push(enc_vop1(0x01, 1, 242)); // v1 = 1.0 (0x3f80_0000)
    words_c.push(enc_vop1(0x01, 2, 244)); // v2 = 2.0 (0x4000_0000)
    words_c.push(enc_vop1(0x01, 3, 246)); // v3 = 4.0 (0x4080_0000)
    words_c.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [1, 1, 1, 1])); // Pos(0)
    words_c.extend_from_slice(&enc_exp(32, 0xF, false, false, false, [1, 1, 1, 1])); // Param(0)
    words_c.extend_from_slice(&enc_exp(46, 0xF, false, false, false, [3, 3, 3, 3])); // Param(14)
    words_c.extend_from_slice(&enc_exp(47, 0xF, false, false, false, [2, 2, 2, 2])); // Param(15)
    words_c.push(enc_vop1(0x01, 8, 0xFF));
    words_c.push((2u32 << 20) | (1u32 << 10));
    words_c.extend_from_slice(&enc_exp(20, 0x1, false, true, false, [8, 0, 0, 0])); // Prim
    words_c.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_DONE)));
    words_c.push(enc_sopp(0x01, 0));

    let out_c = translate_rdna2_to_wgsl(
        &words_to_bytes(&words_c),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Mesh,
            workgroup_size: [4, 1, 1],
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("saturated 15-attribute mesh shader with Param(15) must translate");

    assert!(out_c.naga_validated);
    assert_eq!(out_c.unsupported_op_count, 0, "WGSL:\n{}", out_c.wgsl);
    assert_eq!(
        out_c.mesh_output,
        Some(MeshOutputLayout {
            max_vertices: 3,
            max_primitives: 1,
            vertex_words: 64, // 4 + 4 * 15
            root_len_phase: false,
        })
    );
    assert_eq!(out_c.binding_summary.output_locations, vec![0, 14]);
    assert!(
        !out_c.wgsl.contains("1073741824u") && !out_c.wgsl.contains("2.0"),
        "Param(15) must NOT overwrite Param(0) on saturated 15-attribute mesh layout:\n{}",
        out_c.wgsl
    );
    assert_wgsl_roundtrip_valid(&out_c.wgsl);
}

// ---------------------------------------------------------------------------
// 3. R21 P0 #1 Default: Dynamic mesh shaders reading `s3` or `v5` -> 128 threads
// ---------------------------------------------------------------------------

#[test]
fn mesh_dynamic_workgroup_size_defaults_to_128_when_reading_s3_or_v5() {
    // Helper: build a minimal dynamic-m0 mesh shader with optional `s3` and/or `v5` reads.
    let build_dynamic_mesh = |read_s3: bool, read_v5: bool| -> Vec<u8> {
        let mut words = Vec::new();
        words.push(enc_sop1(0x03, 124, 0)); // s_mov_b32 m0, s0 (dynamic!)
        words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_ALLOC_REQ)));
        if read_s3 {
            words.push(enc_sop2(0x27, 8, 3, 0xFF)); // s_bfe_u32 s8, s3, 0x0004_0018
            words.push(0x0004_0018u32);
            words.push(enc_vop1(0x01, 1, 8)); // v1 = s8
        } else {
            words.push(enc_vop1(0x01, 1, 242)); // v1 = 1.0
        }
        if read_v5 {
            words.push(enc_vop2(0x16, 2, 128 + 7, 5)); // v_lshrrev_b32 v2, 7, v5
        } else {
            words.push(enc_vop1(0x01, 2, 128)); // v2 = 0
        }
        words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [1, 2, 1, 1]));
        words.push(enc_vop1(0x01, 8, 0xFF));
        words.push((2u32 << 20) | (1u32 << 10));
        words.extend_from_slice(&enc_exp(20, 0x1, false, true, false, [8, 0, 0, 0]));
        words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_DONE)));
        words.push(enc_sopp(0x01, 0));
        words_to_bytes(&words)
    };

    // A) Reads `s3` -> defaults to @workgroup_size(128, 1, 1)
    let out_s3 = translate_rdna2_to_wgsl(
        &build_dynamic_mesh(true, false),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Mesh,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("dynamic mesh reading s3 must translate");
    assert!(out_s3.naga_validated);
    assert_eq!(
        out_s3.mesh_output,
        Some(MeshOutputLayout {
            max_vertices: MAX_MESH_VERTICES,
            max_primitives: MAX_MESH_PRIMITIVES,
            vertex_words: 4,
            root_len_phase: false,
        })
    );
    assert!(
        out_s3.wgsl.contains("@compute @workgroup_size(128, 1, 1)"),
        "dynamic mesh reading s3 must default to 128 threads:\n{}",
        out_s3.wgsl
    );
    assert_wgsl_roundtrip_valid(&out_s3.wgsl);

    // B) Reads `v5` -> defaults to @workgroup_size(128, 1, 1)
    let out_v5 = translate_rdna2_to_wgsl(
        &build_dynamic_mesh(false, true),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Mesh,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("dynamic mesh reading v5 must translate");
    assert!(out_v5.naga_validated);
    assert!(
        out_v5.wgsl.contains("@compute @workgroup_size(128, 1, 1)"),
        "dynamic mesh reading v5 must default to 128 threads:\n{}",
        out_v5.wgsl
    );
    assert_wgsl_roundtrip_valid(&out_v5.wgsl);

    // C) Reads `s3` + `v5` WITH explicit smaller FSSM size (64) -> honors FSSM 64!
    let out_fssm = translate_rdna2_to_wgsl(
        &build_dynamic_mesh(true, true),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Mesh,
            fssm_meta: Some(FssmStageMetadata {
                cs_num_threads: Some([64, 1, 1]),
                ..FssmStageMetadata::default()
            }),
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("dynamic mesh with explicit FSSM 64 must translate");
    assert!(out_fssm.naga_validated);
    assert!(
        out_fssm.wgsl.contains("@compute @workgroup_size(64, 1, 1)"),
        "explicit FSSM cs_num_threads=[64,1,1] must not be overridden to 128:\n{}",
        out_fssm.wgsl
    );
    assert_wgsl_roundtrip_valid(&out_fssm.wgsl);

    // D) Reads `s3` WITH explicit caller workgroup_size=[32, 1, 1] -> honors caller 32!
    let out_caller = translate_rdna2_to_wgsl(
        &build_dynamic_mesh(true, false),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Mesh,
            workgroup_size: [32, 1, 1],
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("dynamic mesh with explicit caller workgroup_size=[32,1,1] must translate");
    assert!(out_caller.naga_validated);
    assert!(
        out_caller.wgsl.contains("@compute @workgroup_size(32, 1, 1)"),
        "explicit caller workgroup_size=[32,1,1] must not be overridden to 128:\n{}",
        out_caller.wgsl
    );
    assert_wgsl_roundtrip_valid(&out_caller.wgsl);

    // E) Reads neither `s3` nor `v5` -> keeps baseline 64 threads
    let out_plain = translate_rdna2_to_wgsl(
        &build_dynamic_mesh(false, false),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Mesh,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("plain dynamic mesh without s3/v5 must translate");
    assert!(out_plain.naga_validated);
    assert!(
        out_plain.wgsl.contains("@compute @workgroup_size(64, 1, 1)"),
        "dynamic mesh not reading s3 or v5 should stay at 64 threads:\n{}",
        out_plain.wgsl
    );
    assert_wgsl_roundtrip_valid(&out_plain.wgsl);
}

#[test]
fn mesh_dynamic_honors_fssm_ms_num_threads_and_output_limits() {
    // Dynamic-m0 mesh shader reading `s3` + `v5` with FSSM slot 0x48 metadata:
    //   ms_num_threads = 128, ms_max_vertices = 128, ms_max_primitives = 128
    // Must produce `MeshOutputLayout { max_vertices: 128, max_primitives: 128, vertex_words: 4 }`
    // and `@compute @workgroup_size(128, 1, 1)` instead of defaulting to 256x256.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 124, 0)); // s_mov_b32 m0, s0 (dynamic!)
    words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_ALLOC_REQ)));
    words.push(enc_sop2(0x27, 8, 3, 0xFF)); // s_bfe_u32 s8, s3, 0x0004_0018
    words.push(0x0004_0018u32);
    words.push(enc_vop1(0x01, 1, 8)); // v1 = s8
    words.push(enc_vop2(0x16, 2, 128 + 7, 5)); // v2 = v5 >> 7
    words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [1, 2, 1, 1]));
    words.push(enc_vop1(0x01, 8, 0xFF));
    words.push((2u32 << 20) | (1u32 << 10));
    words.extend_from_slice(&enc_exp(20, 0x1, false, true, false, [8, 0, 0, 0]));
    words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_DONE)));
    words.push(enc_sopp(0x01, 0));
    let bytes = words_to_bytes(&words);

    let out_128 = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Mesh,
            fssm_meta: Some(FssmStageMetadata {
                ms_num_threads: Some(128),
                ms_max_vertices: Some(128),
                ms_max_primitives: Some(128),
                ..FssmStageMetadata::default()
            }),
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("dynamic mesh with FSSM 128x128 metadata must translate");
    assert!(out_128.naga_validated);
    assert_eq!(out_128.unsupported_op_count, 0, "WGSL:\n{}", out_128.wgsl);
    assert_eq!(
        out_128.mesh_output,
        Some(MeshOutputLayout {
            max_vertices: 128,
            max_primitives: 128,
            vertex_words: 4,
            root_len_phase: false,
        })
    );
    assert!(
        out_128.wgsl.contains("@compute @workgroup_size(128, 1, 1)"),
        "expected @workgroup_size(128, 1, 1) from FSSM ms_num_threads:\n{}",
        out_128.wgsl
    );
    assert!(
        out_128.wgsl.contains("local_idx < 128u"),
        "expected per-lane prologue index zeroing to use FSSM max_primitives (128u):\n{}",
        out_128.wgsl
    );
    assert_wgsl_roundtrip_valid(&out_128.wgsl);

    // Smaller FSSM mesh thread count (64) + asymmetric limits (64 verts, 126 prims) takes
    // precedence over both the 128 default and `cs_num_threads`.
    let out_64 = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Mesh,
            fssm_meta: Some(FssmStageMetadata {
                cs_num_threads: Some([256, 1, 1]),
                ms_num_threads: Some(64),
                ms_max_vertices: Some(64),
                ms_max_primitives: Some(126),
                ..FssmStageMetadata::default()
            }),
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("dynamic mesh with FSSM 64-thread metadata must translate");
    assert!(out_64.naga_validated);
    assert_eq!(
        out_64.mesh_output,
        Some(MeshOutputLayout {
            max_vertices: 64,
            max_primitives: 126,
            vertex_words: 4,
            root_len_phase: false,
        })
    );
    assert!(
        out_64.wgsl.contains("@compute @workgroup_size(64, 1, 1)"),
        "ms_num_threads must take precedence over cs_num_threads and 128 default:\n{}",
        out_64.wgsl
    );
    assert_wgsl_roundtrip_valid(&out_64.wgsl);

    // Explicit caller `workgroup_size` override still wins over `fssm_meta.ms_num_threads`.
    let out_override = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Mesh,
            workgroup_size: [32, 1, 1],
            fssm_meta: Some(FssmStageMetadata {
                ms_num_threads: Some(128),
                ms_max_vertices: Some(128),
                ms_max_primitives: Some(128),
                ..FssmStageMetadata::default()
            }),
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("dynamic mesh with caller workgroup_size override must translate");
    assert!(out_override.naga_validated);
    assert!(
        out_override.wgsl.contains("@compute @workgroup_size(32, 1, 1)"),
        "explicit caller workgroup_size must override FSSM ms_num_threads:\n{}",
        out_override.wgsl
    );
    assert_eq!(
        out_override.mesh_output,
        Some(MeshOutputLayout {
            max_vertices: 128,
            max_primitives: 128,
            vertex_words: 4,
            root_len_phase: false,
        })
    );
    assert_wgsl_roundtrip_valid(&out_override.wgsl);
}
