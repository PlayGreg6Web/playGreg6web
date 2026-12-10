//! Integration tests for Wave 2 / R4 RDNA2 Mesh, MUBUF, and DS shader fixes (#2419):
//! 1. VOP3 `v_cmpx_*_e64` sets `needs_exec` without marking `s0`/`s1` as written SGPRs.
//! 2. Dynamic `m0` mesh shaders honor `fssm_meta.cs_num_threads` and default to `(256, 256)`
//!    instead of truncating to `(64, 64)`.
//! 3. `GS_ALLOC_REQ` runs unconditionally on lane 0 (even when lane 0 is masked in `EXEC`) and
//!    `exp prim` overwrites stale `ms_out` indices with `(0u, 0u, 0u)` on inactive lanes.
//! 4. Raw MUBUF loads zero-fill OOB accesses and guard multi-dword index wrap-around;
//!    `buffer_store_byte` (`0x18`) and `buffer_store_short` (`0x1A`) lower via bounds-checked
//!    masked 32-bit RMW (or `atomicAnd`/`atomicOr` on atomic storage buffers).
//! 5. Planned DS ops `ds_write_addtid_b32` (`0xB0`), `ds_read_addtid_b32` (`0xB1`), and
//!    `ds_ordered_count` (`0x3F`) lower cleanly and validate in Naga.

use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::convert::ShaderStage;
use playgta6_shaders::rdna2::{SENDMSG_ID_GS_ALLOC_REQ, SENDMSG_ID_GS_DONE};
use playgta6_shaders::rdna2_to_wgsl::{
    FssmStageMetadata, MAX_MESH_PRIMITIVES, MAX_MESH_VERTICES, MeshOutputLayout,
    Rdna2StageOverride, Rdna2TranslateOptions, WaveEmulMode, translate_rdna2_to_wgsl,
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

fn enc_vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
    (0b0111_110u32 << 25)
        | (u32::from(op) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    let w0 = (0b110101u32 << 26) | (u32::from(op & 0x3FF) << 16) | u32::from(vdst);
    let w1 = (u32::from(src2 & 0x1FF) << 18)
        | (u32::from(src1 & 0x1FF) << 9)
        | u32::from(src0 & 0x1FF);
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
        | u32::from(offset & 0xFFF);
    let w1 = (u32::from(soffset) << 24)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

#[allow(clippy::too_many_arguments)]
fn enc_mubuf_atomic(
    op: u8,
    offset: u16,
    offen: bool,
    idxen: bool,
    glc: bool,
    vaddr: u8,
    vdata: u8,
    srsrc: u8,
    soffset: u8,
) -> [u32; 2] {
    let [w0, w1] = enc_mubuf(op, offset, offen, idxen, vaddr, vdata, srsrc, soffset);
    [w0 | (u32::from(glc) << 14), w1]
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

fn assert_wgsl_valid_with_caps(wgsl: &str, caps: Capabilities) -> naga::Module {
    let module = naga::front::wgsl::parse_str(wgsl)
        .unwrap_or_else(|e| panic!("WGSL parse failed:\n{}\nWGSL:\n{wgsl}", e.emit_to_string(wgsl)));
    let mut validator = Validator::new(ValidationFlags::all(), caps);
    validator.validate(&module).unwrap_or_else(|e| {
        panic!("Naga validation failed:\n{}\nWGSL:\n{wgsl}", e.emit_to_string(wgsl))
    });
    module
}

fn assert_wgsl_valid(wgsl: &str) -> naga::Module {
    assert_wgsl_valid_with_caps(wgsl, Capabilities::empty())
}

// ---------------------------------------------------------------------------
// 1. VOP3 `v_cmpx_*_e64` must set `needs_exec` without marking `s0`/`s1` written
// ---------------------------------------------------------------------------

#[test]
fn vop3_v_cmpx_e64_does_not_mark_s0_s1_written() {
    // Case A: `v_cmpx_ne_u32_e64` (VOP3 op = 0xD5, bit 4 set, vdst = 0) with NO reads of s0/s1.
    // Must NOT declare or write `s_0_` / `s_1_` (previously `plan.rs` marked s0/s1 as written).
    let mut no_s0_words = Vec::new();
    no_s0_words.extend_from_slice(&enc_vop3(0xD5, 0, 256, 128, 0)); // v_cmpx_ne_u32_e64 v0, 0
    no_s0_words.push(enc_vop1(0x01, 4, 128 + 7));
    no_s0_words.extend_from_slice(&enc_mubuf(0x1C, 0, false, true, 0, 4, 1, 128));
    no_s0_words.push(enc_sopp(0x01, 0));

    let out_no_s0 = translate_rdna2_to_wgsl(
        &words_to_bytes(&no_s0_words),
        &Rdna2TranslateOptions::default(),
    )
    .expect("v_cmpx_e64 without s0/s1 reads must translate");
    assert!(out_no_s0.naga_validated);
    assert_eq!(out_no_s0.unsupported_op_count, 0, "WGSL:\n{}", out_no_s0.wgsl);
    assert!(
        !out_no_s0.wgsl.contains("s_0_") && !out_no_s0.wgsl.contains("s_1_"),
        "v_cmpx_e64 with vdst=0 must NOT allocate or mark s0/s1:\n{}",
        out_no_s0.wgsl
    );
    assert_wgsl_valid(&out_no_s0.wgsl);

    // Case B: `v_mov_b32 v4, s0; v_mov_b32 v5, s1` followed by `v_cmpx_ne_u32_e64` (vdst = 0):
    // `s0`/`s1` remain read-before-write workgroup_id seeds (`wg_id.x` / `wg_id.y`) while EXEC
    // predication guards the store.
    let mut words = Vec::new();
    words.push(enc_vop1(0x01, 4, 0)); // v_mov_b32 v4, s0
    words.push(enc_vop1(0x01, 5, 1)); // v_mov_b32 v5, s1
    words.extend_from_slice(&enc_vop3(0xD5, 0, 256, 128, 0)); // v_cmpx_ne_u32_e64 (vdst=0, v0 != 0)
    words.extend_from_slice(&enc_mubuf(0x1D, 0, false, true, 0, 4, 1, 128));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            workgroup_id_sgpr_base: Some(0),
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("v_cmpx_e64 compute shader must translate");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("wg_id.x") && out.wgsl.contains("wg_id.y"),
        "v_cmpx_e64 with vdst=0 must NOT mark s0/s1 as written (must keep workgroup_id seeding):\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("exec_mask") || out.wgsl.contains("local_id.x != 0u"),
        "v_cmpx_e64 must still drive EXEC predication:\n{}",
        out.wgsl
    );
    assert_wgsl_valid(&out.wgsl);
}

// ---------------------------------------------------------------------------
// 2. Dynamic `m0` mesh shader honors `cs_num_threads` & defaults to (256, 256)
// ---------------------------------------------------------------------------

#[test]
fn mesh_dynamic_m0_honors_cs_num_threads_and_defaults_to_256_counts() {
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 124, 0)); // s_mov_b32 m0, s0 (dynamic!)
    words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_ALLOC_REQ)));
    words.push(enc_vop1(0x01, 1, 242)); // v1 = 1.0
    words.push(enc_vop1(0x01, 2, 128)); // v2 = 0.0
    words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [1, 2, 2, 1])); // pos0
    words.extend_from_slice(&enc_exp(32, 0xF, false, false, false, [1, 2, 2, 1])); // param0
    words.push(enc_vop1(0x01, 8, 0xFF));
    words.push((2u32 << 20) | (1u32 << 10));
    words.extend_from_slice(&enc_exp(20, 0x1, false, true, false, [8, 0, 0, 0])); // prim
    words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_DONE)));
    words.push(enc_sopp(0x01, 0));
    let bytes = words_to_bytes(&words);

    // Case A: cs_num_threads = Some([128, 1, 1]) -> workgroup_size=[128,1,1], max_v=256, max_p=256
    let meta_128 = FssmStageMetadata {
        cs_num_threads: Some([128, 1, 1]),
        ..FssmStageMetadata::default()
    };
    let out_128 = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Mesh,
            fssm_meta: Some(meta_128),
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("dynamic m0 mesh shader with cs_num_threads=[128,1,1] must translate");
    assert!(out_128.naga_validated);
    assert_eq!(out_128.stage, ShaderStage::Compute);
    assert_eq!(out_128.unsupported_op_count, 0, "WGSL:\n{}", out_128.wgsl);
    assert_eq!(
        out_128.mesh_output,
        Some(MeshOutputLayout {
            max_vertices: MAX_MESH_VERTICES,
            max_primitives: MAX_MESH_PRIMITIVES,
            vertex_words: 8,
            root_len_phase: false,
        })
    );
    assert!(
        out_128.wgsl.contains("@compute @workgroup_size(128, 1, 1)"),
        "expected flattened cs_num_threads=[128,1,1] workgroup_size:\n{}",
        out_128.wgsl
    );
    assert_wgsl_valid(&out_128.wgsl);

    // Case B: 2D cs_num_threads = Some([16, 8, 1]) flattens to [128, 1, 1]
    let meta_2d = FssmStageMetadata {
        cs_num_threads: Some([16, 8, 1]),
        ..FssmStageMetadata::default()
    };
    let out_2d = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Mesh,
            fssm_meta: Some(meta_2d),
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("dynamic m0 mesh shader with 2D cs_num_threads must translate");
    assert!(out_2d.naga_validated);
    assert!(
        out_2d.wgsl.contains("@compute @workgroup_size(128, 1, 1)"),
        "expected 2D cs_num_threads=[16,8,1] flattened to [128,1,1]:\n{}",
        out_2d.wgsl
    );
    assert_eq!(
        out_2d.mesh_output,
        Some(MeshOutputLayout {
            max_vertices: 256,
            max_primitives: 256,
            vertex_words: 8,
            root_len_phase: false,
        })
    );
    assert_wgsl_valid(&out_2d.wgsl);

    // Case C: No fssm_meta, default workgroup_size=[64,1,1] still gets (256, 256), not (64, 64)
    let out_default = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Mesh,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("dynamic m0 mesh shader without fssm_meta must translate");
    assert!(out_default.naga_validated);
    assert_eq!(
        out_default.mesh_output,
        Some(MeshOutputLayout {
            max_vertices: 256,
            max_primitives: 256,
            vertex_words: 8,
            root_len_phase: false,
        })
    );
    assert_wgsl_valid(&out_default.wgsl);
}

// ---------------------------------------------------------------------------
// 3. Masked lane 0 before `GS_ALLOC_REQ` and `exp prim`
// ---------------------------------------------------------------------------

#[test]
fn mesh_masked_lane0_still_emits_unconditional_gs_alloc_req_and_zeroes_inactive_exp_prim() {
    // Mesh shader where lane 0 is masked off in `EXEC` BEFORE `s_sendmsg(GS_ALLOC_REQ)` and `exp prim`:
    //   v_cmp_ne_u32_e32 vcc, 0, v0        (lane 0 -> 0, lanes 1.. -> 1)
    //   s_and_saveexec_b32 s22, vcc_lo     (lane 0 now has exec_mask == 0u!)
    //   s_mov_b32 m0, (4 << 12) | 4
    //   s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
    //   exp pos0 ...
    //   exp prim ...
    //   s_endpgm
    let mut words = Vec::new();
    words.push(enc_vopc(0xC5, 128, 0)); // v_cmp_ne_u32 vcc, 0, v0
    words.push(enc_sop1(0x3C, 22, 106)); // s_and_saveexec_b32 s22, vcc_lo
    words.push(enc_sop1(0x03, 124, 0xFF));
    words.push((4u32 << 12) | 4u32);
    words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_ALLOC_REQ)));
    words.push(enc_vop1(0x01, 1, 242));
    words.push(enc_vop1(0x01, 2, 128));
    words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [1, 2, 2, 1]));
    words.push(enc_vop1(0x01, 8, 0xFF));
    words.push((2u32 << 20) | (1u32 << 10) | 3u32);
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
    .expect("mesh shader with masked lane 0 must translate");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_wgsl_valid(&out.wgsl);

    // 1) `GS_ALLOC_REQ` header write (`ms_out[...] = 4u;`) must use the exact same unconditional
    //    `local_idx == 0u && rec_ok` condition as the entry zero-init, NOT `exec_mask != 0u`.
    let alloc_store_idx = out
        .wgsl
        .find("= 4u;")
        .unwrap_or_else(|| panic!("expected GS_ALLOC_REQ vertex count store `= 4u;`:\n{}", out.wgsl));
    let alloc_if_line = out.wgsl[..alloc_store_idx]
        .lines()
        .rev()
        .find(|l| l.trim_start().starts_with("if "))
        .unwrap_or_else(|| panic!("expected `if` guarding GS_ALLOC_REQ:\n{}", out.wgsl));
    let lane0_cond_line = out
        .wgsl
        .lines()
        .find(|l| l.contains("local_idx == 0u"))
        .unwrap_or_else(|| panic!("expected `local_idx == 0u` condition:\n{}", out.wgsl));
    assert!(
        !lane0_cond_line.contains("exec_mask") && !alloc_if_line.contains(" & "),
        "GS_ALLOC_REQ guard must NOT depend on exec_mask:\ncond: {lane0_cond_line}\nif: {alloc_if_line}\nWGSL:\n{}",
        out.wgsl
    );

    // 2) `exp prim` must guard its outer `if` on `local_idx < 4u && rec_ok` (NOT `exec_mask != 0u`)
    //    and zero-out inactive lanes (`!(exec)` / `exec == 0u`) alongside `null_prim` (`0x8000_0000`)
    //    so stale `ms_out` indices are overwritten with `(0u, 0u, 0u)`.
    let prim_select_line = out
        .wgsl
        .lines()
        .find(|l| l.contains("select(511u, 0u,"))
        .unwrap_or_else(|| panic!("expected `select(511u, 0u, ...)` prim mask in WGSL:\n{}", out.wgsl));
    assert!(
        prim_select_line.contains("2147483648u") && prim_select_line.contains(" | "),
        "exp prim mask must OR `null_prim` bit 31 with inactive lane check:\nline: {prim_select_line}\nWGSL:\n{}",
        out.wgsl
    );
    let prim_select_idx = out.wgsl.find("select(511u, 0u,").unwrap();
    let prim_if_line = out.wgsl[..prim_select_idx]
        .lines()
        .rev()
        .find(|l| l.trim_start().starts_with("if "))
        .unwrap_or_else(|| panic!("expected outer `if` before exp prim:\n{}", out.wgsl));
    assert!(
        !prim_if_line.contains("exec_mask") && !prim_if_line.contains(" & "),
        "exp prim outer `if` must guard only `local_idx < max_primitives && rec_ok` (no exec guard):\nline: {prim_if_line}\nWGSL:\n{}",
        out.wgsl
    );
}

// ---------------------------------------------------------------------------
// 4. Raw MUBUF OOB zero-fill + wrap guard on `buffer_load_dwordx4`
// ---------------------------------------------------------------------------

#[test]
fn raw_mubuf_load_dwordx4_zero_fills_oob_and_guards_index_wrap() {
    // Compute shader:
    //   buffer_load_dwordx4 v[4:7], v0, s[4:7], 0 offen
    //   buffer_store_dwordx4 v[4:7], v0, s[8:11], 0 idxen
    //   s_endpgm
    let mut words = Vec::new();
    words.extend_from_slice(&enc_mubuf(0x0E, 0, true, false, 0, 4, 1, 128));
    words.extend_from_slice(&enc_mubuf(0x1E, 0, false, true, 0, 4, 2, 128));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &Rdna2TranslateOptions::default())
        .expect("raw MUBUF load_dwordx4 shader must translate");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("select(0u, ")
            && (out.wgsl.contains("arrayLength(&sbuf0_)")
                || out.wgsl.contains("arrayLength((&sbuf0_))")),
        "raw MUBUF load_dwordx4 must zero-fill OOB via select(0u, ..., idx < arrayLength):\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.matches("select(0u, ").count() >= 4,
        "raw MUBUF load_dwordx4 must zero-fill all 4 dwords on OOB:\n{}",
        out.wgsl
    );
    assert_eq!(
        out.wgsl.matches(">=").count(),
        0,
        "overflow-free `>> 2u` dword base should fold redundant `idx_k >= base_dword` wrap checks:\n{}",
        out.wgsl
    );
    assert_wgsl_valid(&out.wgsl);
}

// ---------------------------------------------------------------------------
// 5. `buffer_store_byte` (0x18) & `buffer_store_short` (0x1A)
// ---------------------------------------------------------------------------

#[test]
fn mubuf_store_byte_and_store_short_lower_on_non_atomic_and_atomic_buffers() {
    // Case A: Non-atomic UAV (`array<u32>`): bounds-checked masked 32-bit RMW
    let mut words = Vec::new();
    words.push(enc_vop1(0x01, 4, 0xFF));
    words.push(0x0000_00ABu32);
    words.push(enc_vop1(0x01, 5, 0xFF));
    words.push(0x0000_CDEFu32);
    words.extend_from_slice(&enc_mubuf(0x18, 0, true, false, 0, 4, 1, 128)); // buffer_store_byte offen
    words.extend_from_slice(&enc_mubuf(0x1A, 4, false, true, 0, 5, 1, 128)); // buffer_store_short idxen
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &Rdna2TranslateOptions::default())
        .expect("buffer_store_byte / buffer_store_short shader must translate");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("255u") && out.wgsl.contains("65535u"),
        "expected 0xFF and 0xFFFF byte/short masks:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("arrayLength(&uav_buf0_)")
            || out.wgsl.contains("arrayLength((&uav_buf0_))"),
        "byte/short stores must be bounds-checked against arrayLength:\n{}",
        out.wgsl
    );
    assert_wgsl_valid(&out.wgsl);

    // Case B: Atomic UAV (`array<atomic<u32>>`): emits `atomicAnd` + `atomicOr`
    let mut atomic_words = Vec::new();
    atomic_words.push(enc_vop1(0x01, 4, 128 + 7));
    atomic_words.push(enc_vop1(0x01, 5, 0xFF));
    atomic_words.push(0x0000_1234u32);
    atomic_words.extend_from_slice(&enc_mubuf_atomic(0x32, 0, false, true, false, 0, 4, 1, 128)); // buffer_atomic_add
    atomic_words.extend_from_slice(&enc_mubuf(0x18, 4, true, false, 0, 4, 1, 128)); // buffer_store_byte
    atomic_words.extend_from_slice(&enc_mubuf(0x1A, 8, false, true, 0, 5, 1, 128)); // buffer_store_short
    atomic_words.push(enc_sopp(0x01, 0));

    let atomic_out = translate_rdna2_to_wgsl(
        &words_to_bytes(&atomic_words),
        &Rdna2TranslateOptions::default(),
    )
    .expect("atomic buffer_store_byte / buffer_store_short shader must translate");
    assert!(atomic_out.naga_validated);
    assert_eq!(atomic_out.unsupported_op_count, 0, "WGSL:\n{}", atomic_out.wgsl);
    assert!(
        atomic_out.wgsl.contains("array<atomic<u32>>")
            && atomic_out.wgsl.contains("atomicAnd(")
            && atomic_out.wgsl.contains("atomicOr("),
        "byte/short stores on atomic storage buffers must use atomicAnd/atomicOr:\n{}",
        atomic_out.wgsl
    );
    assert_wgsl_valid(&atomic_out.wgsl);
}

// ---------------------------------------------------------------------------
// 6. Planned DS ops: `0xB0`, `0xB1`, and `0x3F` (`ds_ordered_count`)
// ---------------------------------------------------------------------------

#[test]
fn ds_write_read_addtid_and_ordered_count_lower_and_validate() {
    // Case A: Non-atomic LDS with `ds_write_addtid_b32` (0xB0) + `ds_read_addtid_b32` (0xB1)
    let mut addtid_words = Vec::new();
    addtid_words.push(enc_sop1(0x03, 124, 128 + 16)); // s_mov_b32 m0, 16
    addtid_words.push(enc_vop2(0x25, 4, 128 + 3, 0)); // v4 = 3 + v0
    addtid_words.extend_from_slice(&enc_ds(0xB0, 4, 0, 0, 4, 0, 0)); // ds_write_addtid_b32 data0=v4 offset:4
    addtid_words.push(enc_sopp(0x0A, 0)); // s_barrier
    addtid_words.extend_from_slice(&enc_ds(0xB1, 4, 0, 0, 0, 0, 5)); // ds_read_addtid_b32 vdst=v5 offset:4
    addtid_words.extend_from_slice(&enc_mubuf(0x1C, 0, false, true, 0, 5, 1, 128));
    addtid_words.push(enc_sopp(0x01, 0));

    let out_addtid = translate_rdna2_to_wgsl(
        &words_to_bytes(&addtid_words),
        &Rdna2TranslateOptions::default(),
    )
    .expect("ds_write_addtid_b32 / ds_read_addtid_b32 shader must translate");
    assert!(out_addtid.naga_validated);
    assert_eq!(out_addtid.unsupported_op_count, 0, "WGSL:\n{}", out_addtid.wgsl);
    assert!(
        out_addtid.wgsl.contains("var<workgroup> lds: array<u32, 4096>;"),
        "expected workgroup LDS array:\n{}",
        out_addtid.wgsl
    );
    assert_wgsl_valid(&out_addtid.wgsl);

    // Case B: `ds_ordered_count` (0x3F) + `ds_write_addtid_b32` (0xB0) + `ds_read_addtid_b32` (0xB1)
    // under dynamic EXEC predication and WaveEmulMode::Subgroups (verifies Naga uniformity too!)
    let mut ordered_words = Vec::new();
    ordered_words.push(enc_sop1(0x03, 124, 128 + 32)); // s_mov_b32 m0, 32
    ordered_words.push(enc_vop1(0x01, 2, 128 + 1)); // v2 = 1 (increment)
    ordered_words.push(enc_vopc(0xC5, 128, 0)); // v_cmp_ne_u32 vcc, 0, v0
    ordered_words.push(enc_sop1(0x3C, 22, 106)); // s_and_saveexec_b32 s22, vcc_lo
    ordered_words.extend_from_slice(&enc_ds(0x3F, 0, 0, 2, 0, 0, 6)); // ds_ordered_count v6, v2
    ordered_words.extend_from_slice(&enc_ds(0xB0, 8, 0, 0, 6, 0, 0)); // ds_write_addtid_b32 v6 offset:8
    ordered_words.push(enc_sopp(0x0A, 0)); // s_barrier
    ordered_words.extend_from_slice(&enc_ds(0xB1, 8, 0, 0, 0, 0, 7)); // ds_read_addtid_b32 v7 offset:8
    ordered_words.extend_from_slice(&enc_mubuf(0x1C, 0, false, true, 0, 7, 1, 128));
    ordered_words.push(enc_sopp(0x01, 0));

    for mode in [WaveEmulMode::default(), WaveEmulMode::Subgroups] {
        let out_ord = translate_rdna2_to_wgsl(
            &words_to_bytes(&ordered_words),
            &Rdna2TranslateOptions {
                wave_emul_mode: mode,
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("ds_ordered_count + addtid shader must translate");
        assert!(out_ord.naga_validated);
        assert_eq!(out_ord.unsupported_op_count, 0, "WGSL:\n{}", out_ord.wgsl);
        assert!(
            out_ord.wgsl.contains("var<workgroup> lds: array<atomic<u32>, 4096>;")
                && out_ord.wgsl.contains("atomicAdd("),
            "ds_ordered_count must emit atomic LDS array and atomicAdd:\n{}",
            out_ord.wgsl
        );
        if matches!(mode, WaveEmulMode::Subgroups) {
            assert!(
                out_ord.wgsl.contains("enable subgroups;"),
                "expected subgroups enable directive:\n{}",
                out_ord.wgsl
            );
        } else {
            assert_wgsl_valid(&out_ord.wgsl);
        }
    }
}
