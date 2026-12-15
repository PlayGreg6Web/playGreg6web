//! Regression tests for Wave64 Compute `WorkgroupLds` tile-classifier correctness (#3380, #3404):
//! 1. Constant 64-bit wave lane bitmasks (`s_mov_b64 exec, 1`, `s_mov_b32 s12, 17; s_mov_b32 s13, 17;
//!    s_mov_b64 exec, s12`) must slice per-lane via `local_invocation_index` and never falsely set
//!    `exec_known_one = true`, while saved per-lane `exec` masks (`s_mov_b64 s[8:9], exec_lo`) remain
//!    per-lane booleans.
//! 2. One-shot `StructuredNode::Breakable` blocks (with nested early-exit `if` breaks) lower via a
//!    boolean skip flag instead of `Statement::Loop`, preserving WGSL §16.4 workgroup uniformity so
//!    downstream `pg6_wave_lds` DPP16 / `v_permlanex16_b32` / `v_readlane_b32` reductions run intact.
//! 3. `v_readlane_b32` (`0x360`) in Compute `WorkgroupLds` mode exchanges through `pg6_wave_lds` at
//!    uniform control flow instead of returning the calling thread's own lane.
//! 4. Un-barriered Wave64 LDS write -> atomic -> read sequences emit top-level uniform
//!    `workgroupBarrier()`s for Warp32 / SIMD32 / SIMD16 cross-GPU correctness.

use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, WaveEmulMode, translate_rdna2_to_wgsl,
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

fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b1011_1111_0u32 << 23)
        | (u32::from(op & 0x7F) << 16)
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

fn enc_vop2_dpp16(op: u8, vdst: u8, vsrc0: u8, vsrc1: u8, dpp_ctrl: u16) -> [u32; 2] {
    let w0 = enc_vop2(op, vdst, 0xFA, vsrc1);
    let w1 = (0xFu32 << 28)
        | (0xFu32 << 24)
        | (1u32 << 19) // bound_ctrl = 1
        | (u32::from(dpp_ctrl) << 8)
        | u32::from(vsrc0);
    [w0, w1]
}

fn enc_vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    let w0 = (0b110101u32 << 26) | (u32::from(op & 0x3FF) << 16) | u32::from(vdst);
    let w1 =
        (u32::from(src2 & 0x1FF) << 18) | (u32::from(src1 & 0x1FF) << 9) | u32::from(src0 & 0x1FF);
    [w0, w1]
}

fn enc_ds(op: u8, off0: u8, off1: u8, addr: u8, data0: u8, data1: u8, vdst: u8) -> [u32; 2] {
    let w0 = (0b110110u32 << 26) | (u32::from(op) << 18) | (u32::from(off1) << 8) | u32::from(off0);
    let w1 = (u32::from(vdst) << 24)
        | (u32::from(data1) << 16)
        | (u32::from(data0) << 8)
        | u32::from(addr);
    [w0, w1]
}

fn branch_simm(branch_word_idx: usize, target_word_idx: usize) -> u16 {
    let delta = (target_word_idx as isize) - (branch_word_idx as isize) - 1;
    (delta as i16) as u16
}

fn wave64_lds_opts() -> Rdna2TranslateOptions {
    Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        wave_emul_mode: WaveEmulMode::WorkgroupLds,
        workgroup_size: [8, 8, 1],
        ..Rdna2TranslateOptions::default()
    }
}

#[test]
fn wave64_exec_const_bitmask_lane0_and_subtile_leaders_predicate_lds() {
    // s_mov_b64 exec, 1              // lane 0 only
    // s_mov_b64 s[8:9], exec_lo      // save per-lane exec mask (lane 0)
    // v_mov_b32 v4, 0
    // v_mov_b32 v5, 0
    // ds_write_b32 v4, v5            // guarded by lane 0!
    // s_mov_b64 exec, -1             // all 64 lanes
    // ds_or_b32 v4, v0               // all 64 lanes OR into lds[0]
    // s_mov_b32 s12, 17              // constant sub-tile leader mask (lanes 0, 4, 32, 36)
    // s_mov_b32 s13, 17
    // s_mov_b64 exec, s12            // slice (17u, 17u) by wave lane!
    // ds_write_b32 v4, v5 offset0:16 // guarded by lanes {0, 4, 32, 36}!
    // s_mov_b64 exec, s8             // restore per-lane lane-0 mask
    // s_cbranch_execz +3             // skip if inactive
    // ds_read_b32 v6, v4
    // s_endpgm
    let mut w = Vec::new();
    w.push(enc_sop1(0x04, 126, 129)); // s_mov_b64 exec, 1
    w.push(enc_sop1(0x04, 8, 126)); // s_mov_b64 s[8:9], exec_lo
    w.push(enc_vop1(0x01, 4, 128)); // v_mov_b32 v4, 0
    w.push(enc_vop1(0x01, 5, 128)); // v_mov_b32 v5, 0
    w.extend_from_slice(&enc_ds(0x0D, 0, 0, 4, 5, 0, 0)); // ds_write_b32
    w.push(enc_sop1(0x04, 126, 193)); // s_mov_b64 exec, -1
    w.extend_from_slice(&enc_ds(0x09, 0, 0, 4, 0, 0, 0)); // ds_or_b32
    w.push(enc_sop1(0x03, 12, 128 + 17)); // s_mov_b32 s12, 17
    w.push(enc_sop1(0x03, 13, 128 + 17)); // s_mov_b32 s13, 17
    w.push(enc_sop1(0x04, 126, 12)); // s_mov_b64 exec, s12
    w.extend_from_slice(&enc_ds(0x0D, 16, 0, 4, 5, 0, 0)); // ds_write_b32 offset0:16
    w.push(enc_sop1(0x04, 126, 8)); // s_mov_b64 exec, s8
    let br_idx = w.len();
    w.push(0);
    w.extend_from_slice(&enc_ds(0x36, 0, 0, 4, 0, 0, 6)); // ds_read_b32
    let end_idx = w.len();
    w[br_idx] = enc_sopp(0x08, branch_simm(br_idx, end_idx)); // s_cbranch_execz
    w.push(enc_sopp(0x01, 0)); // s_endpgm

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&w), &wave64_lds_opts())
        .expect("translation must succeed");
    assert!(out.naga_validated);
    validate_wgsl_roundtrip(&out.wgsl);

    assert!(
        out.wgsl.contains("select(1u, 0u,"),
        "s_mov_b64 exec, 1 must slice (1u, 0u) by compute wave lane:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("select(17u, 17u,"),
        "s_mov_b64 exec, s12 (s12=17, s13=17) must slice (17u, 17u) by compute wave lane:\n{}",
        out.wgsl
    );
    // Cross-warp LDS barriers must appear between ds_write -> ds_or -> ds_write -> ds_read.
    let barrier_count = out.wgsl.matches("workgroupBarrier()").count();
    assert!(
        barrier_count >= 2,
        "expected >= 2 cross-warp workgroupBarrier() calls, got {barrier_count}:\n{}",
        out.wgsl
    );
}

#[test]
fn wave64_breakable_flag_lowering_preserves_uniformity_for_dpp_and_readlane() {
    // Nested early-exit Breakable (cannot be collapsed by trivial-Breakable pass because of nested
    // `if { if { break } }`), followed by Wave64 reduction:
    //   v_or_b32 dpp16 + v_permlanex16_b32 + v_readlane_b32(0) + v_or_b32 + v_readlane_b32(63)
    //
    // B0: s_cmp_eq_u32 s0, 0; s_cbranch_scc1 B_MERGE
    // B1: s_cmp_eq_u32 s1, 0; s_cbranch_scc1 B_MERGE
    // B2: v_add_nc_u32 v1, v0, v0; s_cmp_eq_u32 s2, 0; s_cbranch_scc1 B_TAIL
    // B3: v_add_nc_u32 v1, v1, 1; s_cmp_eq_u32 s3, 0; s_cbranch_scc1 B_MERGE
    // B_TAIL: v_or_b32 v1, v1, 2
    // B_MERGE:
    //   v_or_b32 v1, dpp16(quad_perm 1,0,3,2), v1
    //   v_permlanex16_b32 v2, v1, 0, 0
    //   v_or_b32 v1, v1, v2
    //   v_readlane_b32 s18, v1, 0
    //   v_or_b32 v1, s18, v1
    //   v_readlane_b32 s18, v1, 63
    //   s_endpgm
    let mut w = Vec::new();
    // B0
    w.push(enc_sopc(0x00, 0, 128)); // s_cmp_eq_u32 s0, 0
    let br0 = w.len();
    w.push(0);
    // B1
    w.push(enc_sopc(0x00, 1, 128)); // s_cmp_eq_u32 s1, 0
    let br1 = w.len();
    w.push(0);
    // B2
    w.push(enc_vop2(0x25, 1, 256, 0)); // v_add_nc_u32 v1, v0, v0
    w.push(enc_sopc(0x00, 2, 128)); // s_cmp_eq_u32 s2, 0
    let br2 = w.len();
    w.push(0);
    // B3
    w.push(enc_vop2(0x25, 1, 129, 1)); // v_add_nc_u32 v1, 1, v1
    w.push(enc_sopc(0x00, 3, 128)); // s_cmp_eq_u32 s3, 0
    let br3 = w.len();
    w.push(0);
    // B_TAIL
    let tail = w.len();
    w.push(enc_vop2(0x1C, 1, 130, 1)); // v_or_b32 v1, 2, v1
    // B_MERGE
    let merge = w.len();
    w.extend_from_slice(&enc_vop2_dpp16(0x1C, 1, 1, 1, 0x00B1)); // v_or_b32 dpp16 quad_perm [1,0,3,2]
    w.extend_from_slice(&enc_vop3(0x378, 2, 256 + 1, 128, 128)); // v_permlanex16_b32 v2, v1, 0, 0
    w.push(enc_vop2(0x1C, 1, 256 + 2, 1)); // v_or_b32 v1, v2, v1
    w.extend_from_slice(&enc_vop3(0x360, 18, 256 + 1, 128, 0)); // v_readlane_b32 s18, v1, 0
    w.push(enc_vop2(0x1C, 1, 18, 1)); // v_or_b32 v1, s18, v1
    w.extend_from_slice(&enc_vop3(0x360, 18, 256 + 1, 128 + 63, 0)); // v_readlane_b32 s18, v1, 63
    w.push(enc_sopp(0x01, 0)); // s_endpgm

    w[br0] = enc_sopp(0x05, branch_simm(br0, merge)); // s_cbranch_scc1 merge
    w[br1] = enc_sopp(0x05, branch_simm(br1, merge)); // s_cbranch_scc1 merge
    w[br2] = enc_sopp(0x05, branch_simm(br2, tail)); // s_cbranch_scc1 tail
    w[br3] = enc_sopp(0x05, branch_simm(br3, merge)); // s_cbranch_scc1 merge

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&w), &wave64_lds_opts())
        .expect("translation must succeed");
    assert!(out.naga_validated);
    validate_wgsl_roundtrip(&out.wgsl);

    assert!(
        !out.wgsl.contains("loop {"),
        "one-shot Breakable must lower without Statement::Loop to preserve WGSL uniformity:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("pg6_wave_lds"),
        "downstream DPP16 / permlanex16 / readlane must use pg6_wave_lds:\n{}",
        out.wgsl
    );
    // 1 DPP16 + 1 permlanex16 + 2 readlane(0, 63) = 4 exchanges -> 8 barriers.
    let barrier_count = out.wgsl.matches("workgroupBarrier()").count();
    assert!(
        barrier_count >= 8,
        "expected >= 8 workgroupBarrier() calls for DPP + permlane + readlane(0/63), got {barrier_count}:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("63u"),
        "v_readlane_b32(..., 63) must index lane 63 in pg6_wave_lds:\n{}",
        out.wgsl
    );
}

fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b10u32 << 30)
        | (u32::from(op & 0x7F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

#[test]
fn wave64_readfirstlane_broadcasts_lane0_after_exec_const_1_via_pg6_wave_lds() {
    // Mesh-shader prologue pattern: lane 0 computes v5 = v0 >> 7 under `s_mov_b64 exec, 1`,
    // restores `s_mov_b64 exec, -1`, then broadcasts lane 0's v5 to all 64 lanes via
    // `v_readfirstlane_b32 s10, v5`. Without `pg6_wave_lds` broadcast, lanes 1..63 read their
    // unshifted v5 and explode mesh geometry.
    let mut w = Vec::new();
    w.push(enc_vop1(0x01, 5, 256)); // v_mov_b32 v5, v0
    w.push(enc_sop1(0x04, 126, 129)); // s_mov_b64 exec, 1
    w.push(enc_vop2(0x19, 5, 128 + 7, 5)); // v_lshrrev_b32 v5, 7, v5
    w.push(enc_sop1(0x04, 126, 193)); // s_mov_b64 exec, -1
    w.push(enc_vop1(0x02, 10, 256 + 5)); // v_readfirstlane_b32 s10, v5
    w.push(enc_vop1(0x01, 4, 128)); // v_mov_b32 v4, 0
    w.push(enc_vop1(0x01, 6, 10)); // v_mov_b32 v6, s10
    w.extend_from_slice(&enc_ds(0x0D, 0, 0, 4, 6, 0, 0)); // ds_write_b32 v4, v6
    w.push(enc_sopp(0x01, 0)); // s_endpgm

    let mut opts = wave64_lds_opts();
    opts.workgroup_size = [128, 1, 1];
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&w), &opts)
        .expect("translation must succeed");
    assert!(out.naga_validated);
    validate_wgsl_roundtrip(&out.wgsl);
    assert!(
        out.wgsl.contains("pg6_wave_lds"),
        "v_readfirstlane_b32 must broadcast via pg6_wave_lds in WorkgroupLds mode:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.matches("workgroupBarrier()").count() >= 2,
        "expected >= 2 workgroupBarrier() calls for pg6_wave_lds readfirstlane exchange:\n{}",
        out.wgsl
    );
}

#[test]
fn wave64_uniform_counted_loop_preserves_uniformity_for_post_loop_lds_barrier() {
    // Local-exposure histogram pattern (`0x0b4355c5893509fd`):
    //   ds_write_b32 lds zero -> uniform counted loop (s10 = 0; s10 += 8; s10 < 64) { ds_add_u32 }
    //   -> ds_read_b32 lds.
    // Must emit TWO cross-warp workgroupBarrier()s: one before the loop and one AFTER the loop
    // before `ds_read_b32` so Warp 0 never reads LDS while Warp 1 is still finishing `ds_add_u32`.
    let mut w = Vec::new();
    w.push(enc_vop1(0x01, 4, 128)); // v_mov_b32 v4, 0
    w.push(enc_vop1(0x01, 5, 128)); // v_mov_b32 v5, 0
    w.extend_from_slice(&enc_ds(0x0D, 0, 0, 4, 5, 0, 0)); // ds_write_b32 v4, v5
    w.push(enc_sop1(0x03, 10, 128)); // s_mov_b32 s10, 0
    let loop_hdr = w.len();
    w.extend_from_slice(&enc_ds(0x00, 0, 0, 4, 0, 0, 0)); // ds_add_u32 v4, v0
    w.push(enc_sop2(0x00, 10, 10, 128 + 8)); // s_add_u32 s10, s10, 8
    w.push(enc_sopc(0x0A, 10, 128 + 64)); // s_cmp_lt_u32 s10, 64
    let br_idx = w.len();
    w.push(enc_sopp(0x05, branch_simm(br_idx, loop_hdr))); // s_cbranch_scc1 loop_hdr
    w.extend_from_slice(&enc_ds(0x36, 0, 0, 4, 0, 0, 6)); // ds_read_b32 v6, v4
    w.push(enc_sopp(0x01, 0)); // s_endpgm

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&w), &wave64_lds_opts())
        .expect("translation must succeed");
    assert!(out.naga_validated);
    validate_wgsl_roundtrip(&out.wgsl);
    let barrier_count = out.wgsl.matches("workgroupBarrier()").count();
    assert!(
        barrier_count >= 2,
        "expected >= 2 workgroupBarrier()s (pre-loop + post-loop before ds_read), got {barrier_count}:\n{}",
        out.wgsl
    );
}
