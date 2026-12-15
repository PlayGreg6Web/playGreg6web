//! Regression tests for the sky volumetric tile patches and deferred-lighting quadrant seam
//! (#3380, #3404):
//! 1. Non-uniform `if { loop { ... break; } }` without any nested `return` / `discard` has uniform
//!    post-construct control flow (`CF_after`) under WGSL §16.4, so `control_flow.rs` must NOT set
//!    `cf_nonuniform_return = true` and drop downstream `pg6_wave_lds` DPP16 / `v_permlanex16_b32`
//!    / `v_readlane_b32` reductions in Wave64 (`256,1,1`) and Wave32 (`256,1,1`) radix sorts.
//! 2. `exec_dataflow.rs` must propagate `sgpr_const_mask` through pure scalar wave-bitmask
//!    producers (`s_bfm_b64`, `s_bfm_b32`, `s_brev_b32`, `s_brev_b64`, `s_bitreplicate_b64_b32`,
//!    bitwise SOP1/SOP2, and scalar shifts) so `s_mov_b64 exec, s[10:11]` / `s_mov_b32 exec_lo, s10`
//!    slices the lane bitmask per lane instead of collapsing to bit 0 (`false`) and dead-coding
//!    lane-63 / lane-31 wave-total LDS writes.
//! 3. `alu_scalar.rs` must constant-fold and slice direct-to-`exec`/`vcc` writes from
//!    `s_bitreplicate_b64_b32`, `s_bfm_b64`, `s_bfm_b32`, `s_brev_b32`, and `s_brev_b64` under
//!    per-lane compute `exec` tracking (`wave_lane_exec_active()`).
//! 4. Loops containing a real nested non-uniform `return` (`s_endpgm`) MUST still set
//!    `cf_nonuniform_return = true` and suppress downstream `workgroupBarrier()` / `pg6_wave_lds`.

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

fn enc_vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
    (0b0111_110u32 << 25) | (u32::from(op) << 17) | (u32::from(vsrc1) << 9) | u32::from(src0 & 0x1FF)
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

fn compute_lds_opts(wg_x: u32) -> Rdna2TranslateOptions {
    Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        wave_emul_mode: WaveEmulMode::WorkgroupLds,
        workgroup_size: [wg_x, 1, 1],
        ..Rdna2TranslateOptions::default()
    }
}

fn build_wave64_radix_sort_program() -> Vec<u32> {
    let mut w = Vec::new();
    // Initialize v1 = v0, v4 = v0 << 2
    w.push(enc_vop1(0x01, 1, 256)); // v_mov_b32 v1, v0
    w.push(enc_vop2(0x18, 4, 128 + 2, 0)); // v_lshlrev_b32 v4, 2, v0

    // Non-uniform `if (v0 < 16)` containing a loop (no nested return).
    w.push(enc_vopc(0xC9, 128 + 16, 0)); // v_cmp_gt_u32 vcc, 16, v0 (v0 < 16)
    w.push(enc_sop1(0x24, 4, 106)); // s_and_saveexec_b64 s[4:5], vcc
    let skip_if_idx = w.len();
    w.push(0); // s_cbranch_execz after_if

    w.push(enc_sop1(0x03, 8, 128)); // s_mov_b32 s8, 0
    let loop_hdr = w.len();
    w.push(enc_vop2(0x25, 1, 129, 1)); // v_add_nc_u32 v1, 1, v1
    w.push(enc_sop2(0x00, 8, 8, 129)); // s_add_u32 s8, s8, 1
    w.push(enc_sopc(0x0A, 8, 128 + 4)); // s_cmp_lt_u32 s8, 4
    let loop_br = w.len();
    w.push(enc_sopp(0x05, branch_simm(loop_br, loop_hdr))); // s_cbranch_scc1 loop_hdr

    let after_if = w.len();
    w[skip_if_idx] = enc_sopp(0x08, branch_simm(skip_if_idx, after_if));
    w.push(enc_sop1(0x04, 126, 193)); // s_mov_b64 exec, -1
    w.push(enc_sopp(0x0A, 0)); // s_barrier

    // Wave64 prefix sum: 4x DPP16 row_shr + bitreplicate/permlanex16 + bfm64/readlane31
    w.extend_from_slice(&enc_vop2_dpp16(0x25, 1, 1, 1, 0x0111)); // row_shr:1
    w.extend_from_slice(&enc_vop2_dpp16(0x25, 1, 1, 1, 0x0112)); // row_shr:2
    w.extend_from_slice(&enc_vop2_dpp16(0x25, 1, 1, 1, 0x0114)); // row_shr:4
    w.extend_from_slice(&enc_vop2_dpp16(0x25, 1, 1, 1, 0x0118)); // row_shr:8

    // s_bitreplicate_b64_b32 exec, 0xFF00FF00 (lanes 16..31 and 48..63)
    w.push(enc_sop1(0x3B, 126, 255));
    w.push(0xFF00_FF00);
    w.extend_from_slice(&enc_vop3(0x378, 2, 256 + 1, 128, 128)); // v_permlanex16_b32 v2, v1, 0, 0
    w.push(enc_vop2(0x25, 1, 256 + 2, 1)); // v_add_nc_u32 v1, v2, v1

    // s_bfm_b64 exec, 32, 32 (lanes 32..63)
    w.push(enc_sop2(0x25, 126, 128 + 32, 128 + 32));
    w.extend_from_slice(&enc_vop3(0x360, 10, 256 + 1, 128 + 31, 0)); // v_readlane_b32 s10, v1, 31
    w.push(enc_vop2(0x25, 1, 10, 1)); // v_add_nc_u32 v1, s10, v1

    // Lane-63 wave-total LDS write: s_bfm_b64 s[10:11], 1, 63; s_mov_b64 exec, s[10:11]
    w.push(enc_sop2(0x25, 10, 129, 128 + 63));
    w.push(enc_sop1(0x04, 126, 10));
    let skip_total = w.len();
    w.push(0); // s_cbranch_execz end
    w.extend_from_slice(&enc_ds(0x0D, 0, 0, 4, 1, 0, 0)); // ds_write_b32 v4, v1
    let end_idx = w.len();
    w[skip_total] = enc_sopp(0x08, branch_simm(skip_total, end_idx));
    w.push(enc_sopp(0x01, 0)); // s_endpgm
    w
}

fn build_wave32_radix_sort_program() -> Vec<u32> {
    let mut w = Vec::new();
    w.push(enc_vop1(0x01, 1, 256)); // v_mov_b32 v1, v0
    w.push(enc_vop2(0x18, 4, 128 + 2, 0)); // v_lshlrev_b32 v4, 2, v0

    // Non-uniform `if (v0 < 16)` containing a loop (no nested return).
    w.push(enc_vopc(0xC9, 128 + 16, 0)); // v_cmp_gt_u32 vcc_lo, 16, v0
    w.push(enc_sop1(0x3C, 4, 106)); // s_and_saveexec_b32 s4, vcc_lo
    let skip_if_idx = w.len();
    w.push(0); // s_cbranch_execz after_if

    w.push(enc_sop1(0x03, 8, 128)); // s_mov_b32 s8, 0
    let loop_hdr = w.len();
    w.push(enc_vop2(0x25, 1, 129, 1)); // v_add_nc_u32 v1, 1, v1
    w.push(enc_sop2(0x00, 8, 8, 129)); // s_add_u32 s8, s8, 1
    w.push(enc_sopc(0x0A, 8, 128 + 4)); // s_cmp_lt_u32 s8, 4
    let loop_br = w.len();
    w.push(enc_sopp(0x05, branch_simm(loop_br, loop_hdr))); // s_cbranch_scc1 loop_hdr

    let after_if = w.len();
    w[skip_if_idx] = enc_sopp(0x08, branch_simm(skip_if_idx, after_if));
    w.push(enc_sop1(0x03, 126, 193)); // s_mov_b32 exec_lo, -1
    w.push(enc_sopp(0x0A, 0)); // s_barrier

    // Wave32 prefix sum: 4x DPP16 row_shr + s_bfm_b32 exec_lo, 16, 16 + permlanex16
    w.extend_from_slice(&enc_vop2_dpp16(0x25, 1, 1, 1, 0x0111)); // row_shr:1
    w.extend_from_slice(&enc_vop2_dpp16(0x25, 1, 1, 1, 0x0112)); // row_shr:2
    w.extend_from_slice(&enc_vop2_dpp16(0x25, 1, 1, 1, 0x0114)); // row_shr:4
    w.extend_from_slice(&enc_vop2_dpp16(0x25, 1, 1, 1, 0x0118)); // row_shr:8

    // s_bfm_b32 exec_lo, 16, 16 (lanes 16..31 = 0xFFFF_0000)
    w.push(enc_sop2(0x24, 126, 128 + 16, 128 + 16));
    w.extend_from_slice(&enc_vop3(0x378, 2, 256 + 1, 128, 128)); // v_permlanex16_b32 v2, v1, 0, 0
    w.push(enc_vop2(0x25, 1, 256 + 2, 1)); // v_add_nc_u32 v1, v2, v1

    // Lane-31 wave-total LDS write: s_brev_b32 s10, 1 (= 0x8000_0000); s_mov_b32 exec_lo, s10
    w.push(enc_sop1(0x0B, 10, 129));
    w.push(enc_sop1(0x03, 126, 10));
    let skip_total = w.len();
    w.push(0); // s_cbranch_execz end
    w.extend_from_slice(&enc_ds(0x0D, 0, 0, 4, 1, 0, 0)); // ds_write_b32 v4, v1
    let end_idx = w.len();
    w[skip_total] = enc_sopp(0x08, branch_simm(skip_total, end_idx));
    w.push(enc_sopp(0x01, 0)); // s_endpgm
    w
}

#[test]
fn wave64_radix_sort_post_loop_dpp_and_bitmasks_stay_live() {
    let w = build_wave64_radix_sort_program();
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&w), &compute_lds_opts(256))
        .expect("Wave64 radix-sort translation must succeed");
    assert!(out.naga_validated);
    validate_wgsl_roundtrip(&out.wgsl);

    assert!(
        out.wgsl.contains("pg6_wave_lds"),
        "post-loop DPP16 / permlanex16 / readlane must use pg6_wave_lds:\n{}",
        out.wgsl
    );
    // 1 explicit s_barrier + 4 DPP16 + 1 permlanex16 + 1 readlane31 = >= 13 barriers.
    let barrier_count = out.wgsl.matches("workgroupBarrier()").count();
    assert!(
        barrier_count >= 13,
        "expected >= 13 workgroupBarrier() calls for s_barrier + 6 wave exchanges, got {barrier_count}:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains(", false)"),
        "bitreplicate / bfm64 direct-to-exec must slice per-lane, never collapse to false:\n{}",
        out.wgsl
    );
    // s_bitreplicate_b64_b32 exec, 0xFF00FF00 -> (0xFFFF0000, 0xFFFF0000) = 4294901760u
    assert!(
        out.wgsl.contains("4294901760u"),
        "s_bitreplicate_b64_b32 exec, 0xFF00FF00 must fold to 0xFFFF0000u (4294901760u):\n{}",
        out.wgsl
    );
    // s_bfm_b64 exec, 32, 32 -> (0u, 0xFFFF_FFFFu)
    assert!(
        out.wgsl.contains("select(0u, 4294967295u,"),
        "s_bfm_b64 exec, 32, 32 must slice (0u, 4294967295u) by wave lane:\n{}",
        out.wgsl
    );
    // s_bfm_b64 s[10:11], 1, 63 -> (0u, 0x8000_0000u) = 2147483648u, keeping lane-63 LDS store live
    assert!(
        out.wgsl.contains("2147483648u") && out.wgsl.contains("lds["),
        "s_bfm_b64 s[10:11], 1, 63 must slice lane 63 (2147483648u) and keep LDS store live:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("if false"),
        "lane-63 wave-total LDS store must NOT be dead-coded as `if false`:\n{}",
        out.wgsl
    );
}

#[test]
fn wave32_radix_sort_post_loop_dpp_and_bitmasks_stay_live() {
    let w = build_wave32_radix_sort_program();
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&w), &compute_lds_opts(256))
        .expect("Wave32 radix-sort translation must succeed");
    assert!(out.naga_validated);
    validate_wgsl_roundtrip(&out.wgsl);

    assert!(
        out.wgsl.contains("pg6_wave_lds"),
        "post-loop Wave32 DPP16 / permlanex16 must use pg6_wave_lds:\n{}",
        out.wgsl
    );
    // 1 explicit s_barrier + 4 DPP16 + 1 permlanex16 = >= 11 barriers.
    let barrier_count = out.wgsl.matches("workgroupBarrier()").count();
    assert!(
        barrier_count >= 11,
        "expected >= 11 workgroupBarrier() calls for s_barrier + 5 wave exchanges, got {barrier_count}:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains(", false)"),
        "s_bfm_b32 exec_lo, 16, 16 must slice per-lane, never collapse to false:\n{}",
        out.wgsl
    );
    // s_bfm_b32 exec_lo, 16, 16 -> 0xFFFF_0000 = 4294901760u
    assert!(
        out.wgsl.contains("4294901760u"),
        "s_bfm_b32 exec_lo, 16, 16 must fold to 0xFFFF0000u (4294901760u):\n{}",
        out.wgsl
    );
    // s_brev_b32 s10, 1 -> 0x8000_0000 = 2147483648u, keeping lane-31 LDS store live
    assert!(
        out.wgsl.contains("2147483648u") && out.wgsl.contains("lds["),
        "s_brev_b32 s10, 1 must slice lane 31 (2147483648u) and keep LDS store live:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("if false"),
        "lane-31 wave-total LDS store must NOT be dead-coded as `if false`:\n{}",
        out.wgsl
    );
}

#[test]
fn nonuniform_early_return_still_suppresses_downstream_barriers() {
    // Non-uniform `if (v0 < 16) { return; }` followed by DPP16: under WGSL §16.4, control flow
    // after a non-uniform `return` is genuinely non-uniform, so `pg6_wave_lds` / `workgroupBarrier`
    // MUST remain suppressed.
    let mut w = Vec::new();
    w.push(enc_vop1(0x01, 1, 256)); // v_mov_b32 v1, v0
    w.push(enc_vopc(0xC9, 128 + 16, 0)); // v_cmp_gt_u32 vcc, 16, v0
    w.push(enc_sop1(0x24, 4, 106)); // s_and_saveexec_b64 s[4:5], vcc
    let skip_ret = w.len();
    w.push(0); // s_cbranch_execz after_ret
    w.push(enc_sopp(0x01, 0)); // nested early s_endpgm -> `return;` inside non-uniform if!
    let after_ret = w.len();
    w[skip_ret] = enc_sopp(0x08, branch_simm(skip_ret, after_ret));
    w.push(enc_sop1(0x04, 126, 193)); // s_mov_b64 exec, -1
    w.extend_from_slice(&enc_vop2_dpp16(0x25, 1, 1, 1, 0x0111)); // row_shr:1
    w.push(enc_sopp(0x01, 0)); // s_endpgm

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&w), &compute_lds_opts(64))
        .expect("translation must succeed");
    assert!(out.naga_validated);
    validate_wgsl_roundtrip(&out.wgsl);
    assert!(
        !out.wgsl.contains("pg6_wave_lds"),
        "nested non-uniform return must keep pg6_wave_lds / workgroupBarrier suppressed:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("workgroupBarrier()"),
        "nested non-uniform return must not emit workgroupBarrier():\n{}",
        out.wgsl
    );
}

#[test]
fn wave64_bfm_b64_exec_32_0_slices_low_32_lanes() {
    // Local-exposure bilateral-grid pattern: `s_bfm_b64 exec, 32, 0` activates only lanes 0..31
    // in a 64-lane Wave64 workgroup before writing 32-entry LDS slices.
    let mut w = Vec::new();
    w.push(enc_vop2(0x18, 4, 128 + 2, 0)); // v_lshlrev_b32 v4, 2, v0
    w.push(enc_sop2(0x25, 126, 128 + 32, 128)); // s_bfm_b64 exec, 32, 0 -> (0xFFFF_FFFF, 0)
    w.extend_from_slice(&enc_ds(0x0D, 0, 0, 4, 0, 0, 0)); // ds_write_b32 v4, v0
    w.push(enc_sop1(0x04, 126, 193)); // s_mov_b64 exec, -1
    w.push(enc_sopp(0x01, 0)); // s_endpgm

    let mut opts = compute_lds_opts(8);
    opts.workgroup_size = [8, 8, 1];
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&w), &opts)
        .expect("translation must succeed");
    assert!(out.naga_validated);
    validate_wgsl_roundtrip(&out.wgsl);
    assert!(
        out.wgsl.contains("select(4294967295u, 0u,"),
        "s_bfm_b64 exec, 32, 0 must slice (4294967295u, 0u) by wave lane:\n{}",
        out.wgsl
    );
}

#[test]
fn const_mask_propagation_distinguishes_scalar_shifts_from_per_lane_vcmp() {
    // s_lshl_b64 s[10:11], 1, 63 -> const wave mask (lane 63)
    // v_cmp_gt_u32 s[12:13], 16, v0 -> per-lane boolean (NOT a constant wave mask!)
    let mut w = Vec::new();
    w.push(enc_vop2(0x1A, 4, 128 + 2, 0)); // v_lshlrev_b32 v4, 2, v0
    w.push(enc_sop2(0x1F, 10, 129, 128 + 63)); // s_lshl_b64 s[10:11], 1, 63
    w.push(enc_sop1(0x04, 126, 10)); // s_mov_b64 exec, s[10:11] -> lane 63
    let skip_lane63 = w.len();
    w.push(0); // s_cbranch_execz after_lane63
    w.extend_from_slice(&enc_ds(0x0D, 0, 0, 4, 0, 0, 0)); // ds_write_b32
    let after_lane63 = w.len();
    w[skip_lane63] = enc_sopp(0x08, branch_simm(skip_lane63, after_lane63));
    w.push(enc_sop1(0x04, 126, 193)); // s_mov_b64 exec, -1
    // VOP3 v_cmp_gt_u32 s[12:13], 16, v0 (op 0x0C4, vdst = 12)
    w.extend_from_slice(&enc_vop3(0x0C4, 12, 128 + 16, 256, 0));
    w.push(enc_sop1(0x04, 126, 12)); // s_mov_b64 exec, s[12:13] -> per-lane bool
    w.extend_from_slice(&enc_ds(0x0D, 16, 0, 4, 0, 0, 0)); // ds_write_b32 offset0:16
    w.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&w), &compute_lds_opts(64))
        .expect("translation must succeed");
    assert!(out.naga_validated);
    validate_wgsl_roundtrip(&out.wgsl);
    // Lane-63 constant mask must slice via shift/select on wave lane, while v_cmp must compare 16u > v0 directly.
    assert!(
        out.wgsl.contains("16u >"),
        "v_cmp_gt_u32 into SGPR must remain a per-lane comparison:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("select(0u, (1u << 31u),") || out.wgsl.contains("2147483648u"),
        "s_lshl_b64 s[10:11], 1, 63 -> exec must slice the 64-bit wave mask per lane:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("if false"),
        "lane-63 LDS store must stay live:\n{}",
        out.wgsl
    );
}

#[test]
fn radix_sort_sequences_also_validate_in_subgroups_mode() {
    for (name, words) in [
        ("wave64", build_wave64_radix_sort_program()),
        ("wave32", build_wave32_radix_sort_program()),
    ] {
        let opts = Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            wave_emul_mode: WaveEmulMode::Subgroups,
            workgroup_size: [256, 1, 1],
            ..Rdna2TranslateOptions::default()
        };
        let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &opts)
            .unwrap_or_else(|e| panic!("{name} Subgroups translation failed: {e}"));
        assert!(out.naga_validated, "{name} Subgroups failed Naga validation");
    }
}
