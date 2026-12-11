//! Unit & end-to-end tests for Wave 7D exact `EXEC`-mask save/restore & loop-invariance CFG
//! dataflow (`exec_dataflow.rs`) and whole-run `if (exec_mask != 0u)` vector gating
//! (`exec_predication.rs` + `control_flow.rs`) (Refs #2419).

use naga::valid::{Capabilities, ShaderStages, SubgroupOperationSet, ValidationFlags, Validator};

use crate::convert::ShaderStage;
use crate::rdna2::decode_program;
use crate::rdna2_cfg::{ControlFlowGraph, structure_cfg};
use crate::wave_emul::{WGSL_SUBGROUPS_ENABLE, WaveEmulMode};

use super::exec_dataflow::{ExecCfgAnalysis, loop_modifies_exec};
use super::exec_predication::is_exec_run_gateable_inst;
use super::tests::{
    enc_exp, enc_mimg, enc_smem, enc_sop1, enc_sop2, enc_sopp, enc_vop1, enc_vop2, enc_vop3,
    enc_vopc,
};
use super::*;

const BASELINE_CAPS: Capabilities =
    Capabilities::SHADER_FLOAT16_IN_FLOAT32.union(Capabilities::CUBE_ARRAY_TEXTURES);

fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b1011_1111_0u32 << 23)
        | (u32::from(op & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn branch_simm(branch_dword: usize, target_dword: usize) -> u16 {
    let delta = (target_dword as isize) - (branch_dword as isize + 1);
    (delta as i16) as u16
}

fn enc_mubuf(op: u8, offen: bool, idxen: bool, vaddr: u8, vdata: u8, srsrc: u8) -> [u32; 2] {
    let w0 = (0x38u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(idxen) << 13)
        | (u32::from(offen) << 12);
    let w1 = u32::from(vaddr)
        | (u32::from(vdata) << 8)
        | (u32::from(srsrc & 0x1F) << 16)
        | (128u32 << 24);
    [w0, w1]
}

fn enc_ds(op: u8, off0: u8, off1: u8, addr: u8, data0: u8, data1: u8, vdst: u8) -> [u32; 2] {
    let w0 = (0b110110u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(off1) << 8)
        | u32::from(off0);
    let w1 = (u32::from(vdst) << 24)
        | (u32::from(data1) << 16)
        | (u32::from(data0) << 8)
        | u32::from(addr);
    [w0, w1]
}

fn enc_flat(seg: u8, op: u8, addr: u8, data: u8, vdst: u8) -> [u32; 2] {
    let w0 = (0b110111u32 << 26) | (u32::from(op & 0x7F) << 18) | (u32::from(seg & 0x3) << 14);
    let w1 = (u32::from(vdst) << 24) | (0x7Fu32 << 16) | (u32::from(data) << 8) | u32::from(addr);
    [w0, w1]
}

fn validate_wgsl_roundtrip(wgsl: &str, subgroups: bool) {
    let parse_src = if subgroups {
        wgsl.replacen(WGSL_SUBGROUPS_ENABLE, "", 1)
            .replacen("diagnostic(off, subgroup_uniformity);\n", "", 1)
    } else {
        wgsl.to_string()
    };
    let module = naga::front::wgsl::parse_str(&parse_src)
        .unwrap_or_else(|e| panic!("WGSL parse failed:\n{}\n\nWGSL:\n{wgsl}", e.emit_to_string(&parse_src)));
    let caps = if subgroups {
        BASELINE_CAPS | Capabilities::SUBGROUP
    } else {
        BASELINE_CAPS
    };
    let mut validator = Validator::new(ValidationFlags::all(), caps);
    if subgroups {
        validator
            .subgroup_stages(ShaderStages::COMPUTE | ShaderStages::FRAGMENT)
            .subgroup_operations(SubgroupOperationSet::all());
    }
    validator
        .validate(&module)
        .unwrap_or_else(|e| panic!("Naga validation failed:\n{}\n\nWGSL:\n{wgsl}", e.emit_to_string(&parse_src)));
}

fn translate_compute_checked(words: &[u32]) -> Rdna2WgslOutput {
    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Default::default()
        },
    )
    .expect("compute shader must translate and validate");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    validate_wgsl_roundtrip(&out.wgsl, false);
    out
}

fn translate_fragment_checked(words: &[u32]) -> Rdna2WgslOutput {
    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Default::default()
        },
    )
    .expect("fragment shader must translate and validate");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    validate_wgsl_roundtrip(&out.wgsl, false);
    out
}

/// Returns the nesting depth of `{`..`}` at the first occurrence of `needle` inside `entry_fn`,
/// where depth 1 is the top-level body of the entry point (outside any `if`/`loop`).
fn brace_depth_at_token(wgsl: &str, entry_prefix: &str, needle: &str) -> usize {
    let fn_start = wgsl
        .find(entry_prefix)
        .unwrap_or_else(|| panic!("missing `{entry_prefix}` in WGSL:\n{wgsl}"));
    let body = &wgsl[fn_start..];
    let target = body
        .find(needle)
        .unwrap_or_else(|| panic!("missing `{needle}` in entry point:\n{wgsl}"));
    let mut depth = 0usize;
    for b in body[..target].bytes() {
        if b == b'{' {
            depth += 1;
        } else if b == b'}' {
            depth = depth.saturating_sub(1);
        }
    }
    depth
}

// ---------------------------------------------------------------------------
// 1. ExecCfgAnalysis & loop_modifies_exec unit tests
// ---------------------------------------------------------------------------

#[test]
fn cfg_dataflow_tracks_saveexec_and_restore_across_branch_and_join() {
    // B0: v_cmp_ne_i32 vcc, 0, v0; s_and_saveexec_b32 s8, vcc; s_cbranch_execz B2
    // B1: v_add_f32 v1, v0, v0
    // B2: s_mov_b32 exec_lo, s8; s_branch B3
    // B3: v_add_f32 v2, v1, v1; s_endpgm
    let mut words = Vec::new();
    words.push(enc_vopc(0x85, 128, 0)); // 0: v_cmp_ne_i32 vcc, 0, v0
    words.push(enc_sop1(0x3C, 8, 106)); // 1: s_and_saveexec_b32 s8, vcc_lo
    let br0 = words.len();
    words.push(0); // 2: s_cbranch_execz B2
    // B1 (dword 3):
    words.push(enc_vop2(0x03, 1, 256, 0)); // 3: v_add_f32 v1, v0, v0
    // B2 (dword 4):
    let b2 = words.len();
    words[br0] = enc_sopp(0x08, branch_simm(br0, b2));
    words.push(enc_sop1(0x03, 126, 8)); // 4: s_mov_b32 exec_lo, s8
    let br1 = words.len();
    words.push(0); // 5: s_branch B3
    // B3 (dword 6):
    let b3 = words.len();
    words[br1] = enc_sopp(0x02, branch_simm(br1, b3));
    words.push(enc_vop2(0x03, 2, 256 + 1, 1)); // 6: v_add_f32 v2, v1, v1
    words.push(enc_sopp(0x01, 0)); // 7: s_endpgm

    let insts = decode_program(&words_to_bytes(&words));
    let cfg = ControlFlowGraph::from_instructions(&insts);
    let analysis = ExecCfgAnalysis::analyze(&cfg, &insts, false, false);

    assert!(analysis.block_in(0).exec_known_one);
    assert!(analysis.block_in(1).exec_known_one, "Execz fallthrough must prove exec_known_one");
    assert!(analysis.block_in(1).sgpr_is_known_one(8), "s8 saved exec_known_one=true");
    assert!(!analysis.block_in(2).exec_known_one, "join after Execz has exec_known_one=false");
    assert!(
        analysis.block_in(2).sgpr_is_known_one(8),
        "s8 remains known-one across both paths into B2"
    );
    assert!(
        analysis.block_in(3).exec_known_one,
        "s_mov_b32 exec_lo, s8 in B2 must restore exec_known_one=true at B3"
    );

    // Under Subgroups, Execz fallthrough must NOT prove exec_known_one = true.
    let sg_analysis = ExecCfgAnalysis::analyze(&cfg, &insts, true, false);
    assert!(!sg_analysis.block_in(1).exec_known_one);
    assert!(!sg_analysis.block_in(3).exec_known_one);
}

#[test]
fn cfg_dataflow_clobbered_saved_sgpr_never_falsely_restores_exec() {
    // B0: v_cmp_ne_i32 vcc, 0, v0; s_and_saveexec_b32 s8, vcc; s_add_u32 s8, s8, s0;
    //     s_mov_b32 exec_lo, s8; s_branch B1
    // B1: v_add_f32 v1, v0, v0; s_endpgm
    let mut words = Vec::new();
    words.push(enc_vopc(0x85, 128, 0));
    words.push(enc_sop1(0x3C, 8, 106));
    words.push(enc_sop2(0x00, 8, 8, 0)); // clobbers s8!
    words.push(enc_sop1(0x03, 126, 8)); // s_mov_b32 exec_lo, s8 (NOT known-one!)
    let br = words.len();
    words.push(0);
    let b1 = words.len();
    words[br] = enc_sopp(0x02, branch_simm(br, b1));
    words.push(enc_vop2(0x03, 1, 256, 0));
    words.push(enc_sopp(0x01, 0));

    let insts = decode_program(&words_to_bytes(&words));
    let cfg = ControlFlowGraph::from_instructions(&insts);
    let analysis = ExecCfgAnalysis::analyze(&cfg, &insts, false, false);

    assert!(
        !analysis.block_in(1).exec_known_one,
        "clobbered s8 must NOT restore exec_known_one"
    );
    assert!(!analysis.block_in(1).sgpr_is_known_one(8));
}

#[test]
fn loop_modifies_exec_detects_exec_free_vs_exec_mutating_loops() {
    // EXEC-free scalar counted loop:
    //   s_mov_b32 s10, 4
    // L_LOOP:
    //   v_add_f32 v1, v1, v0
    //   s_sub_u32 s10, s10, 1
    //   s_cmp_lg_u32 s10, 0
    //   s_cbranch_scc1 L_LOOP
    //   s_endpgm
    let mut exec_free = Vec::new();
    exec_free.push(enc_sop1(0x03, 10, 128 + 4));
    let loop_hdr = exec_free.len();
    exec_free.push(enc_vop2(0x03, 1, 256 + 1, 0));
    exec_free.push(enc_sop2(0x01, 10, 10, 128 + 1));
    exec_free.push(enc_sopc(0x07, 10, 128));
    let br = exec_free.len();
    exec_free.push(enc_sopp(0x05, branch_simm(br, loop_hdr)));
    exec_free.push(enc_sopp(0x01, 0));

    let insts_free = decode_program(&words_to_bytes(&exec_free));
    let cfg_free = ControlFlowGraph::from_instructions(&insts_free);
    let tree_free = structure_cfg(&cfg_free);
    assert!(!loop_modifies_exec(&tree_free, &cfg_free, &insts_free));

    // EXEC-mutating loop (contains `v_cmpx_ne_i32` inside loop body):
    let mut exec_mut = Vec::new();
    exec_mut.push(enc_sop1(0x03, 10, 128 + 4));
    let loop_hdr2 = exec_mut.len();
    exec_mut.push(enc_vopc(0x95, 128, 0)); // v_cmpx_ne_i32 exec, 0, v0
    exec_mut.push(enc_sop2(0x01, 10, 10, 128 + 1));
    exec_mut.push(enc_sopc(0x07, 10, 128));
    let br2 = exec_mut.len();
    exec_mut.push(enc_sopp(0x05, branch_simm(br2, loop_hdr2)));
    exec_mut.push(enc_sopp(0x01, 0));

    let insts_mut = decode_program(&words_to_bytes(&exec_mut));
    let cfg_mut = ControlFlowGraph::from_instructions(&insts_mut);
    let tree_mut = structure_cfg(&cfg_mut);
    assert!(loop_modifies_exec(&tree_mut, &cfg_mut, &insts_mut));
}

// ---------------------------------------------------------------------------
// 2. End-to-end save/restore tests (`s_mov exec, saved` & `s_or exec, exec, saved`)
// ---------------------------------------------------------------------------

#[test]
fn saveexec_then_s_mov_exec_restore_eliminates_post_restore_predication() {
    // Compute shader:
    //   v_cmp_ne_i32 vcc, 0, v0
    //   s_and_saveexec_b32 s8, vcc_lo
    //   s_cbranch_execz L_RESTORE
    //   v_add_f32 v2, v0, 1.0
    // L_RESTORE:
    //   s_mov_b32 exec_lo, s8           // restores exec_known_one = true!
    //   v_add_f32 v3, v2, 2.0           // MUST NOT emit select(..., exec_mask != 0u)
    //   buffer_store_dword v3, v0, s[4:7] idxen  // MUST be top-level (NOT inside if (exec_mask))
    //   s_endpgm
    let mut words = Vec::new();
    words.push(enc_vopc(0x85, 128, 0)); // v_cmp_ne_i32 vcc, 0, v0
    words.push(enc_sop1(0x3C, 8, 106)); // s_and_saveexec_b32 s8, vcc_lo
    let br = words.len();
    words.push(0); // s_cbranch_execz L_RESTORE
    words.push(enc_vop2(0x03, 2, 242, 0)); // v_add_f32 v2, 1.0, v0
    let restore = words.len();
    words[br] = enc_sopp(0x08, branch_simm(br, restore));
    words.push(enc_sop1(0x03, 126, 8)); // s_mov_b32 exec_lo, s8
    words.push(enc_vop2(0x03, 3, 244, 2)); // v_add_f32 v3, 2.0, v2
    words.extend_from_slice(&enc_mubuf(0x1C, false, true, 0, 3, 1)); // buffer_store_dword s[4:7]
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute_checked(&words);
    // Generalized `if_convert` may legally fold the pre-restore 1-sided `if (local_id.x != 0u)`
    // into a single branchless `select()`, so check at most 1 `select(` total (zero on post-restore VALU!).
    assert!(
        out.wgsl.matches("select(").count() <= 1,
        "post-restore VALU after `s_mov_b32 exec_lo, s8` must emit zero extra select():\n{}",
        out.wgsl
    );
    // The trailing buffer_store_dword sits directly under its own bounds-check `if (_ < arrayLength)`
    // at depth 2 (NOT nested inside an extra `if (exec_mask != 0u)` at depth 3!).
    let store_depth = brace_depth_at_token(&out.wgsl, "fn cs_main", "uav_buf0_[");
    assert_eq!(
        store_depth, 2,
        "post-restore buffer_store_dword must only sit inside its bounds check (depth 2, got {store_depth}):\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("exec_mask"),
        "restored EXEC via s_mov_b32 must fold away exec_mask completely:\n{}",
        out.wgsl
    );
}

#[test]
fn saveexec_then_s_or_exec_restore_both_orders_and_b64_eliminate_post_restore_predication() {
    // Test all three restore encodings:
    //   0: s_or_b32 exec_lo, exec_lo, s8
    //   1: s_or_b32 exec_lo, s8, exec_lo
    //   2: s_or_b64 exec, exec, s[8:9]
    let cases = [
        ("s_or_b32 exec, exec, s8", enc_sop1(0x3C, 8, 106), enc_sop2(0x10, 126, 126, 8)),
        ("s_or_b32 exec, s8, exec", enc_sop1(0x3C, 8, 106), enc_sop2(0x10, 126, 8, 126)),
        ("s_or_b64 exec, exec, s[8:9]", enc_sop1(0x24, 8, 106), enc_sop2(0x11, 126, 126, 8)),
    ];
    for (label, save_inst, restore_inst) in cases {
        let mut words = Vec::new();
        words.push(enc_vopc(0x85, 128, 0)); // v_cmp_ne_i32 vcc, 0, v0
        words.push(save_inst);
        let br = words.len();
        words.push(0); // s_cbranch_execz L_RESTORE
        words.push(enc_vop2(0x03, 2, 242, 0)); // v_add_f32 v2, 1.0, v0
        let restore = words.len();
        words[br] = enc_sopp(0x08, branch_simm(br, restore));
        words.push(restore_inst);
        words.push(enc_vop2(0x03, 3, 244, 2)); // v_add_f32 v3, 2.0, v2
        words.extend_from_slice(&enc_mubuf(0x1C, false, true, 0, 3, 1));
        words.push(enc_sopp(0x01, 0));

        let out = translate_compute_checked(&words);
        assert!(
            out.wgsl.matches("select(").count() <= 1,
            "{label}: post-restore VALU must emit zero extra select():\n{}",
            out.wgsl
        );
        let store_depth = brace_depth_at_token(&out.wgsl, "fn cs_main", "uav_buf0_[");
        assert_eq!(
            store_depth, 2,
            "{label}: post-restore buffer_store must only sit inside its bounds check (depth 2):\n{}",
            out.wgsl
        );
        assert!(
            !out.wgsl.contains("exec_mask"),
            "{label}: restored EXEC must fold away exec_mask completely:\n{}",
            out.wgsl
        );
    }
}

#[test]
fn straight_line_saveexec_and_or_restore_eliminates_post_restore_guard() {
    // Single-block branchless compute shader (`!structured_cf` fast path):
    //   v_cmp_ne_i32 vcc, 0, v0
    //   s_and_saveexec_b32 s8, vcc_lo
    //   v_add_f32 v2, 1.0, v0           // single VALU while exec_may_be_zero() -> select()
    //   s_or_b32 exec_lo, exec_lo, s8   // restores exec_known_one = true on fast path!
    //   buffer_store_dword v2, v0, s[4:7] idxen  // MUST NOT be wrapped in if (exec_mask != 0u)
    //   s_endpgm
    let mut words = Vec::new();
    words.push(enc_vopc(0x85, 128, 0));
    words.push(enc_sop1(0x3C, 8, 106));
    words.push(enc_vop2(0x03, 2, 242, 0));
    words.push(enc_sop2(0x10, 126, 126, 8));
    words.extend_from_slice(&enc_mubuf(0x1C, false, true, 0, 2, 1));
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute_checked(&words);
    let store_depth = brace_depth_at_token(&out.wgsl, "fn cs_main", "uav_buf0_[");
    assert_eq!(
        store_depth, 2,
        "straight-line post-restore store must only sit inside its bounds check (depth 2):\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("exec_mask"),
        "straight-line restored EXEC must fold away exec_mask:\n{}",
        out.wgsl
    );
}

// ---------------------------------------------------------------------------
// 3. EXEC-free loop invariance tests
// ---------------------------------------------------------------------------

#[test]
fn exec_free_loop_preserves_exec_known_one_and_eliminates_in_loop_and_post_loop_selects() {
    // Compute shader where `exec_local` IS active (from an early save/restore prologue), followed
    // by an EXEC-free counted loop with VALU + buffer_store_dword, then post-loop VALU + store.
    // Neither the loop body nor the post-loop block should emit `select(` or `exec_mask` guards!
    let mut words = Vec::new();
    // Prologue: save/restore EXEC so `plan.needs_exec == true` while restoring exec_known_one = true.
    words.push(enc_vopc(0x85, 128, 0)); // v_cmp_ne_i32 vcc, 0, v0
    words.push(enc_sop1(0x3C, 8, 106)); // s_and_saveexec_b32 s8, vcc_lo
    let br_skip = words.len();
    words.push(0); // s_cbranch_execz L_INIT
    words.push(enc_vop1(0x01, 2, 242)); // v2 = 1.0
    let init_off = words.len();
    words[br_skip] = enc_sopp(0x08, branch_simm(br_skip, init_off));
    words.push(enc_sop1(0x03, 126, 8)); // s_mov_b32 exec_lo, s8 (exec_known_one = true!)

    // EXEC-free counted loop: 4 iterations accumulating v2 += 1.0 and storing to sbuf0.
    words.push(enc_sop1(0x03, 10, 128 + 4)); // s10 = 4
    let loop_hdr = words.len();
    words.push(enc_vop2(0x03, 2, 242, 2)); // v_add_f32 v2, 1.0, v2
    words.push(enc_vop2(0x08, 3, 244, 2)); // v_mul_f32 v3, 2.0, v2
    words.push(enc_sop2(0x01, 10, 10, 128 + 1)); // s10 -= 1
    words.push(enc_sopc(0x07, 10, 128)); // s_cmp_lg_u32 s10, 0
    let br_loop = words.len();
    words.push(enc_sopp(0x05, branch_simm(br_loop, loop_hdr))); // s_cbranch_scc1 loop_hdr

    // Post-loop VALU + store: must STILL have exec_known_one = true!
    words.push(enc_vop2(0x03, 4, 242, 3)); // v_add_f32 v4, 1.0, v3
    words.extend_from_slice(&enc_mubuf(0x1C, false, true, 0, 4, 1)); // buffer_store_dword
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute_checked(&words);
    // Check inside and after `loop {` specifically (pre-loop 1-sided `if` may be branchlessly if-converted).
    let from_loop = out
        .wgsl
        .split_once("loop {")
        .map(|(_, rest)| rest)
        .unwrap_or(&out.wgsl);
    assert!(
        !from_loop.contains("select("),
        "EXEC-free loop & post-loop must emit zero select() predication:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("exec_mask"),
        "restored EXEC + EXEC-free loop must fold away exec_mask completely:\n{}",
        out.wgsl
    );
    let store_depth = brace_depth_at_token(&out.wgsl, "fn cs_main", "uav_buf0_[");
    assert_eq!(
        store_depth, 2,
        "post-loop buffer_store must only sit inside its bounds check (depth 2):\n{}",
        out.wgsl
    );
}

#[test]
fn exec_free_loop_preserves_unmodified_saved_exec_sgpr_across_loop() {
    // Pattern from real RDNA2 compute raymarch/GI shaders:
    //   v_cmp_ne_i32 vcc, 0, v0
    //   s_and_saveexec_b32 s20, vcc_lo
    //   s_cbranch_execz L_AFTER
    //   s_mov_b32 s10, 4
    // L_LOOP:
    //   v_add_f32 v2, 1.0, v2           // EXEC-free loop, does NOT touch s20
    //   s_sub_u32 s10, s10, 1
    //   s_cmp_lg_u32 s10, 0
    //   s_cbranch_scc1 L_LOOP
    // L_AFTER:
    //   s_or_b32 exec_lo, exec_lo, s20  // s20 is STILL known-one across L_LOOP!
    //   v_add_f32 v3, 2.0, v2
    //   buffer_store_dword v3, v0, s[4:7] idxen
    //   s_endpgm
    let mut words = Vec::new();
    words.push(enc_vopc(0x85, 128, 0));
    words.push(enc_sop1(0x3C, 20, 106));
    let br_skip = words.len();
    words.push(0); // s_cbranch_execz L_AFTER
    words.push(enc_sop1(0x03, 10, 128 + 4));
    let loop_hdr = words.len();
    words.push(enc_vop2(0x03, 2, 242, 2));
    words.push(enc_sop2(0x01, 10, 10, 128 + 1));
    words.push(enc_sopc(0x07, 10, 128));
    let br_loop = words.len();
    words.push(enc_sopp(0x05, branch_simm(br_loop, loop_hdr)));
    let after = words.len();
    words[br_skip] = enc_sopp(0x08, branch_simm(br_skip, after));
    words.push(enc_sop2(0x10, 126, 126, 20)); // s_or_b32 exec_lo, exec_lo, s20
    words.push(enc_vop2(0x03, 3, 244, 2));
    words.extend_from_slice(&enc_mubuf(0x1C, false, true, 0, 3, 1));
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute_checked(&words);
    assert!(
        !out.wgsl.contains("select("),
        "unmodified s20 across EXEC-free loop must restore exec_known_one with zero select():\n{}",
        out.wgsl
    );
    let store_depth = brace_depth_at_token(&out.wgsl, "fn cs_main", "uav_buf0_[");
    assert_eq!(
        store_depth, 2,
        "post-restore buffer_store after EXEC-free loop must only sit inside its bounds check (depth 2):\n{}",
        out.wgsl
    );
}

#[test]
fn exec_free_loop_clobbering_saved_exec_sgpr_keeps_post_loop_predication() {
    // Negative soundness test: if an EXEC-free loop clobbers `s20` (e.g. `s_add_u32 s20, s20, s0`),
    // a post-loop `s_mov_b32 exec_lo, s20` MUST NOT falsely restore `exec_known_one = true`!
    let mut words = Vec::new();
    words.push(enc_vopc(0x85, 128, 0));
    words.push(enc_sop1(0x3C, 20, 106));
    let br_skip = words.len();
    words.push(0); // s_cbranch_execz L_AFTER
    words.push(enc_sop1(0x03, 10, 128 + 4));
    let loop_hdr = words.len();
    words.push(enc_sop2(0x00, 20, 20, 0)); // clobbers s20 inside loop!
    words.push(enc_vop2(0x03, 2, 242, 2));
    words.push(enc_sop2(0x01, 10, 10, 128 + 1));
    words.push(enc_sopc(0x07, 10, 128));
    let br_loop = words.len();
    words.push(enc_sopp(0x05, branch_simm(br_loop, loop_hdr)));
    let after = words.len();
    words[br_skip] = enc_sopp(0x08, branch_simm(br_skip, after));
    words.push(enc_sop1(0x03, 126, 20)); // s_mov_b32 exec_lo, s20 (clobbered -> exec_may_be_zero!)
    words.extend_from_slice(&enc_mubuf(0x1C, false, true, 0, 2, 1));
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute_checked(&words);
    // Because `s20` was clobbered, the trailing store MUST stay nested inside `if (exec_mask != 0u)`
    // PLUS its bounds check (depth >= 3).
    let store_depth = brace_depth_at_token(&out.wgsl, "fn cs_main", "uav_buf0_[");
    assert!(
        store_depth >= 3,
        "clobbered s20 must keep post-loop store guarded by exec_mask (expected depth >= 3, got {store_depth}):\n{}",
        out.wgsl
    );
}

// ---------------------------------------------------------------------------
// 4. Whole-run `if (exec_mask != 0u)` vector gating tests (MIMG + VALU + MUBUF)
// ---------------------------------------------------------------------------

#[test]
fn coalesced_if_exec_gates_mimg_waitcnt_valu_and_store_into_single_guard() {
    // Compute shader with branchless EXEC narrowing inside structured CF (a trivial branch earlier
    // activates `lower_structured`), followed by a contiguous run of:
    //   image_load -> s_waitcnt vmcnt(0) -> v_add_f32 -> v_mul_f32 ->
    //   image_sample_l -> s_waitcnt vmcnt(0) -> v_add_f32 -> buffer_store_dword
    // All of these MUST coalesce into a SINGLE `if (` guard with ZERO `select(` on the VGPRs!
    let mut words = Vec::new();
    // Dummy uniform branch so `wgsl_emit` uses `lower_structured` / `lower_basic_block`.
    words.push(enc_sopc(0x07, 0, 128)); // s_cmp_lg_u32 s0, 0
    let br0 = words.len();
    words.push(0); // s_cbranch_scc0 L_BODY
    words.push(enc_vop1(0x01, 10, 242)); // v10 = 1.0
    let body_off = words.len();
    words[br0] = enc_sopp(0x04, branch_simm(br0, body_off));

    // Narrow EXEC without s_cbranch_execz (`exec_may_be_zero() == true`):
    words.push(enc_vopc(0x85, 128, 0)); // v_cmp_ne_i32 vcc, 0, v0
    words.push(enc_sop1(0x3C, 20, 106)); // s_and_saveexec_b32 s20, vcc_lo

    // Maximal contiguous gateable run (bridging `s_waitcnt vmcnt(0)`):
    words.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 4, 2, 0)); // image_load v[4:7], v[0:1], s[8:15]
    words.push(enc_sopp(0x0C, 0)); // s_waitcnt vmcnt(0) (transparent no-op bridge)
    words.push(enc_vop2(0x03, 4, 256 + 4, 5)); // v_add_f32 v4, v4, v5
    words.push(enc_vop2(0x08, 4, 256 + 4, 10)); // v_mul_f32 v4, v4, v10
    words.extend_from_slice(&enc_mimg(0x24, 0xF, 1, 0, 12, 4, 1)); // image_sample_l v[12:15], v[0:2], s[16:23], s[4:7]
    words.push(enc_sopp(0x0C, 0)); // s_waitcnt vmcnt(0)
    words.push(enc_vop2(0x03, 4, 256 + 4, 12)); // v_add_f32 v4, v4, v12
    words.extend_from_slice(&enc_mubuf(0x1C, false, true, 0, 4, 6)); // buffer_store_dword v4, v0, s[24:27]

    // Restore EXEC and exit.
    words.push(enc_sop1(0x03, 126, 20)); // s_mov_b32 exec_lo, s20
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute_checked(&words);
    assert!(
        out.wgsl.contains("textureLoad("),
        "expected textureLoad inside coalesced exec guard:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("textureSampleLevel("),
        "expected textureSampleLevel inside coalesced exec guard:\n{}",
        out.wgsl
    );
    // The coalesced MIMG+VALU+MUBUF run must have zero EXEC-predication select() (at most the single
    // branchless if-converted `select(0f, 1f, (wg_id.x != 0u))` from the dummy setup branch).
    assert!(
        out.wgsl.matches("select(").count() <= 1 && !out.wgsl.contains("exec_mask"),
        "coalesced MIMG+VALU+MUBUF run must emit zero EXEC select() predication:\n{}",
        out.wgsl
    );
    // Both texture fetches and the buffer store must be nested inside an `if` (depth >= 2).
    assert!(
        brace_depth_at_token(&out.wgsl, "fn cs_main", "textureLoad(") >= 2,
        "textureLoad must be guarded inside if (exec_mask != 0u):\n{}",
        out.wgsl
    );
    assert!(
        brace_depth_at_token(&out.wgsl, "fn cs_main", "textureSampleLevel(") >= 2,
        "textureSampleLevel must be guarded inside if (exec_mask != 0u):\n{}",
        out.wgsl
    );
    assert!(
        brace_depth_at_token(&out.wgsl, "fn cs_main", "uav_buf0_[") >= 3,
        "buffer_store_dword must be inside the same coalesced if guard + bounds check:\n{}",
        out.wgsl
    );
    // Count `if ` statements in cs_main: 1 coalesced `if` for the entire MIMG+VALU+MIMG+VALU+MUBUF
    // run + 1 bounds check on `uav_buf0_` (+ optional 1 for `s_cbranch_scc0` if not if-converted).
    let fn_body = &out.wgsl[out.wgsl.find("fn cs_main").unwrap()..];
    let if_count = fn_body.matches("if ").count();
    assert!(
        if_count == 2 || if_count == 3,
        "expected 2 or 3 `if` blocks (coalesced exec guard + bounds check, +/- s_cbranch_scc0), got {if_count}:\n{}",
        out.wgsl
    );
}

// ---------------------------------------------------------------------------
// 5. Negative & Uniformity safety tests (`s_barrier`, subgroups, fragment implicit-LOD)
// ---------------------------------------------------------------------------

#[test]
fn is_exec_run_gateable_inst_matrix_rejects_all_forbidden_classes() {
    let words_gateable: Vec<u32> = {
        let mut w = Vec::new();
        w.push(enc_vop1(0x01, 1, 256)); // v_mov_b32
        w.push(enc_vop2(0x03, 1, 256, 2)); // v_add_f32
        w.extend_from_slice(&enc_vop3(0x141, 1, 256, 257, 258, false, 0, 0, 0)); // v_fma_f32
        w.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 4, 2, 0)); // image_load
        w.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 2, 0)); // image_store
        w.extend_from_slice(&enc_mimg(0x24, 0xF, 1, 0, 4, 2, 0)); // image_sample_l
        w.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 0, 4, 2, 0)); // image_sample_lz
        w.extend_from_slice(&enc_mimg(0x40, 0xF, 1, 0, 4, 2, 0)); // image_gather4
        w.extend_from_slice(&enc_mubuf(0x0C, false, true, 0, 4, 1)); // buffer_load_dword
        w.extend_from_slice(&enc_mubuf(0x1C, false, true, 0, 4, 1)); // buffer_store_dword
        w.extend_from_slice(&enc_mubuf(0x32, false, true, 0, 4, 1)); // buffer_atomic_add
        w.extend_from_slice(&enc_flat(2, 0x0C, 0, 0, 4)); // global_load_dword
        w.extend_from_slice(&enc_ds(0x36, 0, 0, 0, 0, 0, 4)); // ds_read_b32
        w.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 4, 0, 0)); // ds_write_b32
        w
    };
    for inst in decode_program(&words_to_bytes(&words_gateable)) {
        assert!(
            is_exec_run_gateable_inst(&inst, ShaderStage::Compute, false),
            "expected gateable in Compute: {} ({:?})",
            inst.mnemonic,
            inst.detail
        );
        assert!(
            is_exec_run_gateable_inst(&inst, ShaderStage::Fragment, false),
            "expected gateable in Fragment (explicit LOD/load/store/VALU): {} ({:?})",
            inst.mnemonic,
            inst.detail
        );
        assert!(
            !is_exec_run_gateable_inst(&inst, ShaderStage::Compute, true),
            "subgroups_active MUST force gateable=false for {}",
            inst.mnemonic
        );
    }

    let words_forbidden: Vec<u32> = {
        let mut w = Vec::new();
        w.push(enc_sopp(0x0A, 0)); // s_barrier
        w.push(enc_sopp(0x0C, 0)); // s_waitcnt
        w.push(enc_sop1(0x03, 4, 5)); // s_mov_b32
        w.push(enc_sop2(0x00, 4, 5, 6)); // s_add_u32
        w.push(enc_sopc(0x00, 4, 5)); // s_cmp_eq_i32
        w.extend_from_slice(&enc_smem(0x02, 4, 2, 0x7D, 0, false, false)); // s_load_dwordx4
        w.push(enc_vop1(0x02, 4, 256)); // v_readfirstlane_b32
        w.push(enc_vop1(0x01, 1, 0xFA)); // v_mov_b32 DPP16
        w.push(0x0000_0000);
        w.push(enc_vopc(0x85, 128, 0)); // v_cmp_ne_i32
        w.push(enc_vopc(0x95, 128, 0)); // v_cmpx_ne_i32
        w.push(enc_vop2(0x28, 1, 256, 2)); // v_add_co_ci_u32 (writes vcc)
        w.extend_from_slice(&enc_vop3(0x0D1, 0, 256, 128, 0, false, 0, 0, 0)); // v_cmpx_lt_u32_e64
        w.extend_from_slice(&enc_vop3(0x360, 4, 256, 128, 0, false, 0, 0, 0)); // v_readlane_b32
        w.extend_from_slice(&enc_vop3(0x361, 1, 4, 128, 0, false, 0, 0, 0)); // v_writelane_b32
        w.extend_from_slice(&enc_vop3(0x377, 1, 256, 257, 258, false, 0, 0, 0)); // v_permlane16_b32
        w.extend_from_slice(&enc_ds(0x35, 0, 0, 0, 1, 0, 2)); // ds_swizzle_b32
        w.extend_from_slice(&enc_ds(0xB2, 0, 0, 0, 1, 0, 2)); // ds_permute_b32
        w.extend_from_slice(&enc_ds(0xB3, 0, 0, 0, 1, 0, 2)); // ds_bpermute_b32
        w.extend_from_slice(&enc_ds(0x3E, 0, 0, 0, 0, 0, 2)); // ds_append
        w.extend_from_slice(&enc_exp(0, 0xF, false, true, false, [0, 1, 2, 3])); // exp mrt0
        w
    };
    for inst in decode_program(&words_to_bytes(&words_forbidden)) {
        assert!(
            !is_exec_run_gateable_inst(&inst, ShaderStage::Compute, false),
            "forbidden op MUST NEVER be gateable: {} ({:?})",
            inst.mnemonic,
            inst.detail
        );
    }

    // Fragment implicit-LOD MIMG ops (`image_sample`, `image_sample_b`, `image_sample_c`,
    // `image_get_lod`) MUST be strictly `false` in Fragment stage!
    let words_frag_implicit: Vec<u32> = {
        let mut w = Vec::new();
        w.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 0, 4, 2, 0)); // image_sample
        w.extend_from_slice(&enc_mimg(0x25, 0xF, 1, 0, 4, 2, 0)); // image_sample_b
        w.extend_from_slice(&enc_mimg(0x28, 0xF, 1, 0, 4, 2, 0)); // image_sample_c
        w.extend_from_slice(&enc_mimg(0x60, 0xF, 1, 0, 4, 2, 0)); // image_get_lod
        w
    };
    for inst in decode_program(&words_to_bytes(&words_frag_implicit)) {
        assert!(
            !is_exec_run_gateable_inst(&inst, ShaderStage::Fragment, false),
            "fragment implicit-LOD MIMG MUST NEVER be gateable: {} ({:?})",
            inst.mnemonic,
            inst.detail
        );
    }
}

#[test]
fn s_barrier_never_enters_exec_gated_if_and_passes_strict_barrier_uniformity() {
    // Compute shader with `s_barrier` sandwiched directly between two gateable VALU runs while
    // `exec_may_be_zero() == true`. `s_barrier` MUST break the run and remain at workgroup-uniform
    // top-level depth 1 so `strict_barrier_uniformity: true` passes with zero dropped barriers!
    let mut words = Vec::new();
    // Uniform scalar branch to engage `lower_structured` / `lower_basic_block`.
    words.push(enc_sopc(0x07, 0, 128));
    let br0 = words.len();
    words.push(0); // s_cbranch_scc0 L_BODY
    words.push(enc_vop1(0x01, 5, 242));
    let body = words.len();
    words[br0] = enc_sopp(0x04, branch_simm(br0, body));

    words.push(enc_vopc(0x85, 128, 0)); // v_cmp_ne_i32 vcc, 0, v0
    words.push(enc_sop1(0x3C, 20, 106)); // s_and_saveexec_b32 s20, vcc_lo
    // Run 1 (before barrier):
    words.push(enc_vop2(0x03, 2, 242, 0));
    words.push(enc_vop2(0x08, 3, 244, 2));
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 3, 0, 0)); // ds_write_b32
    // Workgroup barrier: MUST remain at top-level uniform scope!
    words.push(enc_sopp(0x0A, 0)); // s_barrier
    // Run 2 (after barrier):
    words.extend_from_slice(&enc_ds(0x36, 0, 0, 0, 0, 0, 4)); // ds_read_b32
    words.push(enc_vop2(0x03, 4, 242, 4));
    words.extend_from_slice(&enc_mubuf(0x1C, false, true, 0, 4, 1));
    words.push(enc_sop1(0x03, 126, 20)); // s_mov_b32 exec_lo, s20
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            strict_barrier_uniformity: true,
            ..Default::default()
        },
    )
    .expect("s_barrier between exec-gated runs must stay workgroup-uniform");
    assert!(out.naga_validated);
    assert_eq!(out.barriers_dropped, 0, "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("workgroupBarrier();"), "WGSL:\n{}", out.wgsl);
    validate_wgsl_roundtrip(&out.wgsl, false);

    let barrier_depth = brace_depth_at_token(&out.wgsl, "fn cs_main", "workgroupBarrier();");
    assert_eq!(
        barrier_depth, 1,
        "workgroupBarrier() must sit at top-level depth 1 (got {barrier_depth}):\n{}",
        out.wgsl
    );
}

#[test]
fn fragment_implicit_lod_texture_sample_and_bias_never_enter_exec_gated_if() {
    // Fragment shader where `exec_may_be_zero() == true` at top-level uniform control flow (after
    // branchless `s_and_saveexec_b32`), with gateable VALU runs flanking implicit-LOD
    // `image_sample` (0x20) and `image_sample_b` (0x25).
    // Both implicit-LOD samples MUST remain outside `if (exec_mask != 0u)` at uniform top-level
    // depth 1 and MUST emit true `textureSample(` / `textureSampleBias(` (never LOD-0 fallback)!
    let mut words = Vec::new();
    // Uniform scalar check + empty skip to ensure `lower_structured` / `lower_basic_block` runs
    // while keeping the main body at top-level `cf_depth == 0` (`!in_nonuniform_cf()`).
    words.push(enc_sopc(0x07, 0, 128));
    let br0 = words.len();
    words.push(0); // s_cbranch_scc0 L_MAIN
    words.push(enc_vop1(0x01, 9, 242));
    let main_off = words.len();
    words[br0] = enc_sopp(0x04, branch_simm(br0, main_off));

    // Branchless EXEC mask narrowing (stays at top-level uniform CF!):
    words.push(enc_vopc(0x85, 128, 0)); // v_cmp_ne_i32 vcc, 0, v0
    words.push(enc_sop1(0x3C, 20, 106)); // s_and_saveexec_b32 s20, vcc_lo

    // Gateable VALU run BEFORE implicit-LOD sample:
    words.push(enc_vop2(0x03, 2, 242, 0));
    words.push(enc_vop2(0x08, 3, 244, 1));

    // Implicit-LOD `image_sample` (op 0x20) & `image_sample_b` (op 0x25):
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 2, 4, 2, 1)); // textureSample
    words.extend_from_slice(&enc_mimg(0x25, 0xF, 1, 0, 12, 4, 1)); // textureSampleBias

    // Gateable VALU run AFTER implicit-LOD sample:
    words.push(enc_vop2(0x03, 4, 256 + 4, 12));
    words.push(enc_vop2(0x08, 5, 256 + 5, 13));

    words.push(enc_sop1(0x03, 126, 20)); // s_mov_b32 exec_lo, s20
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, false, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_fragment_checked(&words);
    assert!(
        out.wgsl.contains("textureSample("),
        "fragment implicit-LOD image_sample must keep textureSample():\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("textureSampleBias("),
        "fragment implicit-LOD image_sample_b must keep textureSampleBias():\n{}",
        out.wgsl
    );
    assert_eq!(
        brace_depth_at_token(&out.wgsl, "fn fs_main", "textureSample("),
        1,
        "textureSample() must remain at top-level uniform depth 1:\n{}",
        out.wgsl
    );
    assert_eq!(
        brace_depth_at_token(&out.wgsl, "fn fs_main", "textureSampleBias("),
        1,
        "textureSampleBias() must remain at top-level uniform depth 1:\n{}",
        out.wgsl
    );
}

#[test]
fn subgroups_mode_never_wraps_valu_and_mimg_runs_in_per_lane_if_exec() {
    // Under `WaveEmulMode::Subgroups`, whole-run vector gating MUST stay disabled so lane
    // predication remains branchless `select()` and wave-uniform control flow is preserved.
    let mut words = Vec::new();
    words.push(enc_sopc(0x07, 0, 128));
    let br0 = words.len();
    words.push(0);
    words.push(enc_vop1(0x01, 5, 242));
    let body = words.len();
    words[br0] = enc_sopp(0x04, branch_simm(br0, body));

    words.push(enc_vopc(0x85, 128, 0));
    words.push(enc_sop1(0x24, 20, 106)); // s_and_saveexec_b64 s[20:21], vcc
    words.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 4, 2, 0)); // image_load
    words.push(enc_vop2(0x03, 4, 256 + 4, 5));
    words.push(enc_vop2(0x08, 4, 256 + 4, 5));
    words.push(enc_sop1(0x04, 126, 20)); // s_mov_b64 exec, s[20:21]
    words.extend_from_slice(&enc_mubuf(0x1C, false, true, 0, 4, 4));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(
        &words_to_bytes(&words),
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            wave_emul_mode: WaveEmulMode::Subgroups,
            workgroup_size: [64, 1, 1],
            ..Default::default()
        },
    )
    .expect("subgroups shader must translate and validate");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    validate_wgsl_roundtrip(&out.wgsl, true);

    assert_eq!(
        brace_depth_at_token(&out.wgsl, "fn cs_main", "textureLoad("),
        1,
        "under Subgroups, textureLoad must NOT be wrapped into a per-lane if (exec_mask != 0u):\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("select("),
        "under Subgroups, VGPR writes must keep branchless select() predication:\n{}",
        out.wgsl
    );
}
