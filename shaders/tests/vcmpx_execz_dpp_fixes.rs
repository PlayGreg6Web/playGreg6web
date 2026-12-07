//! Regression tests for RDNA2 VALU / Control-Flow / Wave shader bugs (#2419):
//! 1. VOP3 `v_cmpx_*_e64` (`op <= 0x0FF`, `(op & 0x10) != 0`) must write ONLY `EXEC` and never
//!    clobber `s0`/`s1` (even though GFX10.3 encodes `vdst = 0` in bits `[7:0]`).
//! 2. `s_cbranch_execz` / `s_cbranch_execnz` under `WaveEmulMode::Subgroups` must branch on
//!    wave-uniform `subgroupBallot(exec_mask != 0u)` AND must not mark `exec_known_one = true`
//!    for the fallthrough/target block (preserving `exec_mask != 0u` predication on vector/LDS ops).
//! 3. `v_permlane16_b32` / `v_permlanex16_b32` must mask `src_lane` against `@builtin(subgroup_size)`
//!    before `subgroupShuffle` and honor `op_sel[0]` (`fi`) and `op_sel[1]` (`bound_ctrl`).
//! 4. `VOPC` DPP (`v_cmp_*` and `v_cmpx_*`) with `row_mask`/`bank_mask`/`in_bounds` must preserve
//!    the previous `vcc`/`exec` bit for masked-off lanes.

use naga::valid::{Capabilities, ShaderStages, SubgroupOperationSet, ValidationFlags, Validator};
use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, WaveEmulMode, translate_rdna2_to_wgsl,
};
use playgta6_shaders::wave_emul::WGSL_SUBGROUPS_ENABLE;

const BASELINE_WEBGPU_CAPABILITIES: Capabilities =
    Capabilities::SHADER_FLOAT16_IN_FLOAT32.union(Capabilities::CUBE_ARRAY_TEXTURES);

fn validate_wgsl_roundtrip(wgsl: &str, caps: Capabilities) {
    let parse_src = if caps.contains(Capabilities::SUBGROUP) {
        wgsl.replacen(WGSL_SUBGROUPS_ENABLE, "", 1)
    } else {
        wgsl.to_string()
    };
    let module = naga::front::wgsl::parse_str(&parse_src).unwrap_or_else(|e| {
        panic!(
            "WGSL parse failed:\n{}\n\nWGSL:\n{wgsl}",
            e.emit_to_string(&parse_src)
        )
    });
    let mut validator = Validator::new(ValidationFlags::all(), caps);
    if caps.contains(Capabilities::SUBGROUP) {
        validator
            .subgroup_stages(ShaderStages::COMPUTE | ShaderStages::FRAGMENT)
            .subgroup_operations(SubgroupOperationSet::all());
    }
    validator.validate(&module).unwrap_or_else(|e| {
        panic!(
            "Naga validation failed (caps={caps:?}):\n{}\n\nWGSL:\n{wgsl}",
            e.emit_to_string(&parse_src)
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

fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b0111_111u32 << 25) | (u32::from(vdst) << 17) | (u32::from(op) << 9) | u32::from(src0 & 0x1FF)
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

fn enc_vop3_opsel(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16, op_sel: u8) -> [u32; 2] {
    let w0 = (0b110101u32 << 26)
        | (u32::from(op & 0x3FF) << 16)
        | (u32::from(op_sel & 0xF) << 11)
        | u32::from(vdst);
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

fn enc_dpp16_word(
    vsrc0: u8,
    dpp_ctrl: u16,
    fi: bool,
    bound_ctrl: bool,
    bank_mask: u8,
    row_mask: u8,
) -> u32 {
    u32::from(vsrc0)
        | (u32::from(dpp_ctrl & 0x1FF) << 8)
        | (u32::from(fi) << 18)
        | (u32::from(bound_ctrl) << 19)
        | (u32::from(bank_mask & 0xF) << 24)
        | (u32::from(row_mask & 0xF) << 28)
}

fn subgroups_compute_opts() -> Rdna2TranslateOptions {
    Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        wave_emul_mode: WaveEmulMode::Subgroups,
        workgroup_size: [64, 1, 1],
        ..Rdna2TranslateOptions::default()
    }
}

#[test]
fn vop3_v_cmpx_lt_f32_e64_preserves_s0_wg_id_and_updates_exec() {
    // GFX10.3 VOP3 `v_cmpx_lt_f32_e64` encodes `op=0x011, vdst=0` (bits [7:0] are unused/0).
    // It must update ONLY `exec_mask` and NEVER overwrite `s0` (`wg_id.x`) or `s1` (`wg_id.y`).
    let mut words = Vec::new();
    // Touch s0/s1 before v_cmpx so `compute_seed_wg_sgprs` seeds s0=wg_id.x, s1=wg_id.y.
    words.push(enc_vop2(0x25, 4, 0, 0)); // v4 = s0 + v0
    words.push(enc_vop2(0x25, 5, 1, 0)); // v5 = s1 + v0
    // v1 = v_cvt_f32_u32 v0
    words.push(enc_vop1(0x06, 1, 256));
    // v_cmpx_lt_f32_e64 exec, v1, 1.0 (VOP3 op=0x011, vdst=0, src0=v1(257), src1=1.0(242))
    words.extend_from_slice(&enc_vop3_opsel(0x011, 0, 257, 242, 0, 0));
    // v2 = s0 (wg_id.x) — must still read workgroup_id.x, not the v_cmpx comparison mask!
    words.push(enc_vop1(0x01, 2, 0));
    // v3 = v2 + s1 (wg_id.y) — ensures s1 is also untouched
    words.push(enc_vop2(0x25, 3, 1, 2));
    // ds_write_b32 lds[v0], v3 (exec-guarded by v_cmpx_lt_f32_e64!)
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 3, 0, 0));
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    for (mode, caps) in [
        (WaveEmulMode::WorkgroupLds, BASELINE_WEBGPU_CAPABILITIES),
        (
            WaveEmulMode::Subgroups,
            BASELINE_WEBGPU_CAPABILITIES | Capabilities::SUBGROUP,
        ),
    ] {
        let out = translate_rdna2_to_wgsl(
            &words_to_bytes(&words),
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Compute,
                wave_emul_mode: mode,
                workgroup_size: [64, 1, 1],
                workgroup_id_sgpr_base: Some(0),
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("v_cmpx_lt_f32_e64 compute shader must translate");
        assert!(out.naga_validated);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        validate_wgsl_roundtrip(&out.wgsl, caps);

        // `v_cmpx_lt_f32_e64` updates EXEC so the trailing `ds_write_b32` is guarded by
        // `f32(local_id.x) < 1f` (directly or via `exec_mask`).
        assert!(
            out.wgsl.contains("< 1f") && out.wgsl.contains("if "),
            "v_cmpx_lt_f32_e64 must update exec_mask and guard ds_write_b32 (mode={mode:?}):\n{}",
            out.wgsl
        );
        // `s0` (`wg_id.x`) and `s1` (`wg_id.y`) must remain intact after `v_cmpx_lt_f32_e64`!
        assert!(
            out.wgsl.contains("wg_id.x") && out.wgsl.contains("wg_id.y"),
            "s0 (wg_id.x) and s1 (wg_id.y) must stay live after v_cmpx_lt_f32_e64 (mode={mode:?}):\n{}",
            out.wgsl
        );
        // `s0` / `s1` must NEVER be overwritten by `v_cmpx_lt_f32_e64`!
        assert!(
            !out.wgsl.contains("s_0 =")
                && !out.wgsl.contains("s_0_ =")
                && !out.wgsl.contains("s0 ="),
            "v_cmpx_lt_f32_e64 must not assign to s0 (mode={mode:?}):\n{}",
            out.wgsl
        );
        assert!(
            !out.wgsl.contains("s_1 =")
                && !out.wgsl.contains("s_1_ =")
                && !out.wgsl.contains("s1 ="),
            "v_cmpx_lt_f32_e64 must not assign to s1 (mode={mode:?}):\n{}",
            out.wgsl
        );
    }
}

#[test]
fn s_cbranch_execz_under_subgroups_is_wave_uniform_and_preserves_lane_predication() {
    // Under `WaveEmulMode::Subgroups`:
    //   v_cmpx_lt_u32 exec, v0, 10        (only lanes 0..9 active)
    //   s_cbranch_execz +skip             (must branch on wave-uniform `subgroupBallot(exec_mask != 0u)`)
    //   v_mov_b32 v2, 42                  (MUST remain predicated by `exec_mask != 0u`, NOT unguarded!)
    //   ds_write_b32 lds[v0], v2          (MUST remain guarded by `if (exec_mask != 0u)`!)
    //   s_mov_b64 exec, -1
    //   ds_write_b32 lds[v0+4], v2        (keeps v2 live on inactive lanes too so select() can't DCE)
    //   s_endpgm
    let mut words = Vec::new();
    // Initialize v2 = 7 before the branch so inactive lanes observe preserved v2 = 7.
    words.push(enc_vop1(0x01, 2, 128 + 7));
    // v_cmpx_lt_u32 exec, v0, 10 (VOP3 op=0x0D1, vdst=0)
    words.extend_from_slice(&enc_vop3_opsel(0x0D1, 0, 256, 128 + 10, 0, 0));
    // s_cbranch_execz +3 dwords (skips 1-dword v_mov + 2-dword ds_write)
    words.push(enc_sopp(0x08, 3));
    // Inside the non-zero EXEC fallthrough:
    words.push(enc_vop1(0x01, 2, 128 + 42)); // v2 = 42 (predicated by exec_mask != 0u)
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 2, 0, 0)); // ds_write_b32 lds[v0], v2
    // Restore exec = -1 so all lanes write v2 to lds[v0+4]
    words.push(enc_sop1(0x04, 126, 193)); // s_mov_b64 exec, -1
    words.extend_from_slice(&enc_ds(0x0D, 4, 0, 0, 2, 0, 0)); // ds_write_b32 lds[v0+4], v2
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &subgroups_compute_opts())
        .expect("s_cbranch_execz under Subgroups must translate");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    validate_wgsl_roundtrip(
        &out.wgsl,
        BASELINE_WEBGPU_CAPABILITIES | Capabilities::SUBGROUP,
    );

    assert!(
        out.wgsl.contains("subgroupBallot("),
        "s_cbranch_execz under Subgroups must use wave-uniform subgroupBallot(exec_mask != 0u):\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("select("),
        "VGPR write inside s_cbranch_execz fallthrough must keep select() predication:\n{}",
        out.wgsl
    );
    // Inside the wave-uniform branch, `ds_write_b32` must STILL be guarded by per-lane `exec_mask != 0u`.
    let if_count = out.wgsl.matches("if (").count();
    assert!(
        if_count >= 2,
        "expected both wave-uniform s_cbranch_execz `if` AND per-lane `exec_mask != 0u` `if` guard on ds_write_b32 (found {if_count}):\n{}",
        out.wgsl
    );
}

#[test]
fn s_cbranch_execnz_dispatch_under_subgroups_keeps_exec_predication() {
    // Irreducible 2-entry loop with `s_cbranch_execz` / `s_cbranch_execnz` under `Subgroups`:
    // verifies `dispatch_block_entry_exec_known_one` never sets `exec_known_one = true` from
    // wave-uniform `Execz`/`Execnz` edges, keeping `exec_mask != 0u` predication on `ds_write_b32`.
    let mut words = Vec::new();
    words.push(enc_vop1(0x01, 1, 128 + 3)); // 0: v1 = 3
    words.extend_from_slice(&enc_vop3_opsel(0x0D1, 0, 256, 128 + 8, 0, 0)); // 1..2: v_cmpx_lt_u32
    words.push(enc_sopp(0x08, 4)); // 3: s_cbranch_execz +4 -> dword 8 (B)
    // A (dword 4..7):
    words.push(enc_vop1(0x01, 1, 128 + 9)); // 4: v1 = 9
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 1, 0, 0)); // 5..6: ds_write_b32
    words.push(enc_sopp(0x02, 0)); // 7: s_branch +0 -> dword 8 (B)
    // B (dword 8..10):
    words.push(enc_sop1(0x04, 126, 128)); // 8: s_mov_b64 exec, 0
    words.push(enc_sopp(0x09, (-6i16) as u16)); // 9: s_cbranch_execnz -6 -> dword 4 (A)
    words.push(enc_sopp(0x01, 0)); // 10: s_endpgm

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &subgroups_compute_opts())
        .expect("s_cbranch_execz/execnz loop under Subgroups must translate");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    validate_wgsl_roundtrip(
        &out.wgsl,
        BASELINE_WEBGPU_CAPABILITIES | Capabilities::SUBGROUP,
    );
    assert!(
        out.wgsl.contains("subgroupBallot("),
        "expected subgroupBallot for wave-uniform execz/execnz:\n{}",
        out.wgsl
    );
    // Inside `case 1u` (entered via `s_cbranch_execz` fallthrough and `s_cbranch_execnz` target),
    // both the `v1` write (`select(...)`) and the `lds[...]` write (`if ...`) must stay
    // predicated on per-lane `exec_mask != 0u`!
    let case1_start = out
        .wgsl
        .find("case 1u:")
        .expect("expected case 1u in dispatch switch");
    let case2_start = out
        .wgsl
        .find("case 2u:")
        .expect("expected case 2u in dispatch switch");
    let case1_body = &out.wgsl[case1_start..case2_start];
    assert!(
        case1_body.contains("exec_mask")
            && case1_body.contains("!= 0u")
            && case1_body.contains("select(")
            && case1_body.contains("if "),
        "expected per-lane exec_mask != 0u predication on VGPR + LDS writes in case 1u:\n{case1_body}"
    );
}

#[test]
fn v_permlanex16_masks_lane_by_subgroup_size_and_honors_fi_and_bound_ctrl() {
    // Test `v_permlanex16_b32` (`op=0x378`) under `Subgroups`:
    // - masks `src_lane` with `@builtin(subgroup_size) - 1u` before `subgroupShuffle`
    // - `op_sel=0` (`fi=0, bound_ctrl=0`): checks target lane's `exec_mask` and preserves old `vdst`
    // - `op_sel=2` (`fi=0, bound_ctrl=1`): checks target lane's `exec_mask` and writes `0u` on OOB/inactive
    // - `op_sel=3` (`fi=1, bound_ctrl=1`): fetches inactive lanes (`fi=1`) and writes `0u` only on `src_lane >= sg_size`
    for (op_sel, expect_exec_shuffle) in [(0u8, true), (2u8, true), (3u8, false)] {
        let mut words = Vec::new();
        // Narrow exec_mask so `!exec_known_one` is exercised for `fi=0` vs `fi=1`.
        words.extend_from_slice(&enc_vop3_opsel(0x0D1, 0, 256, 128 + 12, 0, 0));
        // Seed old v2 = 99 (observed when bound_ctrl=0 and OOB/inactive).
        words.push(enc_vop1(0x01, 2, 128 + 5));
        // v_permlanex16_b32 v2, v0, s4, s5 op_sel:[fi, bound_ctrl, 0, 0]
        words.extend_from_slice(&enc_vop3_opsel(0x378, 2, 256, 4, 5, op_sel));
        words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 2, 0, 0));
        words.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &subgroups_compute_opts())
            .expect("v_permlanex16_b32 must translate");
        assert!(out.naga_validated);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        validate_wgsl_roundtrip(
            &out.wgsl,
            BASELINE_WEBGPU_CAPABILITIES | Capabilities::SUBGROUP,
        );

        assert!(
            out.wgsl.contains("@builtin(subgroup_size)"),
            "v_permlanex16_b32 must declare @builtin(subgroup_size) for Wave16 safety (op_sel={op_sel}):\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains("sg_size - 1u") || out.wgsl.contains("(sg_size - 1u)"),
            "v_permlanex16_b32 must mask src_lane with (sg_size - 1u) before subgroupShuffle (op_sel={op_sel}):\n{}",
            out.wgsl
        );
        let shuffle_count = out.wgsl.matches("subgroupShuffle(").count();
        if expect_exec_shuffle {
            assert!(
                shuffle_count >= 2,
                "fi=0 with non-constant exec_mask must shuffle both data and exec_mask (op_sel={op_sel}, count={shuffle_count}):\n{}",
                out.wgsl
            );
        } else {
            assert_eq!(
                shuffle_count, 1,
                "fi=1 must fetch inactive lanes directly without shuffling exec_mask (op_sel={op_sel}, count={shuffle_count}):\n{}",
                out.wgsl
            );
        }
    }
}

#[test]
fn vopc_dpp_row_mask_preserves_vcc_and_exec_for_masked_lanes() {
    // 1. `v_cmp_lt_f32 vcc, v0, v1 dpp(QUAD_PERM ^1, row_mask=0x5, bank_mask=0xF)`
    //    preceded by `v_cmp_gt_u32 vcc, v0, 0` so previous `vcc` is live and non-trivial.
    let mut words = Vec::new();
    words.push(enc_vopc(0xC4, 256, 0)); // v_cmp_gt_u32 vcc, v0, v0 (initial vcc)
    words.push(enc_vop1(0x06, 1, 256)); // v1 = f32(v0)
    words.push(enc_vopc(0x01, 0xFA, 1)); // v_cmp_lt_f32 vcc, dpp(v1), v1
    words.push(enc_dpp16_word(1, 0x0B1, false, true, 0xF, 0x5)); // QUAD_PERM ^1, row_mask=0x5
    // Consume vcc via v_cndmask_b32 v2, 1, 2, vcc -> ds_write_b32
    words.push(enc_vop2(0x01, 2, 128 + 1, 1));
    words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 2, 0, 0));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &subgroups_compute_opts())
        .expect("VOPC DPP with row_mask=0x5 must translate");
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    validate_wgsl_roundtrip(
        &out.wgsl,
        BASELINE_WEBGPU_CAPABILITIES | Capabilities::SUBGROUP,
    );
    assert!(
        out.wgsl.contains("5u") && out.wgsl.contains("select("),
        "VOPC DPP row_mask=0x5 must mask with 5u and preserve prior vcc via select():\n{}",
        out.wgsl
    );

    // 2. `v_cmpx_lt_f32 exec, v1, v1 dpp(ROW_SHL:1, bound_ctrl=0, row_mask=0x5, bank_mask=0xA)`
    let mut cmpx_words = Vec::new();
    cmpx_words.push(enc_vop1(0x06, 1, 256)); // v1 = f32(v0)
    cmpx_words.push(enc_vopc(0x11, 0xFA, 1)); // v_cmpx_lt_f32 exec, dpp(v1), v1
    cmpx_words.push(enc_dpp16_word(1, 0x101, false, false, 0xA, 0x5));
    cmpx_words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 1, 0, 0));
    cmpx_words.push(enc_sopp(0x01, 0));

    let cmpx_out = translate_rdna2_to_wgsl(&words_to_bytes(&cmpx_words), &subgroups_compute_opts())
        .expect("v_cmpx DPP with row_mask/bank_mask must translate");
    assert!(cmpx_out.naga_validated);
    assert_eq!(cmpx_out.unsupported_op_count, 0, "WGSL:\n{}", cmpx_out.wgsl);
    validate_wgsl_roundtrip(
        &cmpx_out.wgsl,
        BASELINE_WEBGPU_CAPABILITIES | Capabilities::SUBGROUP,
    );
    assert!(
        cmpx_out.wgsl.contains("5u")
            && cmpx_out.wgsl.contains("10u")
            // The prior exec mask is either a `var` or, once promoted to a `let`, the masked-lane
            // arm of the `select`.
            && (cmpx_out.wgsl.contains("exec_mask") || cmpx_out.wgsl.contains("select(1u, ")),
        "v_cmpx DPP must apply row_mask=0x5, bank_mask=0xA and preserve prior exec_mask:\n{}",
        cmpx_out.wgsl
    );

    // 3. `v_cmp_lt_u32` DPP with `row_mask=0x5` when `vcc` is u32-backed (`vcc_is_u32 = true`).
    let mut u32_vcc_words = Vec::new();
    u32_vcc_words.push(enc_sop1(0x03, 106, 128 + 3)); // s_mov_b32 vcc_lo, 3 -> forces vcc_is_u32
    u32_vcc_words.push(enc_vopc(0xC1, 0xFA, 0)); // v_cmp_lt_u32 vcc, dpp(v0), v0
    u32_vcc_words.push(enc_dpp16_word(0, 0x0B1, false, true, 0xF, 0x5));
    u32_vcc_words.push(enc_sop1(0x03, 10, 106)); // s_mov_b32 s10, vcc_lo
    u32_vcc_words.push(enc_vop1(0x01, 2, 10)); // v2 = s10
    u32_vcc_words.extend_from_slice(&enc_ds(0x0D, 0, 0, 0, 2, 0, 0));
    u32_vcc_words.push(enc_sopp(0x01, 0));

    let u32_out =
        translate_rdna2_to_wgsl(&words_to_bytes(&u32_vcc_words), &subgroups_compute_opts())
            .expect("VOPC DPP with u32-backed vcc must translate");
    assert!(u32_out.naga_validated);
    assert_eq!(u32_out.unsupported_op_count, 0, "WGSL:\n{}", u32_out.wgsl);
    validate_wgsl_roundtrip(
        &u32_out.wgsl,
        BASELINE_WEBGPU_CAPABILITIES | Capabilities::SUBGROUP,
    );
    assert!(
        u32_out.wgsl.contains("5u") && u32_out.wgsl.contains("subgroupBallot("),
        "VOPC DPP on u32-backed vcc must blend via subgroupBallot(write_cond) with row_mask=0x5:\n{}",
        u32_out.wgsl
    );
}
