//! Unit tests for vertex `@builtin(instance_index)` (`v3`) seeding and scalar-read console
//! user-data SGPR -> `WgslBindingSource::RootConstants` uniform-buffer reflection (`#663`).

use std::collections::{BTreeMap, BTreeSet};

use super::alu_cfg::{branch_simm, enc_sopc, enc_sopk, translate_as};
use super::*;
use crate::rdna2::Rdna2Detail;
use crate::rdna2_to_wgsl::isa_helpers::ResourceKey;
use crate::rdna2_to_wgsl::scalar_root_constants::{
    ScalarRootConstBlock, infer_scalar_root_const_blocks,
};
use crate::reflect::{SidecarBuildOptions, SidecarStageInput, StageReflectionSidecar};

#[test]
fn vs_instance_index_seeds_v3_in_vertex_index_and_attributes_modes_only_when_live_in() {
    // 1. Buffer-pulling VS (`VertexIndex` mode) reading `v3` (`InstanceID`) before writing:
    //    must emit `@builtin(instance_index)` and use it (never fold `v3` to `0`).
    let mut vi_words = Vec::new();
    // v4 = (v3 << 4) + v0  (`v_lshl_add_u32` VOP3 0x346)
    vi_words.extend_from_slice(&enc_vop3(0x346, 4, 256 + 3, 128 + 4, 256 + 0, false, 0, 0, 0));
    vi_words.push(enc_vop1(0x06, 5, 256 + 4)); // v_cvt_f32_u32 v5, v4
    vi_words.push(enc_vop1(0x01, 6, 242)); // v_mov_b32 v6, 1.0
    vi_words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [5, 5, 6, 6]));
    vi_words.push(enc_sopp(0x01, 0));

    let vi_out = translate_as(&vi_words, Rdna2StageOverride::Vertex);
    assert!(vi_out.naga_validated);
    assert_eq!(vi_out.unsupported_op_count, 0, "WGSL:\n{}", vi_out.wgsl);
    assert_eq!(vi_out.binding_summary.vertex_input_mode, "vertex_index");
    assert!(
        vi_out.wgsl.contains("@builtin(vertex_index)"),
        "expected @builtin(vertex_index):\n{}",
        vi_out.wgsl
    );
    assert!(
        vi_out.wgsl.contains("@builtin(instance_index)"),
        "expected @builtin(instance_index) when VS reads v3:\n{}",
        vi_out.wgsl
    );
    assert!(
        vi_out.wgsl.contains("instance_index << 4u")
            || vi_out.wgsl.contains("(instance_index << 4u)"),
        "v3 must NOT fold to 0 in `v_lshl_add_u32 v4, v3, 4, v0`:\n{}",
        vi_out.wgsl
    );
    assert_naga_wgsl_valid(&vi_out.wgsl);

    // 2. Attribute-driven VS (`Attributes` mode) reading `v3` (`InstanceID`) alongside IA fetch:
    //    `buffer_load_format_xyz v[0:2]` writes v0..v2 only, leaving `v3` live-in as InstanceID.
    let mut attr_words = Vec::new();
    // IA vertex fetch of 3-comp position at offset 0 into v[0:2]
    attr_words.extend_from_slice(&enc_mubuf(0x02, 0, 0, 0, 0, true));
    // v4 = f32(v3) (`v_cvt_f32_u32 v4, v3`)
    attr_words.push(enc_vop1(0x06, 4, 256 + 3));
    attr_words.push(enc_vop2(0x03, 0, 256 + 0, 4)); // v0 = v0 + f32(instance_index)
    attr_words.push(enc_vop1(0x01, 5, 242)); // v5 = 1.0
    attr_words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [0, 1, 2, 5]));
    attr_words.push(enc_sopp(0x01, 0));

    let attr_out = translate_as(&attr_words, Rdna2StageOverride::Vertex);
    assert!(attr_out.naga_validated);
    assert_eq!(attr_out.unsupported_op_count, 0, "WGSL:\n{}", attr_out.wgsl);
    assert_eq!(attr_out.binding_summary.vertex_input_mode, "attributes");
    assert!(
        attr_out.wgsl.contains("@builtin(instance_index)"),
        "expected @builtin(instance_index) in Attributes mode when VS reads v3:\n{}",
        attr_out.wgsl
    );
    assert!(
        attr_out.wgsl.contains("f32(instance_index)"),
        "Attributes-mode VS must seed v3 with instance_index:\n{}",
        attr_out.wgsl
    );
    assert_naga_wgsl_valid(&attr_out.wgsl);

    // 3. VS that writes `v3` before reading it must NOT emit `@builtin(instance_index)`.
    let mut clean_words = Vec::new();
    clean_words.push(enc_vop1(0x06, 1, 256 + 0)); // v1 = f32(v0)
    clean_words.push(enc_vop1(0x01, 2, 128)); // v2 = 0.0
    clean_words.push(enc_vop1(0x01, 3, 242)); // v3 = 1.0 (overwrites v3 before export!)
    clean_words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [1, 2, 2, 3]));
    clean_words.push(enc_sopp(0x01, 0));

    let clean_out = translate_as(&clean_words, Rdna2StageOverride::Vertex);
    assert!(clean_out.naga_validated);
    assert!(
        !clean_out.wgsl.contains("@builtin(instance_index)"),
        "VS that writes v3 before reading must NOT emit @builtin(instance_index):\n{}",
        clean_out.wgsl
    );
    assert_naga_wgsl_valid(&clean_out.wgsl);

    // 4. CFG diamond: branch A overwrites v3 while branch B reads v3 before writing ->
    //    CFG-aware liveness must still detect v3 as live-in at entry!
    let mut cfg_words = Vec::new();
    cfg_words.push(enc_sopc(0x01, 8, 128)); // s_cmp_lg_i32 s8, 0
    let cbr_idx = cfg_words.len();
    cfg_words.push(0);
    // then arm: overwrite v3
    cfg_words.push(enc_vop1(0x01, 3, 128 + 7));
    cfg_words.push(enc_vop1(0x06, 4, 256 + 3));
    let br_idx = cfg_words.len();
    cfg_words.push(0);
    // else arm: read entry v3 directly
    let else_off = cfg_words.len() * 4;
    cfg_words.push(enc_vop1(0x06, 4, 256 + 3));
    let merge_off = cfg_words.len() * 4;
    cfg_words[cbr_idx] = enc_sopp(0x04, branch_simm(cbr_idx * 4, else_off));
    cfg_words[br_idx] = enc_sopp(0x02, branch_simm(br_idx * 4, merge_off));
    cfg_words.push(enc_vop1(0x01, 5, 242));
    cfg_words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [4, 5, 5, 5]));
    cfg_words.push(enc_sopp(0x01, 0));

    let cfg_out = translate_as(&cfg_words, Rdna2StageOverride::Vertex);
    assert!(cfg_out.naga_validated);
    assert!(
        cfg_out.wgsl.contains("@builtin(instance_index)"),
        "CFG-diamond VS reading v3 on else arm must emit @builtin(instance_index):\n{}",
        cfg_out.wgsl
    );
    assert_naga_wgsl_valid(&cfg_out.wgsl);
}

#[test]
fn vs_visibility_pattern_seeds_instance_id_and_contiguous_scalar_root_constants_s10_to_s13() {
    // Reproduces the 3D visibility VS pattern (`0x96ad4e188e3b83cd`, #663):
    //   s8  = DescriptorTable 0 (b4 per-draw CBV at +0x20)
    //   s9  = DescriptorTable 1 (b6 per-instance read-only storage buffer at +0x00)
    //   s10 = RootConstant[0] (mode/LOD branch flag: `s_cmp_lg_i32 s10, 0`)
    //   s11 = RootConstant[1] (width term A used in `v_fma_mix_f32`)
    //   s12 = RootConstant[2] (width term B used in `v_fma_mix_f32`)
    //   s13 = RootConstant[3] (per-draw b4 record index: `s_mulk_i32 s13, 336`)
    //   v0  = VertexID, v3 = InstanceID
    let mut words = Vec::new();
    // Table 0 (s8 + 0x20) -> V# in s[16:19] (per-draw CBV b4)
    words.push(enc_sop1(0x03, 2, 8)); // s_mov_b32 s2, s8
    words.push(enc_sop1(0x03, 3, 128)); // s_mov_b32 s3, 0
    words.extend_from_slice(&enc_smem(0x02, 16, 1, 0x7D, 0x20, false, false)); // s[16:19]
    // Table 1 (s9 + 0x00) -> V# in s[20:23] (per-instance storage buffer b6)
    words.push(enc_sop1(0x03, 4, 9)); // s_mov_b32 s4, s9
    words.push(enc_sop1(0x03, 5, 128)); // s_mov_b32 s5, 0
    words.extend_from_slice(&enc_smem(0x02, 20, 2, 0x7D, 0x00, false, false)); // s[20:23]

    // Per-draw record offset: `s_mulk_i32 s13, 336` -> dynamic `s_buffer_load_dwordx4` from b4
    words.push(enc_sopk(0x10, 13, 336));
    words.extend_from_slice(&enc_smem(0x0A, 24, 8, 13, 0, false, false)); // s[24:27] from s[16:19]+s13

    // Per-instance buffer load from b6 indexed by `(v3 << 4) + (v0 << 2)`
    words.extend_from_slice(&enc_vop3(0x346, 4, 256 + 3, 128 + 4, 256 + 0, false, 0, 0, 0));
    words.extend_from_slice(&enc_mubuf_full(0x0C, 0, true, false, 4, 5, 5, 0x80)); // v5 = b6[v4]

    // Branch on `s10 != 0`
    words.push(enc_sopc(0x01, 10, 128)); // s_cmp_lg_i32 s10, 0
    let cbr_idx = words.len();
    words.push(0);
    // Then arm (`s10 != 0`): `v_fma_mix_f32 v6, v5, s11, s12` (VOP3P 0x20, f32 sources)
    words.extend_from_slice(&enc_vop3p(
        0x20,
        6,
        256 + 5,
        11,
        12,
        false,
        0,
        0,
        0,
        0,
    ));
    let br_idx = words.len();
    words.push(0);
    // Else arm (`s10 == 0`): `v_add_f32 v6, s24, v5`
    let else_off = words.len() * 4;
    words.push(enc_vop2(0x03, 6, 24, 5));
    let merge_off = words.len() * 4;
    words[cbr_idx] = enc_sopp(0x04, branch_simm(cbr_idx * 4, else_off));
    words[br_idx] = enc_sopp(0x02, branch_simm(br_idx * 4, merge_off));

    words.push(enc_vop2(0x03, 7, 25, 6)); // v7 = s25 + v6
    words.push(enc_vop1(0x01, 8, 242)); // v8 = 1.0
    words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [6, 7, 5, 8]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Vertex);
    assert!(out.naga_validated);
    assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.binding_summary.vertex_input_mode, "vertex_index");
    assert!(
        out.wgsl.contains("@builtin(instance_index)"),
        "visibility VS must declare @builtin(instance_index):\n{}",
        out.wgsl
    );

    // Exactly ONE RootConstants uniform binding starting at s10, min_binding_size_bytes == 16.
    let rc_bindings: Vec<&WgslBindingInfo> = out
        .bindings
        .iter()
        .filter(|b| matches!(b.source, Some(WgslBindingSource::RootConstants { .. })))
        .collect();
    assert_eq!(
        rc_bindings.len(),
        1,
        "expected exactly one RootConstants binding for contiguous s10..s13: {:?}",
        out.bindings
    );
    let rc = rc_bindings[0];
    assert_eq!(rc.kind, "uniform");
    assert_eq!(rc.source, Some(WgslBindingSource::RootConstants { user_sgpr: 10 }));
    assert_eq!(rc.min_binding_size_bytes, Some(16));
    assert_eq!(rc.highest_vec4_offset, Some(0));

    // Table pointers s8 and s9 must NOT become RootConstants.
    assert!(out.bindings.iter().any(|b| {
        b.source
            == Some(WgslBindingSource::Table {
                user_sgpr: 8,
                table_byte_offset: 0x20,
            })
    }));
    assert!(out.bindings.iter().any(|b| {
        b.source
            == Some(WgslBindingSource::Table {
                user_sgpr: 9,
                table_byte_offset: 0x00,
            })
    }));

    // Verify all 4 dwords (.x, .y, .z, .w) are live, 336 multiplier is preserved, and both
    // branch arms (`if` + `else`) survive ir_opt!
    assert!(
        out.wgsl.contains("336u"),
        "s_mulk_i32 s13, 336 must not fold to 0:\n{}",
        out.wgsl
    );
    assert!(
        (out.wgsl.contains("if ") && out.wgsl.contains("else"))
            || (out.wgsl.contains("select(") && out.wgsl.contains("fma(")),
        "both branch arms of `s_cmp_lg_i32 s10, 0` must be preserved (either as if/else or branchless select):\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("fma("),
        "then-arm v_fma_mix_f32 using s11/s12 must survive:\n{}",
        out.wgsl
    );
    for comp in [".x", ".y", ".z", ".w"] {
        assert!(
            out.wgsl.contains(comp),
            "expected root-constant component `{comp}` in emitted WGSL:\n{}",
            out.wgsl
        );
    }

    // Verify binding summary JSON AND v3 sidecar builder emit exact `root_constants` JSON shape.
    let summary_json = out.to_json();
    assert!(
        summary_json.contains("\"source\": {\"user_sgpr\": 10, \"root_constants\": true}"),
        "output JSON missing root_constants source:\n{summary_json}"
    );
    assert!(
        summary_json.contains("\"min_binding_size_bytes\": 16"),
        "output JSON missing min_binding_size_bytes:\n{summary_json}"
    );

    let sidecar = StageReflectionSidecar::build(
        &[SidecarStageInput {
            hash: 0x96ad_4e18_8e3b_83cd,
            stage: ShaderStage::Vertex,
            bindings: &out.bindings,
            vertex_inputs: &out.vertex_inputs,
            vertex_input_mode: &out.binding_summary.vertex_input_mode,
            vs_outputs: &[],
            ps_inputs: &[],
            mesh_output: None,
            rt_arena: false,
            rect_list_expanded: false,
            ro_pack: None,
            st_spill: None,
        }],
        &SidecarBuildOptions::default(),
    );
    assert_eq!(sidecar.stages.len(), 1);
    let sidecar_json = sidecar.render_json();
    assert!(
        sidecar_json.contains("\"source\": {\"user_sgpr\": 10, \"root_constants\": true}"),
        "sidecar JSON missing root_constants source:\n{sidecar_json}"
    );
    assert!(
        sidecar_json.contains("\"min_binding_size_bytes\": 16"),
        "sidecar JSON missing min_binding_size_bytes:\n{sidecar_json}"
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn compute_and_fragment_scalar_root_constants_exclude_tgid_and_tables() {
    // 1. Compute shader:
    //    s4     = DescriptorTable 0 (storage buffer UAV at +0x00)
    //    s5..s6 = 2 scalar root constants (`s5` branch flag, `s6` addend)
    //    s7     = TGID.x (`v_lshl_add_u32 v1, s7, 6, v0`) -> MUST stay wg_id.x, NOT RootConstants!
    let mut cs_words = Vec::new();
    cs_words.push(enc_sop1(0x03, 20, 4)); // s20 = s4 (table ptr)
    cs_words.push(enc_sop1(0x03, 21, 128));
    cs_words.extend_from_slice(&enc_smem(0x02, 24, 10, 0x7D, 0, false, false)); // V# s[24:27]
    // Global thread id: `v1 = (s7 << 6) + v0` -> pins TGID.x to s7!
    cs_words.extend_from_slice(&enc_vop3(0x346, 1, 7, 128 + 6, 256 + 0, false, 0, 0, 0));
    cs_words.push(enc_sopc(0x01, 5, 128)); // s_cmp_lg_i32 s5, 0
    let cbr_idx = cs_words.len();
    cs_words.push(0);
    cs_words.push(enc_vop2(0x25, 2, 6, 1)); // v_add_nc_u32 v2, s6, v1
    let br_idx = cs_words.len();
    cs_words.push(0);
    let else_off = cs_words.len() * 4;
    cs_words.push(enc_vop1(0x01, 2, 256 + 1)); // v_mov_b32 v2, v1
    let merge_off = cs_words.len() * 4;
    cs_words[cbr_idx] = enc_sopp(0x04, branch_simm(cbr_idx * 4, else_off));
    cs_words[br_idx] = enc_sopp(0x02, branch_simm(br_idx * 4, merge_off));
    cs_words.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 1, 2, 6, 0x80)); // store v2 at v1
    cs_words.push(enc_sopp(0x01, 0));

    let cs_out = translate_as(&cs_words, Rdna2StageOverride::Compute);
    assert!(cs_out.naga_validated);
    assert_eq!(cs_out.unsupported_op_count, 0, "WGSL:\n{}", cs_out.wgsl);
    assert!(
        cs_out.wgsl.contains("wg_id.x << 6u") || cs_out.wgsl.contains("(wg_id.x << 6u)"),
        "compute TGID s7 must stay seeded from wg_id.x:\n{}",
        cs_out.wgsl
    );
    let cs_rc: Vec<&WgslBindingInfo> = cs_out
        .bindings
        .iter()
        .filter(|b| matches!(b.source, Some(WgslBindingSource::RootConstants { .. })))
        .collect();
    assert_eq!(
        cs_rc.len(),
        1,
        "compute must emit one RootConstants block for s5..s6: {:?}",
        cs_out.bindings
    );
    assert_eq!(
        cs_rc[0].source,
        Some(WgslBindingSource::RootConstants { user_sgpr: 5 })
    );
    assert_eq!(cs_rc[0].min_binding_size_bytes, Some(16));
    assert_naga_wgsl_valid(&cs_out.wgsl);

    // 2. Fragment shader reading scalar user SGPRs `s8..s9` with NO other bindings:
    //    must emit reflected `RootConstants { user_sgpr: 8 }` at the fragment reflected offset
    //    (>= FRAGMENT_REFLECTED_BINDING_OFFSET) so it never collides with VS bindings.
    let mut ps_words = Vec::new();
    ps_words.push(enc_vop1(0x01, 0, 8)); // v0 = s8
    ps_words.push(enc_vop1(0x01, 1, 9)); // v1 = s9
    ps_words.push(enc_vop1(0x01, 2, 128)); // v2 = 0.0
    ps_words.push(enc_vop1(0x01, 3, 242)); // v3 = 1.0
    ps_words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 1, 2, 3]));
    ps_words.push(enc_sopp(0x01, 0));

    let ps_out = translate_as(&ps_words, Rdna2StageOverride::Pixel);
    assert!(ps_out.naga_validated);
    assert_eq!(ps_out.unsupported_op_count, 0, "WGSL:\n{}", ps_out.wgsl);
    assert_eq!(ps_out.bindings.len(), 1, "bindings: {:?}", ps_out.bindings);
    assert_eq!(
        ps_out.bindings[0].source,
        Some(WgslBindingSource::RootConstants { user_sgpr: 8 })
    );
    assert!(
        ps_out.bindings[0].binding >= FRAGMENT_REFLECTED_BINDING_OFFSET,
        "reflected PS RootConstants must use fragment binding offset >= {}: {:?}",
        FRAGMENT_REFLECTED_BINDING_OFFSET,
        ps_out.bindings[0]
    );
    assert_naga_wgsl_valid(&ps_out.wgsl);
}

#[test]
fn scalar_root_constants_handles_gaps_multi_vec4_known_rc_anchor_and_pointer_barriers() {
    // 1. Single Constants32Bit block with an unread gap (`s10`, skip `s11`, read `s12..s15`):
    //    must stay ONE RootConstants { user_sgpr: 10 } block with 6 dwords -> 2 vec4s (32 B),
    //    seeding s10 -> data[0].x, s12 -> data[0].z, s15 -> data[1].y.
    let mut gap_words = Vec::new();
    gap_words.push(enc_sop1(0x03, 2, 8)); // s8 = Table ptr (barrier)
    gap_words.push(enc_sop1(0x03, 3, 128));
    gap_words.extend_from_slice(&enc_smem(0x02, 20, 1, 0x7D, 0, false, false));
    gap_words.extend_from_slice(&enc_smem(0x08, 24, 10, 0x7D, 0, false, false)); // read cb0 -> s24
    gap_words.push(enc_vop2(0x03, 1, 10, 0)); // v1 = s10 + v0
    gap_words.push(enc_vop2(0x03, 2, 12, 1)); // v2 = s12 + v1
    gap_words.push(enc_vop2(0x03, 4, 15, 2)); // v4 = s15 + v2
    gap_words.push(enc_vop2(0x03, 5, 24, 4)); // v5 = s24 + v4
    gap_words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [1, 2, 4, 5]));
    gap_words.push(enc_sopp(0x01, 0));

    let gap_out = translate_as(&gap_words, Rdna2StageOverride::Vertex);
    assert!(gap_out.naga_validated);
    let rc_gap: Vec<&WgslBindingInfo> = gap_out
        .bindings
        .iter()
        .filter(|b| matches!(b.source, Some(WgslBindingSource::RootConstants { .. })))
        .collect();
    assert_eq!(rc_gap.len(), 1, "bindings: {:?}", gap_out.bindings);
    assert_eq!(
        rc_gap[0].source,
        Some(WgslBindingSource::RootConstants { user_sgpr: 10 })
    );
    assert_eq!(rc_gap[0].min_binding_size_bytes, Some(32));
    assert_eq!(rc_gap[0].highest_vec4_offset, Some(1));
    assert!(
        gap_out.wgsl.contains("rc0_.data[0]")
            && gap_out.wgsl.contains("rc0_.data[1]")
            && gap_out.wgsl.contains(".x")
            && gap_out.wgsl.contains(".z")
            && gap_out.wgsl.contains(".y"),
        "expected exact dword offsets 0 (data[0].x), 2 (data[0].z), 5 (data[1].y):\n{}",
        gap_out.wgsl
    );
    assert_naga_wgsl_valid(&gap_out.wgsl);

    // 2. Barrier-separated scalar blocks: `s8` scalar, `s9` Table ptr (barrier), `s10..s11` scalars
    //    -> MUST split into TWO RootConstants blocks at user_sgpr 8 and 10, never merging across s9!
    let mut split_words = Vec::new();
    split_words.push(enc_sop1(0x03, 2, 9)); // s9 = Table ptr
    split_words.push(enc_sop1(0x03, 3, 128));
    split_words.extend_from_slice(&enc_smem(0x02, 20, 1, 0x7D, 0, false, false));
    split_words.extend_from_slice(&enc_smem(0x08, 24, 10, 0x7D, 0, false, false));
    split_words.push(enc_vop2(0x03, 1, 8, 0)); // uses s8
    split_words.push(enc_vop2(0x03, 2, 10, 1)); // uses s10
    split_words.push(enc_vop2(0x03, 4, 11, 2)); // uses s11
    split_words.push(enc_vop2(0x03, 5, 24, 4)); // uses cb0
    split_words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [1, 2, 4, 5]));
    split_words.push(enc_sopp(0x01, 0));

    let split_out = translate_as(&split_words, Rdna2StageOverride::Vertex);
    assert!(split_out.naga_validated);
    let mut rc_sgprs: Vec<u32> = split_out
        .bindings
        .iter()
        .filter_map(|b| match b.source {
            Some(WgslBindingSource::RootConstants { user_sgpr }) => Some(user_sgpr),
            _ => None,
        })
        .collect();
    rc_sgprs.sort_unstable();
    assert_eq!(
        rc_sgprs,
        vec![8, 10],
        "Table pointer s9 must split s8 and s10..s11 into separate RootConstants blocks: {:?}",
        split_out.bindings
    );
    assert_naga_wgsl_valid(&split_out.wgsl);

    // 3. `known_rc_mask` anchor: `s10` is ONLY used as SM 6.6 `ResourceHeap` index (suppressed
    //    V# fetch), while `s11` is read as a scalar -> `RootConstants { user_sgpr: 10 }` must
    //    anchor at `s10` so `s11` reads dword 1 (`data[0].y`), not dword 0 (`data[0].x`)!
    let mut anchor_words = Vec::new();
    // Heap base at s8, index at s10 -> s_lshl_b32 s20, s10, 5; s_add_u32 s20, s8, s20; s_load_dwordx4
    anchor_words.push(enc_sop2(0x1E, 20, 10, 128 + 5)); // s20 = s10 << 5
    anchor_words.push(enc_sop2(0x00, 20, 8, 20)); // s20 = s8 + (s10 << 5)
    anchor_words.push(enc_sop1(0x03, 21, 128)); // s21 = 0
    anchor_words.extend_from_slice(&enc_smem(0x02, 24, 10, 0x7D, 0, false, false)); // V# s[24:27]
    anchor_words.extend_from_slice(&enc_mubuf_full(0x0C, 0, true, false, 0, 1, 6, 0x80)); // v1 = heap[s10][v0]
    anchor_words.push(enc_vop2(0x03, 2, 11, 1)); // v2 = s11 + v1 (scalar read of s11 only!)
    anchor_words.push(enc_vop1(0x01, 4, 242));
    anchor_words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [1, 2, 4, 4]));
    anchor_words.push(enc_sopp(0x01, 0));

    let anchor_out = translate_as(&anchor_words, Rdna2StageOverride::Vertex);
    assert!(anchor_out.naga_validated);
    assert!(
        anchor_out.bindings.iter().any(|b| matches!(
            b.source,
            Some(WgslBindingSource::ResourceHeap {
                base_user_sgpr: 8,
                index_user_sgpr: 10,
                ..
            })
        )),
        "expected ResourceHeap(base=s8, index=s10): {:?}",
        anchor_out.bindings
    );
    let rc_anchor: Vec<&WgslBindingInfo> = anchor_out
        .bindings
        .iter()
        .filter(|b| matches!(b.source, Some(WgslBindingSource::RootConstants { .. })))
        .collect();
    assert_eq!(rc_anchor.len(), 1, "bindings: {:?}", anchor_out.bindings);
    assert_eq!(
        rc_anchor[0].source,
        Some(WgslBindingSource::RootConstants { user_sgpr: 10 }),
        "ResourceHeap index s10 must anchor the RootConstants block at user_sgpr 10"
    );
    assert!(
        anchor_out.wgsl.contains("rc0_.data[0]") && anchor_out.wgsl.contains(".y"),
        "s11 must read dword 1 (data[0].y) relative to anchor s10:\n{}",
        anchor_out.wgsl
    );
    assert_naga_wgsl_valid(&anchor_out.wgsl);
}

#[test]
fn non_regression_descriptor_pointers_and_root_descriptors_never_emit_root_constants() {
    // 1. VS with only Table (s8) + 64-bit RootDescriptor (s[10:11]) + ResourceHeap index (s12,
    //    used ONLY for V# load, never as runtime scalar) -> ZERO RootConstants bindings!
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 2, 8));
    words.push(enc_sop1(0x03, 3, 128));
    words.extend_from_slice(&enc_smem(0x02, 16, 1, 0x7D, 0x20, false, false)); // Table(s8, 0x20)
    words.extend_from_slice(&enc_smem(0x08, 24, 8, 0x7D, 0, false, false)); // s24 from Table CBV
    words.extend_from_slice(&enc_smem(0x00, 25, 5, 0x7D, 0, false, false)); // s25 from RootDesc s[10:11]
    // ResourceHeap index s12 ONLY feeding suppressed V# fetch:
    words.push(enc_sop2(0x1E, 20, 12, 128 + 5));
    words.push(enc_sop2(0x00, 20, 8, 20));
    words.push(enc_sop1(0x03, 21, 128));
    words.extend_from_slice(&enc_smem(0x02, 28, 10, 0x7D, 0, false, false));
    words.extend_from_slice(&enc_mubuf_full(0x0C, 0, true, false, 0, 1, 7, 0x80));
    words.push(enc_vop2(0x03, 2, 24, 1));
    words.push(enc_vop2(0x03, 4, 25, 2));
    words.push(enc_vop1(0x01, 5, 242));
    words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [1, 2, 4, 5]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Vertex);
    assert!(out.naga_validated);
    assert!(
        !out.bindings
            .iter()
            .any(|b| matches!(b.source, Some(WgslBindingSource::RootConstants { .. }))),
        "descriptor pointers, root descriptors, and pure heap-index SGPRs must NOT emit RootConstants: {:?}",
        out.bindings
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

fn rc_user_sgprs(bindings: &[WgslBindingInfo]) -> Vec<u32> {
    let mut out: Vec<u32> = bindings
        .iter()
        .filter_map(|b| match b.source {
            Some(WgslBindingSource::RootConstants { user_sgpr }) => Some(user_sgpr),
            _ => None,
        })
        .collect();
    out.sort_unstable();
    out
}

#[test]
fn fragment_prim_mask_m0_direct_and_copy_chain_excluded_while_preserving_lower_rc() {
    // 1. Direct `s_mov_b32 m0, s17` + `v_interp_p1_f32` + downstream `v_writelane_b32 v79, m0, 0`
    //    spill (reproduces the 57-hit fragment `s17` PRIM_MASK false positive, #663 / #2419):
    //    - s8  = DescriptorTable 0 (CBV at +0x00)
    //    - s14 = genuine 32-bit scalar root constant (MUST emit RootConstants { user_sgpr: 14 })
    //    - s16 = DescriptorTable 1 (sampler table at +0x00)
    //    - s17 = hardware-seeded PRIM_MASK copied to `m0` -> MUST NOT emit RootConstants!
    let mut direct_words = Vec::new();
    // Table 0 (s8 + 0x00) -> V# s[20:23] -> CBV load s24
    direct_words.push(enc_sop1(0x03, 18, 8));
    direct_words.push(enc_sop1(0x03, 19, 128));
    direct_words.extend_from_slice(&enc_smem(0x02, 20, 9, 0x7D, 0x00, false, false));
    direct_words.extend_from_slice(&enc_smem(0x08, 24, 10, 0x7D, 0x00, false, false));
    // PRIM_MASK -> m0, followed by interpolation
    direct_words.push(enc_sop1(0x03, 124, 17)); // s_mov_b32 m0, s17
    direct_words.push(enc_vintrp(0x00, 4, 0, 0, 0)); // v_interp_p1_f32 v4, v0, attr0.x
    direct_words.push(enc_vintrp(0x01, 4, 0, 0, 1)); // v_interp_p2_f32 v4, v1, attr0.x
    // Spill m0 into v79[0] and read v79 as a vector (what pulled m0 -> s17 into scalar_sgprs)
    direct_words.extend_from_slice(&enc_vop3(0x361, 79, 124, 128 + 0, 0, false, 0, 0, 0));
    direct_words.push(enc_vop2(0x03, 4, 256 + 79, 4));
    // Table 1 (s16 + 0x00) -> V# s[28:31] -> CBV load s25
    direct_words.push(enc_sop1(0x03, 17, 128)); // zero s17 after PRIM_MASK moved to m0
    direct_words.extend_from_slice(&enc_smem(0x02, 28, 8, 0x7D, 0x00, false, false));
    direct_words.extend_from_slice(&enc_smem(0x08, 25, 14, 0x7D, 0x00, false, false));
    // Genuine scalar root constant s14
    direct_words.push(enc_vop2(0x03, 5, 14, 4));
    direct_words.push(enc_vop2(0x03, 6, 24, 5));
    direct_words.push(enc_vop2(0x03, 7, 25, 6));
    direct_words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    direct_words.push(enc_sopp(0x01, 0));

    let direct_out = translate_as(&direct_words, Rdna2StageOverride::Pixel);
    assert!(direct_out.naga_validated, "WGSL:\n{}", direct_out.wgsl);
    assert_eq!(
        rc_user_sgprs(&direct_out.bindings),
        vec![14],
        "fragment PRIM_MASK s17 must be excluded while preserving genuine RC s14: {:?}",
        direct_out.bindings
    );
    assert_naga_wgsl_valid(&direct_out.wgsl);

    // 2. Indirect copy chain `s_mov_b32 s11, s17; s_mov_b32 s53, s11; s_mov_b32 m0, s53`
    //    (reproduces the 8-hit fragment `s17` copy-chained PRIM_MASK false positive, #663 / #2419):
    let mut chain_words = Vec::new();
    chain_words.push(enc_sop1(0x03, 18, 8));
    chain_words.push(enc_sop1(0x03, 19, 128));
    chain_words.extend_from_slice(&enc_smem(0x02, 20, 9, 0x7D, 0x00, false, false));
    chain_words.extend_from_slice(&enc_smem(0x08, 24, 10, 0x7D, 0x00, false, false));
    // Move s17 -> s11 -> s53 -> m0 so s17 can be zeroed for s[16:17] table pointer
    chain_words.push(enc_sop1(0x03, 11, 17));
    chain_words.push(enc_sop1(0x03, 17, 128));
    chain_words.extend_from_slice(&enc_smem(0x02, 28, 8, 0x7D, 0x00, false, false));
    chain_words.extend_from_slice(&enc_smem(0x08, 25, 14, 0x7D, 0x00, false, false));
    chain_words.push(enc_sop1(0x03, 53, 11));
    chain_words.push(enc_sop1(0x03, 124, 53)); // s_mov_b32 m0, s53
    chain_words.push(enc_vintrp(0x00, 4, 0, 0, 0));
    chain_words.push(enc_vintrp(0x01, 4, 0, 0, 1));
    chain_words.extend_from_slice(&enc_vop3(0x361, 79, 124, 128 + 0, 0, false, 0, 0, 0));
    chain_words.push(enc_vop2(0x03, 4, 256 + 79, 4));
    chain_words.push(enc_vop2(0x03, 5, 14, 4));
    chain_words.push(enc_vop2(0x03, 6, 24, 5));
    chain_words.push(enc_vop2(0x03, 7, 25, 6));
    chain_words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    chain_words.push(enc_sopp(0x01, 0));

    let chain_out = translate_as(&chain_words, Rdna2StageOverride::Pixel);
    assert!(chain_out.naga_validated, "WGSL:\n{}", chain_out.wgsl);
    assert_eq!(
        rc_user_sgprs(&chain_out.bindings),
        vec![14],
        "copy-chained fragment PRIM_MASK s17 -> s11 -> s53 -> m0 must be excluded: {:?}",
        chain_out.bindings
    );
    assert_naga_wgsl_valid(&chain_out.wgsl);
}

#[test]
fn wave64_lane_mask_implicit_def_phis_excluded_on_mesh_vertex_and_fragment() {
    // 1. Vertex shader with `s_cbranch_execz` skipping a `v_cmp_*` write to `s[22:23]`, followed
    //    by `s_and_b64 vcc, s[22:23], exec` + `v_cndmask_b32` (reproduces live VS `s23` false
    //    positive, #663 / #2419): MUST emit ZERO RootConstants for s22/s23.
    let mut vs_words = Vec::new();
    vs_words.push(enc_sop1(0x04, 20, 126)); // s_mov_b64 s[20:21], exec
    vs_words.push(enc_vopc(0x52, 128, 0)); // v_cmpx_eq_i32 exec, 0, v0
    let cbr_vs = vs_words.len();
    vs_words.push(0);
    // Inside guarded block: write s[22:23] via v_cmp_gt_f32
    vs_words.extend_from_slice(&enc_vop3(0x044, 22, 128, 256 + 0, 0, false, 0, 0, 0));
    let merge_vs = vs_words.len() * 4;
    vs_words[cbr_vs] = enc_sopp(0x08, branch_simm(cbr_vs * 4, merge_vs)); // s_cbranch_execz
    vs_words.push(enc_sop2(0x0F, 106, 22, 126)); // s_and_b64 vcc, s[22:23], exec
    vs_words.push(enc_sop1(0x04, 126, 20)); // s_mov_b64 exec, s[20:21]
    vs_words.push(enc_vop2(0x00, 1, 128, 0)); // v_cndmask_b32 v1, 0, v0, vcc
    vs_words.push(enc_vop1(0x01, 2, 242));
    vs_words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [1, 1, 2, 2]));
    vs_words.push(enc_sopp(0x01, 0));

    let vs_out = translate_as(&vs_words, Rdna2StageOverride::Vertex);
    assert!(vs_out.naga_validated, "WGSL:\n{}", vs_out.wgsl);
    assert_eq!(
        rc_user_sgprs(&vs_out.bindings),
        Vec::<u32>::new(),
        "vertex Wave64 lane-mask PHI s[22:23] must NOT emit RootConstants: {:?}",
        vs_out.bindings
    );
    assert_naga_wgsl_valid(&vs_out.wgsl);

    // 2. Fragment shader with `s_cbranch_scc0` skipping `s_mov_b64 s[30:31], -1`, followed by
    //    `s_andn2_b64 s[22:23], s[30:31], exec` + `s_cbranch_scc0` (reproduces live PS `s30`/`s31`
    //    false positives, #663 / #2419): MUST preserve genuine `s9` and exclude `s30`/`s31`.
    let mut ps_words = Vec::new();
    ps_words.push(enc_sopc(0x01, 9, 128)); // s_cmp_lg_i32 s9, 0 (genuine root constant s9!)
    let cbr_ps = ps_words.len();
    ps_words.push(0);
    ps_words.push(enc_sop1(0x04, 30, 193)); // s_mov_b64 s[30:31], -1
    let merge_ps = ps_words.len() * 4;
    ps_words[cbr_ps] = enc_sopp(0x04, branch_simm(cbr_ps * 4, merge_ps)); // s_cbranch_scc0
    ps_words.push(enc_sop2(0x15, 22, 30, 126)); // s_andn2_b64 s[22:23], s[30:31], exec
    let cbr_ps2 = ps_words.len();
    ps_words.push(0);
    ps_words.push(enc_vop1(0x01, 4, 242));
    let done_ps = ps_words.len() * 4;
    ps_words[cbr_ps2] = enc_sopp(0x04, branch_simm(cbr_ps2 * 4, done_ps));
    ps_words.push(enc_vop1(0x01, 5, 128));
    ps_words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 5, 4]));
    ps_words.push(enc_sopp(0x01, 0));

    let ps_out = translate_as(&ps_words, Rdna2StageOverride::Pixel);
    assert!(ps_out.naga_validated, "WGSL:\n{}", ps_out.wgsl);
    assert_eq!(
        rc_user_sgprs(&ps_out.bindings),
        vec![9],
        "fragment Wave64 lane-mask PHI s[30:31] must be excluded while preserving s9: {:?}",
        ps_out.bindings
    );
    assert_naga_wgsl_valid(&ps_out.wgsl);

    // 3. Mesh stage (`is_mesh = true`) with `s_cbranch_execz` skipping `s_and_b64 s[46:47], vcc, exec`
    //    and `s_and_b64 vcc, s[34:35], exec`, followed by `s_and_b64 s[40:41], s[46:47], exec`,
    //    `s_mov_b64 exec, s40`, `s_cbranch_execz`, and `v_cndmask_b32 v6, v4, v5, s46` (reproduces
    //    live mesh `s35`/`s46`/`s47` false positives, #663 / #2419): MUST preserve genuine `s21`
    //    and exclude `s34`/`s35`/`s46`/`s47`.
    let mut mesh_words = Vec::new();
    mesh_words.push(enc_sop1(0x04, 26, 126)); // s_mov_b64 s[26:27], exec
    mesh_words.push(enc_vopc(0x52, 128, 0)); // v_cmpx_eq_i32 exec, 0, v0
    let cbr_m1 = mesh_words.len();
    mesh_words.push(0);
    mesh_words.push(enc_sop2(0x0F, 46, 106, 126)); // s_and_b64 s[46:47], vcc, exec
    mesh_words.push(enc_sop1(0x04, 34, 126)); // s_mov_b64 s[34:35], exec
    let merge_m1 = mesh_words.len() * 4;
    mesh_words[cbr_m1] = enc_sopp(0x08, branch_simm(cbr_m1 * 4, merge_m1));
    mesh_words.push(enc_sop2(0x0F, 40, 46, 126)); // s_and_b64 s[40:41], s[46:47], exec
    mesh_words.push(enc_sop2(0x0F, 106, 34, 126)); // s_and_b64 vcc, s[34:35], exec
    mesh_words.push(enc_sop1(0x04, 126, 40)); // s_mov_b64 exec, s[40:41]
    let cbr_m2 = mesh_words.len();
    mesh_words.push(0);
    mesh_words.extend_from_slice(&enc_vop3(
        0x100,
        6,
        256 + 4,
        256 + 5,
        46,
        false,
        0,
        0,
        0,
    )); // v_cndmask_b32 v6, v4, v5, s46
    let merge_m2 = mesh_words.len() * 4;
    mesh_words[cbr_m2] = enc_sopp(0x08, branch_simm(cbr_m2 * 4, merge_m2));
    mesh_words.push(enc_sop1(0x04, 126, 26)); // restore exec
    // Genuine mesh scalar root constant at s21
    mesh_words.push(enc_vop2(0x25, 7, 21, 6));
    mesh_words.push(enc_sopp(0x01, 0));

    let mesh_bytes = words_to_bytes(&mesh_words);
    let mesh_insts = crate::rdna2::decode_program(&mesh_bytes);
    let mesh_blocks = infer_scalar_root_const_blocks(
        &mesh_insts,
        ShaderStage::Compute,
        true,
        &BTreeSet::new(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &BTreeSet::new(),
        &BTreeSet::new(),
        &[],
        &BTreeMap::new(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &BTreeMap::new(),
    );
    assert_eq!(
        mesh_blocks,
        vec![ScalarRootConstBlock {
            base_sgpr: 21,
            dword_count: 1,
            seeded_sgprs: vec![(21, 0)],
        }],
        "mesh Wave64 lane-mask PHIs s35/s46/s47 must be excluded while preserving s21: {mesh_blocks:?}"
    );
}

#[test]
fn scalar_root_const_feeding_cselect_b64_saveexec_preserved() {
    // Positive preservation test: a genuine 32-bit root constant `s10` compared via `s_cmp_lg_i32`
    // and converted into a 64-bit wave mask via `s_cselect_b64 s[30:31], -1, 0` +
    // `s_and_saveexec_b64 s[28:29], s30` MUST keep `s10` as RootConstants while excluding the
    // compiler-synthesized lane masks `s28..s31`.
    let mut words = Vec::new();
    words.push(enc_sopc(0x01, 10, 128)); // s_cmp_lg_i32 s10, 0
    words.push(enc_sop2(0x0B, 30, 193, 128)); // s_cselect_b64 s[30:31], -1, 0
    words.push(enc_sop1(0x24, 28, 30)); // s_and_saveexec_b64 s[28:29], s[30:31]
    let cbr = words.len();
    words.push(0);
    words.push(enc_vop1(0x01, 1, 242)); // v1 = 1.0
    let merge = words.len() * 4;
    words[cbr] = enc_sopp(0x08, branch_simm(cbr * 4, merge)); // s_cbranch_execz
    words.push(enc_sop1(0x04, 126, 28)); // s_mov_b64 exec, s[28:29]
    words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [1, 1, 1, 1]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Vertex);
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    assert_eq!(
        rc_user_sgprs(&out.bindings),
        vec![10],
        "s10 driving s_cmp -> s_cselect_b64 -> s_and_saveexec_b64 must stay RootConstants: {:?}",
        out.bindings
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn mesh_sm66_trailing_heap_sgpr_excludes_correlated_branch_scratch_s44_and_s47() {
    // Reproduces the live mesh `s44` / `s47` correlated `s_cbranch_execz` false positive
    // (`0xb6a97385ec9039c3`, `0x0394ca66ac08573c`, #663 / #2419):
    //   s16 = explicit DescriptorTable 0
    //   s21 = genuine mesh RootConstants (also used as CbvIndexedResourceHeap index)
    //   s23 = trailing SM 6.6 implicit resource heap pointer (`s_res`)
    //   s44..s47 = scratch loaded inside an `s_cbranch_execz`-guarded block and read inside a
    //              second correlated `s_cbranch_execz` block -> MUST NOT emit RootConstants!
    let mut words = Vec::new();
    // Explicit table s16 -> V# s[36:39]
    words.push(enc_sop1(0x03, 28, 16));
    words.push(enc_sop1(0x03, 29, 128));
    words.extend_from_slice(&enc_smem(0x02, 36, 14, 0x7D, 0x00, false, false));
    // Trailing SM 6.6 implicit resource heap pointer s23 -> V# s[32:35]
    words.push(enc_sop1(0x03, 30, 23));
    words.push(enc_sop1(0x03, 31, 128));
    words.extend_from_slice(&enc_smem(0x02, 32, 15, 0x7D, 0x00, false, false));
    // Correlated guarded block 1: loads s[44:47] from s[36:39]
    let cbr1 = words.len();
    words.push(0);
    words.extend_from_slice(&enc_smem(0x0A, 44, 18, 0x7D, 0x60, false, false)); // s_buffer_load_dwordx4 s[44:47]
    let after1 = words.len() * 4;
    words[cbr1] = enc_sopp(0x08, branch_simm(cbr1 * 4, after1));
    // Correlated guarded block 2: reads s44 and s47
    let cbr2 = words.len();
    words.push(0);
    words.push(enc_vop1(0x01, 7, 44)); // v_mov_b32 v7, s44
    words.push(enc_vop1(0x01, 10, 47)); // v_mov_b32 v10, s47
    let after2 = words.len() * 4;
    words[cbr2] = enc_sopp(0x08, branch_simm(cbr2 * 4, after2));
    // Genuine scalar read of s21
    words.push(enc_vop2(0x25, 8, 21, 7));
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let insts = crate::rdna2::decode_program(&bytes);
    let mut vsharp_fetch_insts = BTreeSet::new();
    for (idx, inst) in insts.iter().enumerate() {
        if matches!(inst.detail, Rdna2Detail::Smem { op: 0x02, .. }) {
            vsharp_fetch_insts.insert(idx);
        }
    }
    assert_eq!(vsharp_fetch_insts.len(), 2);

    let mut inst_storage_buf_keys = BTreeMap::new();
    inst_storage_buf_keys.insert(
        0,
        ResourceKey::Table {
            user_sgpr: 16,
            table_byte_offset: 0,
        },
    );
    inst_storage_buf_keys.insert(
        1,
        ResourceKey::CbvIndexedResourceHeap(CbvIndexedHeapSource {
            cbv: CbvRefSource::RootConstants { user_sgpr: 21 },
            byte_offset: 0,
            bit_offset: 0,
            mask: 0x3FF,
            shift: 5,
            stride: 32,
            index_offset: None,
        }),
    );

    let blocks = infer_scalar_root_const_blocks(
        &insts,
        ShaderStage::Compute,
        true,
        &vsharp_fetch_insts,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &BTreeSet::new(),
        &BTreeSet::new(),
        &[],
        &BTreeMap::new(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &inst_storage_buf_keys,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &BTreeMap::new(),
    );

    assert_eq!(
        blocks,
        vec![ScalarRootConstBlock {
            base_sgpr: 21,
            dword_count: 1,
            seeded_sgprs: vec![(21, 0)],
        }],
        "mesh SM 6.6 trailing heap ptr s23 must exclude correlated-branch scratch s44/s47 while preserving s21: {blocks:?}"
    );
}

#[test]
fn compute_swizzled_and_masked_subtile_tgid_x_seeds_wg_id_and_excludes_root_constants() {
    // Reproduces live Chrome Iter 5B compute clusters A & B (`0x9a531d94e1cba183`,
    // `0x251f99d08e643727`, `0x1a89bf17dd23a373`, #663 / #2419):
    //   s4, s5 = DescriptorTables 0 & 1
    //   s6..s9 = unused 4-dword root constants (never read; s8..s9 overwritten as scratch)
    //   s10    = hardware TGID.x (1D tiled dispatch)
    //
    // Case 1 (Cluster A): `s_lshl_b32 s18, s10, 3; s_and_b32 s18, s18, 8; v_add_nc_u32 v0, s18, v0`
    let mut masked_words = Vec::new();
    masked_words.push(enc_sop1(0x03, 8, 4));
    masked_words.push(enc_sop1(0x03, 9, 128));
    masked_words.push(enc_sop1(0x03, 16, 5));
    masked_words.push(enc_sop1(0x03, 17, 128));
    masked_words.extend_from_slice(&enc_smem(0x02, 20, 4, 0x7D, 0x00, false, false)); // table0 V# s[20:23]
    masked_words.extend_from_slice(&enc_smem(0x02, 24, 8, 0x7D, 0x00, false, false)); // table1 V# s[24:27]
    masked_words.push(enc_sop2(0x1E, 18, 10, 128 + 3)); // s_lshl_b32 s18, s10, 3
    masked_words.push(enc_sop2(0x0E, 18, 18, 128 + 8)); // s_and_b32 s18, s18, 8
    masked_words.push(enc_vop2(0x25, 0, 18, 0)); // v_add_nc_u32 v0, s18, v0
    masked_words.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 0, 0, 6, 0x80));
    masked_words.push(enc_sopp(0x01, 0));

    let masked_out = translate_as(&masked_words, Rdna2StageOverride::Compute);
    assert!(masked_out.naga_validated, "WGSL:\n{}", masked_out.wgsl);
    assert_eq!(
        rc_user_sgprs(&masked_out.bindings),
        Vec::<u32>::new(),
        "masked sub-tile TGID.x s10 must NOT emit RootConstants: {:?}",
        masked_out.bindings
    );
    assert!(
        masked_out.wgsl.contains("wg_id.x"),
        "masked sub-tile TGID.x s10 must bind to wg_id.x:\n{}",
        masked_out.wgsl
    );
    assert_naga_wgsl_valid(&masked_out.wgsl);

    // Case 2 (Cluster B): `s_and_b32 + s_cselect_b32 + s_and_b32` + `v_add_nc_u32 v3, v2, v0`
    // followed by `v_lshl_add_u32 v4, s20, 3, v3` (sub-tile TGID.x at s11 with unused s6..s10).
    let mut csel_words = Vec::new();
    csel_words.push(enc_sop1(0x03, 8, 4));
    csel_words.push(enc_sop1(0x03, 9, 128));
    csel_words.extend_from_slice(&enc_smem(0x02, 24, 4, 0x7D, 0x00, false, false)); // table0 V# s[24:27]
    csel_words.push(enc_sop1(0x03, 20, 128 + 1)); // mask reg s20 = 1
    csel_words.push(enc_sop2(0x0E, 19, 11, 128 + 7)); // s_and_b32 s19, s11, 7
    csel_words.push(enc_sop2(0x0E, 11, 11, 128 + 3)); // s_and_b32 s11, s11, 3
    csel_words.push(enc_sop2(0x0A, 11, 128, 11)); // s_cselect_b32 s11, 0, s11
    csel_words.push(enc_sop2(0x0E, 20, 11, 20)); // s_and_b32 s20, s11, s20
    csel_words.push(enc_vop1(0x01, 2, 128 + 16)); // tile base v2 = 16
    csel_words.push(enc_vop2(0x25, 3, 256 + 2, 0)); // v_add_nc_u32 v3, v2, v0
    csel_words.extend_from_slice(&enc_vop3(0x346, 4, 20, 128 + 3, 256 + 3, false, 0, 0, 0)); // v_lshl_add_u32 v4, s20, 3, v3
    csel_words.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 4, 4, 6, 0x80));
    csel_words.push(enc_sopp(0x01, 0));

    let csel_out = translate_as(&csel_words, Rdna2StageOverride::Compute);
    assert!(csel_out.naga_validated, "WGSL:\n{}", csel_out.wgsl);
    assert_eq!(
        rc_user_sgprs(&csel_out.bindings),
        Vec::<u32>::new(),
        "cselect sub-tile TGID.x s11 must NOT emit RootConstants: {:?}",
        csel_out.bindings
    );
    assert!(
        csel_out.wgsl.contains("wg_id.x"),
        "cselect sub-tile TGID.x s11 must bind to wg_id.x:\n{}",
        csel_out.wgsl
    );
    assert_naga_wgsl_valid(&csel_out.wgsl);
}

#[test]
fn compute_indirect_tile_buffer_tgid_x_seeds_wg_id_and_preserves_lower_root_constants() {
    // Reproduces live Chrome Iter 5B compute cluster D (`0xc1514d933d2a1aed`, `0x4b34c739cf839d32`,
    // `0x7aebc49685ba5971`, #663 / #2419):
    //   s4, s5 = DescriptorTables 0 & 1
    //   s6     = genuine 32-bit scalar root constant (MUST stay RootConstants { user_sgpr: 6 }!)
    //   s7..s9 = unused root constant dwords
    //   s10    = TGID.x indexing a per-workgroup tile buffer via `v_mov_b32 v2, s10;
    //            buffer_load_format_x v2, v2, s[12:15], 0 idxen; v_readfirstlane_b32 s12, v2`
    //            -> `v_lshl_add_u32 v4, s12, 3, v0`.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 8, 5));
    words.push(enc_sop1(0x03, 9, 128));
    words.push(enc_sop1(0x03, 16, 4));
    words.push(enc_sop1(0x03, 17, 128));
    words.extend_from_slice(&enc_smem(0x02, 12, 4, 0x7D, 0x00, false, false)); // tile buffer V# s[12:15]
    words.extend_from_slice(&enc_smem(0x02, 24, 8, 0x7D, 0x00, false, false)); // output UAV V# s[24:27]
    words.push(enc_vop1(0x01, 2, 10)); // v_mov_b32 v2, s10
    words.extend_from_slice(&enc_mubuf(0x00, 0, 2, 2, 3, true)); // buffer_load_format_x v2, v2, s[12:15], 0 idxen
    words.push(enc_vop1(0x02, 12, 256 + 2)); // v_readfirstlane_b32 s12, v2
    words.push(enc_sop2(0x0E, 12, 12, 0xFF)); // s_and_b32 s12, s12, 0x000fffff
    words.push(0x000F_FFFF);
    words.extend_from_slice(&enc_vop3(0x346, 4, 12, 128 + 3, 256 + 0, false, 0, 0, 0)); // v_lshl_add_u32 v4, s12, 3, v0
    words.push(enc_vop2(0x25, 5, 6, 4)); // genuine scalar root constant s6!
    words.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 4, 5, 6, 0x80));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    assert_eq!(
        rc_user_sgprs(&out.bindings),
        vec![6],
        "indirect tile-buffer TGID.x s10 must be excluded while preserving genuine RC s6: {:?}",
        out.bindings
    );
    assert!(
        out.wgsl.contains("wg_id.x"),
        "indirect tile-buffer TGID.x s10 must bind to wg_id.x:\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn compute_smem_tile_table_tgid_x_and_tg_size_wave_id_excluded_from_root_constants() {
    // Reproduces live Chrome Iter 5B compute cluster E (`0x056b0db873b891e1`,
    // `0x5e1f0f6c811cea14`, #663 / #2419):
    //   s4     = DescriptorTable 0
    //   s5..s8 = unused 4-dword root constants
    //   s9     = hardware TGID.x (`s_lshl_b32 s9, s9, 4; s_buffer_load_dwordx2 s[8:9], s[24:27], s9`)
    //   s10    = hardware TG_SIZE (`s_and_b32 s10, s10, 0x00000fc0; v_mbcnt_lo_u32_b32 v3, -1, s10`)
    // MUST seed s9 = wg_id.x, MUST NOT seed s10 as wg_id.y, and MUST emit ZERO RootConstants!
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 12, 4));
    words.push(enc_sop1(0x03, 13, 128));
    words.extend_from_slice(&enc_smem(0x02, 24, 6, 0x7D, 0x00, false, false)); // tile CBV V# s[24:27]
    words.extend_from_slice(&enc_smem(0x02, 28, 6, 0x7D, 0x20, false, false)); // output UAV V# s[28:31]
    words.push(enc_sop2(0x1E, 9, 9, 128 + 4)); // s_lshl_b32 s9, s9, 4
    words.extend_from_slice(&enc_smem(0x09, 8, 12, 9, 0, false, false)); // s_buffer_load_dwordx2 s[8:9], s[24:27], s9
    words.push(enc_sop2(0x0E, 10, 10, 0xFF)); // s_and_b32 s10, s10, 0x00000fc0
    words.push(0x0000_0FC0);
    words.extend_from_slice(&enc_vop3(0x365, 3, 193, 10, 0, false, 0, 0, 0)); // v_mbcnt_lo_u32_b32 v3, -1, s10
    words.push(enc_sop2(0x1E, 8, 8, 128 + 4)); // s_lshl_b32 s8, s8, 4
    words.push(enc_vop2(0x25, 6, 8, 3)); // v_add_nc_u32 v6, s8, v3
    words.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 6, 6, 7, 0x80));
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    assert_eq!(
        rc_user_sgprs(&out.bindings),
        Vec::<u32>::new(),
        "SMEM tile-table TGID.x s9 and TG_SIZE s10 must NOT emit RootConstants: {:?}",
        out.bindings
    );
    assert!(
        out.wgsl.contains("wg_id.x"),
        "SMEM tile-table TGID.x s9 must bind to wg_id.x:\n{}",
        out.wgsl
    );
    assert!(
        !out.wgsl.contains("wg_id.y"),
        "hardware TG_SIZE s10 must NOT be mis-seeded as wg_id.y:\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn sdwa_vop1_and_vop2_scalar_root_constants_are_discovered() {
    // Reproduces bloom upsample `0xae8f466394f53123` (#3380, #3404):
    //   s4     = DescriptorTable 0 (buffer V# at offset 0)
    //   s6, s7 = packed 16-bit (dst_w, dst_h) / (src_w, src_h) root constants read ONLY via
    //            `v_cvt_f32_u32 v*, sdwa` (`src0=0xF9`, `w1[23]=1`, `w1[7:0]=6|7`, `src0_sel=WORD_0/WORD_1`)
    //   s8     = float blend factor read via `v_mul_f32 v*, sdwa` (`w1[23]=1`, `w1[7:0]=8`, `DWORD`)
    // Previously `step_inst` passed raw `src0=0xF9` to `add_scalar_src`, dropping `s6..s8`
    // from `rc0_` and initializing them to `0u` (`1.0 / 0.0 = +Inf`, `+Inf - +Inf = NaN`).
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 12, 4));
    words.push(enc_sop1(0x03, 13, 128));
    words.extend_from_slice(&enc_smem(0x02, 16, 6, 0x7D, 0x00, false, false)); // UAV V# s[16:19]
    // Seed TGID.x at s9 so s6..s8 are user SGPRs below TGID (just like 0xae8f466394f53123).
    words.extend_from_slice(&enc_vop3(0x346, 0, 9, 128 + 3, 256 + 0, false, 0, 0, 0)); // v_lshl_add_u32 v0, s9, 3, v0
    // VOP1 `v_cvt_f32_u32` (op=0x06) v1, sdwa(s6 WORD_0) -> w0 = 0x7E00_0000 | (1<<17) | (6<<9) | 0xF9
    let vop1_sdwa = |vdst: u32, op: u32, sgpr: u32, sel: u32| -> [u32; 2] {
        let w0 = 0x7E00_0000 | ((vdst & 0xFF) << 17) | ((op & 0xFF) << 9) | 0xF9;
        let w1 = (1u32 << 23) | ((sel & 7) << 16) | (6u32 << 8) | (sgpr & 0xFF);
        [w0, w1]
    };
    words.extend_from_slice(&vop1_sdwa(1, 0x06, 6, 4)); // v1 = f32(s6 & 0xFFFF)
    words.extend_from_slice(&vop1_sdwa(2, 0x06, 7, 5)); // v2 = f32(s7 >> 16)
    // VOP2 `v_mul_f32` (op=0x08) v2, sdwa(s8 DWORD), v2 -> w0 = (8<<25) | (2<<17) | (2<<9) | 0xF9
    let w0_vop2 = (0x08u32 << 25) | (2u32 << 17) | (2u32 << 9) | 0xF9;
    let w1_vop2 = (1u32 << 23) | (6u32 << 16) | (6u32 << 24) | (6u32 << 8) | 8u32;
    words.push(w0_vop2);
    words.push(w1_vop2);
    words.push(enc_vop2(0x03, 1, 256 + 1, 2)); // v_add_f32 v1, v1, v2 (keeps s6, s7, s8 all live!)
    words.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 0, 1, 4, 0x80)); // store v1
    words.push(enc_sopp(0x01, 0));

    let out = translate_as(&words, Rdna2StageOverride::Compute);
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    assert_eq!(
        rc_user_sgprs(&out.bindings),
        vec![6],
        "SDWA-read root constants s6..s8 must produce a single RootConstants block anchored at s6: {:?}",
        out.bindings
    );
    assert!(
        out.wgsl.contains("rc0_.data[0]") && !out.wgsl.contains("s_6_ = 0u"),
        "s6..s8 must be loaded from rc0_.data[0], never zero-initialized:\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn compute_tg_size_sgpr_seeds_wave_id_for_multi_wave_mbcnt_even_with_twin_rsrc2() {
    // Reproduces histogram clear `0x1dcbac7d82c45427` and luminance histogram `0xf727c6b743a38d4b`:
    //   s5 = DescriptorTable 0 (buffer V# at offset 0)
    //   s6 = hardware TG_SIZE (`s_and_b32 s16, s6, 0x00000fc0; v_mbcnt_lo -1, s16; v_mbcnt_hi -1, v0`)
    // Even when linked FSSM metadata from an embedded twin reports `USER_SGPR=6, TGID_X_EN=1,
    // TG_SIZE_EN=0`, the native `s6 & 0x0FC0 -> v_mbcnt_lo` proof MUST seed `s6` from
    // `wave_id_in_tg` (`>> 6u` / `<< 6u`) and NEVER mis-seed `s6` as `wg_id.x` or `0u`.
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 8, 5)); // s_mov_b32 s8, s5
    words.push(enc_sop1(0x03, 9, 128)); // s_mov_b32 s9, 0
    words.extend_from_slice(&enc_smem(0x02, 12, 4, 0x7D, 0x00, false, false)); // UAV V# s[12:15]
    words.push(enc_sop2(0x0E, 16, 6, 0xFF)); // s_and_b32 s16, s6, 0x00000fc0
    words.push(0x0000_0FC0);
    words.extend_from_slice(&enc_vop3(0x365, 0, 193, 16, 0, false, 0, 0, 0)); // v_mbcnt_lo_u32_b32 v0, -1, s16
    words.extend_from_slice(&enc_vop3(0x366, 0, 193, 256 + 0, 0, false, 0, 0, 0)); // v_mbcnt_hi_u32_b32 v0, -1, v0
    words.push(enc_vop1(0x01, 2, 128)); // v_mov_b32 v2, 0
    words.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 0, 2, 3, 0x80)); // store v2 at v0
    words.push(enc_sopp(0x01, 0));

    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let twin_rsrc2: u32 = (6 << 1) | (1 << 7); // USER_SGPR=6, TGID_X_EN=1, TG_SIZE_EN=0
    let mut opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        workgroup_size: [16, 16, 1],
        fssm_meta: Some(FssmStageMetadata {
            cs_pgm_rsrc2: Some(twin_rsrc2),
            cs_num_threads: Some([16, 16, 1]),
            ..Default::default()
        }),
        ..Default::default()
    };
    let out = translate_rdna2_to_wgsl(&bytes, &opts).expect("translate");
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    assert!(
        !out.wgsl.contains("wg_id.x"),
        "s6 proven as TG_SIZE must NOT be mis-seeded as wg_id.x:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains(">> 6u") && out.wgsl.contains("<< 6u"),
        "s6 TG_SIZE must seed wave_id_in_tg << 6 for 16x16 multi-wave v_mbcnt:\n{}",
        out.wgsl
    );
    assert_naga_wgsl_valid(&out.wgsl);

    // Also verify the `rsrc2` TG_SIZE_EN=1 path when `s6` is marked by hardware metadata.
    opts.fssm_meta = Some(FssmStageMetadata {
        cs_pgm_rsrc2: Some((6 << 1) | (1 << 10)), // USER_SGPR=6, TG_SIZE_EN=1
        cs_num_threads: Some([16, 16, 1]),
        ..Default::default()
    });
    let out_rsrc2 = translate_rdna2_to_wgsl(&bytes, &opts).expect("translate");
    assert!(out_rsrc2.naga_validated, "WGSL:\n{}", out_rsrc2.wgsl);
    assert!(out_rsrc2.wgsl.contains(">> 6u") && out_rsrc2.wgsl.contains("<< 6u"));
    assert_naga_wgsl_valid(&out_rsrc2.wgsl);
}
