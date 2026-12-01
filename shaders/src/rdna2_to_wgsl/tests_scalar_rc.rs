//! Unit tests for vertex `@builtin(instance_index)` (`v3`) seeding and scalar-read console
//! user-data SGPR -> `WgslBindingSource::RootConstants` uniform-buffer reflection (`#663`).

use super::alu_cfg::{branch_simm, enc_sopc, enc_sopk, translate_as};
use super::*;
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
        out.wgsl.contains("if ") && out.wgsl.contains("else"),
        "both branch arms of `s_cmp_lg_i32 s10, 0` must be preserved:\n{}",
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
