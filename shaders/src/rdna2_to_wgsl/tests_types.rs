//! Tests of `types.rs` (JSON shapes of the translator output and its reflection).

use super::*;

#[test]
fn write_wgsl_bindings_json_emits_unresolved_reason_only_when_source_is_none() {
    let bindings = vec![
        WgslBindingInfo {
            group: 0,
            binding: 0,
            kind: "uniform",
            name: "cb0".to_string(),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: Some(32),
            highest_vec4_offset: Some(1),
            source: Some(WgslBindingSource::Table {
                user_sgpr: 8,
                table_byte_offset: 0,
            }),
            // Even if manually populated alongside Some(source), must be omitted.
            unresolved_reason: Some("should_not_appear"),
            sample_type: None,
        },
        WgslBindingInfo {
            group: 0,
            binding: 1,
            kind: "texture_2d",
            name: "tex0".to_string(),
            view_dimension: Some("2d"),
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: None,
            unresolved_reason: Some("dynamic_offset_unbounded"),
            sample_type: None,
        },
        WgslBindingInfo {
            group: 0,
            binding: 2,
            kind: "sampler",
            name: "samp0".to_string(),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: None,
            unresolved_reason: None,
            sample_type: None,
        },
        WgslBindingInfo {
            group: 0,
            binding: 3,
            kind: "sampler",
            name: "samp1".to_string(),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: None,
            unresolved_reason: Some(""),
            sample_type: None,
        },
        WgslBindingInfo {
            group: 0,
            binding: 4,
            kind: "read-only-storage",
            name: "sbuf0".to_string(),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: None,
            unresolved_reason: Some("escape\"quote\\slash"),
            sample_type: None,
        },
    ];

    let mut out = String::new();
    write_wgsl_bindings_json(&mut out, &bindings, "  ");
    assert!(
        out.contains(
            "    {\"group\": 0, \"binding\": 0, \"kind\": \"uniform\", \"name\": \"cb0\", \"min_binding_size_bytes\": 32, \"highest_vec4_offset\": 1, \"source\": {\"user_sgpr\": 8, \"table_byte_offset\": 0}},"
        ),
        "JSON:\n{out}"
    );
    assert!(
        !out.contains("should_not_appear"),
        "resolved binding must omit unresolved_reason:\n{out}"
    );
    assert!(
        out.contains(
            "    {\"group\": 0, \"binding\": 1, \"kind\": \"texture_2d\", \"name\": \"tex0\", \"view_dimension\": \"2d\", \"unresolved_reason\": \"dynamic_offset_unbounded\"},"
        ),
        "JSON:\n{out}"
    );
    assert!(
        out.contains("    {\"group\": 0, \"binding\": 2, \"kind\": \"sampler\", \"name\": \"samp0\"},"),
        "None unresolved_reason must be omitted:\n{out}"
    );
    assert!(
        out.contains("    {\"group\": 0, \"binding\": 3, \"kind\": \"sampler\", \"name\": \"samp1\"},"),
        "empty unresolved_reason must be omitted:\n{out}"
    );
    assert!(
        out.contains(
            "    {\"group\": 0, \"binding\": 4, \"kind\": \"read-only-storage\", \"name\": \"sbuf0\", \"unresolved_reason\": \"escape\\\"quote\\\\slash\"}\n"
        ),
        "unresolved_reason must be JSON-escaped:\n{out}"
    );
}

#[test]
fn rdna2_wgsl_output_to_json_emits_ro_pack_and_st_spill_and_omits_when_none_or_empty() {
    use crate::reflect::{
        RO_PACK_BIND_GROUP, RO_PACK_BINDING, RoPackEntry, ST_SPILL_BIND_GROUP,
        ST_SPILL_BINDING, SidecarBindingKind, SidecarBindingSource, SidecarBuildOptions,
        SidecarStageInput, StSpillEntry, StageReflectionSidecar, StageRoPack, StageStSpill,
    };

    let ro_pack = StageRoPack {
        group: RO_PACK_BIND_GROUP, binding: RO_PACK_BINDING, direct: Vec::new(),
        entries: vec![RoPackEntry {
            slot: 0,
            kind: SidecarBindingKind::Uniform,
            min_binding_size_bytes: 48,
            source: SidecarBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 64,
            },
        }],
    };
    let st_spill = StageStSpill {
        group: ST_SPILL_BIND_GROUP,
        binding: ST_SPILL_BINDING,
        entries: vec![StSpillEntry {
            slot: 0,
            view_dimension: "2d",
            storage_format: WGPU_STORAGE_FORMAT_RGBA8_UNORM,
            source: Some(SidecarBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 128,
            }),
        }],
    };

    let make_output = |rp: Option<StageRoPack>,
                       sp: Option<StageStSpill>,
                       rect_list_expanded: bool| Rdna2WgslOutput {
        wgsl: "@compute @workgroup_size(64, 1, 1) fn cs_main() {}".to_string(),
        stage: ShaderStage::Compute,
        entry_point: "cs_main".to_string(),
        hash_fnv1a64: 0xabcd_ef01_2345_6789,
        translated_op_count: 5,
        unsupported_op_count: 0,
        naga_validated: true,
        bindings: vec![
            WgslBindingInfo {
                group: RO_PACK_BIND_GROUP,
                binding: RO_PACK_BINDING,
                kind: "read-only-storage",
                name: "pg6_ro_pack".to_string(),
                view_dimension: None,
                storage_format: None,
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                source: Some(WgslBindingSource::RoPack),
                unresolved_reason: None,
                sample_type: None,
            },
            WgslBindingInfo {
                group: ST_SPILL_BIND_GROUP,
                binding: ST_SPILL_BINDING,
                kind: "storage",
                name: "pg6_st_spill".to_string(),
                view_dimension: None,
                storage_format: None,
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                source: Some(WgslBindingSource::StSpill),
                unresolved_reason: None,
                sample_type: None,
            },
        ],
        vertex_inputs: Vec::new(),
        vs_outputs: Vec::new(),
        ps_inputs: Vec::new(),
        mesh_output: None,
        rt_arena: false,
        address_sources: Vec::new(),
        ro_pack: rp,
        st_spill: sp,
        sbuf_strides: None,
        dyn_heap: None,
        rt_prelude_version: None,
        bvh_ops: 0,
        raw_address: false,
        atomic64: false,
        uses_subgroups: false,
        rect_list_expanded,
        binding_summary: Rdna2BindingSummary {
            vertex_input_mode: "none".to_string(),
            ..Rdna2BindingSummary::default()
        },
        active_fragment_input_locations: Vec::new(),
        binding_pack: BindingPackStats::default(),
        ir_opt: IrOptStats::default(),
        barriers_split: 0,
        barriers_dropped: 0,
        fallback_stats: Default::default(),
    };

    // 1) Present: emits ro_pack, st_spill, and rect_list_expanded with exact fields.
    let with_both = make_output(Some(ro_pack.clone()), Some(st_spill.clone()), true);
    let json_both = with_both.to_json();
    assert!(
        json_both.contains("  \"ro_pack\": {\n    \"group\": 3,\n    \"binding\": 5,\n    \"entries\": [\n      {\"slot\": 0, \"kind\": \"uniform\", \"min_binding_size_bytes\": 48, \"source\": {\"user_sgpr\": 4, \"table_byte_offset\": 64}}\n    ]\n  },\n"),
        "missing or malformed ro_pack in translate-rdna2 JSON:\n{json_both}"
    );
    assert!(
        json_both.contains("  \"st_spill\": {\n    \"group\": 3,\n    \"binding\": 6,\n    \"entries\": [\n      {\"slot\": 0, \"view_dimension\": \"2d\", \"storage_format\": 22, \"source\": {\"user_sgpr\": 4, \"table_byte_offset\": 128}}\n    ]\n  },\n"),
        "missing or malformed st_spill in translate-rdna2 JSON:\n{json_both}"
    );
    assert!(
        json_both.contains("  \"rect_list_expanded\": true,\n"),
        "missing rect_list_expanded in translate-rdna2 JSON:\n{json_both}"
    );

    // Verify StageReflectionSidecar render_json / parse_json round-trip compatibility.
    let sidecar = StageReflectionSidecar::build(
        &[SidecarStageInput {
            hash: with_both.hash_fnv1a64,
            stage: with_both.stage,
            bindings: &with_both.bindings,
            vertex_inputs: &with_both.vertex_inputs,
            vertex_input_mode: &with_both.binding_summary.vertex_input_mode,
            vs_outputs: &with_both.vs_outputs,
            ps_inputs: &with_both.ps_inputs,
            mesh_output: with_both.mesh_output,
            rt_arena: with_both.rt_arena,
            rect_list_expanded: false,
            ro_pack: with_both.ro_pack.as_ref(),
            st_spill: with_both.st_spill.as_ref(),
        }],
        &SidecarBuildOptions::default(),
    );
    assert!(
        sidecar.validate().is_empty(),
        "sidecar errors: {:?}",
        sidecar.validate()
    );
    let reparsed = StageReflectionSidecar::parse_json(&sidecar.render_json())
        .expect("sidecar render_json must round-trip cleanly");
    assert_eq!(
        reparsed.stages[&with_both.hash_fnv1a64].ro_pack.as_ref(),
        Some(&ro_pack)
    );
    assert_eq!(
        reparsed.stages[&with_both.hash_fnv1a64].st_spill.as_ref(),
        Some(&st_spill)
    );

    // 2) None: omits stage-level ro_pack, st_spill, and rect_list_expanded.
    let mut with_none = make_output(None, None, false);
    with_none.bindings.clear();
    let json_none = with_none.to_json();
    assert!(
        !json_none.contains("\"ro_pack\""),
        "None ro_pack must be omitted:\n{json_none}"
    );
    assert!(
        !json_none.contains("\"st_spill\""),
        "None st_spill must be omitted:\n{json_none}"
    );
    assert!(
        !json_none.contains("\"rect_list_expanded\""),
        "false rect_list_expanded must be omitted:\n{json_none}"
    );

    // 3) Empty entries: omits stage-level ro_pack and st_spill.
    let mut with_empty = make_output(
        Some(StageRoPack {
            group: RO_PACK_BIND_GROUP, binding: RO_PACK_BINDING, direct: Vec::new(), entries: Vec::new(),
        }),
        Some(StageStSpill {
            group: ST_SPILL_BIND_GROUP,
            binding: ST_SPILL_BINDING,
            entries: Vec::new(),
        }),
        false,
    );
    with_empty.bindings.clear();
    let json_empty = with_empty.to_json();
    assert!(
        !json_empty.contains("\"ro_pack\""),
        "empty ro_pack must be omitted:\n{json_empty}"
    );
    assert!(
        !json_empty.contains("\"st_spill\""),
        "empty st_spill must be omitted:\n{json_empty}"
    );
}
