//! Wave 16 reflection sidecar tests: lossless preservation, JSON round-trip, census accounting,
//! and validation of `index_chain` and `dyn_heap` dynamic binding sources vs genuine `unresolved`.

use playgta6_shaders::convert::ShaderStage;
use playgta6_shaders::rdna2_to_wgsl::{DynHeapBinding, WgslBindingInfo, WgslBindingSource};
use playgta6_shaders::reflect::{
    STAGE_REFLECTION_VERSION_V3, SidecarBuildOptions, SidecarStageInput, StageReflectionSidecar,
};

const SAMPLE_INDEX_CHAIN_JSON: &str = "{\"index_chain\": {\"version\": 1, \"heap\": \"resource\", \"cbvs\": [{\"user_sgpr\": 9, \"table_byte_offset\": 32}, {\"user_sgpr\": 8, \"table_byte_offset\": 2848}], \"ops\": [[\"const\", 20], [\"cbv\", 0], [\"const\", 48], \"mul\", [\"const\", 16], \"add\", [\"cbv\", 1], [\"const\", 5], \"shl\"]}}";

fn make_binding(
    group: u32,
    binding: u32,
    kind: &'static str,
    name: &'static str,
    view_dimension: Option<&'static str>,
    source: Option<WgslBindingSource>,
    unresolved_reason: Option<&'static str>,
) -> WgslBindingInfo {
    WgslBindingInfo {
        group,
        binding,
        kind,
        name: name.to_string(),
        view_dimension,
        sample_type: None,
        storage_format: None,
        min_binding_size_bytes: None,
        highest_vec4_offset: None,
        source,
        unresolved_reason,
    }
}

#[test]
fn sidecar_preserves_and_round_trips_index_chain_and_dyn_heap_without_counting_unresolved() {
    let ps_hash = 0x6d65_c833_6e97_bddfu64;
    let cs_hash = 0xa1d2_71a2_bc98_16dcu64;
    let ps_bindings = [
        make_binding(
            0,
            150,
            "texture_2d",
            "tex10",
            Some("2d"),
            Some(WgslBindingSource::IndexChain(SAMPLE_INDEX_CHAIN_JSON)),
            None,
        ),
        make_binding(
            0,
            151,
            "texture_2d",
            "tex11",
            Some("2d"),
            None,
            Some("dynamic_offset_unbounded"),
        ),
    ];
    let cs_bindings = [
        make_binding(
            3,
            24,
            "read-only-storage",
            "pg6_dh_meta",
            None,
            Some(WgslBindingSource::DynHeap(DynHeapBinding::Meta)),
            None,
        ),
        make_binding(
            3,
            25,
            "read-only-storage",
            "pg6_dh_arena",
            None,
            Some(WgslBindingSource::DynHeap(DynHeapBinding::Arena)),
            None,
        ),
        make_binding(
            3,
            26,
            "uniform",
            "pg6_dh_ctx",
            None,
            Some(WgslBindingSource::DynHeap(DynHeapBinding::Ctx)),
            None,
        ),
    ];

    let inputs = [
        SidecarStageInput {
            hash: ps_hash,
            stage: ShaderStage::Fragment,
            bindings: &ps_bindings,
            vertex_inputs: &[],
            vertex_input_mode: "none",
            vs_outputs: &[],
            ps_inputs: &[],
            mesh_output: None,
            rt_arena: false,
            rect_list_expanded: false,
            ro_pack: None,
            st_spill: None,
        },
        SidecarStageInput {
            hash: cs_hash,
            stage: ShaderStage::Compute,
            bindings: &cs_bindings,
            vertex_inputs: &[],
            vertex_input_mode: "none",
            vs_outputs: &[],
            ps_inputs: &[],
            mesh_output: None,
            rt_arena: false,
            rect_list_expanded: false,
            ro_pack: None,
            st_spill: None,
        },
    ];

    let sidecar = StageReflectionSidecar::build(&inputs, &SidecarBuildOptions::default());
    assert_eq!(sidecar.version, STAGE_REFLECTION_VERSION_V3);
    assert!(sidecar.validate().is_empty(), "errors: {:?}", sidecar.validate());
    // Only the genuine unresolved binding (ps b151) counts as unresolved; index_chain & dyn_heap do not.
    assert_eq!(sidecar.census.stages_with_unresolved, 1);
    assert_eq!(sidecar.census.unresolved_bindings, 1);
    assert_eq!(
        sidecar.index_chain(ps_hash, 0, 150),
        Some(SAMPLE_INDEX_CHAIN_JSON)
    );
    assert_eq!(sidecar.dyn_heap_part(cs_hash, 3, 24), Some("meta"));
    assert_eq!(sidecar.dyn_heap_part(cs_hash, 3, 25), Some("arena"));
    assert_eq!(sidecar.dyn_heap_part(cs_hash, 3, 26), Some("ctx"));

    let json = sidecar.render_json();
    assert!(json.contains("\"index_chain\":"), "{json}");
    assert!(json.contains("\"dyn_heap\": \"meta\""), "{json}");
    assert!(json.contains("\"dyn_heap\": \"arena\""), "{json}");
    assert!(json.contains("\"dyn_heap\": \"ctx\""), "{json}");
    assert!(json.contains("\"unresolved\": \"dynamic_offset_unbounded\""), "{json}");

    let reparsed = StageReflectionSidecar::parse_json(&json).expect("parse rendered sidecar");
    assert!(reparsed.validate().is_empty(), "errors: {:?}", reparsed.validate());
    assert_eq!(reparsed.census.stages_with_unresolved, 1);
    assert_eq!(reparsed.census.unresolved_bindings, 1);
    assert_eq!(
        reparsed.index_chain(ps_hash, 0, 150),
        Some(SAMPLE_INDEX_CHAIN_JSON)
    );
    assert_eq!(reparsed.dyn_heap_part(cs_hash, 3, 24), Some("meta"));
    assert_eq!(reparsed.dyn_heap_part(cs_hash, 3, 25), Some("arena"));
    assert_eq!(reparsed.dyn_heap_part(cs_hash, 3, 26), Some("ctx"));
    assert_eq!(reparsed.render_json(), json);
}

#[test]
fn sidecar_rejects_malformed_index_chain_and_dyn_heap_and_cleans_skipped_stages() {
    let bad_chain = r#"{
      "schema": "playgta6-stage-reflection",
      "version": 3,
      "stages": {
        "0x0000000000000001": {
          "stage": "fragment",
          "bindings": [
            {"group": 0, "binding": 0, "kind": "texture", "view_dimension": "2d", "source": {"index_chain": {"version": 2, "heap": "resource", "ops": []}}}
          ]
        }
      }
    }"#;
    assert!(StageReflectionSidecar::parse_json(bad_chain).is_err());

    let bad_dyn_heap_part = r#"{
      "schema": "playgta6-stage-reflection",
      "version": 3,
      "stages": {
        "0x0000000000000002": {
          "stage": "compute",
          "bindings": [
            {"group": 3, "binding": 24, "kind": "read_only_storage", "source": {"dyn_heap": "bogus"}}
          ]
        }
      }
    }"#;
    assert!(StageReflectionSidecar::parse_json(bad_dyn_heap_part).is_err());

    // Wrong binding kind for index_chain (uniform instead of texture/sampler) fails validate().
    let wrong_kind_chain = r#"{
      "schema": "playgta6-stage-reflection",
      "version": 3,
      "stages": {
        "0x0000000000000003": {
          "stage": "fragment",
          "bindings": [
            {"group": 0, "binding": 0, "kind": "uniform", "source": {"index_chain": {"version": 1, "heap": "resource", "ops": [["const", 0]]}}}
          ]
        }
      }
    }"#;
    let parsed_bad_kind = StageReflectionSidecar::parse_json(wrong_kind_chain).expect("parses syntactically");
    let errs = parsed_bad_kind.validate();
    assert!(
        errs.iter().any(|e| e.contains("index_chain") && e.contains("must be texture or sampler")),
        "expected index_chain kind error, got {errs:?}"
    );

    // A stage skipped due to an unresolved writable binding must not leak stale index_chain state.
    let skipped_hash = 0xdead_beef_0000_0004u64;
    let skipped_bindings = [
        make_binding(
            0,
            10,
            "texture_2d",
            "tex0",
            Some("2d"),
            Some(WgslBindingSource::IndexChain(SAMPLE_INDEX_CHAIN_JSON)),
            None,
        ),
        make_binding(0, 11, "storage", "uav0", None, None, Some("cfg_join_conflict")),
    ];
    let skipped_sidecar = StageReflectionSidecar::build(
        &[SidecarStageInput {
            hash: skipped_hash,
            stage: ShaderStage::Compute,
            bindings: &skipped_bindings,
            vertex_inputs: &[],
            vertex_input_mode: "none",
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
    assert!(skipped_sidecar.stages.is_empty());
    assert_eq!(skipped_sidecar.census.skipped_writable_without_source, 1);
    assert_eq!(skipped_sidecar.index_chain(skipped_hash, 0, 10), None);
}
