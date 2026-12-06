//! Integration tests for RT `address_sources` reflection, `s_load_dwordx2` non-zero table slot
//! offset attribution, and BVH `srsrc` initial user-SGPR liveness (Wave 2 / R1 Phase 2a+2b, #2419).

use std::collections::BTreeMap;

use playgta6_shaders::convert::ShaderStage;
use playgta6_shaders::rdna2_to_wgsl::{
    RT_PRELUDE_VERSION, Rdna2StageOverride, Rdna2TranslateOptions, Rdna2WgslOutput,
    RtAddressSource, RtAddressSourceKind, WgslBindingSource, translate_rdna2_to_wgsl,
};
use playgta6_shaders::reflect::{
    SidecarBuildOptions, SidecarStageInput, StageReflectionSidecar, dedup_and_sort_address_sources,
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

fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b0111_111u32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_smem(op: u8, sdata: u8, sbase: u8, soffset: u8, offset: i32) -> [u32; 2] {
    let w0 = (0b1111_01u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase & 0x3F);
    let w1 = (u32::from(soffset & 0x7F) << 25) | ((offset as u32) & 0x001F_FFFF);
    [w0, w1]
}

fn enc_mimg_bvh(op: u8, vaddr: u8, vdata: u8, srsrc: u8) -> [u32; 2] {
    let w0 = (0b111100u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (0xFu32 << 8)
        | u32::from((op >> 7) & 0x1);
    let w1 = (u32::from(srsrc & 0x1F) << 16) | (u32::from(vdata) << 8) | u32::from(vaddr);
    [w0, w1]
}

fn enc_flat_global_load(op: u8, vaddr: u8, vdst: u8, saddr: u8) -> [u32; 2] {
    // FLAT encoding: bits [31:26] = 0b110111, op [24:18], seg [15:14] = 2 (GLOBAL)
    let w0 = (0b110111u32 << 26) | (u32::from(op & 0x7F) << 18) | (2u32 << 14);
    let w1 = (u32::from(vdst) << 24) | (u32::from(saddr & 0x7F) << 16) | u32::from(vaddr);
    [w0, w1]
}

fn translate_compute(words: &[u32]) -> Rdna2WgslOutput {
    let bytes = words_to_bytes(words);
    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&bytes, &opts).expect("compute translation must succeed");
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    out
}

fn build_and_roundtrip_sidecar(out: &Rdna2WgslOutput) -> (StageReflectionSidecar, String) {
    let mut addr_map = BTreeMap::new();
    if !out.address_sources.is_empty() {
        addr_map.insert(out.hash_fnv1a64, out.address_sources.clone());
    }
    let sidecar = StageReflectionSidecar::build_with_address_sources(
        &[SidecarStageInput {
            hash: out.hash_fnv1a64,
            stage: ShaderStage::Compute,
            bindings: &out.bindings,
            vertex_inputs: &out.vertex_inputs,
            vertex_input_mode: &out.binding_summary.vertex_input_mode,
            vs_outputs: &out.vs_outputs,
            ps_inputs: &out.ps_inputs,
            mesh_output: out.mesh_output,
            rt_arena: out.rt_arena,
            rect_list_expanded: out.rect_list_expanded,
            ro_pack: out.ro_pack.as_ref(),
            st_spill: out.st_spill.as_ref(),
        }],
        &addr_map,
        &SidecarBuildOptions::default(),
    );
    let errs = sidecar.validate();
    assert!(errs.is_empty(), "sidecar validate errors: {errs:#?}");
    let json = sidecar.render_json();
    let reparsed = StageReflectionSidecar::parse_json(&json)
        .expect("sidecar render_json must round-trip cleanly");
    assert!(
        reparsed.validate().is_empty(),
        "reparsed errors: {:?}",
        reparsed.validate()
    );
    assert_eq!(reparsed.stages, sidecar.stages);
    assert_eq!(reparsed.address_sources, sidecar.address_sources);
    (reparsed, json)
}

#[test]
fn s_load_dwordx4_slot_n_feeding_bvh64_emits_tbo_and_address_sources() {
    // Compute shader:
    //   s_mov_b32 s5, 0                     ; 32-bit descriptor table pointer in s4
    //   s_load_dwordx4 s[8:11], s[4:5], 0x40 ; slot N = 2 (64 bytes)
    //   image_bvh64_intersect_ray v[16:19], v[0:11], s[8:11] ; srsrc = 2 (s[8..11])
    //   s_endpgm
    let slot_n: u32 = 2;
    let byte_off = (slot_n * 32) as i32;
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 5, 0x80)); // s_mov_b32 s5, 0 (inline 0 = 0x80)
    words.extend_from_slice(&enc_smem(0x02, 8, 2, 0x7D, byte_off)); // s_load_dwordx4 s[8:11], s[4:5], 64
    words.extend_from_slice(&enc_mimg_bvh(0xE7, 0, 16, 2)); // image_bvh64_intersect_ray
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let out = translate_compute(&words);
    assert!(out.rt_arena);
    assert_eq!(out.rt_prelude_version, Some(RT_PRELUDE_VERSION));
    assert_eq!(out.bvh_ops, 1);

    let cbv = out
        .bindings
        .iter()
        .find(|b| b.kind == "uniform")
        .expect("expected uniform CBV binding for s_load_dwordx4");
    assert_eq!(
        cbv.source,
        Some(WgslBindingSource::RootDescriptor {
            user_sgpr: 4,
            table_byte_offset: Some(slot_n * 32),
        }),
        "expected table_byte_offset == N * 32 on s_load_dwordx4 slot N > 0"
    );

    assert_eq!(
        out.address_sources,
        vec![RtAddressSource::user_data(4, true)],
        "expected bvh_root user_data source on user_sgpr 4"
    );

    let out_json = out.to_json();
    assert!(
        out_json.contains("\"address_sources\""),
        "translate JSON must emit address_sources:\n{out_json}"
    );
    assert!(
        out_json.contains("{\"kind\": \"user_data\", \"index\": 4, \"bvh_root\": true}"),
        "translate JSON must match stage_reflection.cpp wire schema:\n{out_json}"
    );

    let (reparsed, sidecar_json) = build_and_roundtrip_sidecar(&out);
    assert!(
        sidecar_json.contains("\"address_sources\""),
        "sidecar JSON must include address_sources:\n{sidecar_json}"
    );
    assert_eq!(
        reparsed.stage_address_sources(out.hash_fnv1a64),
        &[RtAddressSource::user_data(4, true)]
    );
}

#[test]
fn s_load_dwordx2_slot_n_feeding_global_load_dwordx4_preserves_slot_offset() {
    // Compute shader:
    //   s_mov_b32 s5, 0                     ; 32-bit descriptor table pointer in s4
    //   s_load_dwordx2 s[8:9], s[4:5], 0x60 ; slot N = 3 (96 bytes), 64-bit TLAS/buffer VA
    //   global_load_dwordx4 v[0:3], v4, s[8:9] ; FLAT seg=2, op=0x0F, saddr = 8
    //   s_endpgm
    let slot_n: u32 = 3;
    let byte_off = (slot_n * 32) as i32;
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 5, 0x80)); // s_mov_b32 s5, 0
    words.extend_from_slice(&enc_smem(0x01, 8, 2, 0x7D, byte_off)); // s_load_dwordx2 s[8:9], s[4:5], 96
    words.extend_from_slice(&enc_flat_global_load(0x0F, 4, 0, 8)); // global_load_dwordx4 v[0:3], v4, s[8:9]
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let out = translate_compute(&words);
    assert!(out.rt_arena);
    assert!(out.raw_address);

    let cbv = out
        .bindings
        .iter()
        .find(|b| b.kind == "uniform")
        .expect("expected uniform CBV binding for s_load_dwordx2");
    assert_eq!(
        cbv.source,
        Some(WgslBindingSource::RootDescriptor {
            user_sgpr: 4,
            table_byte_offset: Some(slot_n * 32),
        }),
        "s_load_dwordx2 from slot N > 0 must emit table_byte_offset == N * 32 (not None/slot 0)"
    );

    assert_eq!(
        out.address_sources,
        vec![RtAddressSource::user_data(4, false)]
    );

    let (reparsed, sidecar_json) = build_and_roundtrip_sidecar(&out);
    assert!(
        sidecar_json.contains("{\"kind\": \"user_data\", \"index\": 4}"),
        "sidecar JSON:\n{sidecar_json}"
    );
    assert_eq!(
        reparsed.stage_address_sources(out.hash_fnv1a64),
        &[RtAddressSource::user_data(4, false)]
    );
}

#[test]
fn bvh_direct_user_sgpr_srsrc_stays_live_and_emits_single_user_data_source() {
    // Compute shader passing initial user SGPRs s[4:7] directly as BVH srsrc (srsrc = 1),
    // including the in-place synthesized variant where s6/s7 are overwritten before the op.
    // Verifies `:556` BVH srsrc liveness keeps s[4:7] (or s[4:5]) live-on-entry and emits
    // only user_sgpr 4 (never 5/6/7).
    let mut words = Vec::new();
    words.extend_from_slice(&enc_mimg_bvh(0xE7, 0, 16, 1)); // image_bvh64_intersect_ray ..., s[4:7]
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let out = translate_compute(&words);
    assert!(out.rt_arena);
    assert_eq!(out.bvh_ops, 1);
    assert!(out.wgsl.contains("pg6_bvh_intersect("), "WGSL:\n{}", out.wgsl);
    assert_eq!(
        out.address_sources,
        vec![RtAddressSource::user_data(4, true)]
    );
    let (reparsed, _) = build_and_roundtrip_sidecar(&out);
    assert_eq!(
        reparsed.stage_address_sources(out.hash_fnv1a64),
        &[RtAddressSource::user_data(4, true)]
    );

    // In-place synthesized BVH descriptor: words 2/3 written with constants while s[4:5] stay live.
    let mut synth_words = Vec::new();
    synth_words.push(enc_sop1(0x03, 6, 0x80)); // s_mov_b32 s6, 0
    synth_words.push(enc_sop1(0x03, 7, 0x80)); // s_mov_b32 s7, 0
    synth_words.extend_from_slice(&enc_mimg_bvh(0xE6, 0, 16, 1)); // image_bvh_intersect_ray ..., s[4:7]
    synth_words.push(enc_sopp(0x01, 0)); // s_endpgm

    let synth_out = translate_compute(&synth_words);
    assert!(synth_out.rt_arena);
    assert_eq!(synth_out.bvh_ops, 1);
    assert_eq!(
        synth_out.address_sources,
        vec![RtAddressSource::user_data(4, true)]
    );
}

#[test]
fn bvh64_base_zero_srsrc_traces_tlas_va_through_node_vgpr_and_dedups_flat_load() {
    // Compute shader:
    //   s_mov_b32 s5, 0
    //   s_load_dwordx2 s[8:9], s[4:5], 0x20    ; TLAS VA from slot 1 of table s4
    //   global_load_dwordx4 v[20:23], v12, s[8:9] ; non-BVH global load on same user_sgpr 4
    //   s_lshr_b64 s[10:11], s[8:9], 3         ; address >> 3 node pointer
    //   v_mov_b32 v0, s10
    //   v_mov_b32 v1, s11
    //   s_mov_b32 s12, 0                       ; base-0 synthetic BVH descriptor s[12:15]
    //   s_mov_b32 s13, 0
    //   s_mov_b32 s14, 0
    //   s_mov_b32 s15, 0
    //   image_bvh64_intersect_ray v[16:19], v[0:11], s[12:15] ; srsrc = 3
    //   s_endpgm
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 5, 0x80)); // s_mov_b32 s5, 0
    words.extend_from_slice(&enc_smem(0x01, 8, 2, 0x7D, 32)); // s_load_dwordx2 s[8:9], s[4:5], 32
    words.extend_from_slice(&enc_flat_global_load(0x0F, 12, 20, 8)); // global_load_dwordx4
    words.push(enc_sop2(0x21, 10, 8, 0x83)); // s_lshr_b64 s[10:11], s[8:9], 3 (inline 3 = 0x83)
    words.push(enc_vop1(0x01, 0, 10)); // v_mov_b32 v0, s10
    words.push(enc_vop1(0x01, 1, 11)); // v_mov_b32 v1, s11
    words.push(enc_sop1(0x03, 12, 0x80)); // s_mov_b32 s12, 0
    words.push(enc_sop1(0x03, 13, 0x80)); // s_mov_b32 s13, 0
    words.push(enc_sop1(0x03, 14, 0x80)); // s_mov_b32 s14, 0
    words.push(enc_sop1(0x03, 15, 0x80)); // s_mov_b32 s15, 0
    words.extend_from_slice(&enc_mimg_bvh(0xE7, 0, 16, 3)); // image_bvh64_intersect_ray
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let out = translate_compute(&words);
    assert!(out.rt_arena);
    assert_eq!(out.bvh_ops, 1);
    assert!(out.raw_address);
    // Dedup merges (user_data 4, bvh_root=false) and (user_data 4, bvh_root=true) into bvh_root=true.
    assert_eq!(
        out.address_sources,
        vec![RtAddressSource::user_data(4, true)]
    );
}

#[test]
fn non_rt_stage_omits_address_sources_byte_identically() {
    // Plain non-RT compute shader: s_load_dword s8, s[4:5], 0; v_mov_b32 v0, s8; s_endpgm
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 5, 0x80)); // s_mov_b32 s5, 0
    words.extend_from_slice(&enc_smem(0x00, 8, 2, 0x7D, 0)); // s_load_dword s8, s[4:5], 0
    words.push(enc_vop1(0x01, 0, 8)); // v_mov_b32 v0, s8
    words.push(enc_sopp(0x01, 0)); // s_endpgm

    let out = translate_compute(&words);
    assert!(!out.rt_arena);
    assert!(out.address_sources.is_empty());

    let out_json = out.to_json();
    assert!(
        !out_json.contains("address_sources"),
        "non-RT translate JSON must omit address_sources:\n{out_json}"
    );

    let plain = StageReflectionSidecar::build(
        &[SidecarStageInput {
            hash: out.hash_fnv1a64,
            stage: ShaderStage::Compute,
            bindings: &out.bindings,
            vertex_inputs: &out.vertex_inputs,
            vertex_input_mode: &out.binding_summary.vertex_input_mode,
            vs_outputs: &out.vs_outputs,
            ps_inputs: &out.ps_inputs,
            mesh_output: out.mesh_output,
            rt_arena: out.rt_arena,
            rect_list_expanded: out.rect_list_expanded,
            ro_pack: out.ro_pack.as_ref(),
            st_spill: out.st_spill.as_ref(),
        }],
        &SidecarBuildOptions::default(),
    );
    let (roundtripped, with_map_json) = build_and_roundtrip_sidecar(&out);
    assert_eq!(plain.render_json(), with_map_json);
    assert!(!with_map_json.contains("address_sources"));
    assert!(roundtripped.stage_address_sources(out.hash_fnv1a64).is_empty());
}

#[test]
fn sidecar_address_sources_schema_roundtrips_all_kinds_and_rejects_malformed() {
    let mut sources = vec![
        RtAddressSource::user_data(4, false),
        RtAddressSource::user_data(4, true),
        RtAddressSource::root_param(3, 4096, false),
        RtAddressSource::root_constants(0, 2, true),
    ];
    dedup_and_sort_address_sources(&mut sources);
    assert_eq!(
        sources,
        vec![
            RtAddressSource {
                kind: RtAddressSourceKind::RootParam,
                index: 3,
                dword: 0,
                extent: 4096,
                bvh_root: false,
            },
            RtAddressSource {
                kind: RtAddressSourceKind::RootConstants,
                index: 0,
                dword: 2,
                extent: 1,
                bvh_root: true,
            },
            RtAddressSource {
                kind: RtAddressSourceKind::UserData,
                index: 4,
                dword: 0,
                extent: 1,
                bvh_root: true,
            },
        ]
    );

    let doc = r#"{
  "schema": "playgta6-stage-reflection",
  "version": 1,
  "stages": {
    "0x000000000000007b": {
      "stage": "compute",
      "bindings": [],
      "rt_arena": true,
      "address_sources": [
        {"kind": "root_param", "index": 3, "extent": 4096},
        {"kind": "root_constants", "index": 0, "dword": 2, "bvh_root": true},
        {"kind": "user_data", "index": 4, "bvh_root": true}
      ]
    }
  }
}"#;
    let parsed = StageReflectionSidecar::parse_json(doc).expect("valid sidecar must parse");
    assert!(parsed.validate().is_empty());
    assert_eq!(parsed.stage_address_sources(0x7b), sources.as_slice());

    let reserialized = parsed.render_json();
    let reparsed = StageReflectionSidecar::parse_json(&reserialized).expect("reparse");
    assert_eq!(reparsed, parsed);

    let bad_kind = r#"{
  "schema": "playgta6-stage-reflection",
  "version": 1,
  "stages": {
    "0x000000000000007b": {
      "stage": "compute",
      "bindings": [],
      "address_sources": [{"kind": "bogus", "index": 1}]
    }
  }
}"#;
    assert!(StageReflectionSidecar::parse_json(bad_kind).is_err());
}
