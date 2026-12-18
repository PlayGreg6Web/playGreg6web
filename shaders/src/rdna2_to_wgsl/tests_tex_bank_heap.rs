//! Unit tests for standard WebGPU 1.0 bindless Texture/Sampler Bank lowering (`tex_bank_heap.rs`).

use crate::convert::ShaderStage;
use crate::reflect::{
    SidecarBinding, SidecarBindingKind, SidecarBindingSource, SidecarBuildOptions,
    SidecarStageInput, StageReflectionSidecar, TexBankKind,
};

use super::tex_bank_heap::allocate_adaptive_k;
use super::types::{MrtOutputType, Rdna2StageOverride, Rdna2TranslateOptions, WgslBindingSource};
use super::wgsl_emit::translate_rdna2_to_wgsl;

fn push_u32(buf: &mut Vec<u8>, w: u32) {
    buf.extend_from_slice(&w.to_le_bytes());
}

fn push_sop2(buf: &mut Vec<u8>, op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) {
    let w = (0b10u32 << 30)
        | (u32::from(op) << 23)
        | (u32::from(sdst) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0);
    push_u32(buf, w);
}

fn push_vop1(buf: &mut Vec<u8>, op: u8, vdst: u8, src0: u16) {
    let w = (0b0111_111u32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op) << 9)
        | u32::from(src0 & 0x1FF);
    push_u32(buf, w);
}

fn push_v_readfirstlane(buf: &mut Vec<u8>, sdst: u8, vsrc: u8) {
    // VOP1 op 0x02 = v_readfirstlane_b32; src0 = 256 + vsrc.
    push_vop1(buf, 0x02, sdst, 256 + u16::from(vsrc));
}

fn push_s_load_dwordx4_imm(buf: &mut Vec<u8>, sdata: u8, sbase_pair: u8, offset: u32) {
    let w0 = (0b1111_01u32 << 26)
        | (0x02u32 << 18)
        | (u32::from(sdata) << 6)
        | u32::from(sbase_pair);
    let w1 = (0x7Du32 << 25) | (offset & 0x001F_FFFF);
    push_u32(buf, w0);
    push_u32(buf, w1);
}

fn push_s_load_dwordx4_soff(buf: &mut Vec<u8>, sdata: u8, sbase_pair: u8, soffset: u8) {
    let w0 = (0b1111_01u32 << 26)
        | (0x02u32 << 18)
        | (u32::from(sdata) << 6)
        | u32::from(sbase_pair);
    let w1 = u32::from(soffset) << 25;
    push_u32(buf, w0);
    push_u32(buf, w1);
}

fn push_s_load_dwordx8_soff(buf: &mut Vec<u8>, sdata: u8, sbase_pair: u8, soffset: u8) {
    let w0 = (0b1111_01u32 << 26)
        | (0x03u32 << 18)
        | (u32::from(sdata) << 6)
        | u32::from(sbase_pair);
    let w1 = u32::from(soffset) << 25;
    push_u32(buf, w0);
    push_u32(buf, w1);
}

fn push_mimg(
    buf: &mut Vec<u8>,
    op: u8,
    dmask: u8,
    dim: u8,
    vdata: u8,
    vaddr: u8,
    srsrc_grp: u8,
    ssamp_grp: u8,
) {
    let w0 = (0b1111_00u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3);
    let w1 = (u32::from(ssamp_grp) << 21)
        | (u32::from(srsrc_grp) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    push_u32(buf, w0);
    push_u32(buf, w1);
}

fn push_exp_mrt0_done(buf: &mut Vec<u8>, v0: u8, v1: u8, v2: u8, v3: u8) {
    let w0 = (0b1111_10u32 << 26) | (1u32 << 11) | 0xFu32;
    let w1 = u32::from(v0)
        | (u32::from(v1) << 8)
        | (u32::from(v2) << 16)
        | (u32::from(v3) << 24);
    push_u32(buf, w0);
    push_u32(buf, w1);
}

fn push_endpgm(buf: &mut Vec<u8>) {
    push_u32(buf, 0xBF81_0000);
}

fn frag_opts() -> Rdna2TranslateOptions {
    Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Pixel,
        ..Rdna2TranslateOptions::default()
    }
}

fn assert_wgsl_roundtrips(wgsl: &str) {
    let parsed = naga::front::wgsl::parse_str(wgsl)
        .unwrap_or_else(|e| panic!("WGSL failed Naga parse:\n{}\n---\n{wgsl}", e.emit_to_string(wgsl)));
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::CUBE_ARRAY_TEXTURES,
    );
    validator
        .validate(&parsed)
        .unwrap_or_else(|e| panic!("Parsed WGSL failed Naga validation: {e:?}\n---\n{wgsl}"));
}

#[test]
fn tex_bank_2d_fragment_sample_and_level_emits_lut_and_32_slots() {
    let mut code = Vec::new();
    // Load static sampler S# from table s[8:9] + 0 into s[20:23] (ssamp = 5).
    push_s_load_dwordx4_imm(&mut code, 20, 4, 0);
    // Per-lane heap index from v0 -> s10 -> s11 = s10 << 5 -> T# s[16:23]? Use s[24:31] (srsrc = 6).
    push_v_readfirstlane(&mut code, 10, 0);
    // SOP2 op 0x1E = s_lshl_b32; inline int 5 = 0x85.
    push_sop2(&mut code, 0x1E, 11, 10, 0x85);
    push_s_load_dwordx8_soff(&mut code, 24, 3, 11); // s[6:7] = heap base
    // Implicit-LOD image_sample (0x20, dim=1 2D) -> v[4:7], and explicit-LOD image_sample_l (0x24) -> v[8:11].
    push_mimg(&mut code, 0x20, 0xF, 1, 4, 0, 6, 5);
    push_mimg(&mut code, 0x24, 0xF, 1, 8, 0, 6, 5);
    // Combine outputs so both samples stay live.
    push_exp_mrt0_done(&mut code, 4, 5, 8, 9);
    push_endpgm(&mut code);

    let out = translate_rdna2_to_wgsl(&code, &frag_opts()).expect("translate 2D bank");
    assert!(out.naga_validated);
    assert_wgsl_roundtrips(&out.wgsl);

    // Zero lane_indexed bindings may remain.
    assert!(
        !out.bindings.iter().any(|b| matches!(
            b.source,
            Some(
                WgslBindingSource::LaneIndexedResourceHeap(_)
                    | WgslBindingSource::LaneIndexedResourceHeapWithCbvOffset { .. }
            )
        )),
        "lane_indexed_resource_heap must be eliminated: {:?}",
        out.bindings
    );

    let luts: Vec<_> = out
        .bindings
        .iter()
        .filter(|b| b.source == Some(WgslBindingSource::TexBankLut(TexBankKind::Tex2d)))
        .collect();
    assert_eq!(luts.len(), 1, "expected 1 Tex2d LUT: {:?}", out.bindings);
    assert_eq!(luts[0].name, "pg6_tex2d_lut");
    assert_eq!(luts[0].kind, "read-only-storage");
    assert_eq!(luts[0].min_binding_size_bytes, Some(4));

    let slots: Vec<u32> = out
        .bindings
        .iter()
        .filter_map(|b| match b.source {
            Some(WgslBindingSource::TexBankSlot {
                kind: TexBankKind::Tex2d,
                slot,
            }) => {
                assert_eq!(b.kind, "texture_2d");
                assert_eq!(b.view_dimension, Some("2d"));
                Some(slot)
            }
            _ => None,
        })
        .collect();
    assert_eq!(slots, (0..16u32).collect::<Vec<_>>());

    // Compact helpers emitted (SampleGrad for implicit LOD + SampleLevel for explicit LOD).
    assert!(out.wgsl.contains("fn pg6_tb_2d_sg("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("fn pg6_tb_2d_sl("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("textureSampleGrad("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("textureSampleLevel("), "WGSL:\n{}", out.wgsl);

    // Sidecar JSON serialization + roundtrip + validation.
    let sidecar = StageReflectionSidecar::build(
        &[SidecarStageInput {
            hash: 0x1111_2222_3333_4444,
            stage: ShaderStage::Fragment,
            bindings: &out.bindings,
            vertex_inputs: &[],
            vertex_input_mode: "none",
            vs_outputs: &[],
            ps_inputs: &[],
            rt_arena: false,
            rect_list_expanded: false,
            mesh_output: None,
            ro_pack: None,
            st_spill: None,
        }],
        &SidecarBuildOptions::default(),
    );
    let json = sidecar.render_json();
    assert!(json.contains("\"tex_bank_lut\": \"2d\""), "JSON:\n{json}");
    assert!(
        json.contains("\"tex_bank_slot\": {\"kind\": \"2d\", \"slot\": 0}"),
        "JSON:\n{json}"
    );
    assert!(
        json.contains("\"tex_bank_slot\": {\"kind\": \"2d\", \"slot\": 15}"),
        "JSON:\n{json}"
    );
    let parsed = StageReflectionSidecar::parse_json(&json).expect("parse sidecar JSON");
    assert!(parsed.validate().is_empty(), "validate errors: {:?}", parsed.validate());
}

#[test]
fn tex_bank_2d_array_and_depth_2d_array_shadow_split() {
    let mut code = Vec::new();
    // Normal sampler s[20:23] (ssamp=5) and comparison sampler s[24:27] (ssamp=6).
    push_s_load_dwordx4_imm(&mut code, 20, 4, 0);
    push_s_load_dwordx4_imm(&mut code, 24, 4, 32);
    // Lane-indexed T# into s[32:39] (srsrc=8).
    push_v_readfirstlane(&mut code, 10, 0);
    push_sop2(&mut code, 0x1E, 11, 10, 0x85);
    push_s_load_dwordx8_soff(&mut code, 32, 3, 11);
    // dim=5 (2DArray): normal image_sample_l (0x24) AND shadow compare image_sample_c (0x28).
    push_mimg(&mut code, 0x24, 0xF, 5, 4, 0, 8, 5);
    push_mimg(&mut code, 0x28, 0x1, 5, 8, 0, 8, 6);
    push_exp_mrt0_done(&mut code, 4, 5, 6, 8);
    push_endpgm(&mut code);

    let out = translate_rdna2_to_wgsl(&code, &frag_opts()).expect("translate 2da + depth2da");
    assert!(out.naga_validated);
    assert_wgsl_roundtrips(&out.wgsl);
    assert!(
        !out.bindings.iter().any(|b| matches!(
            b.source,
            Some(WgslBindingSource::LaneIndexedResourceHeap(_))
        )),
        "no lane_indexed bindings may remain: {:?}",
        out.bindings
    );

    assert!(out.bindings.iter().any(|b| {
        b.source == Some(WgslBindingSource::TexBankLut(TexBankKind::Tex2dArray))
            && b.name == "pg6_tex2da_lut"
    }));
    assert!(out.bindings.iter().any(|b| {
        b.source == Some(WgslBindingSource::TexBankLut(TexBankKind::Depth2dArray))
            && b.name == "pg6_depth2da_lut"
    }));
    let n_2da = out
        .bindings
        .iter()
        .filter(|b| {
            matches!(
                b.source,
                Some(WgslBindingSource::TexBankSlot {
                    kind: TexBankKind::Tex2dArray,
                    ..
                })
            )
        })
        .count();
    let n_d2da = out
        .bindings
        .iter()
        .filter(|b| {
            matches!(
                b.source,
                Some(WgslBindingSource::TexBankSlot {
                    kind: TexBankKind::Depth2dArray,
                    ..
                })
            ) && b.sample_type == Some("depth")
        })
        .count();
    assert_eq!(n_2da, 8);
    assert_eq!(n_d2da, 8);
    assert!(out.wgsl.contains("textureSampleCompare("), "WGSL:\n{}", out.wgsl);
}

#[test]
fn tex_bank_both_texture_and_sampler_uses_o_kt_plus_ks_helpers() {
    let mut code = Vec::new();
    // Lane-indexed T# (shift 5, s_load_dwordx8) into s[24:31] (srsrc = 6).
    push_v_readfirstlane(&mut code, 10, 0);
    push_sop2(&mut code, 0x1E, 11, 10, 0x85);
    push_s_load_dwordx8_soff(&mut code, 24, 3, 11);
    // Lane-indexed S# (shift 4, s_load_dwordx4) into s[20:23] (ssamp = 5).
    push_v_readfirstlane(&mut code, 12, 1);
    push_sop2(&mut code, 0x1E, 13, 12, 0x84); // inline int 4 = 0x84
    push_s_load_dwordx4_soff(&mut code, 20, 4, 13);
    // Sample with BOTH banked texture and banked sampler.
    push_mimg(&mut code, 0x24, 0xF, 1, 4, 0, 6, 5);
    push_exp_mrt0_done(&mut code, 4, 5, 6, 7);
    push_endpgm(&mut code);

    let out = translate_rdna2_to_wgsl(&code, &frag_opts()).expect("translate both banked");
    assert!(out.naga_validated);
    assert_wgsl_roundtrips(&out.wgsl);
    assert!(!out.bindings.iter().any(|b| matches!(
        b.source,
        Some(
            WgslBindingSource::LaneIndexedResourceHeap(_)
                | WgslBindingSource::LaneIndexedSamplerHeap(_)
        )
    )));
    assert!(out.bindings.iter().any(|b| {
        b.source == Some(WgslBindingSource::TexBankLut(TexBankKind::Tex2d))
    }));
    assert!(out.bindings.iter().any(|b| {
        b.source == Some(WgslBindingSource::TexBankLut(TexBankKind::Sampler))
            && b.name == "pg6_samp_lut"
    }));
    let n_samp_slots = out
        .bindings
        .iter()
        .filter(|b| {
            matches!(
                b.source,
                Some(WgslBindingSource::TexBankSlot {
                    kind: TexBankKind::Sampler,
                    ..
                })
            )
        })
        .count();
    assert_eq!(n_samp_slots, 4);
    // Two-level O(K_t + K_s) composition: outer sampler helper calls inner texture helper!
    assert!(out.wgsl.contains("fn pg6_tb_both_2d_s_sl("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("fn pg6_tb_2d_sl("), "WGSL:\n{}", out.wgsl);
    // Must stay compact (no 32 x 8 = 256 explosion).
    assert!(
        out.wgsl.len() < 20_000,
        "BOTH-banked WGSL must stay compact, got {} bytes",
        out.wgsl.len()
    );
}

#[test]
fn tex_bank_adaptive_k_respects_stage_limits() {
    // Full headroom defaults (sized for Dawn D3D12 48 sampled-textures/stage limit).
    let k1 = allocate_adaptive_k(&[TexBankKind::Tex2d], 48);
    assert_eq!(k1[&TexBankKind::Tex2d], 16);
    let k2 = allocate_adaptive_k(&[TexBankKind::Tex2dArray, TexBankKind::Depth2dArray], 48);
    assert_eq!(k2[&TexBankKind::Tex2dArray], 8);
    assert_eq!(k2[&TexBankKind::Depth2dArray], 8);
    let k3 = allocate_adaptive_k(&[TexBankKind::Sampler], 16);
    assert_eq!(k3[&TexBankKind::Sampler], 4);

    // 38 existing textures -> avail = 10 -> Tex2d capped to 10 (38 + 10 == 48).
    let tight_tex = allocate_adaptive_k(&[TexBankKind::Tex2d], 10);
    assert_eq!(tight_tex[&TexBankKind::Tex2d], 10);

    // 14 existing samplers -> avail = 2 -> Sampler capped to 2 (14 + 2 == 16).
    let tight_samp = allocate_adaptive_k(&[TexBankKind::Sampler], 2);
    assert_eq!(tight_samp[&TexBankKind::Sampler], 2);

    // Two texture banks sharing 12 slots -> 6 + 6 == 12.
    let split = allocate_adaptive_k(&[TexBankKind::Tex2d, TexBankKind::Tex2dArray], 12);
    assert_eq!(split.values().sum::<usize>(), 12);
    assert_eq!(split[&TexBankKind::Tex2d], 6);
    assert_eq!(split[&TexBankKind::Tex2dArray], 6);

    // Zero headroom -> empty (never overflows).
    assert!(allocate_adaptive_k(&[TexBankKind::Sampler], 0).is_empty());
}

#[test]
fn tex_bank_image_load_resinfo_and_skips_cube_and_int() {
    // 1. image_load + image_get_resinfo on banked 2D texture.
    let mut code = Vec::new();
    push_v_readfirstlane(&mut code, 10, 0);
    push_sop2(&mut code, 0x1E, 11, 10, 0x85);
    push_s_load_dwordx8_soff(&mut code, 24, 3, 11);
    push_mimg(&mut code, 0x00, 0xF, 1, 4, 0, 6, 0); // image_load
    push_mimg(&mut code, 0x0E, 0xF, 1, 8, 0, 6, 0); // image_get_resinfo
    push_exp_mrt0_done(&mut code, 4, 5, 8, 9);
    push_endpgm(&mut code);

    let out = translate_rdna2_to_wgsl(&code, &frag_opts()).expect("translate load+resinfo");
    assert!(out.naga_validated);
    assert_wgsl_roundtrips(&out.wgsl);
    assert!(out.wgsl.contains("fn pg6_tb_2d_ld("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("fn pg6_tb_2d_dims("), "WGSL:\n{}", out.wgsl);
    assert!(!out.bindings.iter().any(|b| matches!(
        b.source,
        Some(WgslBindingSource::LaneIndexedResourceHeap(_))
    )));

    // 2. Integer-hinted lane_indexed 2D texture must NOT be banked.
    let mut int_opts = frag_opts();
    int_opts.ps_mrt_types.insert(0, MrtOutputType::Uint);
    int_opts.tex_component_types_by_source.insert(
        WgslBindingSource::LaneIndexedResourceHeap(super::types::LaneIndexedHeapSource {
            max_count: 64,
            shift: 5,
            stride: 32,
            window_base: None,
        }),
        MrtOutputType::Uint,
    );
    let out_int = translate_rdna2_to_wgsl(&code, &int_opts).expect("translate int skip");
    assert!(out_int.naga_validated);
    assert!(!out_int.bindings.iter().any(|b| matches!(
        b.source,
        Some(WgslBindingSource::TexBankLut(_))
    )));

    // 3. Lane-indexed Cube texture must remain on `cube_array_heap` (`pg6_cube_lut`), untouched.
    let mut cube_code = Vec::new();
    push_s_load_dwordx4_imm(&mut cube_code, 20, 4, 0);
    push_v_readfirstlane(&mut cube_code, 10, 0);
    push_sop2(&mut cube_code, 0x1E, 11, 10, 0x85);
    push_s_load_dwordx8_soff(&mut cube_code, 24, 3, 11);
    push_mimg(&mut cube_code, 0x24, 0xF, 3, 4, 0, 6, 5); // dim=3 (Cube)
    push_exp_mrt0_done(&mut cube_code, 4, 5, 6, 7);
    push_endpgm(&mut cube_code);

    let out_cube = translate_rdna2_to_wgsl(&cube_code, &frag_opts()).expect("translate cube");
    assert!(out_cube.naga_validated);
    assert!(out_cube
        .bindings
        .iter()
        .any(|b| b.source == Some(WgslBindingSource::CubeArrayLut)));
    assert!(!out_cube
        .bindings
        .iter()
        .any(|b| matches!(b.source, Some(WgslBindingSource::TexBankLut(_)))));
}

#[test]
fn tex_bank_sidecar_json_all_six_kinds_and_ubo_lut_validation() {
    let mut sidecar_bindings = Vec::new();
    let mut b_idx = 128u32;
    let specs: &[(TexBankKind, SidecarBindingKind, SidecarBindingKind, Option<&'static str>, Option<&'static str>)] = &[
        (TexBankKind::Tex2d, SidecarBindingKind::ReadOnlyStorage, SidecarBindingKind::Texture, Some("2d"), None),
        (TexBankKind::Tex2dArray, SidecarBindingKind::Uniform, SidecarBindingKind::Texture, Some("2d-array"), Some("unfilterable-float")),
        (TexBankKind::Depth2dArray, SidecarBindingKind::Uniform, SidecarBindingKind::Texture, Some("2d-array"), Some("depth")),
        (TexBankKind::CubeArray, SidecarBindingKind::Uniform, SidecarBindingKind::Texture, Some("cube-array"), None),
        (TexBankKind::Sampler, SidecarBindingKind::ReadOnlyStorage, SidecarBindingKind::Sampler, None, None),
        (TexBankKind::ComparisonSampler, SidecarBindingKind::Uniform, SidecarBindingKind::ComparisonSampler, None, None),
    ];
    for &(kind, lut_kind, bkind, vdim, stype) in specs {
        sidecar_bindings.push(SidecarBinding {
            group: 0,
            binding: b_idx,
            kind: lut_kind,
            source: SidecarBindingSource::TexBankLut(kind),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: Some(if lut_kind == SidecarBindingKind::Uniform {
                if kind.is_sampler() { 8192 } else { 65536 }
            } else {
                4
            }),
            sample_type: None,
            multisampled: false,
        });
        b_idx += 1;
        sidecar_bindings.push(SidecarBinding {
            group: 0,
            binding: b_idx,
            kind: bkind,
            source: SidecarBindingSource::TexBankSlot { kind, slot: 0 },
            view_dimension: vdim,
            storage_format: None,
            min_binding_size_bytes: None,
            sample_type: stype,
            multisampled: false,
        });
        b_idx += 1;
    }

    let mut sidecar = StageReflectionSidecar::build(&[], &SidecarBuildOptions::default());
    sidecar.stages.insert(
        0xDEAD_BEEF_CAFE_BABEu64,
        crate::reflect::SidecarStageEntry {
            hash: 0xDEAD_BEEF_CAFE_BABEu64,
            stage: ShaderStage::Fragment,
            bindings: sidecar_bindings,
            vertex_inputs: Vec::new(),
            vs_outputs: Vec::new(),
            ps_inputs: Vec::new(),
            rt_arena: false,
            rect_list_expanded: false,
            mesh_output: None,
            ro_pack: None,
            st_spill: None,
            sbuf_strides: None,
        },
    );
    assert!(sidecar.validate().is_empty(), "errors: {:?}", sidecar.validate());
    let json = sidecar.render_json();
    for tag in ["2d", "2d-array", "depth-2d-array", "cube-array", "sampler", "comparison-sampler"] {
        assert!(json.contains(&format!("\"tex_bank_lut\": \"{tag}\"")), "missing LUT {tag}");
        assert!(
            json.contains(&format!("\"tex_bank_slot\": {{\"kind\": \"{tag}\", \"slot\": 0}}")),
            "missing slot {tag}"
        );
    }
    let parsed = StageReflectionSidecar::parse_json(&json).expect("roundtrip parse");
    assert!(parsed.validate().is_empty(), "parsed errors: {:?}", parsed.validate());
    assert_eq!(parsed.stages[&0xDEAD_BEEF_CAFE_BABEu64].bindings.len(), 12);

    // Negative validation: sampler slot >= 16 must fail validation.
    let mut bad = parsed;
    bad.stages
        .get_mut(&0xDEAD_BEEF_CAFE_BABEu64)
        .unwrap()
        .bindings[9]
        .source = SidecarBindingSource::TexBankSlot {
        kind: TexBankKind::Sampler,
        slot: 16,
    };
    assert!(!bad.validate().is_empty());
}

#[test]
fn tex_bank_sampler_caps_k_to_4_when_12_existing_samplers_present() {
    let mut code = Vec::new();
    // 1 static 2D texture T# in s[16:23] (srsrc = 4) from table s[8:9] + 0.
    // Use s_load_dwordx8 imm into s[16:23].
    let w0 = (0b1111_01u32 << 26) | (0x03u32 << 18) | (16u32 << 6) | 4u32;
    let w1 = 0x7Du32 << 25;
    push_u32(&mut code, w0);
    push_u32(&mut code, w1);
    // 12 distinct table samplers at table offsets 32, 64, ..., 384, each sampled once into v4..v7.
    for i in 0..12u32 {
        let sdata = 24u8 + ((i % 2) as u8) * 4; // reuse s[24:27] / s[28:31] (ssamp 6/7)
        let ssamp = sdata / 4;
        push_s_load_dwordx4_imm(&mut code, sdata, 4, (i + 1) * 32);
        push_mimg(&mut code, 0x24, 0x1, 1, 4 + (i as u8 % 4), 0, 4, ssamp);
    }
    // 13th sampler: lane-indexed S# (shift 4, s_load_dwordx4) into s[32:35] (ssamp = 8).
    push_v_readfirstlane(&mut code, 10, 0);
    push_sop2(&mut code, 0x1E, 11, 10, 0x84);
    push_s_load_dwordx4_soff(&mut code, 32, 3, 11);
    push_mimg(&mut code, 0x24, 0xF, 1, 8, 0, 4, 8);
    // Mix outputs via v_add_f32 (VOP2 op 0x03) so all 12 static samplers + banked sampler stay live.
    for i in 0..4u8 {
        let w = (0x03u32 << 25)
            | (u32::from(8 + i) << 17)
            | (u32::from(8 + i) << 9)
            | (256 + u32::from(4 + i));
        push_u32(&mut code, w);
    }
    push_exp_mrt0_done(&mut code, 8, 9, 10, 11);
    push_endpgm(&mut code);

    let out = translate_rdna2_to_wgsl(&code, &frag_opts()).expect("translate 12+banked sampler");
    assert!(out.naga_validated);
    assert_wgsl_roundtrips(&out.wgsl);

    let total_samplers = out
        .bindings
        .iter()
        .filter(|b| matches!(b.kind, "sampler" | "sampler_comparison"))
        .count();
    assert!(
        total_samplers <= 16,
        "total samplers must never exceed 16, got {total_samplers}"
    );
    let banked_samplers = out
        .bindings
        .iter()
        .filter(|b| {
            matches!(
                b.source,
                Some(WgslBindingSource::TexBankSlot {
                    kind: TexBankKind::Sampler,
                    ..
                })
            )
        })
        .count();
    assert_eq!(banked_samplers, 4, "expected adaptive K = 16 - 12 = 4 banked samplers");
}

fn push_s_load_dwordx8_imm(buf: &mut Vec<u8>, sdata: u8, sbase_pair: u8, offset: u32) {
    let w0 = (0b1111_01u32 << 26)
        | (0x03u32 << 18)
        | (u32::from(sdata) << 6)
        | u32::from(sbase_pair);
    let w1 = (0x7Du32 << 25) | (offset & 0x001F_FFFF);
    push_u32(buf, w0);
    push_u32(buf, w1);
}

fn push_s_buffer_load_dword_imm(buf: &mut Vec<u8>, sdata: u8, sbase_pair: u8, offset: u32) {
    let w0 = (0b1111_01u32 << 26)
        | (0x08u32 << 18)
        | (u32::from(sdata) << 6)
        | u32::from(sbase_pair);
    let w1 = (0x7Du32 << 25) | (offset & 0x001F_FFFF);
    push_u32(buf, w0);
    push_u32(buf, w1);
}

fn push_mubuf_store_dword(buf: &mut Vec<u8>, vdata: u8, vaddr: u8, srsrc_grp: u8) {
    // MUBUF op 0x1C = buffer_store_dword; offen=1, soffset=0x80 (0).
    let w0 = (0b1110_00u32 << 26) | (0x1Cu32 << 18) | (1u32 << 12);
    let w1 = (0x80u32 << 24)
        | (u32::from(srsrc_grp) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    push_u32(buf, w0);
    push_u32(buf, w1);
}

fn push_s_branch(buf: &mut Vec<u8>, simm16: i16) {
    // SOPP op 0x02 = s_branch.
    push_u32(buf, (0b1011_1111_1u32 << 23) | (0x02u32 << 16) | u32::from(simm16 as u16));
}

#[test]
fn tex_bank_ubo_lut_unlocks_16_storage_buffer_compute_giants() {
    // Compute shader with 16 writable storage buffers (exhausting maxStorageBuffersPerShaderStage = 16)
    // PLUS a lane-indexed 2D-array texture. Fix A must emit `pg6_tex2da_lut` as `var<uniform>`
    // (`array<vec4<u32>, 4096>`) instead of giving up!
    let mut code = Vec::new();
    // 16 distinct writable storage buffers from table s[4:5] + (i * 32) -> buffer_store_dword.
    for i in 0..16u32 {
        let sdata = 16u8; // reuse s[16:19] (srsrc = 4)
        push_s_load_dwordx4_imm(&mut code, sdata, 2, i * 32);
        push_mubuf_store_dword(&mut code, 4, 0, 4);
    }
    // Static sampler S# from table s[4:5] + 512 into s[20:23] (ssamp = 5).
    push_s_load_dwordx4_imm(&mut code, 20, 2, 512);
    // Lane-indexed 2D-array T# into s[24:31] (srsrc = 6) from heap s[6:7].
    push_v_readfirstlane(&mut code, 10, 0);
    push_sop2(&mut code, 0x1E, 11, 10, 0x85);
    push_s_load_dwordx8_soff(&mut code, 24, 3, 11);
    push_mimg(&mut code, 0x24, 0xF, 5, 4, 0, 6, 5); // image_sample_l, dim=5 (2DArray)
    // Keep sample live by storing v4 to storage buffer 0.
    push_s_load_dwordx4_imm(&mut code, 16, 2, 0);
    push_mubuf_store_dword(&mut code, 4, 0, 4);
    push_endpgm(&mut code);

    let cs_opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&code, &cs_opts).expect("translate 16-SB compute + UBO LUT");
    assert!(out.naga_validated);
    assert_wgsl_roundtrips(&out.wgsl);

    let storage_count = out
        .bindings
        .iter()
        .filter(|b| matches!(b.kind, "storage" | "read-only-storage"))
        .count();
    assert_eq!(storage_count, 16, "must stay strictly within 16 storage buffers");

    let lut = out
        .bindings
        .iter()
        .find(|b| b.source == Some(WgslBindingSource::TexBankLut(TexBankKind::Tex2dArray)))
        .expect("expected UBO-backed Tex2dArray LUT");
    assert_eq!(lut.kind, "uniform", "16-SB stage must emit TexBank LUT as uniform");
    assert_eq!(lut.name, "pg6_tex2da_lut");
    assert_eq!(lut.min_binding_size_bytes, Some(65_536));
    assert!(out.wgsl.contains("var<uniform> pg6_tex2da_lut: array<vec4<u32>, 4096>"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains(">> 2u") && out.wgsl.contains("& 3u"), "expected vec4 UBO LUT indexing:\n{}", out.wgsl);

    // Sidecar JSON round-trip & validation must accept uniform TexBankLut.
    let sidecar = StageReflectionSidecar::build(
        &[SidecarStageInput {
            hash: 0xDF1C_44CD_D209_AADA,
            stage: ShaderStage::Compute,
            bindings: &out.bindings,
            vertex_inputs: &[],
            vertex_input_mode: "none",
            vs_outputs: &[],
            ps_inputs: &[],
            rt_arena: false,
            rect_list_expanded: false,
            mesh_output: None,
            ro_pack: None,
            st_spill: None,
        }],
        &SidecarBuildOptions::default(),
    );
    let json = sidecar.render_json();
    let parsed = StageReflectionSidecar::parse_json(&json).expect("parse UBO LUT sidecar");
    assert!(parsed.validate().is_empty(), "validate errors: {:?}", parsed.validate());
}

#[test]
fn tex_bank_cube_array_dim7_emits_cube_array_bank_and_validates() {
    let mut code = Vec::new();
    // Static sampler S# in s[20:23] (ssamp = 5).
    push_s_load_dwordx4_imm(&mut code, 20, 4, 0);
    // Lane-indexed CubeArray (MIMG dim = 7) T# in s[24:31] (srsrc = 6).
    push_v_readfirstlane(&mut code, 10, 0);
    push_sop2(&mut code, 0x1E, 11, 10, 0x85);
    push_s_load_dwordx8_soff(&mut code, 24, 3, 11);
    // image_sample_l (0x24) + image_get_resinfo (0x0E) with dim=7 (CubeArray).
    push_mimg(&mut code, 0x24, 0xF, 7, 4, 0, 6, 5);
    push_mimg(&mut code, 0x0E, 0xF, 7, 8, 0, 6, 0);
    push_exp_mrt0_done(&mut code, 4, 5, 8, 9);
    push_endpgm(&mut code);

    let out = translate_rdna2_to_wgsl(&code, &frag_opts()).expect("translate CubeArray bank");
    assert!(out.naga_validated);
    assert_wgsl_roundtrips(&out.wgsl);
    assert!(
        !out.bindings.iter().any(|b| matches!(
            b.source,
            Some(WgslBindingSource::LaneIndexedResourceHeap(_))
        )),
        "lane_indexed CubeArray must be banked: {:?}",
        out.bindings
    );
    let lut = out
        .bindings
        .iter()
        .find(|b| b.source == Some(WgslBindingSource::TexBankLut(TexBankKind::CubeArray)))
        .expect("expected CubeArray LUT");
    assert_eq!(lut.name, "pg6_cubearr_lut");
    let slots: Vec<u32> = out
        .bindings
        .iter()
        .filter_map(|b| match b.source {
            Some(WgslBindingSource::TexBankSlot {
                kind: TexBankKind::CubeArray,
                slot,
            }) => {
                assert_eq!(b.kind, "texture_cube_array");
                assert_eq!(b.view_dimension, Some("cube-array"));
                Some(slot)
            }
            _ => None,
        })
        .collect();
    assert_eq!(slots, vec![0, 1, 2, 3]);
    assert!(out.wgsl.contains("fn pg6_tb_ca_sl("), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("fn pg6_tb_ca_dims("), "WGSL:\n{}", out.wgsl);
}

#[test]
fn tex_bank_prunes_dead_static_textures_before_computing_k() {
    // 1 live static texture + 1 live lane-indexed 2D texture + 40 CFG-unreachable static textures
    // skipped over by an unconditional `s_branch`. Without Fix C, 41 static textures would squeeze
    // TexBank to K = 48 - 41 = 7; with Fix C, dead textures are excluded so TexBank gets full K = 16.
    let mut code = Vec::new();
    // Static sampler s[20:23] (ssamp = 5).
    push_s_load_dwordx4_imm(&mut code, 20, 4, 0);
    // Live static texture T# s[16:23] (srsrc = 4) -> sample into v4.
    push_s_load_dwordx8_imm(&mut code, 16, 4, 32);
    push_mimg(&mut code, 0x24, 0xF, 1, 4, 0, 4, 5);
    // Unconditional s_branch jumping over 40 dead static texture fetches + samples.
    // Each dead entry = s_load_dwordx8 (2 dwords) + mimg (2 dwords) = 4 dwords -> 40 * 4 = 160 dwords.
    push_s_branch(&mut code, 160);
    for i in 0..40u32 {
        push_s_load_dwordx8_imm(&mut code, 24, 4, 64 + i * 32);
        push_mimg(&mut code, 0x24, 0xF, 1, 8, 0, 6, 5);
    }
    // Live lane-indexed 2D texture T# s[24:31] (srsrc = 6).
    push_v_readfirstlane(&mut code, 10, 0);
    push_sop2(&mut code, 0x1E, 11, 10, 0x85);
    push_s_load_dwordx8_soff(&mut code, 24, 3, 11);
    push_mimg(&mut code, 0x24, 0xF, 1, 8, 0, 6, 5);
    push_exp_mrt0_done(&mut code, 4, 5, 8, 9);
    push_endpgm(&mut code);

    let out = translate_rdna2_to_wgsl(&code, &frag_opts()).expect("translate dead-prune test");
    assert!(out.naga_validated);
    assert_wgsl_roundtrips(&out.wgsl);
    let k_2d = out
        .bindings
        .iter()
        .filter(|b| {
            matches!(
                b.source,
                Some(WgslBindingSource::TexBankSlot {
                    kind: TexBankKind::Tex2d,
                    ..
                })
            )
        })
        .count();
    assert_eq!(k_2d, 16, "dead static textures must not squeeze TexBank K below 16");
}

#[test]
fn tex_bank_keeps_cpu_resolvable_index_chain_direct_within_stage_budget() {
    // Stage with BOTH a lane-indexed 2D texture AND a CPU-resolvable CBV-chained `IndexChain` 2D
    // texture well within the 48 sampled-texture budget:
    // Wave 16 keeps the CPU-resolvable `IndexChain` directly bound (avoiding global Tex2d top-16
    // eviction of character/material textures) while routing the lane-indexed fetch via `TexBank`.
    let mut code = Vec::new();
    // Static sampler s[20:23] (ssamp = 5) + two CBVs s[24:27] (sbase=12) and s[28:31] (sbase=14).
    push_s_load_dwordx4_imm(&mut code, 20, 4, 0x80);
    push_s_load_dwordx4_imm(&mut code, 24, 4, 0x40);
    push_s_load_dwordx4_imm(&mut code, 28, 4, 0x60);
    // 1. IndexChain lookup: s0 = CB0[0x10]; s1 = CB1[s0]; s1 = (s1 + 3) << 5; s_load_dwordx8 s[32:39], heap(s[14:15]), s1.
    // (s[14:15] is >= initial_user_sgpr_base(Fragment) = 8 so `index_chain` resolves it to `ResourceKey::IndexChain`.)
    push_s_buffer_load_dword_imm(&mut code, 0, 12, 0x10);
    let w0 = (0b1111_01u32 << 26) | (0x08u32 << 18) | (1u32 << 6) | 14u32;
    let w1 = 0u32 << 25; // soffset = s0
    push_u32(&mut code, w0);
    push_u32(&mut code, w1);
    push_sop2(&mut code, 0x00, 1, 1, 0x83); // s_add_u32 s1, s1, 3
    push_sop2(&mut code, 0x1E, 1, 1, 0x85); // s_lshl_b32 s1, s1, 5
    push_s_load_dwordx8_soff(&mut code, 32, 7, 1);
    push_mimg(&mut code, 0x24, 0xF, 1, 4, 0, 8, 5);
    // 2. Lane-indexed lookup: v0 (varying via s_add_u32 with s0) -> s2 -> s3 = s2 << 5; s_load_dwordx8 s[40:47], heap(s[14:15]), s3.
    push_v_readfirstlane(&mut code, 2, 0);
    push_sop2(&mut code, 0x00, 2, 2, 0); // s_add_u32 s2, s2, s0 (prevents constant folding to 0u)
    push_sop2(&mut code, 0x1E, 3, 2, 0x85);
    push_s_load_dwordx8_soff(&mut code, 40, 7, 3);
    push_mimg(&mut code, 0x24, 0xF, 1, 8, 0, 10, 5);
    push_exp_mrt0_done(&mut code, 4, 5, 8, 9);
    push_endpgm(&mut code);

    let out = translate_rdna2_to_wgsl(&code, &frag_opts()).expect("translate direct index_chain + bank");
    assert!(out.naga_validated);
    assert_wgsl_roundtrips(&out.wgsl);
    assert_eq!(
        out.bindings
            .iter()
            .filter(|b| matches!(b.source, Some(WgslBindingSource::IndexChain(_))))
            .count(),
        1,
        "CPU-resolvable IndexChain must stay directly bound when within budget: {:?}",
        out.bindings
    );
    assert!(out.bindings.iter().any(|b| {
        b.source == Some(WgslBindingSource::TexBankLut(TexBankKind::Tex2d))
    }));
    // 1 helper definition (`fn pg6_tb_2d_sl(`) + 1 call site (only lane-indexed srsrc 10); IndexChain samples directly.
    assert_eq!(
        out.wgsl.matches("pg6_tb_2d_sl(").count(),
        2,
        "expected 1 def + 1 lane-indexed call to pg6_tb_2d_sl:\n{}",
        out.wgsl
    );
}
