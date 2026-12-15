//! Regression tests for:
//! 1. Standard WebGPU 1.0 `lane_indexed_resource_heap` cubemap array + LUT lowering (#3380, #3404).
//! 2. GFX10.3 NGG/Mesh `MSG_GS_ALLOC_REQ` dummy-export handshake `s_barrier` uniformity proof (#3380, #3404).

use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, WgslBindingSource, translate_rdna2_to_wgsl,
};
use playgta6_shaders::reflect::{
    SidecarBindingKind, SidecarBindingSource, SidecarBuildOptions, SidecarStageInput,
    StageReflectionSidecar,
};

fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
    0xBE80_0000 | (u32::from(sdst) << 16) | (u32::from(op) << 8) | u32::from(ssrc0)
}

fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    0x8000_0000
        | (u32::from(op) << 23)
        | (u32::from(sdst) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_sopp(op: u8, simm16: i16) -> u32 {
    0xBF80_0000 | (u32::from(op) << 16) | u32::from(simm16 as u16)
}

fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (u32::from(vdst) << 17) | (u32::from(op) << 9) | u32::from(src0)
}

fn enc_vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    let w0 = 0xD500_0000 | (u32::from(op) << 16) | u32::from(vdst);
    let w1 = u32::from(src0) | (u32::from(src1) << 9) | (u32::from(src2) << 18);
    [w0, w1]
}

fn enc_vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
    0x7C00_0000 | (u32::from(op) << 17) | (u32::from(vsrc1) << 9) | u32::from(src0)
}

fn enc_smem(op: u8, sdata: u8, sbase_pair: u8, soffset: u8, offset: u32) -> [u32; 2] {
    let w0 = 0xF400_0000
        | (u32::from(op) << 18)
        | (u32::from(sdata) << 6)
        | u32::from(sbase_pair & 0x3F);
    let w1 = (u32::from(soffset) << 25) | (offset & 0x001F_FFFF);
    [w0, w1]
}

fn enc_mimg(op: u8, dmask: u8, dim: u8, vaddr: u8, vdata: u8, srsrc: u8, ssamp: u8) -> [u32; 2] {
    let w0 = 0xF000_0000
        | (u32::from(op) << 18)
        | (u32::from(dmask) << 8)
        | (u32::from(dim & 0x7) << 3);
    let w1 = (u32::from(ssamp) << 21)
        | (u32::from(srsrc) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn enc_exp(target: u8, en: u8, done: bool, v0: u8, v1: u8, v2: u8, v3: u8) -> [u32; 2] {
    let w0 = 0xF800_0000
        | (u32::from(done) << 11)
        | (u32::from(target) << 4)
        | u32::from(en & 0xF);
    let w1 = (u32::from(v3) << 24)
        | (u32::from(v2) << 16)
        | (u32::from(v1) << 8)
        | u32::from(v0);
    [w0, w1]
}

fn enc_ds(op: u8, addr: u8, data0: u8, vdst: u8) -> [u32; 2] {
    let w0 = 0xD800_0000 | (u32::from(op) << 18);
    let w1 = (u32::from(vdst) << 24) | (u32::from(data0) << 8) | u32::from(addr);
    [w0, w1]
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn assert_wgsl_roundtrip(wgsl: &str) {
    let module = naga::front::wgsl::parse_str(wgsl)
        .unwrap_or_else(|e| panic!("WGSL round-trip parse failed: {e}\n{wgsl}"));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32
            | naga::valid::Capabilities::CUBE_ARRAY_TEXTURES,
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("WGSL round-trip Naga validation failed: {e}\n{wgsl}"));
}

#[test]
fn lane_indexed_cube_lowers_to_cube_array_and_lut_in_fragment() {
    // Fragment shader that derives a per-lane heap index via `v_readfirstlane_b32`, scales by
    // 32 (`s_lshl_b32 << 5`), fetches a cubemap T# via `s_load_dwordx8`, and samples with
    // `image_sample_l dim:5` (Cube).
    let mut w = Vec::new();
    // Resource heap base in s[12:13] from user SGPR s5; sampler table in s[14:15] from s6.
    w.push(enc_sop1(0x03, 12, 5)); // s_mov_b32 s12, s5
    w.push(enc_sop1(0x03, 13, 0x80)); // s_mov_b32 s13, 0
    w.push(enc_sop1(0x03, 14, 6)); // s_mov_b32 s14, s6
    w.push(enc_sop1(0x03, 15, 0x80)); // s_mov_b32 s15, 0
    // Static sampler S# in s[28:31] from s[14:15] + 0x10.
    w.extend_from_slice(&enc_smem(0x02, 28, 7, 0x7D, 0x10));
    // Per-lane heap slot index -> s24 -> byte offset (s24 << 5) -> T# in s[64:71].
    w.push(enc_vop1(0x02, 24, 256)); // v_readfirstlane_b32 s24, v0
    w.push(enc_sop2(0x1E, 24, 24, 128 + 5)); // s_lshl_b32 s24, s24, 5
    w.extend_from_slice(&enc_smem(0x03, 64, 6, 24, 0)); // s_load_dwordx8 s[64:71], s[12:13], s24
    // Cube sample coords in v[4:7] (u, v, v_cubeid_f32 face, lod) -> image_sample_l dim:5.
    w.push(enc_vop1(0x01, 4, 128 + 1)); // v_mov_b32 v4, 1
    w.push(enc_vop1(0x01, 5, 128 + 1)); // v_mov_b32 v5, 1
    w.extend_from_slice(&enc_vop3(0x144, 6, 256 + 1, 256 + 2, 256 + 3)); // v_cubeid_f32 v6, v1, v2, v3
    w.push(enc_vop1(0x01, 7, 128)); // v_mov_b32 v7, 0
    w.extend_from_slice(&enc_mimg(0x24, 0xF, 3, 4, 8, 16, 7)); // image_sample_l dim:5
    // Export MRT0 so the sample stays live.
    w.extend_from_slice(&enc_exp(0, 0xF, true, 8, 9, 10, 11));
    w.push(enc_sopp(0x01, 0)); // s_endpgm

    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Pixel,
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&w), &opts).expect("translate must succeed");
    assert!(out.naga_validated, "Naga validation must pass");
    assert_eq!(out.unsupported_op_count, 0);
    assert!(
        out.wgsl.contains("texture_cube_array<f32>"),
        "expected texture_cube_array<f32>:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("pg6_cube_lut: array<u32>"),
        "expected pg6_cube_lut storage array:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.contains("textureSampleLevel(") && out.wgsl.contains("textureNumLayers("),
        "expected bounds-checked textureSampleLevel on cube array:\n{}",
        out.wgsl
    );
    assert_wgsl_roundtrip(&out.wgsl);

    let cube_b = out
        .bindings
        .iter()
        .find(|b| b.view_dimension == Some("cube-array"))
        .expect("must reflect cube-array texture binding");
    assert!(matches!(
        cube_b.source,
        Some(WgslBindingSource::LaneIndexedResourceHeap(_))
    ));
    let lut_b = out
        .bindings
        .iter()
        .find(|b| b.source == Some(WgslBindingSource::CubeArrayLut))
        .expect("must reflect cube_array_lut binding");
    assert_eq!(lut_b.kind, "read-only-storage");
    assert_eq!(lut_b.name, "pg6_cube_lut");

    // Verify sidecar JSON serialization + round-trip validation accepts cube_array_lut.
    let sidecar = StageReflectionSidecar::build(
        &[SidecarStageInput {
            hash: 0x1122_3344_5566_7788,
            stage: out.stage,
            bindings: &out.bindings,
            vertex_inputs: &out.vertex_inputs,
            vertex_input_mode: "none",
            vs_outputs: &[],
            ps_inputs: &[],
            mesh_output: out.mesh_output,
            rt_arena: false,
            rect_list_expanded: false,
            ro_pack: None,
            st_spill: None,
        }],
        &SidecarBuildOptions::default(),
    );
    assert!(sidecar.validate().is_empty(), "sidecar errors: {:?}", sidecar.validate());
    let json = sidecar.render_json();
    assert!(
        json.contains("\"cube_array_lut\": true"),
        "sidecar JSON must serialize cube_array_lut:\n{json}"
    );
    let parsed = StageReflectionSidecar::parse_json(&json).expect("sidecar parse must succeed");
    let stage = &parsed.stages[&0x1122_3344_5566_7788];
    assert!(
        stage
            .bindings
            .iter()
            .any(|b| b.kind == SidecarBindingKind::ReadOnlyStorage
                && b.source == SidecarBindingSource::CubeArrayLut)
    );
}

#[test]
fn static_table_cube_stays_texture_cube_without_lut() {
    let mut w = Vec::new();
    w.push(enc_sop1(0x03, 12, 5)); // s12 = table base
    w.push(enc_sop1(0x03, 13, 0x80));
    w.push(enc_sop1(0x03, 14, 6));
    w.push(enc_sop1(0x03, 15, 0x80));
    w.extend_from_slice(&enc_smem(0x02, 28, 7, 0x7D, 0x10)); // S#
    w.extend_from_slice(&enc_smem(0x03, 64, 6, 0x7D, 0x40)); // static table T#
    w.push(enc_vop1(0x01, 4, 128 + 1));
    w.push(enc_vop1(0x01, 5, 128 + 1));
    w.extend_from_slice(&enc_vop3(0x144, 6, 256 + 1, 256 + 2, 256 + 3)); // v_cubeid_f32 v6, v1, v2, v3
    w.push(enc_vop1(0x01, 7, 128));
    w.extend_from_slice(&enc_mimg(0x24, 0xF, 3, 4, 8, 16, 7));
    w.extend_from_slice(&enc_exp(0, 0xF, true, 8, 9, 10, 11));
    w.push(enc_sopp(0x01, 0));

    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Pixel,
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&w), &opts).expect("translate must succeed");
    assert!(out.wgsl.contains("texture_cube<f32>"));
    assert!(!out.wgsl.contains("pg6_cube_lut"));
    assert!(
        !out.bindings
            .iter()
            .any(|b| b.source == Some(WgslBindingSource::CubeArrayLut))
    );
    assert_wgsl_roundtrip(&out.wgsl);
}

#[test]
fn mesh_ngg_gs_alloc_req_dummy_export_barrier_is_not_dropped_unproven() {
    // Models the exact GFX10.3 mesh-shader epilogue:
    //   if (lane == 0) {
    //       s_sendmsg(MSG_GS_ALLOC_REQ)
    //       s_waitcnt
    //       if (!vccnz) {
    //           s_barrier           // NGG hardware GS_ALLOC_REQ handshake before dummy exp
    //           v_bfrev_b32 v6, 1
    //           exp pos0 off, off, off, off done
    //           exp prim v6, off, off, off done
    //       }
    //   }
    //   s_mov_b64 exec, s[0:1]
    //   s_barrier                   // workgroup-uniform barrier (must survive!)
    let mut w = Vec::new();
    // Save exec into s[0:1], mask exec to lane 0.
    w.push(enc_sop1(0x04, 0, 126)); // 0: s_mov_b64 s[0:1], exec
    w.push(enc_vopc(0xD2, 128, 0)); // 1: v_cmpx_eq_u32 exec, 0, v0
    w.push(enc_sopp(0x08, 9)); // 2: s_cbranch_execz -> +9 dwords (idx 12: s_mov_b64 exec)
    w.push(enc_sop1(0x03, 124, 129)); // 3: s_mov_b32 m0, 1
    w.push(enc_sopp(0x10, 0x0022)); // 4: s_sendmsg MSG_GS_ALLOC_REQ (id=2, op=2)
    w.push(enc_sopp(0x0C, 0)); // 5: s_waitcnt 0
    w.push(enc_sopp(0x07, 5)); // 6: s_cbranch_vccnz -> +5 dwords (idx 12: merge)
    w.push(enc_sopp(0x0A, 0)); // 7: s_barrier (NGG GS_ALLOC_REQ dummy-export handshake)
    w.push(enc_vop1(0x38, 6, 129)); // 8: v_bfrev_b32 v6, 1
    w.extend_from_slice(&enc_exp(12, 0x0, true, 0, 0, 0, 0)); // 9..10: exp pos0 off done
    w.extend_from_slice(&enc_exp(20, 0x1, true, 6, 0, 0, 0)); // 11..12: exp prim v6 done
    // Fix branch displacements dynamically from actual word offsets:
    let merge_word = w.len();
    w[2] = enc_sopp(0x08, (merge_word as i32 - 3) as i16);
    w[6] = enc_sopp(0x07, (merge_word as i32 - 7) as i16);
    w.push(enc_sop1(0x04, 126, 0)); // s_mov_b64 exec, s[0:1]
    w.push(enc_sopp(0x0A, 0)); // top-level workgroup-uniform s_barrier
    w.push(enc_sopp(0x01, 0)); // s_endpgm

    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Mesh,
        workgroup_size: [128, 1, 1],
        strict_barrier_uniformity: true,
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&w), &opts)
        .expect("mesh shader must pass strict barrier uniformity without dropping barriers");
    assert!(out.naga_validated);
    assert_eq!(out.barriers_dropped, 0, "WGSL:\n{}", out.wgsl);
    assert!(
        out.wgsl.contains("storageBarrier();") && out.wgsl.contains("workgroupBarrier();"),
        "outer workgroup-uniform s_barrier must survive:\n{}",
        out.wgsl
    );
    assert_wgsl_roundtrip(&out.wgsl);
}

#[test]
fn mesh_nonuniform_barrier_with_lds_is_not_elided_as_ngg_handshake() {
    // Soundness negative test: if the inner dummy branch performs an LDS write (ds_write_b32),
    // it MUST NOT be treated as a pure NGG GS_ALLOC_REQ handshake barrier.
    let mut w = Vec::new();
    w.push(enc_sop1(0x04, 0, 126)); // 0: s_mov_b64 s[0:1], exec
    w.push(enc_vopc(0xD2, 128, 0)); // 1: v_cmpx_eq_u32 exec, 0, v0
    w.push(enc_sopp(0x08, 0)); // 2: placeholder s_cbranch_execz -> merge
    w.push(enc_sop1(0x03, 124, 129)); // 3: s_mov_b32 m0, 1
    w.push(enc_sopp(0x10, 0x0022)); // 4: s_sendmsg MSG_GS_ALLOC_REQ
    w.push(enc_sopp(0x0C, 0)); // 5: s_waitcnt 0
    w.push(enc_sopp(0x07, 0)); // 6: placeholder s_cbranch_vccnz -> merge
    w.push(enc_sopp(0x0A, 0)); // 7: non-uniform s_barrier with LDS write!
    w.extend_from_slice(&enc_ds(0x0D, 0, 6, 0)); // ds_write_b32
    w.extend_from_slice(&enc_exp(12, 0x0, true, 0, 0, 0, 0));
    w.extend_from_slice(&enc_exp(20, 0x1, true, 6, 0, 0, 0));
    let merge_word = w.len();
    w[2] = enc_sopp(0x08, (merge_word as i32 - 3) as i16);
    w[6] = enc_sopp(0x07, (merge_word as i32 - 7) as i16);
    w.push(enc_sop1(0x04, 126, 0));
    w.push(enc_sopp(0x0A, 0));
    w.push(enc_sopp(0x01, 0));

    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Mesh,
        workgroup_size: [128, 1, 1],
        strict_barrier_uniformity: false,
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&w), &opts)
        .expect("translate must succeed with non-strict uniformity");
    assert!(
        !out.wgsl.contains("MSG_GS_ALLOC_REQ dummy-export handshake"),
        "non-uniform s_barrier in a branch with LDS access must NOT be elided as NGG handshake:\n{}",
        out.wgsl
    );
    assert!(
        out.wgsl.matches("storageBarrier()").count() == 2
            || out.barriers_dropped == 1,
        "non-uniform s_barrier with LDS access must either be uniformized or dropped, never elided:\n{}",
        out.wgsl
    );
}

#[test]
fn lane_indexed_cube_lowers_to_cube_array_and_lut_in_compute() {
    // Compute shader sampling a lane-indexed cubemap via `image_sample_l` must lower to
    // `texture_cube_array<f32>` + `pg6_cube_lut` with WGSL-valid `textureSampleLevel`.
    let mut w = Vec::new();
    w.push(enc_sop1(0x03, 12, 5)); // s12 = heap base lo
    w.push(enc_sop1(0x03, 13, 0x80)); // s13 = 0
    w.push(enc_sop1(0x03, 14, 6)); // s14 = sampler table lo
    w.push(enc_sop1(0x03, 15, 0x80)); // s15 = 0
    w.extend_from_slice(&enc_smem(0x02, 28, 7, 0x7D, 0x10)); // S#
    w.push(enc_vop1(0x02, 24, 256)); // v_readfirstlane_b32 s24, v0
    w.push(enc_sop2(0x1E, 24, 24, 128 + 5)); // s_lshl_b32 s24, s24, 5
    w.extend_from_slice(&enc_smem(0x03, 64, 6, 24, 0)); // s_load_dwordx8 T#
    w.push(enc_vop1(0x01, 4, 128 + 1));
    w.push(enc_vop1(0x01, 5, 128 + 1));
    w.extend_from_slice(&enc_vop3(0x144, 6, 256 + 1, 256 + 2, 256 + 3)); // v_cubeid_f32
    w.push(enc_vop1(0x01, 7, 128));
    w.extend_from_slice(&enc_mimg(0x24, 0xF, 3, 4, 8, 16, 7)); // image_sample_l dim:5
    w.push(enc_sopp(0x01, 0)); // s_endpgm

    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        workgroup_size: [64, 1, 1],
        ..Rdna2TranslateOptions::default()
    };
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&w), &opts).expect("translate must succeed");
    assert!(out.naga_validated, "Naga validation must pass");
    assert_eq!(out.unsupported_op_count, 0);
    assert!(out.wgsl.contains("texture_cube_array<f32>"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("pg6_cube_lut: array<u32>"), "WGSL:\n{}", out.wgsl);
    assert!(out.wgsl.contains("textureSampleLevel("), "WGSL:\n{}", out.wgsl);
    assert!(
        out.bindings
            .iter()
            .any(|b| b.view_dimension == Some("cube-array")
                && matches!(b.source, Some(WgslBindingSource::LaneIndexedResourceHeap(_))))
    );
    assert!(
        out.bindings
            .iter()
            .any(|b| b.source == Some(WgslBindingSource::CubeArrayLut))
    );
    assert_wgsl_roundtrip(&out.wgsl);
}
