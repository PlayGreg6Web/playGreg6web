//! Integration tests for PR 4 (Refs #663, #2419):
//! - Goal 1: 2-level CBV-to-CBV indirection (`cbv_index_offset`) emission for P1, P2, P3/C6,
//!   depth-1 non-recursion & mutual-exclusion & stride/alignment ABI enforcement,
//!   `ro_pack` + `st_spill` preservation, and reflection sidecar JSON round-trip.
//! - Goal 2: C5 (`s_cselect_b32` 2-way CBV choice for fragment `image_sample` with implicit
//!   derivatives, compute `image_load`, compute `image_store`, and mixed CBV1/CBV2 arms)
//!   & C7 (mutually-exclusive guarded in-place `s_lshl_b32 sR, sR, 5` reuse across `cube` and
//!   `2d-array` branches).

use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::convert::ShaderStage;
use playgta6_shaders::rdna2_to_wgsl::{
    CbvDwordSource, CbvIndexedHeapSource, CbvRefSource, CbvRootIndexOffset, Rdna2StageOverride,
    Rdna2TranslateOptions, Rdna2WgslOutput, WgslBindingSource, translate_rdna2_to_wgsl,
};
use playgta6_shaders::reflect::{
    SidecarBindingSource, SidecarBuildOptions, SidecarStageInput, StageReflectionSidecar,
    validate_bindless_binding_strides,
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

fn branch_simm(branch_byte_off: usize, target_byte_off: usize) -> u16 {
    let delta_dwords = ((target_byte_off as isize) - (branch_byte_off as isize + 4)) / 4;
    (delta_dwords as i16) as u16
}

fn enc_sopp(op: u8, simm16: u16) -> u32 {
    (0b1011_1111_1u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
}

fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b1011_1111_0u32 << 23)
        | (u32::from(op & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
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

fn enc_sopk(op: u8, sdst: u8, simm16: i16) -> u32 {
    (0b1011u32 << 28)
        | (u32::from(op & 0x1F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | u32::from(simm16 as u16)
}

fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b0111_111u32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_vop2(op: u8, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
    (u32::from(op & 0x3F) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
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

fn enc_mimg(op: u8, dmask: u8, dim: u8, vaddr: u8, vdata: u8, srsrc: u8, ssamp: u8) -> [u32; 2] {
    let w0 = (0b1111_00u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3)
        | u32::from((op >> 7) & 0x1);
    let w1 = u32::from(vaddr)
        | (u32::from(vdata) << 8)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(ssamp & 0x1F) << 21);
    [w0, w1]
}

fn enc_exp_mrt0(v0: u8, v1: u8, v2: u8, v3: u8) -> [u32; 2] {
    // EXP mrt0 (target=0), en=0xF, done=1
    let w0 = (0b1111_10u32 << 26) | (1u32 << 11) | 0xF;
    let w1 = u32::from(v0)
        | (u32::from(v1) << 8)
        | (u32::from(v2) << 16)
        | (u32::from(v3) << 24);
    [w0, w1]
}

fn translate_compute(words: &[u32]) -> Rdna2WgslOutput {
    let bytes = words_to_bytes(words);
    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Default::default()
        },
    )
    .expect("compute translation must succeed");
    assert!(out.naga_validated, "Naga failed:\n{}", out.wgsl);
    validate_wgsl_roundtrip(&out.wgsl);
    out
}

fn translate_pixel(words: &[u32]) -> Rdna2WgslOutput {
    let bytes = words_to_bytes(words);
    let out = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Pixel,
            ..Default::default()
        },
    )
    .expect("pixel translation must succeed");
    assert!(out.naga_validated, "Naga failed:\n{}", out.wgsl);
    validate_wgsl_roundtrip(&out.wgsl);
    out
}

fn verify_sidecar_roundtrip(out: &Rdna2WgslOutput, stage: ShaderStage) -> StageReflectionSidecar {
    let violations = validate_bindless_binding_strides(&out.bindings);
    assert!(
        violations.is_empty(),
        "bindless binding strides must satisfy ABI: {violations:#?}"
    );
    let sidecar = StageReflectionSidecar::build(
        &[SidecarStageInput {
            hash: out.hash_fnv1a64,
            stage,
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
    assert!(
        sidecar.stride_violations.is_empty(),
        "sidecar stride violations: {:#?}",
        sidecar.stride_violations
    );
    let errors = sidecar.validate();
    assert!(errors.is_empty(), "sidecar validate errors: {errors:#?}");
    let json = sidecar.render_json();
    let parsed = StageReflectionSidecar::parse_json(&json)
        .expect("sidecar JSON round-trip parse must succeed");
    let parsed_errors = parsed.validate();
    assert!(
        parsed_errors.is_empty(),
        "round-tripped sidecar validate errors: {parsed_errors:#?}"
    );
    assert_eq!(
        parsed.stages, sidecar.stages,
        "sidecar JSON round-trip stages must be exact"
    );
    sidecar
}

#[test]
fn p1_cbv2_mul_stride_resource_and_sampler_emit_and_roundtrip() {
    // P1 pattern (pixel shader):
    //   s2 = DescriptorTable ptr (s[16:17] = {s2, 0})
    //   s[20:23] = cbvA V# loaded from table@0x00
    //   s[24:27] = cbvB V# loaded from table@0x20
    //   s_buffer_load_dwordx2 s[30:31], s[20:23], 0x78      (s30 = cbvA@0x78)
    //   s_mul_i32 s32, s30, 0x130                           (stride = 0x130)
    //   s_add_u32 s32, s32, 0x40                            (field = 0x40)
    //   s_buffer_load_dword s34, s[24:27], s32, 0x00        (tex handle -> cbvB@0x40 + s30*0x130)
    //   s_buffer_load_dword s35, s[24:27], s32, 0x04        (samp handle -> cbvB@0x44 + s30*0x130)
    //   s_lshl_b32 s34, s34, 5                              (<< 5 = 32B resource heap)
    //   s_lshl_b32 s35, s35, 4                              (<< 4 = 16B sampler heap)
    //   s_load_dwordx8 s[40:47], s[4:5], s34, 0x00          (T# from resource heap)
    //   s_load_dwordx4 s[48:51], s[6:7], s35, 0x00          (S# from sampler heap)
    //   image_sample v[4:7], v[0:1], s[40:47], s[48:51] dmask:0xf dim:SQ_RSRC_IMG_2D
    //   exp mrt0 v4, v5, v6, v7 done
    let mut words = Vec::new();
    // Table base s[16:17] = {s8, 0} (Pixel user SGPRs start at s8 on RDNA2!)
    words.push(enc_sop1(0x03, 16, 8));
    words.push(enc_sop1(0x03, 17, 128));
    // Load cbvA (table@0x00) and cbvB (table@0x20)
    words.extend_from_slice(&enc_smem(0x02, 20, 8, 0x7D, 0x00));
    words.extend_from_slice(&enc_smem(0x02, 24, 8, 0x7D, 0x20));
    // s_buffer_load_dwordx2 s[30:31], s[20:23], 0x78
    words.extend_from_slice(&enc_smem(0x09, 30, 10, 0x7D, 0x78));
    // s_mulk_i32 s30, 0x130  (also exercises SOPK s_mulk_i32 + s_addk_i32!)
    words.push(enc_sopk(0x10, 30, 0x130));
    words.push(enc_sopk(0x0F, 30, 0x40));
    // s_buffer_load_dword s34, s[24:27], s30, 0x00
    words.extend_from_slice(&enc_smem(0x08, 34, 12, 30, 0x00));
    // s_buffer_load_dword s35, s[24:27], s30, 0x04
    words.extend_from_slice(&enc_smem(0x08, 35, 12, 30, 0x04));
    // s_lshl_b32 s34, s34, 5  and  s_lshl_b32 s35, s35, 4
    words.push(enc_sop2(0x1E, 34, 34, 128 + 5));
    words.push(enc_sop2(0x1E, 35, 35, 128 + 4));
    // Heap bases s[18:19] = {s10, 0} (resource heap), s[52:53] = {s12, 0} (sampler heap)
    words.push(enc_sop1(0x03, 18, 10));
    words.push(enc_sop1(0x03, 19, 128));
    words.push(enc_sop1(0x03, 52, 12));
    words.push(enc_sop1(0x03, 53, 128));
    // s_load_dwordx8 s[40:47], s[18:19], s34, 0x00
    words.extend_from_slice(&enc_smem(0x03, 40, 9, 34, 0x00));
    // s_load_dwordx4 s[48:51], s[52:53], s35, 0x00
    words.extend_from_slice(&enc_smem(0x02, 48, 26, 35, 0x00));
    // image_sample (op=0x20, dmask=0xF, dim=1 (2D), vaddr=v0, vdata=v4, srsrc=s40/4=10, ssamp=s48/4=12)
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 0, 4, 10, 12));
    words.extend_from_slice(&enc_exp_mrt0(4, 5, 6, 7));
    words.push(enc_sopp(0x01, 0));

    let out = translate_pixel(&words);
    let sidecar = verify_sidecar_roundtrip(&out, ShaderStage::Fragment);

    let expected_outer = CbvDwordSource {
        cbv: CbvRefSource::Table {
            user_sgpr: 8,
            table_byte_offset: 0x00,
        },
        byte_offset: 0x78,
        bit_offset: 0,
        mask: u32::MAX,
        index_offset: None,
    };
    let expected_tex_src = WgslBindingSource::Cbv2IndexedResourceHeap {
        heap: CbvIndexedHeapSource {
            cbv: CbvRefSource::Table {
                user_sgpr: 8,
                table_byte_offset: 0x20,
            },
            byte_offset: 0x40,
            shift: 5,
            bit_offset: 0,
            mask: u32::MAX,
            stride: 32,
            index_offset: None,
        },
        cbv_index_offset: expected_outer,
        cbv_index_stride: 0x130,
    };
    let expected_samp_src = WgslBindingSource::Cbv2IndexedSamplerHeap {
        heap: CbvIndexedHeapSource {
            cbv: CbvRefSource::Table {
                user_sgpr: 8,
                table_byte_offset: 0x20,
            },
            byte_offset: 0x44,
            shift: 4,
            bit_offset: 0,
            mask: u32::MAX,
            stride: 16,
            index_offset: None,
        },
        cbv_index_offset: expected_outer,
        cbv_index_stride: 0x130,
    };

    assert!(
        out.bindings
            .iter()
            .any(|b| b.source == Some(expected_tex_src)),
        "expected P1 Cbv2IndexedResourceHeap in bindings: {:#?}",
        out.bindings
    );
    assert!(
        out.bindings
            .iter()
            .any(|b| b.source == Some(expected_samp_src)),
        "expected P1 Cbv2IndexedSamplerHeap in bindings: {:#?}",
        out.bindings
    );
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "zero unresolved bindings expected in P1: {:#?}",
        out.bindings
    );
    assert!(sidecar.stages[&out.hash_fnv1a64].bindings.iter().any(|b| matches!(
        b.source,
        SidecarBindingSource::Cbv2IndexedSamplerHeap {
            cbv_index_stride: 0x130,
            ..
        }
    )));
}

#[test]
fn p2_cbv2_indexed_outer_pack_hh_and_synthesized_root_vsharp() {
    // P2 pattern:
    //   cbvA = table@0x00, indexed by (s8 & -4) + 16 (`index_offset: { user_sgpr: 8, stride: 1 }`)
    //   s_pack_hh_b32_b16 s30, s30, 0      (>> 16 & 0xffff)
    //   s_mul_i32 s30, s30, 24             (stride = 24)
    //   cbvB = synthesized root V# at s[6:7] (s[24:27] = {s6, s7, 0xFFFF, 0x00020000})
    //   s_buffer_load_dwordx4 s[32:35], s[24:27], s30, 0x8  (reads 4 dwords at +8,+12,+16,+20)
    //   s_lshl_b32 s33, s33, 5             (word 1 => inner byte_offset = 0x0c)
    //   s_load_dwordx8 s[40:47], s[18:19], s33, 0x0
    //   image_load v[4:7], v[0:1], s[40:47]
    //   image_store v[4:7], v[0:1], s[56:63] (UAV at table@0x40)
    let mut words = Vec::new();
    // Table base s[16:17] = {s4, 0}
    words.push(enc_sop1(0x03, 16, 4));
    words.push(enc_sop1(0x03, 17, 128));
    // Load cbvA from table@0x00 into s[20:23] and UAV T# from table@0x40 into s[56:63]
    words.extend_from_slice(&enc_smem(0x02, 20, 8, 0x7D, 0x00));
    words.extend_from_slice(&enc_smem(0x03, 56, 8, 0x7D, 0x40));
    // Outer byte offset: s28 = (s8 & -4) + 16
    words.push(enc_sop2(0x0E, 28, 8, 196)); // 196 = inline -4
    words.push(enc_sop2(0x00, 28, 28, 128 + 16));
    // s_buffer_load_dword s30, s[20:23], s28, 0x0
    words.extend_from_slice(&enc_smem(0x08, 30, 10, 28, 0x00));
    // s_pack_hh_b32_b16 s30, s30, 0
    words.push(enc_sop2(0x34, 30, 30, 128));
    // s_mul_i32 s30, s30, 24
    words.push(enc_sop2(0x26, 30, 30, 128 + 24));
    // Synthesized root V# for cbvB in s[24:27] = {s6, s7, 0xFFFF, 0x00020000}
    words.push(enc_sop1(0x03, 24, 6));
    words.push(enc_sop1(0x03, 25, 7));
    words.push(enc_sop1(0x03, 26, 255));
    words.push(0xFFFF);
    words.push(enc_sop1(0x03, 27, 255));
    words.push(0x0002_0000);
    // s_buffer_load_dwordx4 s[32:35], s[24:27], s30, 0x8
    words.extend_from_slice(&enc_smem(0x0A, 32, 12, 30, 0x08));
    // s_lshl_b32 s33, s33, 5 (word 1 -> byte_offset = 0x8 + 4 = 0xC)
    words.push(enc_sop2(0x1E, 33, 33, 128 + 5));
    // Heap base s[18:19] = {s10, 0}
    words.push(enc_sop1(0x03, 18, 10));
    words.push(enc_sop1(0x03, 19, 128));
    // s_load_dwordx8 s[40:47], s[18:19], s33, 0x0
    words.extend_from_slice(&enc_smem(0x03, 40, 9, 33, 0x00));
    // image_load (op=0x00, dmask=0xF, dim=1, vaddr=v0, vdata=v4, srsrc=s40/4=10)
    words.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 4, 10, 0));
    // image_store (op=0x08, dmask=0xF, dim=1, vaddr=v0, vdata=v4, srsrc=s56/4=14)
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 14, 0));
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute(&words);
    verify_sidecar_roundtrip(&out, ShaderStage::Compute);

    let expected_src = WgslBindingSource::Cbv2IndexedResourceHeap {
        heap: CbvIndexedHeapSource {
            cbv: CbvRefSource::RootDescriptor { user_sgpr: 6 },
            byte_offset: 0x0C,
            shift: 5,
            bit_offset: 0,
            mask: u32::MAX,
            stride: 32,
            index_offset: None,
        },
        cbv_index_offset: CbvDwordSource {
            cbv: CbvRefSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0x00,
            },
            byte_offset: 16,
            bit_offset: 16,
            mask: 0xFFFF,
            index_offset: Some(CbvRootIndexOffset {
                user_sgpr: 8,
                stride: 1,
            }),
        },
        cbv_index_stride: 24,
    };

    assert!(
        out.bindings.iter().any(|b| b.source == Some(expected_src)),
        "expected P2 Cbv2IndexedResourceHeap with outer index_offset & bit_offset=16, mask=0xFFFF, stride=24: {:#?}",
        out.bindings
    );
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "zero unresolved bindings expected in P2: {:#?}",
        out.bindings
    );
}

#[test]
fn p2_variants_bfe_u32_and_lshr_b32_emit_exact_cbv2_bitfields() {
    // Same P2 chain using `s_bfe_u32 s30, s30, (12 << 16) | 8` (bit_offset=8, mask=0xFFF)
    // and `s_lshl2_add_u32 s31, s30, s30` (s30 * 5) -> `s_lshl_b32 s31, s31, 2` (stride = 20).
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 16, 8));
    words.push(enc_sop1(0x03, 17, 128));
    words.extend_from_slice(&enc_smem(0x02, 20, 8, 0x7D, 0x00)); // cbvA
    words.extend_from_slice(&enc_smem(0x02, 24, 8, 0x7D, 0x20)); // cbvB
    // s_buffer_load_dword s30, cbvA, 0x10
    words.extend_from_slice(&enc_smem(0x08, 30, 10, 0x7D, 0x10));
    // s_bfe_u32 s30, s30, lit((12 << 16) | 8)
    words.push(enc_sop2(0x27, 30, 30, 255));
    words.push((12u32 << 16) | 8u32);
    // s_lshl2_add_u32 s31, s30, s30 -> s30 * 5
    words.push(enc_sop2(0x2F, 31, 30, 30));
    // s_lshl_b32 s31, s31, 2 -> s30 * 20
    words.push(enc_sop2(0x1E, 31, 31, 128 + 2));
    // s_buffer_load_dword s34, cbvB, s31, 0x04
    words.extend_from_slice(&enc_smem(0x08, 34, 12, 31, 0x04));
    // s_lshr_b32 s34, s34, 16  (inner bit_offset = 16, mask = 0xFFFF)
    words.push(enc_sop2(0x20, 34, 34, 128 + 16));
    // s_lshl_b32 s34, s34, 5
    words.push(enc_sop2(0x1E, 34, 34, 128 + 5));
    // Heap load
    words.push(enc_sop1(0x03, 18, 10));
    words.push(enc_sop1(0x03, 19, 128));
    words.extend_from_slice(&enc_smem(0x03, 40, 9, 34, 0x00));
    words.extend_from_slice(&enc_smem(0x02, 48, 8, 0x7D, 0x40)); // static table sampler
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 0, 4, 10, 12));
    words.extend_from_slice(&enc_exp_mrt0(4, 5, 6, 7));
    words.push(enc_sopp(0x01, 0));

    let out = translate_pixel(&words);
    verify_sidecar_roundtrip(&out, ShaderStage::Fragment);

    let expected_src = WgslBindingSource::Cbv2IndexedResourceHeap {
        heap: CbvIndexedHeapSource {
            cbv: CbvRefSource::Table {
                user_sgpr: 8,
                table_byte_offset: 0x20,
            },
            byte_offset: 0x04,
            shift: 5,
            bit_offset: 16,
            mask: 0xFFFF,
            stride: 32,
            index_offset: None,
        },
        cbv_index_offset: CbvDwordSource {
            cbv: CbvRefSource::Table {
                user_sgpr: 8,
                table_byte_offset: 0x00,
            },
            byte_offset: 0x10,
            bit_offset: 8,
            mask: 0xFFF,
            index_offset: None,
        },
        cbv_index_stride: 20,
    };

    assert!(
        out.bindings.iter().any(|b| b.source == Some(expected_src)),
        "expected BFE + shift-add stride=20 + inner lshr=16 Cbv2IndexedResourceHeap: {:#?}",
        out.bindings
    );
}

#[test]
fn p3_c6_cbv2_masked_byte_offset_stride_1_emits_and_validates() {
    // P3 & C6 pattern:
    //   s_buffer_load_dword s30, cbvA, 0x20
    //   s_and_b32 s30, s30, -4              (stride = 1, 4-byte aligned mask)
    //   s_add_u32 s30, s30, 0x10            (field = 0x10)
    //   s_buffer_load_dword s34, cbvB, s30  (inner byte_offset = 0x10)
    //   s_lshl_b32 s34, s34, 5
    //   s_load_dwordx8 s[40:47], heap, s34
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 16, 8));
    words.push(enc_sop1(0x03, 17, 128));
    words.extend_from_slice(&enc_smem(0x02, 20, 8, 0x7D, 0x00)); // cbvA
    words.extend_from_slice(&enc_smem(0x02, 24, 8, 0x7D, 0x20)); // cbvB
    words.extend_from_slice(&enc_smem(0x08, 30, 10, 0x7D, 0x20));
    words.push(enc_sop2(0x0E, 30, 30, 196)); // & -4
    words.push(enc_sop2(0x00, 30, 30, 128 + 16)); // + 0x10
    words.extend_from_slice(&enc_smem(0x08, 34, 12, 30, 0x00));
    words.push(enc_sop2(0x1E, 34, 34, 128 + 5));
    words.push(enc_sop1(0x03, 18, 10));
    words.push(enc_sop1(0x03, 19, 128));
    words.extend_from_slice(&enc_smem(0x03, 40, 9, 34, 0x00));
    words.extend_from_slice(&enc_smem(0x02, 48, 8, 0x7D, 0x40));
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 0, 4, 10, 12));
    words.extend_from_slice(&enc_exp_mrt0(4, 5, 6, 7));
    words.push(enc_sopp(0x01, 0));

    let out = translate_pixel(&words);
    verify_sidecar_roundtrip(&out, ShaderStage::Fragment);

    let expected_src = WgslBindingSource::Cbv2IndexedResourceHeap {
        heap: CbvIndexedHeapSource {
            cbv: CbvRefSource::Table {
                user_sgpr: 8,
                table_byte_offset: 0x20,
            },
            byte_offset: 0x10,
            shift: 5,
            bit_offset: 0,
            mask: u32::MAX,
            stride: 32,
            index_offset: None,
        },
        cbv_index_offset: CbvDwordSource {
            cbv: CbvRefSource::Table {
                user_sgpr: 8,
                table_byte_offset: 0x00,
            },
            byte_offset: 0x20,
            bit_offset: 0,
            mask: u32::MAX,
            index_offset: None,
        },
        cbv_index_stride: 1,
    };

    assert!(
        out.bindings.iter().any(|b| b.source == Some(expected_src)),
        "expected P3/C6 stride=1 Cbv2IndexedResourceHeap: {:#?}",
        out.bindings
    );
}

#[test]
fn abi_enforces_depth_1_non_recursion_and_rejects_invalid_strides_and_mutual_exclusion() {
    // 1. 3-level chain: cbvA -> cbvB -> cbvC -> heap MUST NOT emit Cbv2Indexed* (max depth = 1).
    let mut words_depth3 = Vec::new();
    words_depth3.push(enc_sop1(0x03, 16, 8));
    words_depth3.push(enc_sop1(0x03, 17, 128));
    words_depth3.extend_from_slice(&enc_smem(0x02, 20, 8, 0x7D, 0x00)); // cbvA
    words_depth3.extend_from_slice(&enc_smem(0x02, 24, 8, 0x7D, 0x20)); // cbvB
    words_depth3.extend_from_slice(&enc_smem(0x02, 28, 8, 0x7D, 0x40)); // cbvC
    // Level 1: s32 = cbvA[0x08] * 16
    words_depth3.extend_from_slice(&enc_smem(0x08, 32, 10, 0x7D, 0x08));
    words_depth3.push(enc_sop2(0x1E, 32, 32, 128 + 4));
    // Level 2: s33 = cbvB[s32] * 16   (Cbv2Dword -> ScaledCbv2Dword)
    words_depth3.extend_from_slice(&enc_smem(0x08, 33, 12, 32, 0x00));
    words_depth3.push(enc_sop2(0x1E, 33, 33, 128 + 4));
    // Level 3: s34 = cbvC[s33] << 5 -> MUST NOT form depth-2 cbv_index_offset!
    words_depth3.extend_from_slice(&enc_smem(0x08, 34, 14, 33, 0x00));
    words_depth3.push(enc_sop2(0x1E, 34, 34, 128 + 5));
    words_depth3.push(enc_sop1(0x03, 18, 10));
    words_depth3.push(enc_sop1(0x03, 19, 128));
    words_depth3.extend_from_slice(&enc_smem(0x03, 40, 9, 34, 0x00));
    words_depth3.extend_from_slice(&enc_smem(0x02, 48, 8, 0x7D, 0x60));
    words_depth3.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 0, 4, 10, 12));
    words_depth3.extend_from_slice(&enc_exp_mrt0(4, 5, 6, 7));
    words_depth3.push(enc_sopp(0x01, 0));

    let out_d3 = translate_pixel(&words_depth3);
    verify_sidecar_roundtrip(&out_d3, ShaderStage::Fragment);
    assert!(
        !out_d3.bindings.iter().any(|b| matches!(
            b.source,
            Some(
                WgslBindingSource::Cbv2IndexedResourceHeap { .. }
                    | WgslBindingSource::Cbv2IndexedSamplerHeap { .. }
            )
        )),
        "3-level CBV chain must NOT emit Cbv2Indexed* (strict max depth 1): {:#?}",
        out_d3.bindings
    );

    // 2. Invalid odd stride (`* 3`) or unaligned mask (`& -2`) or unaligned add (`+ 2`) must be rejected.
    let mut words_bad_stride = Vec::new();
    words_bad_stride.push(enc_sop1(0x03, 16, 8));
    words_bad_stride.push(enc_sop1(0x03, 17, 128));
    words_bad_stride.extend_from_slice(&enc_smem(0x02, 20, 8, 0x7D, 0x00));
    words_bad_stride.extend_from_slice(&enc_smem(0x02, 24, 8, 0x7D, 0x20));
    words_bad_stride.extend_from_slice(&enc_smem(0x08, 30, 10, 0x7D, 0x08));
    words_bad_stride.push(enc_sop2(0x26, 30, 30, 128 + 3)); // odd stride 3 -> invalid!
    words_bad_stride.extend_from_slice(&enc_smem(0x08, 34, 12, 30, 0x00));
    words_bad_stride.push(enc_sop2(0x1E, 34, 34, 128 + 5));
    words_bad_stride.push(enc_sop1(0x03, 18, 10));
    words_bad_stride.push(enc_sop1(0x03, 19, 128));
    words_bad_stride.extend_from_slice(&enc_smem(0x03, 40, 9, 34, 0x00));
    words_bad_stride.extend_from_slice(&enc_smem(0x02, 48, 8, 0x7D, 0x40));
    words_bad_stride.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 0, 4, 10, 12));
    words_bad_stride.extend_from_slice(&enc_exp_mrt0(4, 5, 6, 7));
    words_bad_stride.push(enc_sopp(0x01, 0));

    let out_bad = translate_pixel(&words_bad_stride);
    verify_sidecar_roundtrip(&out_bad, ShaderStage::Fragment);
    assert!(
        !out_bad.bindings.iter().any(|b| matches!(
            b.source,
            Some(WgslBindingSource::Cbv2IndexedResourceHeap { .. })
        )),
        "odd outer stride 3 must be rejected: {:#?}",
        out_bad.bindings
    );

    // 3. Mutual exclusion: an inner CBV that already uses `IndexedCbvPtr` (`index_offset`)
    //    combined with an outer `Cbv2ByteOffset` MUST NOT emit a binding with both `index_offset`
    //    and `cbv_index_offset`.
    let mut words_mutex = Vec::new();
    words_mutex.push(enc_sop1(0x03, 16, 8));
    words_mutex.push(enc_sop1(0x03, 17, 128));
    words_mutex.extend_from_slice(&enc_smem(0x02, 20, 8, 0x7D, 0x00)); // cbvA
    words_mutex.extend_from_slice(&enc_smem(0x02, 24, 8, 0x7D, 0x20)); // cbvB
    // Make cbvB pointer indexed by root constant s14: `s24 = cbvB_lo + (s14 & -4)` -> IndexedCbvPtr
    words_mutex.push(enc_sop2(0x0E, 28, 14, 196)); // s28 = s14 & -4
    words_mutex.push(enc_sop2(0x00, 24, 24, 28)); // s24 = IndexedCbvPtr(cbvB, s14)
    // Outer byte offset from cbvA@0x08 * 16
    words_mutex.extend_from_slice(&enc_smem(0x08, 30, 10, 0x7D, 0x08));
    words_mutex.push(enc_sop2(0x1E, 30, 30, 128 + 4));
    // Dynamic read from IndexedCbvPtr with Cbv2ByteOffset MUST NOT emit both!
    words_mutex.extend_from_slice(&enc_smem(0x08, 34, 12, 30, 0x00));
    words_mutex.push(enc_sop2(0x1E, 34, 34, 128 + 5));
    words_mutex.push(enc_sop1(0x03, 18, 10));
    words_mutex.push(enc_sop1(0x03, 19, 128));
    words_mutex.extend_from_slice(&enc_smem(0x03, 40, 9, 34, 0x00));
    words_mutex.extend_from_slice(&enc_smem(0x02, 48, 8, 0x7D, 0x40));
    words_mutex.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 0, 4, 10, 12));
    words_mutex.extend_from_slice(&enc_exp_mrt0(4, 5, 6, 7));
    words_mutex.push(enc_sopp(0x01, 0));

    let out_mutex = translate_pixel(&words_mutex);
    verify_sidecar_roundtrip(&out_mutex, ShaderStage::Fragment);
    assert!(
        !out_mutex.bindings.iter().any(|b| matches!(
            b.source,
            Some(WgslBindingSource::Cbv2IndexedResourceHeap { heap, .. })
                if heap.index_offset.is_some()
        )),
        "index_offset and cbv_index_offset must remain strictly mutually exclusive: {:#?}",
        out_mutex.bindings
    );
}

#[test]
fn lane_indexed_resource_heap_with_cbv2_window_base_emits_and_roundtrips() {
    // LaneIndex (max_count = 16) + Cbv2Dword window_base -> << 5 -> s_load_dwordx8 -> image_load
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 16, 4));
    words.push(enc_sop1(0x03, 17, 128));
    words.push(enc_sop1(0x03, 18, 6));
    words.push(enc_sop1(0x03, 19, 128));
    words.extend_from_slice(&enc_smem(0x02, 20, 8, 0x7D, 0x00)); // cbvA
    words.extend_from_slice(&enc_smem(0x02, 24, 8, 0x7D, 0x20)); // cbvB
    words.extend_from_slice(&enc_smem(0x03, 56, 8, 0x7D, 0x40)); // output UAV
    // s30 = cbvB[cbvA@0x04 * 16 + 0x08] (Cbv2Dword window_base!)
    words.extend_from_slice(&enc_smem(0x08, 29, 10, 0x7D, 0x04));
    words.push(enc_sop2(0x1E, 29, 29, 128 + 4));
    words.extend_from_slice(&enc_smem(0x08, 30, 12, 29, 0x08));
    // s31 = readfirstlane(v0 & 15) + s30
    words.push(enc_vop2(0x1B, 1, 0, 128 + 15));
    words.push(enc_vop1(0x02, 31, 256 + 1));
    words.push(enc_sop2(0x00, 31, 31, 30));
    words.push(enc_sop2(0x1E, 31, 31, 128 + 5));
    words.extend_from_slice(&enc_smem(0x03, 40, 9, 31, 0x00));
    words.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 4, 10, 0));
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 14, 0));
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute(&words);
    let sidecar = verify_sidecar_roundtrip(&out, ShaderStage::Compute);
    assert!(
        out.bindings.iter().any(|b| matches!(
            b.source,
            Some(WgslBindingSource::LaneIndexedResourceHeapWithCbvOffset {
                heap,
                cbv_index_stride: 16,
                ..
            }) if heap.shift == 5 && heap.max_count == 16 && heap.window_base.is_some()
        )),
        "expected LaneIndexedResourceHeapWithCbvOffset(shift=5, max_count=16, cbv_index_stride=16): {:#?}",
        out.bindings
    );
    assert!(
        sidecar.stages[&out.hash_fnv1a64].bindings.iter().any(|b| matches!(
            b.source,
            SidecarBindingSource::LaneIndexedResourceHeapWithCbvOffset {
                cbv_index_stride: 16,
                ..
            }
        )),
        "sidecar must emit LaneIndexedResourceHeapWithCbvOffset"
    );
}

#[test]
fn cbv2_survives_ro_pack_and_st_spill_and_roundtrips_sidecar() {
    // 1. st_spill test: 10 distinct CBV2-indexed 2D storage textures (`image_store`) exceeds
    //    WebGPU's 8 storage-texture limit, forcing `st_spill` to spill >=2 CBV2-indexed UAVs
    //    and preserve their `Cbv2IndexedResourceHeap` binding sources in `sidecar.st_spill`!
    let mut words = Vec::new();
    words.push(enc_sop1(0x03, 16, 4));
    words.push(enc_sop1(0x03, 17, 128));
    words.extend_from_slice(&enc_smem(0x02, 20, 8, 0x7D, 0x00)); // cbvA
    words.extend_from_slice(&enc_smem(0x02, 24, 8, 0x7D, 0x20)); // cbvB
    // s30 = cbvA[0x04] * 0x40
    words.extend_from_slice(&enc_smem(0x08, 30, 10, 0x7D, 0x04));
    words.push(enc_sop2(0x1E, 30, 30, 128 + 6));
    // Heap base s[18:19] = {s6, 0}
    words.push(enc_sop1(0x03, 18, 6));
    words.push(enc_sop1(0x03, 19, 128));
    // Zero data v[4:7]
    for v in 4..8 {
        words.push(enc_vop1(0x01, v, 128));
    }
    // 10 distinct CBV2-indexed storage textures at inner byte offsets 0x00, 0x04, ..., 0x24
    for i in 0u32..10 {
        words.extend_from_slice(&enc_smem(0x08, 32, 12, 30, (i * 4) as i32));
        words.push(enc_sop2(0x1E, 32, 32, 128 + 5));
        words.extend_from_slice(&enc_smem(0x03, 40, 9, 32, 0x00));
        // image_store (op=0x08, dmask=0xF, dim=1 (2D), vaddr=v0, vdata=v4, srsrc=s40/4=10)
        words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 10, 0));
    }
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute(&words);
    let sidecar = verify_sidecar_roundtrip(&out, ShaderStage::Compute);
    let spill = out
        .st_spill
        .as_ref()
        .expect("10 CBV2-indexed storage textures must trigger st_spill");
    assert!(
        spill.entries.len() >= 2,
        "expected >=2 spilled CBV2 storage textures, got {}",
        spill.entries.len()
    );
    assert!(
        spill.entries.iter().all(|s| matches!(
            s.source,
            Some(SidecarBindingSource::Cbv2IndexedResourceHeap {
                cbv_index_stride: 64,
                ..
            })
        )),
        "every spilled slot must retain Cbv2IndexedResourceHeap: {:#?}",
        spill.entries
    );
    assert!(
        sidecar.stages[&out.hash_fnv1a64].st_spill.is_some(),
        "sidecar must preserve st_spill metadata"
    );

    // 2. ro_pack test: 14 distinct CBV2-indexed uniform CBVs (`s_buffer_load_dword`) exceeds
    //    WebGPU's 12 uniform-buffer limit, forcing `ro_pack` (or uniform->storage spillover + ro_pack)
    //    to preserve every `Cbv2IndexedResourceHeap` source cleanly.
    let mut words_ro = Vec::new();
    words_ro.push(enc_sop1(0x03, 16, 4));
    words_ro.push(enc_sop1(0x03, 17, 128));
    words_ro.extend_from_slice(&enc_smem(0x02, 20, 8, 0x7D, 0x00)); // cbvA
    words_ro.extend_from_slice(&enc_smem(0x02, 24, 8, 0x7D, 0x20)); // cbvB
    words_ro.extend_from_slice(&enc_smem(0x03, 56, 8, 0x7D, 0x40)); // output UAV T#
    words_ro.extend_from_slice(&enc_smem(0x08, 30, 10, 0x7D, 0x04));
    words_ro.push(enc_sop2(0x1E, 30, 30, 128 + 6)); // stride = 64
    words_ro.push(enc_sop1(0x03, 18, 6));
    words_ro.push(enc_sop1(0x03, 19, 128));
    words_ro.push(enc_vop1(0x01, 4, 128)); // acc = 0
    for i in 0u32..14 {
        // Load handle from cbvB[s30 + i*4], shift << 5, fetch V# s[40:43], read dword at +0x00
        words_ro.extend_from_slice(&enc_smem(0x08, 32, 12, 30, (i * 4) as i32));
        words_ro.push(enc_sop2(0x1E, 32, 32, 128 + 5));
        words_ro.extend_from_slice(&enc_smem(0x02, 40, 9, 32, 0x00));
        words_ro.extend_from_slice(&enc_smem(0x08, 34, 20, 0x7D, 0x00));
        words_ro.push(enc_vop2(0x25, 4, 4, 34)); // v4 += s34
    }
    words_ro.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 14, 0));
    words_ro.push(enc_sopp(0x01, 0));

    let out_ro = translate_compute(&words_ro);
    let sidecar_ro = verify_sidecar_roundtrip(&out_ro, ShaderStage::Compute);
    let cbv2_direct = out_ro
        .bindings
        .iter()
        .filter(|b| {
            matches!(
                b.source,
                Some(WgslBindingSource::Cbv2IndexedResourceHeap {
                    cbv_index_stride: 64,
                    ..
                })
            )
        })
        .count();
    let cbv2_packed = out_ro.ro_pack.as_ref().map_or(0, |p| {
        p.entries
            .iter()
            .filter(|s| {
                matches!(
                    s.source,
                    SidecarBindingSource::Cbv2IndexedResourceHeap {
                        cbv_index_stride: 64,
                        ..
                    }
                )
            })
            .count()
    });
    assert_eq!(
        cbv2_direct + cbv2_packed,
        14,
        "all 14 CBV2-indexed CBV bindings must be preserved across direct + ro_pack (direct={cbv2_direct}, packed={cbv2_packed})"
    );
    assert!(
        !sidecar_ro.stages[&out_ro.hash_fnv1a64].bindings.is_empty(),
        "sidecar must emit bindings cleanly"
    );
}

#[test]
fn c5_cselect_two_way_cbv_choice_fragment_sample_and_compute_load_store() {
    // 1. Fragment shader: s_cselect_b32 between two CbvDwords -> << 5 -> s_load_dwordx8 -> image_sample
    //    (implicit derivatives! Must precompute dpdx/dpdy before the if/else and pass Naga!)
    let mut ps_words = Vec::new();
    ps_words.push(enc_sop1(0x03, 16, 8));
    ps_words.push(enc_sop1(0x03, 17, 128));
    ps_words.extend_from_slice(&enc_smem(0x02, 20, 8, 0x7D, 0x00)); // cbvA
    ps_words.extend_from_slice(&enc_smem(0x02, 48, 8, 0x7D, 0x20)); // static sampler
    // Load two texture handles from cbvA@0x08 and cbvA@0x0C, plus a condition dword at cbvA@0x00
    ps_words.extend_from_slice(&enc_smem(0x08, 30, 10, 0x7D, 0x00)); // cond
    ps_words.extend_from_slice(&enc_smem(0x08, 31, 10, 0x7D, 0x08)); // handle0 (true)
    ps_words.extend_from_slice(&enc_smem(0x08, 32, 10, 0x7D, 0x0C)); // handle1 (false)
    // s_cmp_lg_u32 s30, 0; s_cselect_b32 s33, s31, s32
    ps_words.push(enc_sopc(0x07, 30, 128));
    ps_words.push(enc_sop2(0x0A, 33, 31, 32));
    // s_lshl_b32 s33, s33, 5 -> s_load_dwordx8 s[40:47], heap, s33
    ps_words.push(enc_sop2(0x1E, 33, 33, 128 + 5));
    ps_words.push(enc_sop1(0x03, 18, 10));
    ps_words.push(enc_sop1(0x03, 19, 128));
    ps_words.extend_from_slice(&enc_smem(0x03, 40, 9, 33, 0x00));
    ps_words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 0, 4, 10, 12));
    ps_words.extend_from_slice(&enc_exp_mrt0(4, 5, 6, 7));
    ps_words.push(enc_sopp(0x01, 0));

    let ps_out = translate_pixel(&ps_words);
    verify_sidecar_roundtrip(&ps_out, ShaderStage::Fragment);
    let ps_cbv_tex_offsets: Vec<u32> = ps_out
        .bindings
        .iter()
        .filter_map(|b| match b.source {
            Some(WgslBindingSource::CbvIndexedResourceHeap(h)) => Some(h.byte_offset),
            _ => None,
        })
        .collect();
    assert!(
        ps_cbv_tex_offsets.contains(&0x08) && ps_cbv_tex_offsets.contains(&0x0C),
        "C5 fragment image_sample must emit BOTH CBV-indexed textures (0x08 & 0x0C): {:#?}",
        ps_out.bindings
    );
    assert!(
        ps_out.bindings.iter().all(|b| b.source.is_some()),
        "zero unresolved bindings expected in C5 fragment sample: {:#?}",
        ps_out.bindings
    );

    // 2. Compute shader: C5 s_cselect_b32 for BOTH image_load (read-only) AND image_store (writable)
    let mut cs_words = Vec::new();
    cs_words.push(enc_sop1(0x03, 16, 4));
    cs_words.push(enc_sop1(0x03, 17, 128));
    cs_words.extend_from_slice(&enc_smem(0x02, 20, 8, 0x7D, 0x00)); // cbvA
    cs_words.extend_from_slice(&enc_smem(0x08, 30, 10, 0x7D, 0x00)); // cond
    cs_words.extend_from_slice(&enc_smem(0x08, 31, 10, 0x7D, 0x10)); // src0
    cs_words.extend_from_slice(&enc_smem(0x08, 32, 10, 0x7D, 0x14)); // src1
    cs_words.extend_from_slice(&enc_smem(0x08, 34, 10, 0x7D, 0x20)); // dst0
    cs_words.extend_from_slice(&enc_smem(0x08, 35, 10, 0x7D, 0x24)); // dst1
    cs_words.push(enc_sopc(0x07, 30, 128));
    cs_words.push(enc_sop2(0x0A, 33, 31, 32)); // src choice
    cs_words.push(enc_sop2(0x0A, 36, 34, 35)); // dst choice
    cs_words.push(enc_sop2(0x1E, 33, 33, 128 + 5));
    cs_words.push(enc_sop2(0x1E, 36, 36, 128 + 5));
    cs_words.push(enc_sop1(0x03, 18, 6));
    cs_words.push(enc_sop1(0x03, 19, 128));
    cs_words.extend_from_slice(&enc_smem(0x03, 40, 9, 33, 0x00)); // src T#
    cs_words.extend_from_slice(&enc_smem(0x03, 48, 9, 36, 0x00)); // dst T#
    cs_words.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 4, 10, 0)); // image_load
    cs_words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 12, 0)); // image_store
    cs_words.push(enc_sopp(0x01, 0));

    let cs_out = translate_compute(&cs_words);
    verify_sidecar_roundtrip(&cs_out, ShaderStage::Compute);
    let cs_offsets: Vec<u32> = cs_out
        .bindings
        .iter()
        .filter_map(|b| match b.source {
            Some(WgslBindingSource::CbvIndexedResourceHeap(h)) => Some(h.byte_offset),
            _ => None,
        })
        .collect();
    for off in [0x10, 0x14, 0x20, 0x24] {
        assert!(
            cs_offsets.contains(&off),
            "C5 compute image_load+image_store missing CBV offset 0x{off:x}: {:#?}",
            cs_out.bindings
        );
    }
    assert!(
        cs_out.bindings.iter().all(|b| b.source.is_some()),
        "zero unresolved bindings expected in C5 compute load+store: {:#?}",
        cs_out.bindings
    );
}

#[test]
fn c7_mutually_exclusive_guarded_in_place_shift_reuse_recovers_cube_and_2d_array() {
    // C7 pattern (matches `cs_top400_t41` cube + 2d-array dispatch):
    //   s20 = kind (loaded from cbvA@0x00)
    //   s30 = per-lane texture index (v_readfirstlane_b32 s30, v0 + cbvA@0x04 window_base)
    //   if (s20 == 1) {
    //       s_lshl_b32 s30, s30, 5      // in-place shift!
    //       s_load_dwordx8 s[40:47], heap, s30
    //       image_load dim=CUBE (3)
    //   }
    //   // Merge block M: s30 is ScaledLaneIndex from branch 1 and LaneIndex from skip!
    //   if (s20 == 2) {
    //       s_lshl_b32 s30, s30, 5      // second in-place shift on the same s30!
    //       s_load_dwordx8 s[40:47], heap, s30
    //       image_load dim=2D_ARRAY (4)
    //   }
    //   image_store UAV (table@0x40)
    //
    // Test BOTH (a) provable `s_cmp_eq_u32 s20, 1` vs `s_cmp_eq_u32 s20, 2` guards
    // AND (b) opaque/unprovable guards relying on `UnshiftedOrShifted` join!
    for provable_guards in [true, false] {
        let mut words: Vec<u32> = Vec::new();
        // Table base s[16:17] = {s4, 0}, heap base s[18:19] = {s6, 0}
        words.push(enc_sop1(0x03, 16, 4));
        words.push(enc_sop1(0x03, 17, 128));
        words.push(enc_sop1(0x03, 18, 6));
        words.push(enc_sop1(0x03, 19, 128));
        words.extend_from_slice(&enc_smem(0x02, 24, 8, 0x7D, 0x00)); // cbvA
        words.extend_from_slice(&enc_smem(0x03, 56, 8, 0x7D, 0x40)); // output UAV
        // Load s20 (kind), s21 (opaque cond2), s22 (window_base)
        words.extend_from_slice(&enc_smem(0x08, 20, 12, 0x7D, 0x00));
        words.extend_from_slice(&enc_smem(0x08, 21, 12, 0x7D, 0x04));
        words.extend_from_slice(&enc_smem(0x08, 22, 12, 0x7D, 0x08));
        // s30 = readfirstlane(v0 & 15) + s22 (LaneIndex with window_base = cbvA@0x08, max_count = 16)
        words.push(enc_vop2(0x1B, 1, 0, 128 + 15)); // v_and_b32 v1, 15, v0
        words.push(enc_vop1(0x02, 30, 256 + 1)); // v_readfirstlane_b32 s30, v1
        words.push(enc_sop2(0x00, 30, 30, 22)); // s_add_u32 s30, s30, s22
        // Initialize output v[4:7] = 0
        for v in 4..8 {
            words.push(enc_vop1(0x01, v, 128));
        }

        // Branch 1: if (s20 == 1) -> CUBE load
        words.push(enc_sopc(0x06, 20, 128 + 1)); // s_cmp_eq_u32 s20, 1
        let br1_idx = words.len();
        words.push(enc_sopp(0x04, 0)); // s_cbranch_scc0 -> merge1 (patched below)
        // Body 1 (CUBE): in-place s_lshl_b32 s30, s30, 5
        words.push(enc_sop2(0x1E, 30, 30, 128 + 5));
        words.extend_from_slice(&enc_smem(0x03, 40, 9, 30, 0x00));
        words.extend_from_slice(&enc_mimg(0x00, 0xF, 3, 0, 4, 10, 0)); // dim=3 (CUBE)

        // Merge 1:
        let merge1_byte = words.len() * 4;
        words[br1_idx] = enc_sopp(0x04, branch_simm(br1_idx * 4, merge1_byte));

        // Branch 2: if (s20 == 2) [provable] or if (s21 == 2) [opaque] -> 2D_ARRAY load
        if provable_guards {
            words.push(enc_sopc(0x06, 20, 128 + 2)); // s_cmp_eq_u32 s20, 2
        } else {
            words.push(enc_sopc(0x06, 21, 128 + 2)); // s_cmp_eq_u32 s21, 2
        }
        let br2_idx = words.len();
        words.push(enc_sopp(0x04, 0)); // s_cbranch_scc0 -> merge2 (patched below)
        // Body 2 (2D_ARRAY): second in-place s_lshl_b32 s30, s30, 5!
        words.push(enc_sop2(0x1E, 30, 30, 128 + 5));
        words.extend_from_slice(&enc_smem(0x03, 40, 9, 30, 0x00));
        words.extend_from_slice(&enc_mimg(0x00, 0xF, 4, 0, 4, 10, 0)); // dim=4 (2D_ARRAY)

        // Merge 2:
        let merge2_byte = words.len() * 4;
        words[br2_idx] = enc_sopp(0x04, branch_simm(br2_idx * 4, merge2_byte));

        words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 14, 0));
        words.push(enc_sopp(0x01, 0));

        let out = translate_compute(&words);
        verify_sidecar_roundtrip(&out, ShaderStage::Compute);
        assert!(
            out.bindings.iter().all(|b| b.source.is_some()),
            "C7 (provable={provable_guards}) must resolve BOTH cube and 2d-array with 0 unresolved: {:#?}",
            out.bindings
        );
        let lane_tex_count = out
            .bindings
            .iter()
            .filter(|b| {
                matches!(
                    b.source,
                    Some(WgslBindingSource::LaneIndexedResourceHeap(h))
                        if h.shift == 5 && h.window_base.is_some()
                )
            })
            .count();
        assert!(
            lane_tex_count >= 1,
            "C7 (provable={provable_guards}) must preserve LaneIndexedResourceHeap(shift=5, window_base): {:#?}",
            out.bindings
        );
        assert!(
            out.wgsl.contains("texture_2d_array") && out.wgsl.matches("textureLoad(").count() >= 2,
            "C7 (provable={provable_guards}) must emit BOTH cube and 2d-array loads without falling back to unresolved:\n{}",
            out.wgsl
        );
    }
}

#[test]
fn c7_cbv_dword_and_cbv2_dword_survive_execz_bypass_and_in_place_shift_reuse() {
    // Also verify `CbvDword` & `Cbv2Dword` survive `s_cbranch_execz` bypass (`ExeczCbvDword` /
    // `ExeczCbv2Dword`) and mutually-exclusive in-place `s_lshl_b32 sR, sR, 5` across `cube` +
    // `2d-array` branches!
    let mut words: Vec<u32> = Vec::new();
    words.push(enc_sop1(0x03, 16, 4));
    words.push(enc_sop1(0x03, 17, 128));
    words.push(enc_sop1(0x03, 18, 6));
    words.push(enc_sop1(0x03, 19, 128));
    words.extend_from_slice(&enc_smem(0x02, 24, 8, 0x7D, 0x00)); // cbvA
    words.extend_from_slice(&enc_smem(0x02, 28, 8, 0x7D, 0x20)); // cbvB
    words.extend_from_slice(&enc_smem(0x03, 56, 8, 0x7D, 0x40)); // output UAV
    // s30 = cbvB[cbvA@0x04 * 16 + 0x08] (Cbv2Dword!)
    words.extend_from_slice(&enc_smem(0x08, 31, 12, 0x7D, 0x04));
    words.push(enc_sop2(0x1E, 31, 31, 128 + 4));
    words.extend_from_slice(&enc_smem(0x08, 30, 14, 31, 0x08));
    // s_cbranch_execz -> merge1 (bypasses cube block!)
    for v in 4..8 {
        words.push(enc_vop1(0x01, v, 128));
    }
    let br_execz = words.len();
    words.push(enc_sopp(0x08, 0)); // s_cbranch_execz -> merge1
    // Cube block: in-place s_lshl_b32 s30, s30, 5
    words.push(enc_sop2(0x1E, 30, 30, 128 + 5));
    words.extend_from_slice(&enc_smem(0x03, 40, 9, 30, 0x00));
    words.extend_from_slice(&enc_mimg(0x00, 0xF, 3, 0, 4, 10, 0)); // dim=3 (CUBE)

    let merge1_byte = words.len() * 4;
    words[br_execz] = enc_sopp(0x08, branch_simm(br_execz * 4, merge1_byte));

    // Second block (2D_ARRAY): in-place s_lshl_b32 s30, s30, 5 on joined `ExeczCbv2Dword ⊔ ScaledCbv2Dword`!
    words.push(enc_sop2(0x1E, 30, 30, 128 + 5));
    words.extend_from_slice(&enc_smem(0x03, 40, 9, 30, 0x00));
    words.extend_from_slice(&enc_mimg(0x00, 0xF, 4, 0, 4, 10, 0)); // dim=4 (2D_ARRAY)

    words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 14, 0));
    words.push(enc_sopp(0x01, 0));

    let out = translate_compute(&words);
    verify_sidecar_roundtrip(&out, ShaderStage::Compute);
    assert!(
        out.bindings.iter().all(|b| b.source.is_some()),
        "C7 Cbv2Dword across execz bypass + in-place shift must have 0 unresolved: {:#?}",
        out.bindings
    );
    assert!(
        out.bindings.iter().any(|b| matches!(
            b.source,
            Some(WgslBindingSource::Cbv2IndexedResourceHeap {
                cbv_index_stride: 16,
                ..
            })
        )),
        "expected Cbv2IndexedResourceHeap preserved across execz + C7 shift join: {:#?}",
        out.bindings
    );
    assert!(
        out.wgsl.contains("texture_2d_array") && out.wgsl.matches("textureLoad(").count() >= 2,
        "expected both cube and 2d-array texture loads resolved:\n{}",
        out.wgsl
    );
}
