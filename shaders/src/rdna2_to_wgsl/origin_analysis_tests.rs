use super::*;
use super::origin_step_helpers::CbvMaskedByteOffset;
use crate::convert::ShaderStage;
use crate::rdna2_to_wgsl::{CbvIndexedHeapSource, CbvRefSource, CbvRootIndexOffset};
use crate::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, translate_rdna2_to_wgsl,
};
use crate::reflect::{
    SidecarBuildOptions, SidecarStageInput, StageReflectionSidecar,
    validate_bindless_binding_strides,
};

fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
    (0b1011_1110_1u32 << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(op) << 8)
        | u32::from(ssrc0)
}

fn enc_sopk(op: u8, sdst: u8, simm16: i16) -> u32 {
    (0b1011u32 << 28)
        | (u32::from(op & 0x1F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | u32::from(simm16 as u16)
}

fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b10u32 << 30)
        | (u32::from(op & 0x7F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_sopp(op: u8, simm16: u16) -> u32 {
    (0b1011_1111_1u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
}

fn enc_smem(op: u8, sdata: u8, sbase: u8, soffset: u8, offset: i32) -> [u32; 2] {
    let w0 = (0b1111_01u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase & 0x3F);
    let w1 = (u32::from(soffset & 0x7F) << 25) | ((offset as u32) & 0x001F_FFFF);
    [w0, w1]
}

fn enc_mimg_load(vaddr: u8, vdata: u8, srsrc: u8) -> [u32; 2] {
    let w0 = (0b1111_00u32 << 26) | (0xFu32 << 8) | (1u32 << 3);
    let w1 = (u32::from(srsrc & 0x1F) << 16) | (u32::from(vdata) << 8) | u32::from(vaddr);
    [w0, w1]
}

fn enc_mimg_sample_lz(vaddr: u8, vdata: u8, srsrc: u8, ssamp: u8) -> [u32; 2] {
    let w0 = (0b1111_00u32 << 26) | (0x27u32 << 18) | (0xFu32 << 8) | (1u32 << 3);
    let w1 = (u32::from(ssamp & 0x1F) << 21)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn enc_exp_mrt0(v0: u8, v1: u8, v2: u8, v3: u8) -> [u32; 2] {
    // EXP: target=0 (mrt0), en=0xF, done=1
    let w0 = (0b1111_10u32 << 26) | (1u32 << 11) | 0xFu32;
    let w1 = u32::from(v0)
        | (u32::from(v1) << 8)
        | (u32::from(v2) << 16)
        | (u32::from(v3) << 24);
    [w0, w1]
}

fn translate_stage(
    words: &[u32],
    stage: Rdna2StageOverride,
) -> crate::rdna2_to_wgsl::Rdna2WgslOutput {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("RDNA2 translation should succeed")
}

fn assert_naga_and_sidecar_valid(
    out: &crate::rdna2_to_wgsl::Rdna2WgslOutput,
    stage: ShaderStage,
) {
    assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
    let module = naga::front::wgsl::parse_str(&out.wgsl).expect("WGSL must parse in Naga");
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .expect("WGSL must pass Naga round-trip validation");

    let stride_violations = validate_bindless_binding_strides(&out.bindings);
    assert!(
        stride_violations.is_empty(),
        "expected 0 bindless stride violations, got: {stride_violations:?}"
    );

    let sidecar = StageReflectionSidecar::build(
        &[SidecarStageInput {
            hash: 0x0000_0000_0000_c001,
            stage,
            bindings: &out.bindings,
            vertex_input_mode: &out.binding_summary.vertex_input_mode,
            vertex_inputs: &out.vertex_inputs,
            mesh_output: out.mesh_output,
            rt_arena: out.rt_arena,
            ro_pack: out.ro_pack.as_ref(),
            st_spill: out.st_spill.as_ref(),
            rect_list_expanded: out.rect_list_expanded,
            vs_outputs: &out.vs_outputs,
            ps_inputs: &out.ps_inputs,
        }],
        &SidecarBuildOptions::default(),
    );
    let sidecar_errors = sidecar.validate();
    assert!(
        sidecar_errors.is_empty(),
        "expected 0 sidecar validation errors, got: {sidecar_errors:?}"
    );
}

#[test]
fn pixel_and_neg4_cbv_indexed_texture_and_sampler_emit_stride_1() {
    // Pixel stage (user data starts at s8):
    //   s[12:13] = resource heap base from s9
    //   s[14:15] = sampler heap base from s10
    //   s[16:19] = CBV V# from Table(s8, 0)
    //   s_and_b32 s20, s11, -4                         ; root-constant byte offset (stride = 1)
    //   s_buffer_load_dwordx2 s[24:25], s[16:19], s20  ; s24 @ +0, s25 @ +4
    //   s_lshl_b32 s24, s24, 5                         ; T# stride 32
    //   s_lshl_b32 s25, s25, 4                         ; S# stride 16
    //   s_load_dwordx8 s[32:39], s[12:13], s24
    //   s_load_dwordx4 s[40:43], s[14:15], s25
    //   image_sample_lz v[4:7], v0, s[32:39], s[40:43]
    //   exp mrt0, v4, v5, v6, v7 done
    let mut w = Vec::new();
    w.push(enc_sop1(0x03, 12, 9));
    w.push(enc_sop1(0x03, 13, 0x80));
    w.push(enc_sop1(0x03, 14, 10));
    w.push(enc_sop1(0x03, 15, 0x80));
    w.extend_from_slice(&enc_smem(0x02, 16, 4, 0x7D, 0)); // sbase=4 -> s[8:9]
    w.push(enc_sop2(0x0E, 20, 11, 196)); // s_and_b32 s20, s11, -4 (inline -4 = 196)
    w.extend_from_slice(&enc_smem(0x09, 24, 8, 20, 0)); // s_buffer_load_dwordx2 s[24:25], s[16:19], s20
    w.push(enc_sop2(0x1E, 24, 24, 128 + 5));
    w.push(enc_sop2(0x1E, 25, 25, 128 + 4));
    w.extend_from_slice(&enc_smem(0x03, 32, 6, 24, 0)); // T# from s[12:13]
    w.extend_from_slice(&enc_smem(0x02, 40, 7, 25, 0)); // S# from s[14:15]
    w.extend_from_slice(&enc_mimg_sample_lz(0, 4, 8, 10));
    w.extend_from_slice(&enc_exp_mrt0(4, 5, 6, 7));
    w.push(enc_sopp(0x01, 0));

    let out = translate_stage(&w, Rdna2StageOverride::Pixel);
    assert_naga_and_sidecar_valid(&out, ShaderStage::Fragment);

    let tex = out
        .bindings
        .iter()
        .find(|b| b.kind == "texture_2d")
        .expect("expected texture_2d binding");
    assert_eq!(
        tex.source,
        Some(WgslBindingSource::CbvIndexedResourceHeap(
            CbvIndexedHeapSource {
                cbv: CbvRefSource::Table {
                    user_sgpr: 8,
                    table_byte_offset: 0,
                },
                byte_offset: 0,
                shift: 5,
                bit_offset: 0,
                mask: u32::MAX,
                stride: 32,
                index_offset: Some(CbvRootIndexOffset {
                    user_sgpr: 11,
                    stride: 1,
                }),
            }
        ))
    );
    assert_eq!(tex.unresolved_reason, None);

    let samp = out
        .bindings
        .iter()
        .find(|b| b.kind == "sampler")
        .expect("expected sampler binding");
    assert_eq!(
        samp.source,
        Some(WgslBindingSource::CbvIndexedSamplerHeap(
            CbvIndexedHeapSource {
                cbv: CbvRefSource::Table {
                    user_sgpr: 8,
                    table_byte_offset: 0,
                },
                byte_offset: 4,
                shift: 4,
                bit_offset: 0,
                mask: u32::MAX,
                stride: 16,
                index_offset: Some(CbvRootIndexOffset {
                    user_sgpr: 11,
                    stride: 1,
                }),
            }
        ))
    );
    assert_eq!(samp.unresolved_reason, None);
}

#[test]
fn commuted_literal_mask_and_const_adds_accumulate_cb_byte_offset() {
    // Tests commuted literal `0xFFFF_FFFC` + `s_add_u32` + `s_addk_i32` + `s_mov_b32` +
    // `s_buffer_load_dword offset:8`: total cb_byte_offset = 16 + 12 + 8 = 36, stride = 1.
    let mut w = Vec::new();
    w.push(enc_sop1(0x03, 12, 9));
    w.push(enc_sop1(0x03, 13, 0x80));
    w.extend_from_slice(&enc_smem(0x02, 16, 4, 0x7D, 0)); // CBV V# from Table(s8, 0)
    w.push(enc_sop2(0x0E, 20, 0xFF, 11)); // s_and_b32 s20, 0xFFFFFFFC, s11 (commuted!)
    w.push(0xFFFF_FFFC);
    w.push(enc_sop2(0x00, 20, 20, 128 + 16)); // s_add_u32 s20, s20, 16
    w.push(enc_sopk(0x0F, 20, 12)); // s_addk_i32 s20, 12
    w.push(enc_sop1(0x03, 21, 20)); // s_mov_b32 s21, s20
    w.extend_from_slice(&enc_smem(0x08, 24, 8, 21, 8)); // s_buffer_load_dword s24, s[16:19], s21 offset:8
    w.push(enc_sop2(0x1E, 24, 24, 128 + 5));
    w.extend_from_slice(&enc_smem(0x03, 32, 6, 24, 0));
    w.extend_from_slice(&enc_mimg_load(0, 4, 8));
    w.extend_from_slice(&enc_exp_mrt0(4, 5, 6, 7));
    w.push(enc_sopp(0x01, 0));

    let out = translate_stage(&w, Rdna2StageOverride::Pixel);
    assert_naga_and_sidecar_valid(&out, ShaderStage::Fragment);

    let tex = out
        .bindings
        .iter()
        .find(|b| b.kind == "texture_2d")
        .expect("expected texture_2d binding");
    assert_eq!(
        tex.source,
        Some(WgslBindingSource::CbvIndexedResourceHeap(
            CbvIndexedHeapSource {
                cbv: CbvRefSource::Table {
                    user_sgpr: 8,
                    table_byte_offset: 0,
                },
                byte_offset: 36,
                shift: 5,
                bit_offset: 0,
                mask: u32::MAX,
                stride: 32,
                index_offset: Some(CbvRootIndexOffset {
                    user_sgpr: 11,
                    stride: 1,
                }),
            }
        ))
    );
}

#[test]
fn andn2_3_and_indexed_cbv_ptr_add_emit_stride_1() {
    // `s_andn2_b32 s20, s11, 3` (`s11 & ~3`) added into a 2-level CBV base VA (`TableDesc`)
    // via `s_add_u32` + `s_addc_u32` -> `IndexedCbvPtr` with `stride: 1` -> `s_load_dword`.
    let mut w = Vec::new();
    w.push(enc_sop1(0x03, 12, 9));
    w.push(enc_sop1(0x03, 13, 0x80));
    w.extend_from_slice(&enc_smem(0x01, 16, 4, 0x7D, 0)); // s_load_dwordx2 s[16:17], s[8:9], 0 (CBV ptr)
    w.push(enc_sop2(0x14, 20, 11, 128 + 3)); // s_andn2_b32 s20, s11, 3
    w.push(enc_sop2(0x00, 16, 16, 20)); // s_add_u32 s16, s16, s20 -> IndexedCbvPtr(stride=1)
    w.push(enc_sop2(0x04, 17, 17, 128)); // s_addc_u32 s17, s17, 0
    w.extend_from_slice(&enc_smem(0x00, 24, 8, 0x7D, 16)); // s_load_dword s24, s[16:17], 16
    w.push(enc_sop2(0x1E, 24, 24, 128 + 5));
    w.extend_from_slice(&enc_smem(0x03, 32, 6, 24, 0));
    w.extend_from_slice(&enc_mimg_load(0, 4, 8));
    w.extend_from_slice(&enc_exp_mrt0(4, 5, 6, 7));
    w.push(enc_sopp(0x01, 0));

    let out = translate_stage(&w, Rdna2StageOverride::Pixel);
    assert_naga_and_sidecar_valid(&out, ShaderStage::Fragment);

    let tex = out
        .bindings
        .iter()
        .find(|b| b.kind == "texture_2d")
        .expect("expected texture_2d binding");
    assert_eq!(
        tex.source,
        Some(WgslBindingSource::CbvIndexedResourceHeap(
            CbvIndexedHeapSource {
                cbv: CbvRefSource::Table {
                    user_sgpr: 8,
                    table_byte_offset: 0,
                },
                byte_offset: 16,
                shift: 5,
                bit_offset: 0,
                mask: u32::MAX,
                stride: 32,
                index_offset: Some(CbvRootIndexOffset {
                    user_sgpr: 11,
                    stride: 1,
                }),
            }
        ))
    );
}

#[test]
fn negative_invalid_masks_unmasked_unaligned_and_system_sgpr_do_not_emit_stride_1() {
    // 1. Invalid masks: -3 (0xFFFFFFFD), -2 (0xFFFFFFFE), -8 (0xFFFFFFF8) must NOT match stride=1.
    for bad_mask in [0xFFFF_FFFDu32, 0xFFFF_FFFEu32, 0xFFFF_FFF8u32] {
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 12, 9));
        w.push(enc_sop1(0x03, 13, 0x80));
        w.extend_from_slice(&enc_smem(0x02, 16, 4, 0x7D, 0));
        w.push(enc_sop2(0x0E, 20, 11, 0xFF));
        w.push(bad_mask);
        w.extend_from_slice(&enc_smem(0x08, 24, 8, 20, 0));
        w.push(enc_sop2(0x1E, 24, 24, 128 + 5));
        w.extend_from_slice(&enc_smem(0x03, 32, 6, 24, 0));
        w.extend_from_slice(&enc_mimg_load(0, 4, 8));
        w.extend_from_slice(&enc_exp_mrt0(4, 5, 6, 7));
        w.push(enc_sopp(0x01, 0));

        let out = translate_stage(&w, Rdna2StageOverride::Pixel);
        assert_naga_and_sidecar_valid(&out, ShaderStage::Fragment);
        let tex = out
            .bindings
            .iter()
            .find(|b| b.kind == "texture_2d")
            .expect("expected texture_2d binding");
        // The lattice keeps no shape for it; the per-draw index chain carries it (#2419 N4).
        assert!(matches!(tex.source, Some(crate::rdna2_to_wgsl::WgslBindingSource::IndexChain(_))), "{tex:?}");
    }

    // 2. Unaligned constant add (+2) after `s_and_b32 s11, -4` must NOT emit stride=1.
    {
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 12, 9));
        w.push(enc_sop1(0x03, 13, 0x80));
        w.extend_from_slice(&enc_smem(0x02, 16, 4, 0x7D, 0));
        w.push(enc_sop2(0x0E, 20, 11, 196)); // s_and_b32 s20, s11, -4
        w.push(enc_sop2(0x00, 20, 20, 128 + 2)); // s_add_u32 s20, s20, 2 (misaligned!)
        w.extend_from_slice(&enc_smem(0x08, 24, 8, 20, 0));
        w.push(enc_sop2(0x1E, 24, 24, 128 + 5));
        w.extend_from_slice(&enc_smem(0x03, 32, 6, 24, 0));
        w.extend_from_slice(&enc_mimg_load(0, 4, 8));
        w.extend_from_slice(&enc_exp_mrt0(4, 5, 6, 7));
        w.push(enc_sopp(0x01, 0));

        let out = translate_stage(&w, Rdna2StageOverride::Pixel);
        assert_naga_and_sidecar_valid(&out, ShaderStage::Fragment);
        let tex = out
            .bindings
            .iter()
            .find(|b| b.kind == "texture_2d")
            .expect("expected texture_2d binding");
        // The lattice keeps no shape for it; the per-draw index chain carries it (#2419 N4).
        assert!(matches!(tex.source, Some(crate::rdna2_to_wgsl::WgslBindingSource::IndexChain(_))), "{tex:?}");
    }

    // 3. System SGPR (`s2`, below pixel user-data base s8) masked with -4 must NOT emit stride=1.
    {
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 12, 9));
        w.push(enc_sop1(0x03, 13, 0x80));
        w.extend_from_slice(&enc_smem(0x02, 16, 4, 0x7D, 0));
        w.push(enc_sop2(0x0E, 20, 2, 196)); // s_and_b32 s20, s2 (system SGPR!), -4
        w.extend_from_slice(&enc_smem(0x08, 24, 8, 20, 0));
        w.push(enc_sop2(0x1E, 24, 24, 128 + 5));
        w.extend_from_slice(&enc_smem(0x03, 32, 6, 24, 0));
        w.extend_from_slice(&enc_mimg_load(0, 4, 8));
        w.extend_from_slice(&enc_exp_mrt0(4, 5, 6, 7));
        w.push(enc_sopp(0x01, 0));

        let bytes: Vec<u8> = w.iter().flat_map(|d| d.to_le_bytes()).collect();
        let active = crate::rdna2::decode_program(&bytes);
        let origin = analyze_vsharp_indirections_with_excluded_user_sgprs(
            &bytes,
            &active,
            ShaderStage::Fragment,
            false,
            0,
        );
        assert!(
            origin.inst_tex_keys.is_empty(),
            "system SGPR s2 must NOT emit CbvIndexedResourceHeap stride=1 in origin_analysis: {:?}",
            origin.inst_tex_keys
        );
        assert!(
            origin
                .inst_tex_unresolved_reasons
                .values()
                .any(|r| *r == crate::rdna2_to_wgsl::unresolved_reason::UnresolvedReason::DynamicOffsetUnbounded),
            "origin_analysis must leave system SGPR s2 as DynamicOffsetUnbounded"
        );

        let out = translate_stage(&w, Rdna2StageOverride::Pixel);
        assert_naga_and_sidecar_valid(&out, ShaderStage::Fragment);
        assert!(
            out.bindings.iter().all(|b| !matches!(
                b.source,
                Some(
                    crate::rdna2_to_wgsl::WgslBindingSource::CbvIndexedResourceHeap(_)
                        | crate::rdna2_to_wgsl::WgslBindingSource::IndexChain(_)
                )
            )),
            "system SGPR s2 must NOT emit CPU CbvIndexedResourceHeap or IndexChain: {:?}",
            out.bindings
        );
    }
}

#[test]
fn cbv_byte_offset_state_join_is_monotonic() {
    let m1 = CbvMaskedByteOffset {
        user_sgpr: 11,
        byte_offset: 16,
    };
    let m2 = CbvMaskedByteOffset {
        user_sgpr: 11,
        byte_offset: 32,
    };
    let mut dst = CbvByteOffsetState::default();
    let mut src = CbvByteOffsetState::default();
    src.set(20, Some(m1));

    let mut dst_origins = [SgprOrigin::Unwritten; TRACKED_SGPR_COUNT];
    let mut src_origins = [SgprOrigin::Unwritten; TRACKED_SGPR_COUNT];
    src_origins[20] = SgprOrigin::UserTable {
        user_sgpr: 11,
        byte_offset: 16,
    };

    // Unwritten + Some(m1) -> Some(m1)
    assert!(dst.join_from(&dst_origins, &src, &src_origins));
    assert_eq!(dst.get(20), Some(m1));

    // Same value on both non-Unwritten arms -> stable (no change)
    dst_origins[20] = src_origins[20];
    assert!(!dst.join_from(&dst_origins, &src, &src_origins));
    assert_eq!(dst.get(20), Some(m1));

    // Conflicting offset on another arm -> drops monotonically to None
    src.set(20, Some(m2));
    assert!(dst.join_from(&dst_origins, &src, &src_origins));
    assert_eq!(dst.get(20), None);
    // Joining again stays None (fixed point)
    assert!(!dst.join_from(&dst_origins, &src, &src_origins));
}
