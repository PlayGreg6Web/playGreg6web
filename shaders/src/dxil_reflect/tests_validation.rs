use crate::convert::ShaderStage;
use crate::reflect::{
    BindingLayout, BufferBindingType, D3dRegister, RegisterClass, RegisterConvention, ResourceKind,
    SamplerBindingType, TextureSampleType, TextureViewDimension,
};

use super::sig_elem;
use super::super::test_builders::*;
use super::super::*;

#[test]
fn rejects_duplicate_and_overlapping_register_indices_with_clean_diagnostics() {
    let dxil = build_dxil_chunk(0, 6, 6); // ps_6_6

    // 1. Two root CBVs targeting b0 space0 with overlapping visibility (All + Pixel).
    let dup_cbv = RootSignature {
        version: RootSignatureVersion::V1_1,
        flags: 0,
        parameters: vec![
            RootParameter {
                visibility: D3dShaderVisibility::All,
                kind: RootParameterKind::Cbv {
                    shader_register: 0,
                    register_space: 0,
                    flags: 0,
                },
            },
            RootParameter {
                visibility: D3dShaderVisibility::Pixel,
                kind: RootParameterKind::Cbv {
                    shader_register: 0,
                    register_space: 0,
                    flags: 0,
                },
            },
        ],
        static_samplers: vec![],
    };
    let c1 = build_container(&[(*b"DXIL", &dxil), (*b"RTS0", &encode_rts0(&dup_cbv))]);
    assert!(matches!(
        reflect_dxil_bytes(&c1),
        Err(DxilReflectError::DuplicateRegister {
            register: D3dRegister {
                class: RegisterClass::B,
                index: 0,
                space: 0,
            },
            ..
        })
    ));

    // 2. Overlapping descriptor table ranges within the same visibility (t0..=t2 and t2..=t3).
    let overlap_ranges = RootSignature {
        version: RootSignatureVersion::V1_1,
        flags: 0,
        parameters: vec![RootParameter {
            visibility: D3dShaderVisibility::Pixel,
            kind: RootParameterKind::DescriptorTable(vec![
                DescriptorRange {
                    range_type: DescriptorRangeType::Srv,
                    num_descriptors: 3,
                    base_shader_register: 0,
                    register_space: 0,
                    flags: 0,
                    offset_in_descriptors_from_table_start: 0,
                },
                DescriptorRange {
                    range_type: DescriptorRangeType::Srv,
                    num_descriptors: 2,
                    base_shader_register: 2,
                    register_space: 0,
                    flags: 0,
                    offset_in_descriptors_from_table_start: 3,
                },
            ]),
        }],
        static_samplers: vec![],
    };
    let c2 = build_container(&[(*b"DXIL", &dxil), (*b"RTS0", &encode_rts0(&overlap_ranges))]);
    assert!(matches!(
        reflect_dxil_bytes(&c2),
        Err(DxilReflectError::DuplicateRegister {
            register: D3dRegister {
                class: RegisterClass::T,
                index: 2,
                space: 0,
            },
            ..
        })
    ));

    // 3. Unbounded descriptor range overlapping a concrete SRV on the same stage.
    let overlap_unbounded = RootSignature {
        version: RootSignatureVersion::V1_1,
        flags: 0,
        parameters: vec![
            RootParameter {
                visibility: D3dShaderVisibility::All,
                kind: RootParameterKind::DescriptorTable(vec![DescriptorRange {
                    range_type: DescriptorRangeType::Srv,
                    num_descriptors: u32::MAX,
                    base_shader_register: 0,
                    register_space: 1,
                    flags: 0,
                    offset_in_descriptors_from_table_start: 0,
                }]),
            },
            RootParameter {
                visibility: D3dShaderVisibility::All,
                kind: RootParameterKind::Srv {
                    shader_register: 5,
                    register_space: 1,
                    flags: 0,
                },
            },
        ],
        static_samplers: vec![],
    };
    let c3 = build_container(&[
        (*b"DXIL", &dxil),
        (*b"RTS0", &encode_rts0(&overlap_unbounded)),
    ]);
    assert!(matches!(
        reflect_dxil_bytes(&c3),
        Err(DxilReflectError::DuplicateRegister {
            register: D3dRegister {
                class: RegisterClass::T,
                index: 5,
                space: 1,
            },
            ..
        })
    ));

    // 4. Table sampler colliding with static sampler on the same stage and register.
    let dup_sampler = RootSignature {
        version: RootSignatureVersion::V1_1,
        flags: 0,
        parameters: vec![RootParameter {
            visibility: D3dShaderVisibility::Pixel,
            kind: RootParameterKind::DescriptorTable(vec![DescriptorRange {
                range_type: DescriptorRangeType::Sampler,
                num_descriptors: 1,
                base_shader_register: 0,
                register_space: 0,
                flags: 0,
                offset_in_descriptors_from_table_start: 0,
            }]),
        }],
        static_samplers: vec![sample_static_sampler(
            0,
            0,
            D3dShaderVisibility::Pixel,
            false,
        )],
    };
    let c4 = build_container(&[(*b"DXIL", &dxil), (*b"RTS0", &encode_rts0(&dup_sampler))]);
    assert!(matches!(
        reflect_dxil_bytes(&c4),
        Err(DxilReflectError::DuplicateRegister {
            register: D3dRegister {
                class: RegisterClass::S,
                index: 0,
                space: 0,
            },
            ..
        })
    ));

    // 5. Disjoint stages (Vertex vs Pixel) with INCOMPATIBLE layouts on the same t0 space0
    // (root SRV buffer vs table SRV texture) must return DuplicateRegister.
    let incompatible_cross_stage = RootSignature {
        version: RootSignatureVersion::V1_1,
        flags: 0,
        parameters: vec![
            RootParameter {
                visibility: D3dShaderVisibility::Vertex,
                kind: RootParameterKind::Srv {
                    shader_register: 0,
                    register_space: 0,
                    flags: 0,
                },
            },
            RootParameter {
                visibility: D3dShaderVisibility::Pixel,
                kind: RootParameterKind::DescriptorTable(vec![DescriptorRange {
                    range_type: DescriptorRangeType::Srv,
                    num_descriptors: 1,
                    base_shader_register: 0,
                    register_space: 0,
                    flags: 0,
                    offset_in_descriptors_from_table_start: 0,
                }]),
            },
        ],
        static_samplers: vec![],
    };
    let c5 = build_container(&[
        (*b"DXIL", &dxil),
        (*b"RTS0", &encode_rts0(&incompatible_cross_stage)),
    ]);
    assert!(matches!(
        reflect_dxil_bytes(&c5),
        Err(DxilReflectError::DuplicateRegister {
            register: D3dRegister {
                class: RegisterClass::T,
                index: 0,
                space: 0,
            },
            ..
        })
    ));

    // 6. PSV0-only container with overlapping resource bindings must fail cleanly.
    let psv_dup = encode_psv0(
        0,
        [0, 0, 0],
        &[
            PsvResourceBinding {
                res_type: 2, // CBV
                space: 0,
                lower_bound: 0,
                upper_bound: 2,
                res_kind: Some(0),
                res_flags: Some(0),
            },
            PsvResourceBinding {
                res_type: 2, // CBV overlapping b1
                space: 0,
                lower_bound: 1,
                upper_bound: 1,
                res_kind: Some(0),
                res_flags: Some(0),
            },
        ],
    );
    let c6 = build_container(&[(*b"DXIL", &dxil), (*b"PSV0", &psv_dup)]);
    assert!(matches!(
        reflect_dxil_bytes(&c6),
        Err(DxilReflectError::DuplicateRegister {
            register: D3dRegister {
                class: RegisterClass::B,
                index: 1,
                space: 0,
            },
            ..
        })
    ));
}

#[test]
fn guards_truncated_malformed_and_overflowing_chunks_against_panics() {
    // 1. Truncated DXIL chunk (< 24B) inside a valid DXBC container.
    let trunc_dxil = build_container(&[(*b"DXIL", &[0u8; 12])]);
    assert!(matches!(
        reflect_dxil_bytes(&trunc_dxil),
        Err(DxilReflectError::TruncatedChunk {
            fourcc: "DXIL",
            actual: 12,
            expected_min: 24,
        })
    ));

    // 2. DXIL chunk with out-of-range / overflowing bitcode_offset.
    let mut bad_dxil = build_dxil_chunk(0, 6, 6);
    bad_dxil[16..20].copy_from_slice(&u32::MAX.to_le_bytes()); // bitcode_offset = u32::MAX
    let bad_dxil_container = build_container(&[(*b"DXIL", &bad_dxil)]);
    assert!(matches!(
        reflect_dxil_bytes(&bad_dxil_container),
        Err(DxilReflectError::OutOfBounds { fourcc: "DXIL", .. }
            | DxilReflectError::Overflow { fourcc: "DXIL", .. })
    ));

    // 3. Truncated SHDR chunk (< 8B).
    let trunc_shdr = build_container(&[(*b"SHDR", &[1, 2, 3, 4])]);
    assert!(matches!(
        reflect_dxil_bytes(&trunc_shdr),
        Err(DxilReflectError::TruncatedChunk {
            fourcc: "SHDR",
            actual: 4,
            expected_min: 8,
        })
    ));

    // 4. RTS0 parameter data_off pointing inside header (< 24).
    let mut header_alias_param = vec![0u8; 36];
    header_alias_param[0..4].copy_from_slice(&2u32.to_le_bytes());
    header_alias_param[4..8].copy_from_slice(&1u32.to_le_bytes());
    header_alias_param[8..12].copy_from_slice(&24u32.to_le_bytes());
    header_alias_param[24..28].copy_from_slice(&2u32.to_le_bytes()); // Root CBV
    header_alias_param[28..32].copy_from_slice(&0u32.to_le_bytes()); // All
    header_alias_param[32..36].copy_from_slice(&4u32.to_le_bytes()); // inside header!
    assert!(matches!(
        parse_rts0_chunk(&header_alias_param),
        Err(DxilReflectError::OutOfBounds { fourcc: "RTS0", .. })
    ));

    // 5. RTS0 descriptor range register-index overflow (base = u32::MAX, count = 2).
    let overflow_rs = RootSignature {
        version: RootSignatureVersion::V1_1,
        flags: 0,
        parameters: vec![RootParameter {
            visibility: D3dShaderVisibility::All,
            kind: RootParameterKind::DescriptorTable(vec![DescriptorRange {
                range_type: DescriptorRangeType::Srv,
                num_descriptors: 2,
                base_shader_register: u32::MAX,
                register_space: 0,
                flags: 0,
                offset_in_descriptors_from_table_start: 0,
            }]),
        }],
        static_samplers: vec![],
    };
    assert!(matches!(
        parse_rts0_chunk(&encode_rts0(&overflow_rs)),
        Err(DxilReflectError::Overflow { fourcc: "RTS0", .. })
    ));

    // 6. RTS0 invalid descriptor range type (raw = 9).
    let mut bad_range_type = encode_rts0(&RootSignature {
        version: RootSignatureVersion::V1_1,
        flags: 0,
        parameters: vec![RootParameter {
            visibility: D3dShaderVisibility::All,
            kind: RootParameterKind::DescriptorTable(vec![DescriptorRange {
                range_type: DescriptorRangeType::Srv,
                num_descriptors: 1,
                base_shader_register: 0,
                register_space: 0,
                flags: 0,
                offset_in_descriptors_from_table_start: 0,
            }]),
        }],
        static_samplers: vec![],
    });
    // Header (24) + 1 param header (12) + table header (8) = byte 44 is range_type.
    bad_range_type[44..48].copy_from_slice(&9u32.to_le_bytes());
    assert!(matches!(
        parse_rts0_chunk(&bad_range_type),
        Err(DxilReflectError::InvalidDescriptorRangeType {
            param_index: 0,
            range_index: 0,
            raw: 9,
        })
    ));

    // 7. ISG1 semantic name offset pointing into header (< 8).
    let mut header_alias_sig = encode_signature(
        true,
        &[sig_elem("POSITION", 0, 0, SignatureComponentType::Float32, 0, 0x7)],
    );
    // Header (8) + stream (4) = byte 12 is name_offset in ISG1.
    header_alias_sig[12..16].copy_from_slice(&0u32.to_le_bytes());
    assert!(matches!(
        parse_signature_elements(*b"ISG1", &header_alias_sig),
        Err(DxilReflectError::InvalidSignatureString { fourcc: "ISG1", .. })
    ));

    // 8. PSV0 runtime_info_size < 24.
    let mut tiny_psv = vec![0u8; 20];
    tiny_psv[0..4].copy_from_slice(&12u32.to_le_bytes());
    assert!(matches!(
        parse_psv0_chunk(&tiny_psv),
        Err(DxilReflectError::TruncatedChunk {
            fourcc: "PSV0",
            actual: 12,
            expected_min: 24,
        })
    ));

    // 9. PSV0 truncated trailing resource_count (2 bytes after runtime info).
    let mut trunc_psv_tail = vec![0u8; 4 + 48 + 2];
    trunc_psv_tail[0..4].copy_from_slice(&48u32.to_le_bytes());
    assert!(matches!(
        parse_psv0_chunk(&trunc_psv_tail),
        Err(DxilReflectError::TruncatedChunk {
            fourcc: "PSV0",
            actual: 2,
            expected_min: 4,
        })
    ));

    // 10. PSV0 inverted register bounds (lower_bound > upper_bound).
    let inverted_psv = encode_psv0(
        0,
        [0, 0, 0],
        &[PsvResourceBinding {
            res_type: 3,
            space: 0,
            lower_bound: 8,
            upper_bound: 3,
            res_kind: Some(2),
            res_flags: Some(0),
        }],
    );
    assert!(matches!(
        parse_psv0_chunk(&inverted_psv),
        Err(DxilReflectError::InvalidResourceBounds {
            fourcc: "PSV0",
            index: 0,
            lower_bound: 8,
            upper_bound: 3,
        })
    ));

    // 11. Exhaustive prefix-truncation sweep over a full valid container and every chunk
    // payload: every strict prefix must return Err(...) and never panic.
    let full_rs = RootSignature {
        version: RootSignatureVersion::V1_1,
        flags: 0,
        parameters: vec![
            RootParameter {
                visibility: D3dShaderVisibility::Vertex,
                kind: RootParameterKind::Constants32Bit {
                    shader_register: 0,
                    register_space: 0,
                    num_32bit_values: 4,
                },
            },
            RootParameter {
                visibility: D3dShaderVisibility::Pixel,
                kind: RootParameterKind::DescriptorTable(vec![DescriptorRange {
                    range_type: DescriptorRangeType::Srv,
                    num_descriptors: 2,
                    base_shader_register: 0,
                    register_space: 0,
                    flags: 0,
                    offset_in_descriptors_from_table_start: 0,
                }]),
            },
        ],
        static_samplers: vec![sample_static_sampler(0, 1, D3dShaderVisibility::Pixel, false)],
    };
    let rts0 = encode_rts0(&full_rs);
    let isg1 = encode_signature(
        true,
        &[sig_elem("POSITION", 0, 0, SignatureComponentType::Float32, 0, 0x7)],
    );
    let psv0 = encode_psv0(
        5,
        [8, 8, 1],
        &[PsvResourceBinding {
            res_type: 5,
            space: 0,
            lower_bound: 0,
            upper_bound: 0,
            res_kind: Some(12),
            res_flags: Some(0),
        }],
    );
    let dxil = build_dxil_chunk(5, 6, 6);
    let full_container = build_container(&[
        (*b"DXIL", &dxil),
        (*b"RTS0", &rts0),
        (*b"ISG1", &isg1),
        (*b"PSV0", &psv0),
    ]);

    for cut in 0..rts0.len() {
        assert!(
            parse_rts0_chunk(&rts0[..cut]).is_err(),
            "truncated RTS0 prefix of {cut} bytes must fail cleanly"
        );
    }
    for cut in 0..isg1.len() {
        assert!(
            parse_signature_elements(*b"ISG1", &isg1[..cut]).is_err(),
            "truncated ISG1 prefix of {cut} bytes must fail cleanly"
        );
    }
    for cut in 0..psv0.len() {
        // Note: exact cut at 4 + 48 = 52 is a valid PSV0 with zero trailing resource table.
        if cut == 52 {
            assert!(parse_psv0_chunk(&psv0[..cut]).is_ok());
        } else {
            assert!(
                parse_psv0_chunk(&psv0[..cut]).is_err(),
                "truncated PSV0 prefix of {cut} bytes must fail cleanly"
            );
        }
    }
    for cut in 0..full_container.len() {
        assert!(
            reflect_dxil_bytes(&full_container[..cut]).is_err(),
            "truncated DXBC container prefix of {cut} bytes must fail cleanly"
        );
    }
}

#[test]
fn classifies_cbv_srv_uav_and_sampler_variants_across_rts0_and_psv0() {
    // Part A: Full RTS0 + PSV0 classification covering CBV, SRV (buffer + texture dims + MSAA),
    // UAV, and Sampler (table filtering + static filtering + static comparison).
    let rs = RootSignature {
        version: RootSignatureVersion::V1_1,
        flags: 0,
        parameters: vec![
            RootParameter {
                visibility: D3dShaderVisibility::All,
                kind: RootParameterKind::Constants32Bit {
                    shader_register: 0,
                    register_space: 0,
                    num_32bit_values: 12,
                },
            },
            RootParameter {
                visibility: D3dShaderVisibility::All,
                kind: RootParameterKind::Cbv {
                    shader_register: 1,
                    register_space: 0,
                    flags: 0,
                },
            },
            RootParameter {
                visibility: D3dShaderVisibility::All,
                kind: RootParameterKind::Srv {
                    shader_register: 0,
                    register_space: 1,
                    flags: 0,
                },
            },
            RootParameter {
                visibility: D3dShaderVisibility::All,
                kind: RootParameterKind::Uav {
                    shader_register: 0,
                    register_space: 2,
                    flags: 0,
                },
            },
            RootParameter {
                visibility: D3dShaderVisibility::All,
                kind: RootParameterKind::DescriptorTable(vec![
                    DescriptorRange {
                        range_type: DescriptorRangeType::Cbv,
                        num_descriptors: 1,
                        base_shader_register: 2,
                        register_space: 0,
                        flags: 0,
                        offset_in_descriptors_from_table_start: 0,
                    },
                    DescriptorRange {
                        range_type: DescriptorRangeType::Srv,
                        num_descriptors: 6,
                        base_shader_register: 1,
                        register_space: 1,
                        flags: 0,
                        offset_in_descriptors_from_table_start: 1,
                    },
                    DescriptorRange {
                        range_type: DescriptorRangeType::Uav,
                        num_descriptors: 1,
                        base_shader_register: 1,
                        register_space: 2,
                        flags: 0,
                        offset_in_descriptors_from_table_start: 7,
                    },
                    DescriptorRange {
                        range_type: DescriptorRangeType::Sampler,
                        num_descriptors: 1,
                        base_shader_register: 0,
                        register_space: 3,
                        flags: 0,
                        offset_in_descriptors_from_table_start: 8,
                    },
                ]),
            },
        ],
        static_samplers: vec![
            sample_static_sampler(1, 3, D3dShaderVisibility::All, false),
            sample_static_sampler(2, 3, D3dShaderVisibility::All, true),
        ],
    };

    let psv0 = encode_psv0(
        0,
        [0, 0, 0],
        &[
            PsvResourceBinding {
                res_type: 4, // SRVRaw -> ReadOnlyStorage buffer
                space: 1,
                lower_bound: 1,
                upper_bound: 1,
                res_kind: Some(10),
                res_flags: Some(0),
            },
            PsvResourceBinding {
                res_type: 3, // Texture1D
                space: 1,
                lower_bound: 2,
                upper_bound: 2,
                res_kind: Some(1),
                res_flags: Some(0),
            },
            PsvResourceBinding {
                res_type: 3, // Texture2DMS -> multisampled D2 UnfilterableFloat
                space: 1,
                lower_bound: 3,
                upper_bound: 3,
                res_kind: Some(3),
                res_flags: Some(0),
            },
            PsvResourceBinding {
                res_type: 3, // Texture3D
                space: 1,
                lower_bound: 4,
                upper_bound: 4,
                res_kind: Some(4),
                res_flags: Some(0),
            },
            PsvResourceBinding {
                res_type: 3, // TextureCubeArray
                space: 1,
                lower_bound: 5,
                upper_bound: 5,
                res_kind: Some(9),
                res_flags: Some(0),
            },
            // t6 has no PSV0 annotation -> defaults to Texture2D Float
        ],
    );

    let container = build_container(&[
        (*b"DXIL", &build_dxil_chunk(0, 6, 6)),
        (*b"RTS0", &encode_rts0(&rs)),
        (*b"PSV0", &psv0),
    ]);
    let refl = reflect_dxil_bytes(&container).expect("classification test should succeed");

    let find_reg = |class: RegisterClass, index: u32, space: u32| {
        refl.entry
            .bindings
            .iter()
            .find(|b| b.register == Some(D3dRegister { class, index, space }))
            .expect("expected reflected binding")
    };

    // CBVs (group 0)
    assert_eq!(
        find_reg(RegisterClass::B, 0, 0).layout,
        Some(BindingLayout::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: 48,
        })
    );
    assert!(find_reg(RegisterClass::B, 0, 0).root_constants);
    assert_eq!(find_reg(RegisterClass::B, 1, 0).resource, ResourceKind::Buffer);
    assert_eq!(find_reg(RegisterClass::B, 2, 0).resource, ResourceKind::Buffer);

    // SRVs (group 1)
    assert_eq!(
        find_reg(RegisterClass::T, 0, 1).layout,
        Some(BindingLayout::Buffer {
            ty: BufferBindingType::ReadOnlyStorage,
            has_dynamic_offset: false,
            min_binding_size: 0,
        })
    );
    assert_eq!(
        find_reg(RegisterClass::T, 1, 1).layout,
        Some(BindingLayout::Buffer {
            ty: BufferBindingType::ReadOnlyStorage,
            has_dynamic_offset: false,
            min_binding_size: 0,
        })
    );
    assert_eq!(
        find_reg(RegisterClass::T, 2, 1).layout,
        Some(BindingLayout::Texture {
            sample_type: TextureSampleType::Float,
            view_dimension: TextureViewDimension::D1,
            multisampled: false,
        })
    );
    assert_eq!(
        find_reg(RegisterClass::T, 3, 1).layout,
        Some(BindingLayout::Texture {
            sample_type: TextureSampleType::UnfilterableFloat,
            view_dimension: TextureViewDimension::D2,
            multisampled: true,
        })
    );
    assert_eq!(
        find_reg(RegisterClass::T, 4, 1).layout,
        Some(BindingLayout::Texture {
            sample_type: TextureSampleType::Float,
            view_dimension: TextureViewDimension::D3,
            multisampled: false,
        })
    );
    assert_eq!(
        find_reg(RegisterClass::T, 5, 1).layout,
        Some(BindingLayout::Texture {
            sample_type: TextureSampleType::Float,
            view_dimension: TextureViewDimension::CubeArray,
            multisampled: false,
        })
    );
    assert_eq!(
        find_reg(RegisterClass::T, 6, 1).layout,
        Some(BindingLayout::Texture {
            sample_type: TextureSampleType::Float,
            view_dimension: TextureViewDimension::D2,
            multisampled: false,
        })
    );

    // UAVs (group 2)
    for idx in [0u32, 1u32] {
        assert_eq!(
            find_reg(RegisterClass::U, idx, 2).layout,
            Some(BindingLayout::Buffer {
                ty: BufferBindingType::Storage,
                has_dynamic_offset: false,
                min_binding_size: 0,
            })
        );
    }

    // Samplers (group 3)
    assert_eq!(
        find_reg(RegisterClass::S, 0, 3).layout,
        Some(BindingLayout::Sampler {
            ty: SamplerBindingType::Filtering,
        })
    );
    assert_eq!(
        find_reg(RegisterClass::S, 1, 3).layout,
        Some(BindingLayout::Sampler {
            ty: SamplerBindingType::Filtering,
        })
    );
    assert_eq!(
        find_reg(RegisterClass::S, 2, 3).layout,
        Some(BindingLayout::Sampler {
            ty: SamplerBindingType::Comparison,
        })
    );

    // Part B: PSV0-only fallback (no RTS0 chunk) classifies all 4 register classes canonically.
    let psv_only = encode_psv0(
        5,
        [16, 4, 1],
        &[
            PsvResourceBinding {
                res_type: 1, // Sampler s0
                space: 0,
                lower_bound: 0,
                upper_bound: 0,
                res_kind: Some(14),
                res_flags: Some(0),
            },
            PsvResourceBinding {
                res_type: 8, // UAVStructured u0
                space: 0,
                lower_bound: 0,
                upper_bound: 0,
                res_kind: Some(12),
                res_flags: Some(0),
            },
            PsvResourceBinding {
                res_type: 5, // SRVStructured t0
                space: 0,
                lower_bound: 0,
                upper_bound: 0,
                res_kind: Some(12),
                res_flags: Some(0),
            },
            PsvResourceBinding {
                res_type: 2, // CBV b0
                space: 0,
                lower_bound: 0,
                upper_bound: 0,
                res_kind: Some(13),
                res_flags: Some(0),
            },
        ],
    );
    let psv_container =
        build_container(&[(*b"DXIL", &build_dxil_chunk(5, 6, 6)), (*b"PSV0", &psv_only)]);
    let psv_refl = reflect_dxil_bytes(&psv_container).expect("PSV0-only reflection should succeed");
    assert_eq!(psv_refl.entry.stage, ShaderStage::Compute);
    assert_eq!(psv_refl.entry.workgroup_size, Some([16, 4, 1]));
    let classes: Vec<RegisterClass> = psv_refl
        .entry
        .bindings
        .iter()
        .map(|b| b.register.unwrap().class)
        .collect();
    // Canonical order: B (CBV) -> T (SRV) -> U (UAV) -> S (Sampler)
    assert_eq!(
        classes,
        vec![
            RegisterClass::B,
            RegisterClass::T,
            RegisterClass::U,
            RegisterClass::S,
        ]
    );
}

#[test]
fn manifest_dedup_is_order_independent_and_detects_shader_hash_collisions() {
    let rs = RootSignature {
        version: RootSignatureVersion::V1_1,
        flags: 0,
        parameters: vec![RootParameter {
            visibility: D3dShaderVisibility::All,
            kind: RootParameterKind::Cbv {
                shader_register: 0,
                register_space: 0,
                flags: 0,
            },
        }],
        static_samplers: vec![],
    };
    let bytes = build_container(&[
        (*b"DXIL", &build_dxil_chunk(5, 6, 6)),
        (*b"RTS0", &encode_rts0(&rs)),
    ]);
    let conv = RegisterConvention::default();
    let refl_z = reflect_dxil_bytes_with_options(&bytes, Some("z_menu.dxil"), &conv).unwrap();
    let refl_a = reflect_dxil_bytes_with_options(&bytes, Some("a_menu.dxil"), &conv).unwrap();

    let errs = vec![
        DxilReflectionErrorRecord {
            source: "bad.dxil".to_string(),
            error: "truncated".to_string(),
        },
        DxilReflectionErrorRecord {
            source: "bad.dxil".to_string(),
            error: "truncated".to_string(),
        },
    ];

    let m_za =
        build_dxil_reflection_manifest(&[refl_z.clone(), refl_a.clone()], &errs, &conv).unwrap();
    let m_az =
        build_dxil_reflection_manifest(&[refl_a.clone(), refl_z.clone()], &errs, &conv).unwrap();
    assert_eq!(m_za.render_json(), m_az.render_json());
    assert_eq!(
        m_za.shaders.values().next().unwrap().source.as_deref(),
        Some("a_menu.dxil")
    );
    assert_eq!(m_za.errors.len(), 1);

    // Synthetic hash collision (same hash, different entry stage) must error cleanly.
    let mut collided = refl_a.clone();
    collided.entry.stage = ShaderStage::Fragment;
    assert!(matches!(
        build_dxil_reflection_manifest(&[refl_a, collided], &[], &conv),
        Err(DxilReflectError::HashCollision {
            table: "shaders",
            ..
        })
    ));
}
