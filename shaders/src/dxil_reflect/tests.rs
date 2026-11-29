use std::collections::BTreeSet;
use std::path::Path;

use crate::compat::WEBGPU_MAX_BIND_GROUPS;
use crate::convert::ShaderStage;
use crate::reflect::{
    BindingLayout, BufferBindingType, D3dRegister, LayoutEntry, LoweringKind, RegisterClass,
    RegisterConvention, SamplerBindingType, ShaderIo, TextureSampleType, TextureViewDimension,
    VISIBILITY_COMPUTE, VISIBILITY_FRAGMENT, VISIBILITY_VERTEX,
};

use super::types::D3D_NAME_TARGET;
use super::test_builders::*;
use super::*;

pub(super) fn sig_elem(
    name: &str,
    semantic_index: u32,
    system_value_type: u32,
    component_type: SignatureComponentType,
    register: u32,
    mask: u8,
) -> SignatureElement {
    SignatureElement {
        stream: 0,
        semantic_name: name.to_string(),
        semantic_index,
        system_value_type,
        component_type,
        register,
        mask,
        rw_mask: mask,
        min_precision: 0,
    }
}

#[test]
fn parses_rts0_v1_0_and_v1_1_with_all_parameter_kinds_and_static_samplers() {
    for version in [RootSignatureVersion::V1_0, RootSignatureVersion::V1_1] {
        let rs = RootSignature {
            version,
            flags: 0x0000_0001, // ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
            parameters: vec![
                RootParameter {
                    visibility: D3dShaderVisibility::Vertex,
                    kind: RootParameterKind::Constants32Bit {
                        shader_register: 0,
                        register_space: 0,
                        num_32bit_values: 16,
                    },
                },
                RootParameter {
                    visibility: D3dShaderVisibility::Vertex,
                    kind: RootParameterKind::Cbv {
                        shader_register: 1,
                        register_space: 0,
                        flags: if version == RootSignatureVersion::V1_1 {
                            0x2
                        } else {
                            0
                        },
                    },
                },
                RootParameter {
                    visibility: D3dShaderVisibility::Pixel,
                    kind: RootParameterKind::Srv {
                        shader_register: 0,
                        register_space: 1,
                        flags: if version == RootSignatureVersion::V1_1 {
                            0x4
                        } else {
                            0
                        },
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
                    visibility: D3dShaderVisibility::Pixel,
                    kind: RootParameterKind::DescriptorTable(vec![
                        DescriptorRange {
                            range_type: DescriptorRangeType::Srv,
                            num_descriptors: 2,
                            base_shader_register: 0,
                            register_space: 0,
                            flags: if version == RootSignatureVersion::V1_1 {
                                0x1
                            } else {
                                0
                            },
                            offset_in_descriptors_from_table_start: u32::MAX,
                        },
                        DescriptorRange {
                            range_type: DescriptorRangeType::Sampler,
                            num_descriptors: 1,
                            base_shader_register: 0,
                            register_space: 3,
                            flags: 0,
                            offset_in_descriptors_from_table_start: 0,
                        },
                    ]),
                },
            ],
            static_samplers: vec![
                sample_static_sampler(1, 3, D3dShaderVisibility::Pixel, false),
                sample_static_sampler(2, 3, D3dShaderVisibility::Pixel, true),
            ],
        };

        let rts0_bytes = encode_rts0(&rs);
        let parsed = parse_rts0_chunk(&rts0_bytes).expect("RTS0 chunk should parse cleanly");
        assert_eq!(parsed, rs);

        let dxil = build_dxil_chunk(1, 6, 6); // vs_6_6
        let isg1 = encode_signature(
            true,
            &[
                sig_elem("POSITION", 0, 0, SignatureComponentType::Float32, 0, 0x7),
                sig_elem("TEXCOORD", 0, 0, SignatureComponentType::Float32, 1, 0x3),
                sig_elem("COLOR", 0, 0, SignatureComponentType::Uint32, 2, 0xF),
                sig_elem("SV_VertexID", 0, 6, SignatureComponentType::Uint32, 3, 0x1),
            ],
        );
        let osg1 = encode_signature(
            true,
            &[
                sig_elem("SV_Position", 0, 1, SignatureComponentType::Float32, 0, 0xF),
                sig_elem("TEXCOORD", 0, 0, SignatureComponentType::Float32, 1, 0x3),
            ],
        );
        let mut hash_chunk = Vec::new();
        hash_chunk.extend_from_slice(&0u32.to_le_bytes());
        hash_chunk.extend_from_slice(&[0xab; 16]);

        let container = build_container(&[
            (*b"DXIL", &dxil),
            (*b"RTS0", &rts0_bytes),
            (*b"ISG1", &isg1),
            (*b"OSG1", &osg1),
            (*b"HASH", &hash_chunk),
        ]);

        let refl = reflect_dxil_bytes_with_options(
            &container,
            Some("vs_pbr.dxil"),
            &RegisterConvention::default(),
        )
        .expect("full DXIL reflection should succeed");

        assert_eq!(refl.entry.stage, ShaderStage::Vertex);
        assert!(refl.entry.layout_complete());
        assert!(refl.bind_group_remaps.is_empty());
        assert_eq!(
            refl.shader_hash_digest.as_deref(),
            Some("abababababababababababababababab")
        );
        assert_eq!(refl.pipeline_layout.bind_group_layouts.len(), 4);

        // Group 0: b0 (root constants, 64B, VERTEX), b1 (root CBV, VERTEX),
        // t0 & t1 (table SRVs -> textures, FRAGMENT, collision-free binding indices).
        let g0 = &refl.pipeline_layout.bind_group_layouts[0].entries;
        assert_eq!(g0.len(), 4);
        assert_eq!(
            g0[0],
            LayoutEntry {
                binding: 0,
                visibility: VISIBILITY_VERTEX,
                layout: BindingLayout::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: 64,
                },
            }
        );
        assert_eq!(
            g0[1],
            LayoutEntry {
                binding: 1,
                visibility: VISIBILITY_VERTEX,
                layout: BindingLayout::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: 0,
                },
            }
        );
        // t0 collided with b0 -> allocated binding 2; t1 collided with b1 -> allocated binding 3.
        assert_eq!(
            g0[2],
            LayoutEntry {
                binding: 2,
                visibility: VISIBILITY_FRAGMENT,
                layout: BindingLayout::Texture {
                    sample_type: TextureSampleType::Float,
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
            }
        );
        assert_eq!(g0[3].binding, 3);
        assert_eq!(g0[3].layout, g0[2].layout);

        // Group 1: root SRV t0 -> read-only-storage buffer, FRAGMENT
        let g1 = &refl.pipeline_layout.bind_group_layouts[1].entries;
        assert_eq!(g1.len(), 1);
        assert_eq!(
            g1[0],
            LayoutEntry {
                binding: 0,
                visibility: VISIBILITY_FRAGMENT,
                layout: BindingLayout::Buffer {
                    ty: BufferBindingType::ReadOnlyStorage,
                    has_dynamic_offset: false,
                    min_binding_size: 0,
                },
            }
        );

        // Group 2: root UAV u0 -> storage buffer, VERTEX | FRAGMENT (ALL on VS container)
        let g2 = &refl.pipeline_layout.bind_group_layouts[2].entries;
        assert_eq!(g2.len(), 1);
        assert_eq!(
            g2[0],
            LayoutEntry {
                binding: 0,
                visibility: VISIBILITY_VERTEX | VISIBILITY_FRAGMENT,
                layout: BindingLayout::Buffer {
                    ty: BufferBindingType::Storage,
                    has_dynamic_offset: false,
                    min_binding_size: 0,
                },
            }
        );

        // Group 3: table sampler s0 (filtering), static sampler s1 (filtering), static sampler s2 (comparison)
        let g3 = &refl.pipeline_layout.bind_group_layouts[3].entries;
        assert_eq!(g3.len(), 3);
        assert_eq!(
            g3[0].layout,
            BindingLayout::Sampler {
                ty: SamplerBindingType::Filtering
            }
        );
        assert_eq!(
            g3[1].layout,
            BindingLayout::Sampler {
                ty: SamplerBindingType::Filtering
            }
        );
        assert_eq!(
            g3[2].layout,
            BindingLayout::Sampler {
                ty: SamplerBindingType::Comparison
            }
        );

        // Vertex inputs from ISG1 (SV_VertexID skipped!)
        assert_eq!(
            refl.entry.vertex_inputs,
            vec![
                ShaderIo {
                    location: 0,
                    wgsl_type: "vec3<f32>".to_string(),
                    vertex_format: Some("float32x3"),
                },
                ShaderIo {
                    location: 1,
                    wgsl_type: "vec2<f32>".to_string(),
                    vertex_format: Some("float32x2"),
                },
                ShaderIo {
                    location: 2,
                    wgsl_type: "vec4<u32>".to_string(),
                    vertex_format: Some("uint32x4"),
                },
            ]
        );
        assert!(refl.entry.fragment_outputs.is_empty());

        // Root constants flag preserved on ReflectedBinding
        let rc = refl
            .entry
            .bindings
            .iter()
            .find(|b| b.group == 0 && b.binding == 0)
            .unwrap();
        assert!(rc.root_constants);
        assert_eq!(
            rc.register,
            Some(D3dRegister {
                class: RegisterClass::B,
                index: 0,
                space: 0,
            })
        );
    }
}

#[test]
fn clamps_overflow_register_spaces_above_three_into_webgpu_four_group_ceiling() {
    let rs = RootSignature {
        version: RootSignatureVersion::V1_1,
        flags: 0,
        parameters: vec![
            // Native spaces 0..=3 (each with 1 binding)
            RootParameter {
                visibility: D3dShaderVisibility::All,
                kind: RootParameterKind::Cbv {
                    shader_register: 0,
                    register_space: 0,
                    flags: 0,
                },
            },
            RootParameter {
                visibility: D3dShaderVisibility::All,
                kind: RootParameterKind::Cbv {
                    shader_register: 0,
                    register_space: 1,
                    flags: 0,
                },
            },
            RootParameter {
                visibility: D3dShaderVisibility::All,
                kind: RootParameterKind::Cbv {
                    shader_register: 0,
                    register_space: 2,
                    flags: 0,
                },
            },
            RootParameter {
                visibility: D3dShaderVisibility::All,
                kind: RootParameterKind::Cbv {
                    shader_register: 0,
                    register_space: 3,
                    flags: 0,
                },
            },
            // Overflow spaces 4, 5, 9
            RootParameter {
                visibility: D3dShaderVisibility::All,
                kind: RootParameterKind::Srv {
                    shader_register: 0,
                    register_space: 4,
                    flags: 0,
                },
            },
            RootParameter {
                visibility: D3dShaderVisibility::All,
                kind: RootParameterKind::Uav {
                    shader_register: 0,
                    register_space: 5,
                    flags: 0,
                },
            },
            RootParameter {
                visibility: D3dShaderVisibility::All,
                kind: RootParameterKind::DescriptorTable(vec![DescriptorRange {
                    range_type: DescriptorRangeType::Srv,
                    num_descriptors: 2,
                    base_shader_register: 0,
                    register_space: 9,
                    flags: 0,
                    offset_in_descriptors_from_table_start: 0,
                }]),
            },
        ],
        static_samplers: vec![],
    };

    let dxil = build_dxil_chunk(5, 6, 6); // cs_6_6
    let rts0 = encode_rts0(&rs);
    let psv0 = encode_psv0(5, [8, 8, 1], &[]);
    let container = build_container(&[(*b"DXIL", &dxil), (*b"RTS0", &rts0), (*b"PSV0", &psv0)]);

    let refl = reflect_dxil_bytes(&container).expect("overflow spaces should lower cleanly");
    assert_eq!(refl.entry.stage, ShaderStage::Compute);
    assert_eq!(refl.entry.workgroup_size, Some([8, 8, 1]));
    assert_eq!(
        refl.pipeline_layout.bind_group_layouts.len(),
        WEBGPU_MAX_BIND_GROUPS as usize
    );
    assert!(refl.limit_violations.is_empty());

    // Every emitted binding must lie within groups 0..=3 with unique (group, binding).
    let mut seen = BTreeSet::new();
    for b in &refl.entry.bindings {
        assert!(b.group < WEBGPU_MAX_BIND_GROUPS);
        assert!(seen.insert((b.group, b.binding)));
    }
    // All 4 overflow bindings (space 4 t0, space 5 u0, space 9 t0 & t1) must be recorded in remaps.
    assert_eq!(refl.bind_group_remaps.len(), 4);
    assert!(refl.bind_group_remaps.iter().all(|r| r.webgpu_group < 4));
    assert!(refl.bind_group_remaps.iter().all(|r| r.original_space >= 4));
    // Compute stage visibility on all entries
    for bgl in &refl.pipeline_layout.bind_group_layouts {
        for e in &bgl.entries {
            assert_eq!(e.visibility, VISIBILITY_COMPUTE);
        }
    }
}

#[test]
fn parses_pixel_shader_osg1_render_targets_and_psv0_resource_refinement() {
    let rs = RootSignature {
        version: RootSignatureVersion::V1_1,
        flags: RTS0_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS,
        parameters: vec![RootParameter {
            visibility: D3dShaderVisibility::All,
            kind: RootParameterKind::DescriptorTable(vec![
                DescriptorRange {
                    range_type: DescriptorRangeType::Srv,
                    num_descriptors: 2,
                    base_shader_register: 0,
                    register_space: 0,
                    flags: 0,
                    offset_in_descriptors_from_table_start: 0,
                },
                DescriptorRange {
                    range_type: DescriptorRangeType::Srv,
                    num_descriptors: u32::MAX, // unbounded bindless table
                    base_shader_register: 10,
                    register_space: 1,
                    flags: 0,
                    offset_in_descriptors_from_table_start: u32::MAX,
                },
            ]),
        }],
        static_samplers: vec![],
    };

    // PSV0 annotates t0 as StructuredBuffer (read-only-storage) and t1 as TextureCube.
    let psv0 = encode_psv0(
        0,
        [0, 0, 0],
        &[
            PsvResourceBinding {
                res_type: 5, // SRVStructured
                space: 0,
                lower_bound: 0,
                upper_bound: 0,
                res_kind: Some(12), // StructuredBuffer
                res_flags: Some(0),
            },
            PsvResourceBinding {
                res_type: 3, // SRVTyped
                space: 0,
                lower_bound: 1,
                upper_bound: 1,
                res_kind: Some(5), // TextureCube
                res_flags: Some(0),
            },
        ],
    );
    let dxil = build_dxil_chunk(0, 6, 6); // ps_6_6
    let rts0 = encode_rts0(&rs);
    let osg1 = encode_signature(
        true,
        &[
            sig_elem("SV_Target", 0, D3D_NAME_TARGET, SignatureComponentType::Float32, 0, 0xF),
            sig_elem("SV_Target", 1, D3D_NAME_TARGET, SignatureComponentType::Uint32, 1, 0x3),
            sig_elem("SV_Depth", 0, 65, SignatureComponentType::Float32, 0xFFFF_FFFF, 0x1),
        ],
    );

    let container = build_container(&[
        (*b"DXIL", &dxil),
        (*b"RTS0", &rts0),
        (*b"OSG1", &osg1),
        (*b"PSV0", &psv0),
    ]);

    let refl = reflect_dxil_bytes(&container).expect("pixel shader reflection should succeed");
    assert_eq!(refl.entry.stage, ShaderStage::Fragment);
    assert!(!refl.entry.layout_complete()); // due to unbounded bindless range t10 space1

    // DENY_VERTEX_SHADER_ROOT_ACCESS strips VERTEX bit -> visibility == FRAGMENT (2) only!
    let g0 = &refl.pipeline_layout.bind_group_layouts[0].entries;
    assert_eq!(g0.len(), 2);
    assert_eq!(
        g0[0],
        LayoutEntry {
            binding: 0,
            visibility: VISIBILITY_FRAGMENT,
            layout: BindingLayout::Buffer {
                ty: BufferBindingType::ReadOnlyStorage,
                has_dynamic_offset: false,
                min_binding_size: 0,
            },
        }
    );
    assert_eq!(
        g0[1],
        LayoutEntry {
            binding: 1,
            visibility: VISIBILITY_FRAGMENT,
            layout: BindingLayout::Texture {
                sample_type: TextureSampleType::Float,
                view_dimension: TextureViewDimension::Cube,
                multisampled: false,
            },
        }
    );

    assert_eq!(
        refl.entry.fragment_outputs,
        vec![
            ShaderIo {
                location: 0,
                wgsl_type: "vec4<f32>".to_string(),
                vertex_format: None,
            },
            ShaderIo {
                location: 1,
                wgsl_type: "vec2<u32>".to_string(),
                vertex_format: None,
            },
        ]
    );
    assert!(
        refl.entry
            .requires_lowering
            .iter()
            .any(|n| n.kind == LoweringKind::UnboundedBindingArray)
    );
}

#[test]
fn rejects_malformed_and_truncated_rts0_isg1_and_psv0_without_panicking() {
    // 1. Truncated RTS0 header
    assert!(matches!(
        parse_rts0_chunk(&[1, 0, 0, 0]),
        Err(DxilReflectError::TruncatedChunk { fourcc: "RTS0", .. })
    ));

    // 2. Unsupported RTS0 version (e.g. 99)
    let mut bad_ver = vec![0u8; 24];
    bad_ver[0..4].copy_from_slice(&99u32.to_le_bytes());
    assert!(matches!(
        parse_rts0_chunk(&bad_ver),
        Err(DxilReflectError::UnsupportedRootSignatureVersion(99))
    ));

    // 3. Overflowing parameter count
    let mut huge_params = vec![0u8; 24];
    huge_params[0..4].copy_from_slice(&2u32.to_le_bytes());
    huge_params[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    huge_params[8..12].copy_from_slice(&24u32.to_le_bytes());
    assert!(matches!(
        parse_rts0_chunk(&huge_params),
        Err(DxilReflectError::OutOfBounds { .. } | DxilReflectError::Overflow { .. })
    ));

    // 4. Unknown root parameter type (99)
    let mut bad_param = vec![0u8; 36];
    bad_param[0..4].copy_from_slice(&2u32.to_le_bytes());
    bad_param[4..8].copy_from_slice(&1u32.to_le_bytes());
    bad_param[8..12].copy_from_slice(&24u32.to_le_bytes());
    bad_param[24..28].copy_from_slice(&99u32.to_le_bytes());
    assert!(matches!(
        parse_rts0_chunk(&bad_param),
        Err(DxilReflectError::InvalidRootParameterType { index: 0, raw: 99 })
    ));

    // 5. Invalid shader visibility (42)
    let mut bad_vis = vec![0u8; 48];
    bad_vis[0..4].copy_from_slice(&2u32.to_le_bytes());
    bad_vis[4..8].copy_from_slice(&1u32.to_le_bytes());
    bad_vis[8..12].copy_from_slice(&24u32.to_le_bytes());
    bad_vis[24..28].copy_from_slice(&1u32.to_le_bytes()); // Constants32Bit
    bad_vis[28..32].copy_from_slice(&42u32.to_le_bytes()); // bad visibility
    bad_vis[32..36].copy_from_slice(&36u32.to_le_bytes());
    assert!(matches!(
        parse_rts0_chunk(&bad_vis),
        Err(DxilReflectError::InvalidShaderVisibility { raw: 42, .. })
    ));

    // 6. Descriptor table range pointing past chunk end
    let mut oob_range = vec![0u8; 44];
    oob_range[0..4].copy_from_slice(&2u32.to_le_bytes());
    oob_range[4..8].copy_from_slice(&1u32.to_le_bytes());
    oob_range[8..12].copy_from_slice(&24u32.to_le_bytes());
    oob_range[24..28].copy_from_slice(&0u32.to_le_bytes()); // DescriptorTable
    oob_range[28..32].copy_from_slice(&0u32.to_le_bytes()); // All
    oob_range[32..36].copy_from_slice(&36u32.to_le_bytes());
    oob_range[36..40].copy_from_slice(&2u32.to_le_bytes()); // 2 ranges
    oob_range[40..44].copy_from_slice(&44u32.to_le_bytes()); // past end
    assert!(matches!(
        parse_rts0_chunk(&oob_range),
        Err(DxilReflectError::OutOfBounds { fourcc: "RTS0", .. })
    ));

    // 7. Static sampler table truncated
    let mut bad_samp = vec![0u8; 32];
    bad_samp[0..4].copy_from_slice(&2u32.to_le_bytes());
    bad_samp[12..16].copy_from_slice(&1u32.to_le_bytes());
    bad_samp[16..20].copy_from_slice(&24u32.to_le_bytes());
    assert!(matches!(
        parse_rts0_chunk(&bad_samp),
        Err(DxilReflectError::OutOfBounds { fourcc: "RTS0", .. })
    ));

    // 8. Truncated ISG1 & unterminated semantic name string
    assert!(matches!(
        parse_signature_elements(*b"ISG1", &[1, 0, 0, 0]),
        Err(DxilReflectError::TruncatedChunk { fourcc: "ISG1", .. })
    ));
    let mut unterminated_isg1 = encode_signature(
        true,
        &[sig_elem("POSITION", 0, 0, SignatureComponentType::Float32, 0, 0x7)],
    );
    // Overwrite NUL terminator with 'X'
    let last = unterminated_isg1.len() - 1;
    unterminated_isg1[last] = b'X';
    assert!(matches!(
        parse_signature_elements(*b"ISG1", &unterminated_isg1),
        Err(DxilReflectError::InvalidSignatureString { fourcc: "ISG1", .. })
    ));

    // 9. Truncated PSV0
    assert!(matches!(
        parse_psv0_chunk(&[64, 0, 0, 0, 1, 2]),
        Err(DxilReflectError::OutOfBounds { fourcc: "PSV0", .. })
    ));

    // 10. Invalid DXBC container fails cleanly
    assert!(matches!(
        reflect_dxil_bytes(b"NOT_DXBC"),
        Err(DxilReflectError::Dxbc(_))
    ));
}

#[test]
fn manifest_json_is_deterministic_sanitized_and_matches_s6_layout_hashes() {
    let rs_a = RootSignature {
        version: RootSignatureVersion::V1_1,
        flags: 0,
        parameters: vec![RootParameter {
            visibility: D3dShaderVisibility::Vertex,
            kind: RootParameterKind::Cbv {
                shader_register: 0,
                register_space: 0,
                flags: 0,
            },
        }],
        static_samplers: vec![],
    };
    let rs_b = RootSignature {
        version: RootSignatureVersion::V1_0,
        flags: 0,
        parameters: vec![RootParameter {
            visibility: D3dShaderVisibility::Pixel,
            kind: RootParameterKind::DescriptorTable(vec![DescriptorRange {
                range_type: DescriptorRangeType::Srv,
                num_descriptors: 1,
                base_shader_register: 0,
                register_space: 0,
                flags: 0,
                offset_in_descriptors_from_table_start: 0,
            }]),
        }],
        static_samplers: vec![sample_static_sampler(0, 0, D3dShaderVisibility::Pixel, false)],
    };

    let vs_bytes = build_container(&[
        (*b"DXIL", &build_dxil_chunk(1, 6, 6)),
        (*b"RTS0", &encode_rts0(&rs_a)),
        (
            *b"ISG1",
            &encode_signature(
                true,
                &[sig_elem("POSITION", 0, 0, SignatureComponentType::Float32, 0, 0x7)],
            ),
        ),
    ]);
    let ps_bytes = build_container(&[
        (*b"DXIL", &build_dxil_chunk(0, 6, 6)),
        (*b"RTS0", &encode_rts0(&rs_b)),
        (
            *b"OSG1",
            &encode_signature(
                true,
                &[sig_elem("SV_Target", 0, D3D_NAME_TARGET, SignatureComponentType::Float32, 0, 0xF)],
            ),
        ),
    ]);

    let conv = RegisterConvention::default();
    let r1 = reflect_dxil_bytes_with_options(&vs_bytes, Some("vs.dxil"), &conv).unwrap();
    let r2 = reflect_dxil_bytes_with_options(&ps_bytes, Some("ps.dxil"), &conv).unwrap();

    // Order-independent deterministic output
    let m_ab = build_dxil_reflection_manifest(&[r1.clone(), r2.clone()], &[], &conv).unwrap();
    let m_ba = build_dxil_reflection_manifest(&[r2, r1], &[], &conv).unwrap();
    assert_eq!(m_ab.render_json(), m_ba.render_json());

    let json = m_ab.render_json();
    assert!(json.starts_with("{\n  \"schema_version\": 1,\n"));
    assert!(json.contains("\"bind_group_layouts\": {"));
    assert!(json.contains("\"pipeline_layouts\": {"));
    assert!(json.contains("\"shaders\": {"));
    assert!(json.contains("\"vertex_inputs\": ["));
    assert!(json.contains("\"format\":\"float32x3\""));
    assert!(json.contains("\"fragment_outputs\": ["));
    assert!(json.contains("\"type\":\"vec4<f32>\""));
    assert!(json.contains("\"rts0_version\": \"1.1\""));
    assert!(json.contains("\"rts0_version\": \"1.0\""));

    // Verify projected LayoutManifest uses exact same BGL & PL content hashes
    let s6 = m_ab.to_layout_manifest();
    assert_eq!(s6.bind_group_layouts, m_ab.bind_group_layouts);
    assert_eq!(s6.pipeline_layouts, m_ab.pipeline_layouts);
    assert_eq!(s6.shaders.len(), 2);

    // Verify path sanitization strips host paths & drive letters identically on POSIX and Windows
    assert_eq!(
        sanitize_source_path(Path::new("/Users/alice/secret/shaders/sky.dxil"), None),
        "sky.dxil"
    );
    assert_eq!(
        sanitize_source_path(Path::new(r"C:\Games\SecretTitle\shaders\sky.dxil"), None),
        "sky.dxil"
    );
    assert_eq!(
        sanitize_source_path(
            Path::new(r"C:\Games\SecretTitle\shaders\nested\sky.dxil"),
            Some(Path::new(r"C:\Games\SecretTitle\shaders")),
        ),
        "nested/sky.dxil"
    );
    assert_eq!(
        sanitize_source_path(
            Path::new("/home/runner/work/shaders/nested/sky.dxil"),
            Some(Path::new("/home/runner/work/shaders/")),
        ),
        "nested/sky.dxil"
    );
    assert_eq!(
        sanitize_source_path(
            Path::new("/home/runner/shaders_other/sky.dxil"),
            Some(Path::new("/home/runner/shaders")),
        ),
        "sky.dxil"
    );
}

#[test]
fn supports_legacy_isgn_osgn_cbv_uav_tables_large_arrays_and_visibility_merging() {
    let rs = RootSignature {
        version: RootSignatureVersion::V1_0,
        flags: 0,
        parameters: vec![
            // Same CBV b0 space0 declared for VERTEX and PIXEL -> visibility must merge to 3
            RootParameter {
                visibility: D3dShaderVisibility::Vertex,
                kind: RootParameterKind::DescriptorTable(vec![DescriptorRange {
                    range_type: DescriptorRangeType::Cbv,
                    num_descriptors: 1,
                    base_shader_register: 0,
                    register_space: 0,
                    flags: 0,
                    offset_in_descriptors_from_table_start: 0,
                }]),
            },
            RootParameter {
                visibility: D3dShaderVisibility::Pixel,
                kind: RootParameterKind::DescriptorTable(vec![
                    DescriptorRange {
                        range_type: DescriptorRangeType::Cbv,
                        num_descriptors: 1,
                        base_shader_register: 0,
                        register_space: 0,
                        flags: 0,
                        offset_in_descriptors_from_table_start: 0,
                    },
                    DescriptorRange {
                        range_type: DescriptorRangeType::Uav,
                        num_descriptors: 1,
                        base_shader_register: 2,
                        register_space: 0,
                        flags: 0,
                        offset_in_descriptors_from_table_start: 1,
                    },
                    DescriptorRange {
                        range_type: DescriptorRangeType::Srv,
                        num_descriptors: MAX_EXPANDED_RANGE_DESCRIPTORS + 16,
                        base_shader_register: 0,
                        register_space: 1,
                        flags: 0,
                        offset_in_descriptors_from_table_start: 2,
                    },
                ]),
            },
        ],
        static_samplers: vec![],
    };

    let isgn = encode_signature(
        false,
        &[
            sig_elem("POSITION", 0, 0, SignatureComponentType::Float32, 0, 0xF),
            sig_elem("NORMAL", 0, 0, SignatureComponentType::Sint32, 1, 0x7),
        ],
    );
    let osgn = encode_signature(
        false,
        &[sig_elem(
            "SV_Position",
            0,
            1,
            SignatureComponentType::Float32,
            0,
            0xF,
        )],
    );
    let shdr = crate::dxbc::test_dxbc::build_shdr_chunk_payload(1, 5, 0, 12); // vs_5_0
    let container = build_container(&[
        (*b"SHDR", &shdr),
        (*b"RTS0", &encode_rts0(&rs)),
        (*b"ISGN", &isgn),
        (*b"OSGN", &osgn),
    ]);

    let refl = reflect_dxil_bytes(&container).expect("legacy ISGN/OSGN + RTS0 v1.0 should succeed");
    assert_eq!(refl.entry.stage, ShaderStage::Vertex);
    assert!(!refl.entry.layout_complete());

    let g0 = &refl.pipeline_layout.bind_group_layouts[0].entries;
    assert_eq!(g0.len(), 2);
    assert_eq!(g0[0].binding, 0);
    assert_eq!(g0[0].visibility, VISIBILITY_VERTEX | VISIBILITY_FRAGMENT);
    assert_eq!(
        g0[0].layout,
        BindingLayout::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: 0,
        }
    );
    assert_eq!(g0[1].binding, 2);
    assert_eq!(g0[1].visibility, VISIBILITY_FRAGMENT);
    assert_eq!(
        g0[1].layout,
        BindingLayout::Buffer {
            ty: BufferBindingType::Storage,
            has_dynamic_offset: false,
            min_binding_size: 0,
        }
    );

    assert!(
        refl.entry
            .requires_lowering
            .iter()
            .any(|n| n.kind == LoweringKind::BindingArray)
    );
    assert_eq!(
        refl.entry.vertex_inputs,
        vec![
            ShaderIo {
                location: 0,
                wgsl_type: "vec4<f32>".to_string(),
                vertex_format: Some("float32x4"),
            },
            ShaderIo {
                location: 1,
                wgsl_type: "vec3<i32>".to_string(),
                vertex_format: Some("sint32x3"),
            },
        ]
    );
}

#[test]
fn deterministic_binding_sort_order_invariant_to_rts0_psv0_and_signature_permutation() {
    let params_forward = vec![
        // Disjoint cross-stage shared b0 space0 (Vertex root constants + Pixel root CBV)
        RootParameter {
            visibility: D3dShaderVisibility::Vertex,
            kind: RootParameterKind::Constants32Bit {
                shader_register: 0,
                register_space: 0,
                num_32bit_values: 8,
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
        RootParameter {
            visibility: D3dShaderVisibility::Pixel,
            kind: RootParameterKind::Srv {
                shader_register: 2,
                register_space: 1,
                flags: 0,
            },
        },
        RootParameter {
            visibility: D3dShaderVisibility::All,
            kind: RootParameterKind::Uav {
                shader_register: 1,
                register_space: 2,
                flags: 0,
            },
        },
        RootParameter {
            visibility: D3dShaderVisibility::Pixel,
            kind: RootParameterKind::DescriptorTable(vec![
                DescriptorRange {
                    range_type: DescriptorRangeType::Sampler,
                    num_descriptors: 1,
                    base_shader_register: 0,
                    register_space: 0,
                    flags: 0,
                    offset_in_descriptors_from_table_start: 0,
                },
                DescriptorRange {
                    range_type: DescriptorRangeType::Uav,
                    num_descriptors: 1,
                    base_shader_register: 0,
                    register_space: 0,
                    flags: 0,
                    offset_in_descriptors_from_table_start: 1,
                },
                DescriptorRange {
                    range_type: DescriptorRangeType::Srv,
                    num_descriptors: 2,
                    base_shader_register: 0,
                    register_space: 0,
                    flags: 0,
                    offset_in_descriptors_from_table_start: 2,
                },
                DescriptorRange {
                    range_type: DescriptorRangeType::Cbv,
                    num_descriptors: 1,
                    base_shader_register: 1,
                    register_space: 0,
                    flags: 0,
                    offset_in_descriptors_from_table_start: 4,
                },
            ]),
        },
        // Overflow spaces in non-sorted order (space 9 before space 4)
        RootParameter {
            visibility: D3dShaderVisibility::Pixel,
            kind: RootParameterKind::Srv {
                shader_register: 0,
                register_space: 9,
                flags: 0,
            },
        },
        RootParameter {
            visibility: D3dShaderVisibility::Pixel,
            kind: RootParameterKind::Cbv {
                shader_register: 0,
                register_space: 4,
                flags: 0,
            },
        },
    ];

    // Reverse parameter list AND reverse ranges inside the descriptor table.
    let mut params_reversed = params_forward.clone();
    params_reversed.reverse();
    for p in &mut params_reversed {
        if let RootParameterKind::DescriptorTable(ranges) = &mut p.kind {
            ranges.reverse();
        }
    }

    let samplers_forward = vec![
        sample_static_sampler(1, 3, D3dShaderVisibility::Pixel, false),
        sample_static_sampler(0, 3, D3dShaderVisibility::Pixel, true),
    ];
    let mut samplers_reversed = samplers_forward.clone();
    samplers_reversed.reverse();

    let psv_forward = vec![
        PsvResourceBinding {
            res_type: 5, // SRVStructured
            space: 0,
            lower_bound: 0,
            upper_bound: 0,
            res_kind: Some(12),
            res_flags: Some(0),
        },
        PsvResourceBinding {
            res_type: 3, // SRVTyped Cube
            space: 0,
            lower_bound: 1,
            upper_bound: 1,
            res_kind: Some(5),
            res_flags: Some(0),
        },
        // Broader range covering t0..=t1; narrower exact entries above must always win regardless of order.
        PsvResourceBinding {
            res_type: 3,
            space: 0,
            lower_bound: 0,
            upper_bound: 1,
            res_kind: Some(2),
            res_flags: Some(0),
        },
    ];
    let mut psv_reversed = psv_forward.clone();
    psv_reversed.reverse();

    let isg_forward = vec![
        sig_elem("COLOR", 0, 0, SignatureComponentType::Float32, 2, 0xF),
        sig_elem("POSITION", 0, 0, SignatureComponentType::Float32, 0, 0x7),
        sig_elem("TEXCOORD", 0, 0, SignatureComponentType::Float32, 1, 0x3),
    ];
    let mut isg_reversed = isg_forward.clone();
    isg_reversed.reverse();

    let rs_a = RootSignature {
        version: RootSignatureVersion::V1_1,
        flags: 0,
        parameters: params_forward,
        static_samplers: samplers_forward,
    };
    let rs_b = RootSignature {
        version: RootSignatureVersion::V1_1,
        flags: 0,
        parameters: params_reversed,
        static_samplers: samplers_reversed,
    };

    let dxil = build_dxil_chunk(1, 6, 6); // vs_6_6
    let container_a = build_container(&[
        (*b"DXIL", &dxil),
        (*b"RTS0", &encode_rts0(&rs_a)),
        (*b"PSV0", &encode_psv0(1, [0, 0, 0], &psv_forward)),
        (*b"ISG1", &encode_signature(true, &isg_forward)),
    ]);
    let container_b = build_container(&[
        (*b"DXIL", &dxil),
        (*b"RTS0", &encode_rts0(&rs_b)),
        (*b"PSV0", &encode_psv0(1, [0, 0, 0], &psv_reversed)),
        (*b"ISG1", &encode_signature(true, &isg_reversed)),
    ]);

    let refl_a = reflect_dxil_bytes(&container_a).expect("forward reflection should succeed");
    let refl_b = reflect_dxil_bytes(&container_b).expect("reversed reflection should succeed");

    assert_eq!(refl_a.entry, refl_b.entry);
    assert_eq!(refl_a.pipeline_layout, refl_b.pipeline_layout);
    assert_eq!(refl_a.bind_group_remaps, refl_b.bind_group_remaps);
    assert_eq!(refl_a.limit_violations, refl_b.limit_violations);

    // Verify strict canonical ascending (group, binding) ordering across all emitted bindings.
    for pair in refl_a.entry.bindings.windows(2) {
        assert!(
            (pair[0].group, pair[0].binding) < (pair[1].group, pair[1].binding),
            "bindings must be strictly ascending by (group, binding): {:?} vs {:?}",
            pair[0],
            pair[1]
        );
    }

    // Verify space 0 canonical class order: B(b0, b1) -> T(t0, t1) -> U(u0) -> S(s0).
    let group0_regs: Vec<D3dRegister> = refl_a
        .entry
        .bindings
        .iter()
        .filter(|b| b.group == 0 && b.register.is_some_and(|r| r.space == 0))
        .map(|b| b.register.unwrap())
        .collect();
    assert_eq!(
        group0_regs,
        vec![
            D3dRegister { class: RegisterClass::B, index: 0, space: 0 },
            D3dRegister { class: RegisterClass::B, index: 1, space: 0 },
            D3dRegister { class: RegisterClass::T, index: 0, space: 0 },
            D3dRegister { class: RegisterClass::T, index: 1, space: 0 },
            D3dRegister { class: RegisterClass::U, index: 0, space: 0 },
            D3dRegister { class: RegisterClass::S, index: 0, space: 0 },
        ]
    );

    // Cross-stage merged b0 must preserve root_constants, max min_binding_size (32B),
    // merged visibility (VERTEX | FRAGMENT), and canonical name independent of parameter order.
    let b0 = refl_a
        .entry
        .bindings
        .iter()
        .find(|b| b.register == Some(D3dRegister { class: RegisterClass::B, index: 0, space: 0 }))
        .unwrap();
    assert!(b0.root_constants);
    assert_eq!(b0.name.as_deref(), Some("root_cbv_b0_space0"));
    assert_eq!(
        b0.layout,
        Some(BindingLayout::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: 32,
        })
    );
    let g0_b0 = refl_a.pipeline_layout.bind_group_layouts[0]
        .entries
        .iter()
        .find(|e| e.binding == b0.binding)
        .unwrap();
    assert_eq!(g0_b0.visibility, VISIBILITY_VERTEX | VISIBILITY_FRAGMENT);
}

#[path = "tests_validation.rs"]
mod validation;
