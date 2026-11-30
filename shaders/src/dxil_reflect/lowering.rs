//! Deterministic lowering of RTS0/PSV0/RDEF/ISG1/OSG1 metadata into S6 WebGPU
//! bind group layouts and stage I/O descriptors.

use std::collections::{BTreeMap, BTreeSet};

use crate::compat::WEBGPU_MAX_BIND_GROUPS;
use crate::convert::ShaderStage;
use crate::dxbc::{DxbcChunkDetail, DxilShaderKind, parse_dxbc_with_chunks};
use crate::lower::WEBGPU_MAX_BINDINGS_PER_GROUP;
use crate::reflect::{
    BindGroupLayoutDesc, BindingArraySize, BindingLayout, BufferBindingType, D3dRegister,
    EntryPointReflection, LayoutEntry, LoweringKind, LoweringNeed, PipelineLayoutDesc,
    ReflectedBinding, RegisterClass, RegisterConvention, ResourceKind, SamplerBindingType,
    ShaderIo, TextureSampleType, TextureViewDimension, VISIBILITY_COMPUTE, VISIBILITY_FRAGMENT,
    VISIBILITY_VERTEX, check_pipeline_limits,
};

use super::parsers::{
    parse_psv0_chunk, parse_rts0_chunk, parse_signature_elements, validate_dxil_chunk,
    validate_legacy_shader_chunk,
};
use super::rdef::{RdefInfo, extract_slots_from_rdef, parse_rdef_chunk};
use super::types::{
    D3dShaderVisibility, DescriptorRangeType, DxilBindGroupRemap, DxilReflectError,
    DxilShaderReflection, MAX_EXPANDED_RANGE_DESCRIPTORS, PsvInfo, PsvResourceBinding,
    RTS0_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS, RTS0_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS,
    RootParameterKind, RootSignature, SignatureElement, StageSignature,
};

// ---------------------------------------------------------------------------
// Deterministic Lowering: RTS0 + ISG1/OSG1 + PSV0 -> S6 WebGPU BindGroupLayouts
// ---------------------------------------------------------------------------

/// Intermediate D3D12 resource slot extracted from `RTS0` or `PSV0` before WebGPU group/binding
/// assignment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ExtractedSlot {
    pub(super) register: D3dRegister,
    /// Inclusive upper register index covered by this slot (`register.index` for single bindings,
    /// `register.index + count - 1` for unexpanded fixed arrays, `u32::MAX` for unbounded ranges).
    pub(super) range_end: u32,
    /// D3D12 shader stage visibility mask (`D3dShaderVisibility::d3d_stage_mask`) used to reject
    /// illegal same-stage duplicate/overlapping register indices.
    pub(super) d3d_visibility_mask: u8,
    pub(super) name: String,
    pub(super) visibility: u32,
    pub(super) resource: ResourceKind,
    pub(super) layout: Option<BindingLayout>,
    pub(super) root_constants: bool,
    pub(super) binding_array: Option<BindingArraySize>,
    pub(super) lowering_need: Option<(LoweringKind, String)>,
}

/// Reflect a `DXBC`/`DXIL` binary container into an S6-compatible [`DxilShaderReflection`]
/// using default [`RegisterConvention`] shifts (`0`).
pub fn reflect_dxil_bytes(bytes: &[u8]) -> Result<DxilShaderReflection, DxilReflectError> {
    reflect_dxil_bytes_with_options(bytes, None, &RegisterConvention::default())
}

/// Reflect a `DXBC`/`DXIL` binary container into an S6-compatible [`DxilShaderReflection`].
///
/// `source` should already be a sanitized relative path or basename (never a host path).
pub fn reflect_dxil_bytes_with_options(
    bytes: &[u8],
    source: Option<&str>,
    convention: &RegisterConvention,
) -> Result<DxilShaderReflection, DxilReflectError> {
    let (info, chunk_refs) = parse_dxbc_with_chunks(bytes)?;

    let mut root_signature: Option<RootSignature> = None;
    let mut isg1: Option<StageSignature> = None;
    let mut isgn: Option<StageSignature> = None;
    let mut osg1: Option<StageSignature> = None;
    let mut osgn: Option<StageSignature> = None;
    let mut psv: Option<PsvInfo> = None;
    let mut rdef: Option<RdefInfo> = None;

    for chunk in chunk_refs {
        match &chunk.fourcc {
            b"DXIL" => {
                validate_dxil_chunk(chunk.payload)?;
            }
            b"SHDR" => {
                validate_legacy_shader_chunk("SHDR", chunk.payload)?;
            }
            b"SHEX" => {
                validate_legacy_shader_chunk("SHEX", chunk.payload)?;
            }
            b"RTS0" => {
                if root_signature.is_none() {
                    root_signature = Some(parse_rts0_chunk(chunk.payload)?);
                }
            }
            b"ISG1" => {
                if isg1.is_none() {
                    isg1 = Some(parse_signature_elements(chunk.fourcc, chunk.payload)?);
                }
            }
            b"ISGN" => {
                if isgn.is_none() {
                    isgn = Some(parse_signature_elements(chunk.fourcc, chunk.payload)?);
                }
            }
            b"OSG1" => {
                if osg1.is_none() {
                    osg1 = Some(parse_signature_elements(chunk.fourcc, chunk.payload)?);
                }
            }
            b"OSGN" => {
                if osgn.is_none() {
                    osgn = Some(parse_signature_elements(chunk.fourcc, chunk.payload)?);
                }
            }
            b"PSV0" => {
                if psv.is_none() {
                    psv = Some(parse_psv0_chunk(chunk.payload)?);
                }
            }
            b"RDEF" => {
                if rdef.is_none() {
                    rdef = parse_rdef_chunk(chunk.payload).ok();
                }
            }
            _ => {}
        }
    }

    let input_signature = isg1.or(isgn);
    let output_signature = osg1.or(osgn);

    let shader_hash_digest = info.find_chunk(b"HASH").and_then(|c| match &c.detail {
        DxbcChunkDetail::Hash(h) => Some(h.digest_hex.clone()),
        _ => None,
    });

    let shader_kind = info
        .shader_kind()
        .or_else(|| psv.as_ref().and_then(|p| p.shader_stage))
        .or_else(|| {
            rdef.as_ref()
                .map(|r| DxilShaderKind::from_u16(r.program_type))
        });
    let shader_model = info.shader_model();

    let (stage, stage_lowering_note) = infer_webgpu_stage(
        shader_kind,
        root_signature.as_ref(),
        input_signature.as_ref(),
        output_signature.as_ref(),
    );

    let mut requires_lowering = Vec::new();
    if let Some(note) = stage_lowering_note {
        requires_lowering.push(note);
    }

    let psv_resources: &[PsvResourceBinding] = psv
        .as_ref()
        .map(|p| p.resources.as_slice())
        .unwrap_or(&[]);

    // Extract D3D12 resource slots from RTS0 (authoritative), fallback to PSV0, then RDEF.
    let extracted = if let Some(rs) = &root_signature {
        extract_slots_from_rts0(rs, stage, shader_kind, psv_resources)?
    } else if !psv_resources.is_empty() {
        extract_slots_from_psv0(psv_resources, stage)?
    } else if let Some(rdef_info) = &rdef {
        extract_slots_from_rdef(rdef_info, stage)?
    } else {
        Vec::new()
    };

    // Deterministically lower extracted slots into WebGPU groups 0..=3.
    let (bindings, pipeline_layout, bind_group_remaps, slot_lowering) =
        lower_slots_to_webgpu(extracted, convention)?;
    requires_lowering.extend(slot_lowering);

    // Lower ISG1/OSG1 stage signatures to S6 vertex_inputs / fragment_outputs.
    let (vertex_inputs, fragment_outputs, io_lowering) = lower_stage_io(
        stage,
        input_signature.as_ref(),
        output_signature.as_ref(),
    );
    requires_lowering.extend(io_lowering);

    requires_lowering.sort();
    requires_lowering.dedup();

    let workgroup_size = if stage == ShaderStage::Compute {
        psv.as_ref().and_then(|p| p.workgroup_size)
    } else {
        None
    };

    let entry = EntryPointReflection {
        name: "main".to_string(),
        stage,
        bindings,
        vertex_inputs,
        fragment_outputs,
        workgroup_size,
        requires_lowering,
    };

    let limit_violations = check_pipeline_limits(&pipeline_layout, &[&entry]);

    Ok(DxilShaderReflection {
        source: source.map(|s| s.to_string()),
        hash: info.fnv1a_hash,
        container_digest: info.digest_hex(),
        shader_hash_digest,
        shader_kind,
        shader_model,
        root_signature,
        input_signature,
        output_signature,
        psv,
        entry,
        pipeline_layout,
        limit_violations,
        bind_group_remaps,
    })
}

pub(super) fn infer_webgpu_stage(
    shader_kind: Option<DxilShaderKind>,
    root_signature: Option<&RootSignature>,
    input_sig: Option<&StageSignature>,
    output_sig: Option<&StageSignature>,
) -> (ShaderStage, Option<LoweringNeed>) {
    match shader_kind {
        Some(DxilShaderKind::Vertex) => (ShaderStage::Vertex, None),
        Some(DxilShaderKind::Pixel) => (ShaderStage::Fragment, None),
        Some(DxilShaderKind::Compute) => (ShaderStage::Compute, None),
        Some(DxilShaderKind::Mesh | DxilShaderKind::Amplification) => (ShaderStage::Compute, None),
        Some(other) => (
            ShaderStage::Compute,
            Some(LoweringNeed {
                kind: LoweringKind::UnsupportedResource,
                group: None,
                binding: None,
                detail: format!(
                    "DXIL stage '{other}' has no native WebGPU stage; lowered to compute pipeline slot"
                ),
            }),
        ),
        None => {
            // Standalone RTS0 or signature-only container: infer stage cleanly from metadata.
            if let Some(osig) = output_sig
                && osig.elements.iter().any(SignatureElement::is_render_target)
            {
                return (ShaderStage::Fragment, None);
            }
            if let Some(isig) = input_sig
                && isig.elements.iter().any(|e| !e.is_system_value())
            {
                return (ShaderStage::Vertex, None);
            }
            if let Some(rs) = root_signature {
                let mut saw_v = false;
                let mut saw_p = false;
                let mut saw_all = false;
                for p in &rs.parameters {
                    match p.visibility {
                        D3dShaderVisibility::Vertex => saw_v = true,
                        D3dShaderVisibility::Pixel => saw_p = true,
                        D3dShaderVisibility::All => saw_all = true,
                        _ => {}
                    }
                }
                if saw_v && !saw_p && !saw_all {
                    return (ShaderStage::Vertex, None);
                }
                if saw_p && !saw_v && !saw_all {
                    return (ShaderStage::Fragment, None);
                }
                if (rs.flags & RTS0_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS) != 0
                    && (rs.flags & RTS0_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS) != 0
                {
                    return (ShaderStage::Compute, None);
                }
            }
            (ShaderStage::Compute, None)
        }
    }
}

fn map_visibility(
    vis: D3dShaderVisibility,
    rts0_flags: u32,
    container_stage: ShaderStage,
    shader_kind: Option<DxilShaderKind>,
) -> u32 {
    match vis {
        D3dShaderVisibility::Vertex => VISIBILITY_VERTEX,
        D3dShaderVisibility::Pixel => VISIBILITY_FRAGMENT,
        D3dShaderVisibility::Hull | D3dShaderVisibility::Domain | D3dShaderVisibility::Geometry => {
            VISIBILITY_VERTEX
        }
        D3dShaderVisibility::Amplification | D3dShaderVisibility::Mesh => VISIBILITY_COMPUTE,
        D3dShaderVisibility::All => {
            if matches!(
                shader_kind,
                Some(
                    DxilShaderKind::Compute
                        | DxilShaderKind::Mesh
                        | DxilShaderKind::Amplification
                )
            ) {
                return VISIBILITY_COMPUTE;
            }
            let mut mask = if shader_kind.is_none() && container_stage == ShaderStage::Compute {
                VISIBILITY_VERTEX | VISIBILITY_FRAGMENT | VISIBILITY_COMPUTE
            } else {
                VISIBILITY_VERTEX | VISIBILITY_FRAGMENT
            };
            if (rts0_flags & RTS0_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS) != 0 {
                mask &= !VISIBILITY_VERTEX;
            }
            if (rts0_flags & RTS0_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS) != 0 {
                mask &= !VISIBILITY_FRAGMENT;
            }
            if mask == 0 {
                VISIBILITY_COMPUTE
            } else {
                mask
            }
        }
    }
}

fn find_psv_resource(
    psv_resources: &[PsvResourceBinding],
    class: RegisterClass,
    index: u32,
    space: u32,
) -> Option<&PsvResourceBinding> {
    psv_resources
        .iter()
        .filter(|r| r.matches(class, index, space))
        .min_by_key(|r| {
            (
                r.upper_bound.saturating_sub(r.lower_bound),
                r.res_type,
                r.lower_bound,
                r.upper_bound,
                r.res_kind,
                r.res_flags,
            )
        })
}

pub(super) fn classify_table_range_resource(
    range_type: DescriptorRangeType,
    register_index: u32,
    register_space: u32,
    psv_resources: &[PsvResourceBinding],
) -> (ResourceKind, BindingLayout) {
    match range_type {
        DescriptorRangeType::Cbv => (
            ResourceKind::Buffer,
            BindingLayout::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: 0,
            },
        ),
        DescriptorRangeType::Sampler => (
            ResourceKind::Sampler,
            BindingLayout::Sampler {
                ty: SamplerBindingType::Filtering,
            },
        ),
        DescriptorRangeType::Uav => (
            ResourceKind::Buffer,
            BindingLayout::Buffer {
                ty: BufferBindingType::Storage,
                has_dynamic_offset: false,
                min_binding_size: 0,
            },
        ),
        DescriptorRangeType::Srv => {
            if let Some(psv_res) =
                find_psv_resource(psv_resources, RegisterClass::T, register_index, register_space)
            {
                if psv_res.is_buffer_srv() {
                    return (
                        ResourceKind::Buffer,
                        BindingLayout::Buffer {
                            ty: BufferBindingType::ReadOnlyStorage,
                            has_dynamic_offset: false,
                            min_binding_size: 0,
                        },
                    );
                }
                let multisampled = psv_res.is_multisampled();
                let view_dimension = if multisampled {
                    TextureViewDimension::D2
                } else {
                    psv_res.view_dimension()
                };
                let sample_type = if multisampled {
                    TextureSampleType::UnfilterableFloat
                } else {
                    TextureSampleType::Float
                };
                return (
                    ResourceKind::Texture,
                    BindingLayout::Texture {
                        sample_type,
                        view_dimension,
                        multisampled,
                    },
                );
            }
            // Default for descriptor-table SRV without PSV0 buffer annotation: sampled 2D texture.
            (
                ResourceKind::Texture,
                BindingLayout::Texture {
                    sample_type: TextureSampleType::Float,
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
            )
        }
    }
}

pub(super) fn extract_slots_from_rts0(
    rs: &RootSignature,
    container_stage: ShaderStage,
    shader_kind: Option<DxilShaderKind>,
    psv_resources: &[PsvResourceBinding],
) -> Result<Vec<ExtractedSlot>, DxilReflectError> {
    let mut slots = Vec::with_capacity(rs.parameters.len().saturating_add(rs.static_samplers.len()));

    for param in &rs.parameters {
        let vis = map_visibility(param.visibility, rs.flags, container_stage, shader_kind);
        let d3d_vis = param.visibility.d3d_stage_mask();
        match &param.kind {
            RootParameterKind::Constants32Bit {
                shader_register,
                register_space,
                num_32bit_values,
            } => {
                let min_binding_size = u64::from(*num_32bit_values).saturating_mul(4);
                slots.push(ExtractedSlot {
                    register: D3dRegister {
                        class: RegisterClass::B,
                        index: *shader_register,
                        space: *register_space,
                    },
                    range_end: *shader_register,
                    d3d_visibility_mask: d3d_vis,
                    name: format!("root_const_b{shader_register}_space{register_space}"),
                    visibility: vis,
                    resource: ResourceKind::Buffer,
                    layout: Some(BindingLayout::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size,
                    }),
                    root_constants: true,
                    binding_array: None,
                    lowering_need: None,
                });
            }
            RootParameterKind::Cbv {
                shader_register,
                register_space,
                ..
            } => {
                slots.push(ExtractedSlot {
                    register: D3dRegister {
                        class: RegisterClass::B,
                        index: *shader_register,
                        space: *register_space,
                    },
                    range_end: *shader_register,
                    d3d_visibility_mask: d3d_vis,
                    name: format!("root_cbv_b{shader_register}_space{register_space}"),
                    visibility: vis,
                    resource: ResourceKind::Buffer,
                    layout: Some(BindingLayout::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: 0,
                    }),
                    root_constants: false,
                    binding_array: None,
                    lowering_need: None,
                });
            }
            RootParameterKind::Srv {
                shader_register,
                register_space,
                ..
            } => {
                // In D3D12, root SRV descriptors are always buffer views (Raw/Structured).
                slots.push(ExtractedSlot {
                    register: D3dRegister {
                        class: RegisterClass::T,
                        index: *shader_register,
                        space: *register_space,
                    },
                    range_end: *shader_register,
                    d3d_visibility_mask: d3d_vis,
                    name: format!("root_srv_t{shader_register}_space{register_space}"),
                    visibility: vis,
                    resource: ResourceKind::Buffer,
                    layout: Some(BindingLayout::Buffer {
                        ty: BufferBindingType::ReadOnlyStorage,
                        has_dynamic_offset: false,
                        min_binding_size: 0,
                    }),
                    root_constants: false,
                    binding_array: None,
                    lowering_need: None,
                });
            }
            RootParameterKind::Uav {
                shader_register,
                register_space,
                ..
            } => {
                // In D3D12, root UAV descriptors are always read-write storage buffers.
                slots.push(ExtractedSlot {
                    register: D3dRegister {
                        class: RegisterClass::U,
                        index: *shader_register,
                        space: *register_space,
                    },
                    range_end: *shader_register,
                    d3d_visibility_mask: d3d_vis,
                    name: format!("root_uav_u{shader_register}_space{register_space}"),
                    visibility: vis,
                    resource: ResourceKind::Buffer,
                    layout: Some(BindingLayout::Buffer {
                        ty: BufferBindingType::Storage,
                        has_dynamic_offset: false,
                        min_binding_size: 0,
                    }),
                    root_constants: false,
                    binding_array: None,
                    lowering_need: None,
                });
            }
            RootParameterKind::DescriptorTable(ranges) => {
                for range in ranges {
                    if range.num_descriptors == 0 {
                        continue;
                    }
                    let class = range.range_type.register_class();
                    if range.num_descriptors == u32::MAX {
                        let (resource, _) = classify_table_range_resource(
                            range.range_type,
                            range.base_shader_register,
                            range.register_space,
                            psv_resources,
                        );
                        let name = format!(
                            "table_{}_{}{}_space{}",
                            range.range_type.as_str(),
                            class.as_str(),
                            range.base_shader_register,
                            range.register_space
                        );
                        slots.push(ExtractedSlot {
                            register: D3dRegister {
                                class,
                                index: range.base_shader_register,
                                space: range.register_space,
                            },
                            range_end: u32::MAX,
                            d3d_visibility_mask: d3d_vis,
                            name: name.clone(),
                            visibility: vis,
                            resource,
                            layout: None,
                            root_constants: false,
                            binding_array: Some(BindingArraySize::Unbounded),
                            lowering_need: Some((
                                LoweringKind::UnboundedBindingArray,
                                format!(
                                    "'{name}': unbounded descriptor range ({}{}, space{}) has no baseline WebGPU layout",
                                    class.as_str(),
                                    range.base_shader_register,
                                    range.register_space
                                ),
                            )),
                        });
                    } else {
                        let range_end = range
                            .base_shader_register
                            .checked_add(range.num_descriptors - 1)
                            .ok_or_else(|| DxilReflectError::Overflow {
                                fourcc: "RTS0",
                                detail: format!(
                                    "descriptor range register index overflow (base={}, count={})",
                                    range.base_shader_register, range.num_descriptors
                                ),
                            })?;
                        if range.num_descriptors > MAX_EXPANDED_RANGE_DESCRIPTORS {
                            let (resource, _) = classify_table_range_resource(
                                range.range_type,
                                range.base_shader_register,
                                range.register_space,
                                psv_resources,
                            );
                            let name = format!(
                                "table_{}_{}{}_space{}",
                                range.range_type.as_str(),
                                class.as_str(),
                                range.base_shader_register,
                                range.register_space
                            );
                            slots.push(ExtractedSlot {
                                register: D3dRegister {
                                    class,
                                    index: range.base_shader_register,
                                    space: range.register_space,
                                },
                                range_end,
                                d3d_visibility_mask: d3d_vis,
                                name: name.clone(),
                                visibility: vis,
                                resource,
                                layout: None,
                                root_constants: false,
                                binding_array: Some(BindingArraySize::Fixed(range.num_descriptors)),
                                lowering_need: Some((
                                    LoweringKind::BindingArray,
                                    format!(
                                        "'{name}': descriptor range of {} elements ({}{}, space{}) exceeds WebGPU expansion limit ({MAX_EXPANDED_RANGE_DESCRIPTORS})",
                                        range.num_descriptors,
                                        class.as_str(),
                                        range.base_shader_register,
                                        range.register_space
                                    ),
                                )),
                            });
                        } else {
                            for offset in 0..range.num_descriptors {
                                let reg_idx = range
                                    .base_shader_register
                                    .checked_add(offset)
                                    .ok_or_else(|| DxilReflectError::Overflow {
                                        fourcc: "RTS0",
                                        detail: format!(
                                            "descriptor range register index overflow (base={}, offset={offset})",
                                            range.base_shader_register
                                        ),
                                    })?;
                                let (resource, layout) = classify_table_range_resource(
                                    range.range_type,
                                    reg_idx,
                                    range.register_space,
                                    psv_resources,
                                );
                                slots.push(ExtractedSlot {
                                    register: D3dRegister {
                                        class,
                                        index: reg_idx,
                                        space: range.register_space,
                                    },
                                    range_end: reg_idx,
                                    d3d_visibility_mask: d3d_vis,
                                    name: format!(
                                        "{}_{}{}_space{}",
                                        range.range_type.as_str(),
                                        class.as_str(),
                                        reg_idx,
                                        range.register_space
                                    ),
                                    visibility: vis,
                                    resource,
                                    layout: Some(layout),
                                    root_constants: false,
                                    binding_array: None,
                                    lowering_need: None,
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    for sampler in &rs.static_samplers {
        let vis = map_visibility(
            sampler.shader_visibility,
            rs.flags,
            container_stage,
            shader_kind,
        );
        slots.push(ExtractedSlot {
            register: D3dRegister {
                class: RegisterClass::S,
                index: sampler.shader_register,
                space: sampler.register_space,
            },
            range_end: sampler.shader_register,
            d3d_visibility_mask: sampler.shader_visibility.d3d_stage_mask(),
            name: format!(
                "static_sampler_s{}_space{}",
                sampler.shader_register, sampler.register_space
            ),
            visibility: vis,
            resource: ResourceKind::Sampler,
            layout: Some(BindingLayout::Sampler {
                ty: sampler.sampler_binding_type(),
            }),
            root_constants: false,
            binding_array: None,
            lowering_need: None,
        });
    }

    Ok(slots)
}

fn extract_slots_from_psv0(
    psv_resources: &[PsvResourceBinding],
    container_stage: ShaderStage,
) -> Result<Vec<ExtractedSlot>, DxilReflectError> {
    let (vis, d3d_vis) = match container_stage {
        ShaderStage::Vertex => (VISIBILITY_VERTEX, D3dShaderVisibility::Vertex.d3d_stage_mask()),
        ShaderStage::Fragment => (VISIBILITY_FRAGMENT, D3dShaderVisibility::Pixel.d3d_stage_mask()),
        ShaderStage::Compute => (VISIBILITY_COMPUTE, D3dShaderVisibility::All.d3d_stage_mask()),
    };
    let mut slots = Vec::with_capacity(psv_resources.len());
    for (idx, res) in psv_resources.iter().enumerate() {
        if res.upper_bound < res.lower_bound {
            return Err(DxilReflectError::InvalidResourceBounds {
                fourcc: "PSV0",
                index: idx,
                lower_bound: res.lower_bound,
                upper_bound: res.upper_bound,
            });
        }
        let range_type = match res.res_type {
            1 => DescriptorRangeType::Sampler,
            2 => DescriptorRangeType::Cbv,
            3 | 4 | 5 | 10 => DescriptorRangeType::Srv,
            6 | 7 | 8 | 9 | 11 => DescriptorRangeType::Uav,
            _ => continue,
        };
        let class = range_type.register_class();
        if res.upper_bound == u32::MAX {
            let (resource, _) =
                classify_table_range_resource(range_type, res.lower_bound, res.space, psv_resources);
            let name = format!("psv_{}{}_space{}", class.as_str(), res.lower_bound, res.space);
            slots.push(ExtractedSlot {
                register: D3dRegister {
                    class,
                    index: res.lower_bound,
                    space: res.space,
                },
                range_end: u32::MAX,
                d3d_visibility_mask: d3d_vis,
                name: name.clone(),
                visibility: vis,
                resource,
                layout: None,
                root_constants: false,
                binding_array: Some(BindingArraySize::Unbounded),
                lowering_need: Some((
                    LoweringKind::UnboundedBindingArray,
                    format!("'{name}': unbounded PSV0 resource binding"),
                )),
            });
            continue;
        }
        let count = (res.upper_bound - res.lower_bound)
            .checked_add(1)
            .ok_or_else(|| DxilReflectError::Overflow {
                fourcc: "PSV0",
                detail: format!(
                    "PSV0 resource {idx} binding count overflow ({}..={})",
                    res.lower_bound, res.upper_bound
                ),
            })?;
        if count > MAX_EXPANDED_RANGE_DESCRIPTORS {
            let (resource, _) =
                classify_table_range_resource(range_type, res.lower_bound, res.space, psv_resources);
            let name = format!("psv_{}{}_space{}", class.as_str(), res.lower_bound, res.space);
            slots.push(ExtractedSlot {
                register: D3dRegister {
                    class,
                    index: res.lower_bound,
                    space: res.space,
                },
                range_end: res.upper_bound,
                d3d_visibility_mask: d3d_vis,
                name: name.clone(),
                visibility: vis,
                resource,
                layout: None,
                root_constants: false,
                binding_array: Some(BindingArraySize::Fixed(count)),
                lowering_need: Some((
                    LoweringKind::BindingArray,
                    format!("'{name}': PSV0 resource array of {count} elements exceeds expansion limit"),
                )),
            });
            continue;
        }
        for offset in 0..count {
            let reg_idx = res
                .lower_bound
                .checked_add(offset)
                .ok_or_else(|| DxilReflectError::Overflow {
                    fourcc: "PSV0",
                    detail: format!(
                        "PSV0 resource {idx} register index overflow (base={}, offset={offset})",
                        res.lower_bound
                    ),
                })?;
            let (resource, layout) =
                classify_table_range_resource(range_type, reg_idx, res.space, psv_resources);
            slots.push(ExtractedSlot {
                register: D3dRegister {
                    class,
                    index: reg_idx,
                    space: res.space,
                },
                range_end: reg_idx,
                d3d_visibility_mask: d3d_vis,
                name: format!("psv_{}{}_space{}", class.as_str(), reg_idx, res.space),
                visibility: vis,
                resource,
                layout: Some(layout),
                root_constants: false,
                binding_array: None,
                lowering_need: None,
            });
        }
    }
    Ok(slots)
}

fn slots_layout_compatible(a: &ExtractedSlot, b: &ExtractedSlot) -> bool {
    if a.resource != b.resource || a.binding_array != b.binding_array {
        return false;
    }
    match (a.layout, b.layout) {
        (None, None) => true,
        (
            Some(BindingLayout::Buffer {
                ty: ty_a,
                has_dynamic_offset: dyn_a,
                ..
            }),
            Some(BindingLayout::Buffer {
                ty: ty_b,
                has_dynamic_offset: dyn_b,
                ..
            }),
        ) => ty_a == ty_b && dyn_a == dyn_b,
        (Some(la), Some(lb)) => la == lb,
        _ => false,
    }
}

/// Detect illegal overlapping or duplicate register ranges sharing any D3D12 shader stage
/// visibility within the same `(register_space, RegisterClass)`.
fn validate_no_overlapping_same_stage_registers(
    raw_slots: &[ExtractedSlot],
) -> Result<(), DxilReflectError> {
    let mut by_space_class: BTreeMap<(u32, RegisterClass), Vec<(u32, u32, u8)>> = BTreeMap::new();
    for slot in raw_slots {
        by_space_class
            .entry((slot.register.space, slot.register.class))
            .or_default()
            .push((slot.register.index, slot.range_end, slot.d3d_visibility_mask));
    }

    for ((space, class), mut intervals) in by_space_class {
        intervals.sort_unstable();
        let mut active_max_end: [Option<(u32, u32)>; 7] = [None; 7];
        for (start, end, stage_mask) in intervals {
            for (bit_idx, active) in active_max_end.iter_mut().enumerate() {
                if (stage_mask & (1u8 << bit_idx)) == 0 {
                    continue;
                }
                if let Some((prev_start, prev_end)) = *active
                    && prev_end >= start
                {
                    return Err(DxilReflectError::DuplicateRegister {
                        register: D3dRegister {
                            class,
                            index: start,
                            space,
                        },
                        detail: format!(
                            "register range [{}..={}] overlaps existing range [{}..={}] with overlapping shader stage visibility",
                            start, end, prev_start, prev_end
                        ),
                    });
                }
                *active = Some((start, end));
            }
        }
    }
    Ok(())
}

/// Deduplicate identical D3D registers `(space, class, index)` across disjoint shader stages by
/// OR-ing visibility and keeping canonical deterministic order, reject illegal same-stage or
/// incompatible duplicates, and assign WebGPU `(group in 0..4, binding)` cleanly.
pub(super) fn lower_slots_to_webgpu(
    raw_slots: Vec<ExtractedSlot>,
    convention: &RegisterConvention,
) -> Result<
    (
        Vec<ReflectedBinding>,
        PipelineLayoutDesc,
        Vec<DxilBindGroupRemap>,
        Vec<LoweringNeed>,
    ),
    DxilReflectError,
> {
    // 0. Reject any overlapping/duplicate registers that share D3D12 stage visibility.
    validate_no_overlapping_same_stage_registers(&raw_slots)?;

    // 1. Canonical sort + disjoint-stage merge by (space, class, index).
    let mut by_reg: BTreeMap<(u32, RegisterClass, u32), ExtractedSlot> = BTreeMap::new();
    for slot in raw_slots {
        let key = (slot.register.space, slot.register.class, slot.register.index);
        match by_reg.get_mut(&key) {
            Some(existing) => {
                if existing.range_end != slot.range_end || !slots_layout_compatible(existing, &slot)
                {
                    return Err(DxilReflectError::DuplicateRegister {
                        register: slot.register,
                        detail: format!(
                            "conflicting resource/layout declarations ('{}' vs '{}')",
                            existing.name, slot.name
                        ),
                    });
                }
                existing.visibility |= slot.visibility;
                existing.d3d_visibility_mask |= slot.d3d_visibility_mask;
                existing.root_constants |= slot.root_constants;
                if slot.name < existing.name {
                    existing.name = slot.name;
                }
                if let (
                    Some(BindingLayout::Buffer {
                        min_binding_size: a,
                        ..
                    }),
                    Some(BindingLayout::Buffer {
                        min_binding_size: b,
                        ..
                    }),
                ) = (&mut existing.layout, &slot.layout)
                {
                    *a = (*a).max(*b);
                }
                match (&mut existing.lowering_need, slot.lowering_need) {
                    (None, Some(need)) => existing.lowering_need = Some(need),
                    (Some(cur), Some(cand)) if cand < *cur => *cur = cand,
                    _ => {}
                }
            }
            None => {
                by_reg.insert(key, slot);
            }
        }
    }

    let mut native_slots = Vec::new();
    let mut overflow_spaces: BTreeMap<u32, Vec<ExtractedSlot>> = BTreeMap::new();
    for ((space, _, _), slot) in by_reg {
        if space < WEBGPU_MAX_BIND_GROUPS {
            native_slots.push(slot);
        } else {
            overflow_spaces.entry(space).or_default().push(slot);
        }
    }

    let mut used: [BTreeSet<u32>; WEBGPU_MAX_BIND_GROUPS as usize] = Default::default();
    let mut group_entries: [BTreeMap<u32, LayoutEntry>; WEBGPU_MAX_BIND_GROUPS as usize] =
        Default::default();
    let mut bindings = Vec::with_capacity(native_slots.len());
    let mut remaps = Vec::new();
    let mut lowering_needs = Vec::new();

    // Pass 1: Place native spaces (0..4) into their matching WebGPU bind groups.
    for slot in native_slots {
        let group = slot.register.space;
        let preferred_binding = slot
            .register
            .index
            .checked_add(convention.shift(slot.register.class));
        let binding =
            allocate_preferred_or_next(group, &mut used[group as usize], preferred_binding)?;

        if let Some((kind, detail)) = slot.lowering_need {
            lowering_needs.push(LoweringNeed {
                kind,
                group: Some(group),
                binding: Some(binding),
                detail,
            });
        }
        if let Some(layout) = slot.layout {
            group_entries[group as usize].insert(
                binding,
                LayoutEntry {
                    binding,
                    visibility: slot.visibility,
                    layout,
                },
            );
        }
        bindings.push(ReflectedBinding {
            group,
            binding,
            name: Some(slot.name),
            resource: slot.resource,
            layout: slot.layout,
            binding_array: slot.binding_array,
            register: Some(slot.register),
            spirv: None,
            root_constants: slot.root_constants,
        });
    }

    // Pass 2: Deterministically clamp/remap overflow spaces (`space >= 4`) into `groups[0..4]`.
    for (orig_space, space_slots) in overflow_spaces {
        // Choose the least-populated WebGPU group in 0..4, tie-breaking by lowest group index.
        let mut target_group = select_least_populated_group(&used);
        for slot in space_slots {
            if used[target_group as usize].len() >= WEBGPU_MAX_BINDINGS_PER_GROUP {
                target_group = select_least_populated_group(&used);
            }
            let binding = allocate_next_binding(target_group, &mut used[target_group as usize])?;

            remaps.push(DxilBindGroupRemap {
                register: slot.register,
                original_space: orig_space,
                webgpu_group: target_group,
                webgpu_binding: binding,
            });

            if let Some((kind, detail)) = slot.lowering_need {
                lowering_needs.push(LoweringNeed {
                    kind,
                    group: Some(target_group),
                    binding: Some(binding),
                    detail,
                });
            }
            if let Some(layout) = slot.layout {
                group_entries[target_group as usize].insert(
                    binding,
                    LayoutEntry {
                        binding,
                        visibility: slot.visibility,
                        layout,
                    },
                );
            }
            bindings.push(ReflectedBinding {
                group: target_group,
                binding,
                name: Some(slot.name),
                resource: slot.resource,
                layout: slot.layout,
                binding_array: slot.binding_array,
                register: Some(slot.register),
                spirv: None,
                root_constants: slot.root_constants,
            });
        }
    }

    // Total canonical sort matching EntryPointReflection::canonicalized().
    bindings.sort();
    remaps.sort();
    lowering_needs.sort();
    lowering_needs.dedup();

    // Build dense PipelineLayoutDesc over 0..=highest_used_group (guaranteed <= 4).
    let highest_group = group_entries
        .iter()
        .enumerate()
        .rev()
        .find_map(|(g, map)| (!map.is_empty()).then_some(g));

    let bind_group_layouts = match highest_group {
        None => Vec::new(),
        Some(max_g) => (0..=max_g)
            .map(|g| BindGroupLayoutDesc {
                entries: group_entries[g].values().copied().collect(),
            })
            .collect(),
    };

    Ok((
        bindings,
        PipelineLayoutDesc { bind_group_layouts },
        remaps,
        lowering_needs,
    ))
}

fn select_least_populated_group(used: &[BTreeSet<u32>; WEBGPU_MAX_BIND_GROUPS as usize]) -> u32 {
    (0..(WEBGPU_MAX_BIND_GROUPS as usize))
        .min_by_key(|&g| (used[g].len(), g))
        .unwrap_or(0) as u32
}

fn allocate_preferred_or_next(
    group: u32,
    occupied: &mut BTreeSet<u32>,
    preferred: Option<u32>,
) -> Result<u32, DxilReflectError> {
    if let Some(slot) = preferred
        && !occupied.contains(&slot)
    {
        occupied.insert(slot);
        return Ok(slot);
    }
    allocate_next_binding(group, occupied)
}

fn allocate_next_binding(
    group: u32,
    occupied: &mut BTreeSet<u32>,
) -> Result<u32, DxilReflectError> {
    let candidate = match occupied.last().copied() {
        None => 0,
        Some(max_existing) => match max_existing.checked_add(1) {
            Some(next) => next,
            None => {
                let mut found = None;
                let mut slot = 0u32;
                loop {
                    if !occupied.contains(&slot) {
                        found = Some(slot);
                        break;
                    }
                    let Some(next) = slot.checked_add(1) else {
                        break;
                    };
                    slot = next;
                }
                found.ok_or(DxilReflectError::BindingSpaceExhausted { group })?
            }
        },
    };
    occupied.insert(candidate);
    Ok(candidate)
}

pub(super) fn lower_stage_io(
    stage: ShaderStage,
    input_sig: Option<&StageSignature>,
    output_sig: Option<&StageSignature>,
) -> (Vec<ShaderIo>, Vec<ShaderIo>, Vec<LoweringNeed>) {
    let mut vertex_inputs = Vec::new();
    let mut fragment_outputs = Vec::new();
    let mut lowering = Vec::new();

    match stage {
        ShaderStage::Vertex => {
            if let Some(isig) = input_sig {
                let mut ordered: Vec<&SignatureElement> = isig.elements.iter().collect();
                ordered.sort_by(|a, b| {
                    (
                        a.register,
                        a.semantic_name.as_str(),
                        a.semantic_index,
                        a.mask,
                        a.component_type,
                    )
                        .cmp(&(
                            b.register,
                            b.semantic_name.as_str(),
                            b.semantic_index,
                            b.mask,
                            b.component_type,
                        ))
                });
                let mut seen_locations = BTreeSet::new();
                for elem in ordered {
                    if elem.is_system_value() || elem.component_count() == 0 {
                        continue;
                    }
                    if !seen_locations.insert(elem.register) {
                        continue;
                    }
                    let (wgsl_type, vertex_format) = elem.to_wgsl_io_type();
                    if vertex_format.is_none() {
                        lowering.push(LoweringNeed {
                            kind: LoweringKind::VertexInputFormat,
                            group: None,
                            binding: None,
                            detail: format!(
                                "vertex input @location({}) ({}{}) of type {} has no GPUVertexFormat",
                                elem.register, elem.semantic_name, elem.semantic_index, wgsl_type
                            ),
                        });
                    }
                    vertex_inputs.push(ShaderIo {
                        location: elem.register,
                        wgsl_type,
                        vertex_format,
                    });
                }
                vertex_inputs.sort();
            }
        }
        ShaderStage::Fragment => {
            if let Some(osig) = output_sig {
                let mut ordered: Vec<&SignatureElement> = osig.elements.iter().collect();
                ordered.sort_by(|a, b| {
                    (
                        a.semantic_index,
                        a.register,
                        a.semantic_name.as_str(),
                        a.mask,
                        a.component_type,
                    )
                        .cmp(&(
                            b.semantic_index,
                            b.register,
                            b.semantic_name.as_str(),
                            b.mask,
                            b.component_type,
                        ))
                });
                let mut seen_locations = BTreeSet::new();
                for elem in ordered {
                    if !elem.is_render_target() || elem.component_count() == 0 {
                        continue;
                    }
                    let location = elem.semantic_index;
                    if !seen_locations.insert(location) {
                        continue;
                    }
                    let (wgsl_type, _) = elem.to_wgsl_io_type();
                    fragment_outputs.push(ShaderIo {
                        location,
                        wgsl_type,
                        vertex_format: None,
                    });
                }
                fragment_outputs.sort();
            }
        }
        ShaderStage::Compute => {}
    }

    (vertex_inputs, fragment_outputs, lowering)
}
