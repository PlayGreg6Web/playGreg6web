//! RDEF (Resource Definition) and STAT (Shader Statistics) chunk parsing and slot extraction.

use std::collections::HashMap;

use crate::convert::ShaderStage;
use crate::reflect::{
    BindingArraySize, BindingLayout, BufferBindingType, D3dRegister, LoweringKind, RegisterClass,
    ResourceKind, SamplerBindingType, StorageTextureAccess, TextureSampleType,
    TextureViewDimension, VISIBILITY_COMPUTE, VISIBILITY_FRAGMENT, VISIBILITY_VERTEX,
};

use super::lowering::ExtractedSlot;
use super::parsers::{
    checked_add_offset, checked_mul_size, ensure_slice, read_bounded_c_string, read_u8_checked,
    read_u32_checked,
};
use super::types::{
    D3dShaderVisibility, DxilReflectError, MAX_EXPANDED_RANGE_DESCRIPTORS, MAX_SEMANTIC_NAME_LEN,
    MAX_TOTAL_DESCRIPTOR_RANGES,
};

const RDEF_MIN_HEADER_BYTES: usize = 28;
const RDEF_RD11_HEADER_BYTES: usize = 60;
const RDEF_CBUFFER_BYTES: usize = 24;
const RDEF_BINDING_SM4_BYTES: usize = 32;
const RDEF_BINDING_RD11_BYTES: usize = 40;
const D3D_SIF_COMPARISON_SAMPLER: u32 = 0x02;

/// `D3D_SHADER_INPUT_TYPE` values encoded in `RDEF` resource binding records.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RdefInputType {
    CBuffer,
    TBuffer,
    Texture,
    Sampler,
    UavRwTyped,
    Structured,
    UavRwStructured,
    ByteAddress,
    UavRwByteAddress,
    UavAppendStructured,
    UavConsumeStructured,
    UavRwStructuredWithCounter,
    RtAccelerationStructure,
    Other(u32),
}

impl RdefInputType {
    pub const fn from_u32(raw: u32) -> Self {
        match raw {
            0 => Self::CBuffer,
            1 => Self::TBuffer,
            2 => Self::Texture,
            3 => Self::Sampler,
            4 => Self::UavRwTyped,
            5 => Self::Structured,
            6 => Self::UavRwStructured,
            7 => Self::ByteAddress,
            8 => Self::UavRwByteAddress,
            9 => Self::UavAppendStructured,
            10 => Self::UavConsumeStructured,
            11 => Self::UavRwStructuredWithCounter,
            12 => Self::RtAccelerationStructure,
            other => Self::Other(other),
        }
    }

    pub const fn register_class(self) -> Option<RegisterClass> {
        match self {
            Self::CBuffer => Some(RegisterClass::B),
            Self::TBuffer
            | Self::Texture
            | Self::Structured
            | Self::ByteAddress
            | Self::RtAccelerationStructure => Some(RegisterClass::T),
            Self::Sampler => Some(RegisterClass::S),
            Self::UavRwTyped
            | Self::UavRwStructured
            | Self::UavRwByteAddress
            | Self::UavAppendStructured
            | Self::UavConsumeStructured
            | Self::UavRwStructuredWithCounter => Some(RegisterClass::U),
            Self::Other(_) => None,
        }
    }
}

/// `D3D_SRV_DIMENSION` values encoded in `RDEF` resource binding records.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RdefResourceDimension {
    Unknown,
    Buffer,
    Texture1D,
    Texture1DArray,
    Texture2D,
    Texture2DArray,
    Texture2DMS,
    Texture2DMSArray,
    Texture3D,
    TextureCube,
    TextureCubeArray,
    BufferEx,
    Other(u32),
}

impl RdefResourceDimension {
    pub const fn from_u32(raw: u32) -> Self {
        match raw {
            0 => Self::Unknown,
            1 => Self::Buffer,
            2 => Self::Texture1D,
            3 => Self::Texture1DArray,
            4 => Self::Texture2D,
            5 => Self::Texture2DArray,
            6 => Self::Texture2DMS,
            7 => Self::Texture2DMSArray,
            8 => Self::Texture3D,
            9 => Self::TextureCube,
            10 => Self::TextureCubeArray,
            11 => Self::BufferEx,
            other => Self::Other(other),
        }
    }

    pub const fn to_view_dimension(self) -> TextureViewDimension {
        match self {
            Self::Texture1D => TextureViewDimension::D1,
            Self::Texture2D | Self::Texture2DMS => TextureViewDimension::D2,
            Self::Texture2DArray | Self::Texture2DMSArray | Self::Texture1DArray => {
                TextureViewDimension::D2Array
            }
            Self::Texture3D => TextureViewDimension::D3,
            Self::TextureCube => TextureViewDimension::Cube,
            Self::TextureCubeArray => TextureViewDimension::CubeArray,
            _ => TextureViewDimension::D2,
        }
    }

    pub const fn is_multisampled(self) -> bool {
        matches!(self, Self::Texture2DMS | Self::Texture2DMSArray)
    }
}

/// Constant buffer reflection descriptor extracted from an `RDEF` chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RdefCBufferDesc {
    pub name: String,
    pub size_bytes: u32,
    pub variable_count: u32,
    pub flags: u32,
    pub cb_type: u32,
}

/// Resource binding reflection descriptor extracted from an `RDEF` chunk (SM4/5 or SM5.1 `RD11`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RdefResourceBinding {
    pub name: String,
    pub input_type: RdefInputType,
    pub return_type: u32,
    pub dimension: RdefResourceDimension,
    pub num_samples: u32,
    pub bind_point: u32,
    /// Number of bound registers (`0` in SM5.1 `RD11` indicates an unbounded bindless array).
    pub bind_count: u32,
    pub flags: u32,
    pub space: u32,
    pub id: u32,
}

impl RdefResourceBinding {
    pub const fn is_comparison_sampler(&self) -> bool {
        (self.flags & D3D_SIF_COMPARISON_SAMPLER) != 0
    }

    pub const fn is_unbounded(&self) -> bool {
        self.bind_count == 0 || self.bind_count == u32::MAX
    }
}

/// Full parsed `RDEF` (Resource Definition) chunk metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RdefInfo {
    pub target_major: u8,
    pub target_minor: u8,
    pub program_type: u16,
    pub is_rd11: bool,
    pub creator: Option<String>,
    pub cbuffers: Vec<RdefCBufferDesc>,
    pub resources: Vec<RdefResourceBinding>,
}

/// Parsed `STAT` (Shader Statistics) chunk metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StatInfo {
    pub instruction_count: u32,
    pub temp_register_count: u32,
    pub def_count: u32,
    pub dcl_count: u32,
    pub float_instruction_count: u32,
    pub int_instruction_count: u32,
    pub uint_instruction_count: u32,
    pub texture_normal_instructions: Option<u32>,
    pub texture_load_instructions: Option<u32>,
    pub texture_comp_instructions: Option<u32>,
    pub texture_bias_instructions: Option<u32>,
    pub texture_gradient_instructions: Option<u32>,
}

/// Parse an `RDEF` chunk (SM4/5 and SM5.1 `RD11`) with full bounds and overflow checks.
pub fn parse_rdef_chunk(payload: &[u8]) -> Result<RdefInfo, DxilReflectError> {
    const TAG: &str = "RDEF";
    if payload.len() < RDEF_MIN_HEADER_BYTES {
        return Err(DxilReflectError::TruncatedChunk {
            fourcc: TAG,
            actual: payload.len(),
            expected_min: RDEF_MIN_HEADER_BYTES,
        });
    }

    let cbuffer_count = read_u32_checked(TAG, payload, 0)? as usize;
    let cbuffer_offset = read_u32_checked(TAG, payload, 4)? as usize;
    let resource_count = read_u32_checked(TAG, payload, 8)? as usize;
    let resource_offset = read_u32_checked(TAG, payload, 12)? as usize;
    let target_minor = read_u8_checked(TAG, payload, 16)?;
    let target_major = read_u8_checked(TAG, payload, 17)?;
    let program_type = u16::from_le_bytes([
        read_u8_checked(TAG, payload, 18)?,
        read_u8_checked(TAG, payload, 19)?,
    ]);
    let creator_offset = read_u32_checked(TAG, payload, 24)?;

    let is_rd11 = payload.get(28..32) == Some(b"RD11".as_slice());
    let binding_stride = if is_rd11 && payload.len() >= RDEF_RD11_HEADER_BYTES {
        let declared = read_u32_checked(TAG, payload, 48)? as usize;
        if declared >= RDEF_BINDING_RD11_BYTES {
            declared
        } else {
            RDEF_BINDING_RD11_BYTES
        }
    } else if is_rd11 {
        RDEF_BINDING_RD11_BYTES
    } else {
        RDEF_BINDING_SM4_BYTES
    };
    let cbuffer_stride = if is_rd11 && payload.len() >= RDEF_RD11_HEADER_BYTES {
        let declared = read_u32_checked(TAG, payload, 36)? as usize;
        if declared >= RDEF_CBUFFER_BYTES {
            declared
        } else {
            RDEF_CBUFFER_BYTES
        }
    } else {
        RDEF_CBUFFER_BYTES
    };

    if cbuffer_count > MAX_TOTAL_DESCRIPTOR_RANGES {
        return Err(DxilReflectError::TooManyDescriptorRanges {
            count: cbuffer_count,
            max: MAX_TOTAL_DESCRIPTOR_RANGES,
        });
    }
    if resource_count > MAX_TOTAL_DESCRIPTOR_RANGES {
        return Err(DxilReflectError::TooManyDescriptorRanges {
            count: resource_count,
            max: MAX_TOTAL_DESCRIPTOR_RANGES,
        });
    }

    let creator = if creator_offset as usize >= RDEF_MIN_HEADER_BYTES {
        read_bounded_c_string(TAG, payload, creator_offset, RDEF_MIN_HEADER_BYTES, 0, MAX_SEMANTIC_NAME_LEN).ok()
    } else {
        None
    };

    let mut cbuffers = Vec::new();
    if cbuffer_count > 0 {
        let total_cb_bytes =
            checked_mul_size(TAG, cbuffer_count, cbuffer_stride, "RDEF cbuffer table overflow")?;
        ensure_slice(TAG, payload, cbuffer_offset, total_cb_bytes)?;
        cbuffers.reserve(cbuffer_count);
        for i in 0..cbuffer_count {
            let delta = checked_mul_size(TAG, i, cbuffer_stride, "RDEF cbuffer offset overflow")?;
            let off = checked_add_offset(TAG, cbuffer_offset, delta, "RDEF cbuffer offset overflow")?;
            let name_off = read_u32_checked(TAG, payload, off)?;
            let name = read_bounded_c_string(
                TAG,
                payload,
                name_off,
                RDEF_MIN_HEADER_BYTES,
                i,
                MAX_SEMANTIC_NAME_LEN,
            )
            .unwrap_or_else(|_| format!("cbuffer_{i}"));
            let variable_count = read_u32_checked(TAG, payload, off + 4)?;
            let size_bytes = read_u32_checked(TAG, payload, off + 12)?;
            let flags = read_u32_checked(TAG, payload, off + 16)?;
            let cb_type = read_u32_checked(TAG, payload, off + 20)?;
            cbuffers.push(RdefCBufferDesc {
                name,
                size_bytes,
                variable_count,
                flags,
                cb_type,
            });
        }
    }

    let mut resources = Vec::new();
    if resource_count > 0 {
        let total_res_bytes = checked_mul_size(
            TAG,
            resource_count,
            binding_stride,
            "RDEF resource binding table overflow",
        )?;
        ensure_slice(TAG, payload, resource_offset, total_res_bytes)?;
        resources.reserve(resource_count);
        for i in 0..resource_count {
            let delta = checked_mul_size(TAG, i, binding_stride, "RDEF resource offset overflow")?;
            let off =
                checked_add_offset(TAG, resource_offset, delta, "RDEF resource offset overflow")?;
            let name_off = read_u32_checked(TAG, payload, off)?;
            let name = read_bounded_c_string(
                TAG,
                payload,
                name_off,
                RDEF_MIN_HEADER_BYTES,
                i,
                MAX_SEMANTIC_NAME_LEN,
            )
            .unwrap_or_else(|_| format!("res_{i}"));
            let input_type = RdefInputType::from_u32(read_u32_checked(TAG, payload, off + 4)?);
            let return_type = read_u32_checked(TAG, payload, off + 8)?;
            let dimension =
                RdefResourceDimension::from_u32(read_u32_checked(TAG, payload, off + 12)?);
            let num_samples = read_u32_checked(TAG, payload, off + 16)?;
            let bind_point = read_u32_checked(TAG, payload, off + 20)?;
            let bind_count = read_u32_checked(TAG, payload, off + 24)?;
            let flags = read_u32_checked(TAG, payload, off + 28)?;
            let (space, id) = if is_rd11 && binding_stride >= RDEF_BINDING_RD11_BYTES {
                (
                    read_u32_checked(TAG, payload, off + 32)?,
                    read_u32_checked(TAG, payload, off + 36)?,
                )
            } else {
                (0, i as u32)
            };
            resources.push(RdefResourceBinding {
                name,
                input_type,
                return_type,
                dimension,
                num_samples,
                bind_point,
                bind_count,
                flags,
                space,
                id,
            });
        }
    }

    Ok(RdefInfo {
        target_major,
        target_minor,
        program_type,
        is_rd11,
        creator,
        cbuffers,
        resources,
    })
}

/// Parse a `STAT` shader statistics chunk cleanly with bounds checks.
pub fn parse_stat_chunk(payload: &[u8]) -> Result<StatInfo, DxilReflectError> {
    const TAG: &str = "STAT";
    if payload.len() < 28 {
        return Err(DxilReflectError::TruncatedChunk {
            fourcc: TAG,
            actual: payload.len(),
            expected_min: 28,
        });
    }
    let opt_u32 = |off: usize| -> Option<u32> { read_u32_checked(TAG, payload, off).ok() };
    Ok(StatInfo {
        instruction_count: read_u32_checked(TAG, payload, 0)?,
        temp_register_count: read_u32_checked(TAG, payload, 4)?,
        def_count: read_u32_checked(TAG, payload, 8)?,
        dcl_count: read_u32_checked(TAG, payload, 12)?,
        float_instruction_count: read_u32_checked(TAG, payload, 16)?,
        int_instruction_count: read_u32_checked(TAG, payload, 20)?,
        uint_instruction_count: read_u32_checked(TAG, payload, 24)?,
        texture_normal_instructions: opt_u32(44),
        texture_load_instructions: opt_u32(48),
        texture_comp_instructions: opt_u32(52),
        texture_bias_instructions: opt_u32(56),
        texture_gradient_instructions: opt_u32(60),
    })
}

pub(super) fn rdef_resource_layout(
    res: &RdefResourceBinding,
    cbuffer_sizes: &HashMap<&str, u32>,
) -> (ResourceKind, Option<BindingLayout>, Option<u32>, bool) {
    let sample_type_for_return = |ret: u32, multisampled: bool| -> TextureSampleType {
        match ret {
            3 => TextureSampleType::Sint,
            4 => TextureSampleType::Uint,
            _ if multisampled => TextureSampleType::UnfilterableFloat,
            _ => TextureSampleType::Float,
        }
    };
    match res.input_type {
        RdefInputType::CBuffer => {
            let min_size = cbuffer_sizes.get(res.name.as_str()).copied().unwrap_or(0);
            (
                ResourceKind::Buffer,
                Some(BindingLayout::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: u64::from(min_size),
                }),
                (min_size > 0).then_some(min_size),
                false,
            )
        }
        RdefInputType::Sampler => (
            ResourceKind::Sampler,
            Some(BindingLayout::Sampler {
                ty: if res.is_comparison_sampler() {
                    SamplerBindingType::Comparison
                } else {
                    SamplerBindingType::Filtering
                },
            }),
            None,
            false,
        ),
        RdefInputType::Structured | RdefInputType::ByteAddress | RdefInputType::TBuffer => (
            ResourceKind::Buffer,
            Some(BindingLayout::Buffer {
                ty: BufferBindingType::ReadOnlyStorage,
                has_dynamic_offset: false,
                min_binding_size: 0,
            }),
            None,
            false,
        ),
        RdefInputType::Texture => {
            let multisampled = res.dimension.is_multisampled();
            let view_dimension = if multisampled {
                TextureViewDimension::D2
            } else {
                res.dimension.to_view_dimension()
            };
            let sample_type = sample_type_for_return(res.return_type, multisampled);
            (
                ResourceKind::Texture,
                Some(BindingLayout::Texture {
                    sample_type,
                    view_dimension,
                    multisampled,
                }),
                None,
                false,
            )
        }
        RdefInputType::UavRwTyped => {
            let view_dimension = match res.dimension {
                RdefResourceDimension::Texture1D => TextureViewDimension::D1,
                RdefResourceDimension::Texture2DArray | RdefResourceDimension::Texture1DArray => {
                    TextureViewDimension::D2Array
                }
                RdefResourceDimension::Texture3D => TextureViewDimension::D3,
                _ => TextureViewDimension::D2,
            };
            (
                ResourceKind::StorageTexture,
                Some(BindingLayout::StorageTexture {
                    access: StorageTextureAccess::WriteOnly,
                    format: "rgba8unorm",
                    view_dimension,
                }),
                None,
                true,
            )
        }
        RdefInputType::UavRwStructured
        | RdefInputType::UavRwByteAddress
        | RdefInputType::UavAppendStructured
        | RdefInputType::UavConsumeStructured
        | RdefInputType::UavRwStructuredWithCounter => (
            ResourceKind::Buffer,
            Some(BindingLayout::Buffer {
                ty: BufferBindingType::Storage,
                has_dynamic_offset: false,
                min_binding_size: 0,
            }),
            None,
            true,
        ),
        RdefInputType::RtAccelerationStructure => {
            (ResourceKind::AccelerationStructure, None, None, false)
        }
        RdefInputType::Other(_) => (ResourceKind::Buffer, None, None, false),
    }
}

pub(super) fn extract_slots_from_rdef(
    rdef: &RdefInfo,
    container_stage: ShaderStage,
) -> Result<Vec<ExtractedSlot>, DxilReflectError> {
    let (vis, d3d_vis) = match container_stage {
        ShaderStage::Vertex => (VISIBILITY_VERTEX, D3dShaderVisibility::Vertex.d3d_stage_mask()),
        ShaderStage::Fragment => (VISIBILITY_FRAGMENT, D3dShaderVisibility::Pixel.d3d_stage_mask()),
        ShaderStage::Compute => (VISIBILITY_COMPUTE, D3dShaderVisibility::All.d3d_stage_mask()),
    };
    let mut cbuffer_sizes: HashMap<&str, u32> = HashMap::with_capacity(rdef.cbuffers.len());
    for cb in &rdef.cbuffers {
        cbuffer_sizes.insert(cb.name.as_str(), cb.size_bytes);
    }

    let mut slots = Vec::with_capacity(rdef.resources.len());
    for res in &rdef.resources {
        let Some(class) = res.input_type.register_class() else {
            continue;
        };
        let (resource, layout, _min_size, _writable) = rdef_resource_layout(res, &cbuffer_sizes);
        if res.is_unbounded() {
            slots.push(ExtractedSlot {
                register: D3dRegister {
                    class,
                    index: res.bind_point,
                    space: res.space,
                },
                range_end: u32::MAX,
                d3d_visibility_mask: d3d_vis,
                name: res.name.clone(),
                visibility: vis,
                resource,
                layout: None,
                root_constants: false,
                binding_array: Some(BindingArraySize::Unbounded),
                lowering_need: Some((
                    LoweringKind::UnboundedBindingArray,
                    format!("'{}': unbounded RDEF resource binding", res.name),
                )),
            });
            continue;
        }
        if res.bind_count > MAX_EXPANDED_RANGE_DESCRIPTORS {
            let range_end = res
                .bind_point
                .checked_add(res.bind_count - 1)
                .ok_or_else(|| DxilReflectError::Overflow {
                    fourcc: "RDEF",
                    detail: format!(
                        "RDEF resource '{}' register index overflow (base={}, count={})",
                        res.name, res.bind_point, res.bind_count
                    ),
                })?;
            slots.push(ExtractedSlot {
                register: D3dRegister {
                    class,
                    index: res.bind_point,
                    space: res.space,
                },
                range_end,
                d3d_visibility_mask: d3d_vis,
                name: res.name.clone(),
                visibility: vis,
                resource,
                layout: None,
                root_constants: false,
                binding_array: Some(BindingArraySize::Fixed(res.bind_count)),
                lowering_need: Some((
                    LoweringKind::BindingArray,
                    format!(
                        "'{}': RDEF resource array of {} elements exceeds expansion limit",
                        res.name, res.bind_count
                    ),
                )),
            });
            continue;
        }
        for offset in 0..res.bind_count {
            let reg_idx = res
                .bind_point
                .checked_add(offset)
                .ok_or_else(|| DxilReflectError::Overflow {
                    fourcc: "RDEF",
                    detail: format!(
                        "RDEF resource '{}' register index overflow (base={}, offset={offset})",
                        res.name, res.bind_point
                    ),
                })?;
            let slot_name = if res.bind_count == 1 {
                res.name.clone()
            } else {
                format!("{}_{offset}", res.name)
            };
            slots.push(ExtractedSlot {
                register: D3dRegister {
                    class,
                    index: reg_idx,
                    space: res.space,
                },
                range_end: reg_idx,
                d3d_visibility_mask: d3d_vis,
                name: slot_name,
                visibility: vis,
                resource,
                layout,
                root_constants: false,
                binding_array: None,
                lowering_need: if layout.is_none() {
                    Some((
                        LoweringKind::UnsupportedResource,
                        format!("'{}': unsupported RDEF resource kind", res.name),
                    ))
                } else {
                    None
                },
            });
        }
    }
    Ok(slots)
}
