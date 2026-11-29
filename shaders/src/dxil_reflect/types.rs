//! Core data models, constants, and error types for DXBC/DXIL reflection.

use std::collections::BTreeMap;
use std::fmt;

use crate::convert::format_shader_hash;
use crate::dxbc::{DxbcError, DxilShaderKind};
use crate::reflect::{
    BindGroupLayoutDesc, D3dRegister, EntryPointReflection, LimitViolation, PipelineLayoutDesc,
    RegisterClass, RegisterConvention, SamplerBindingType, TextureViewDimension,
};

/// Minimum size of an `RTS0` serialized root signature header in bytes (6 x `u32`).
pub const RTS0_HEADER_BYTES: usize = 24;

/// Serialized size of one `RTS0` root parameter table entry in bytes (3 x `u32`).
pub(super) const RTS0_PARAM_HEADER_BYTES: usize = 12;

/// Serialized size of one `RTS0` v1.0 descriptor range in bytes (5 x `u32`).
pub(super) const RTS0_RANGE_V1_0_BYTES: usize = 20;

/// Serialized size of one `RTS0` v1.1 descriptor range in bytes (6 x `u32`).
pub(super) const RTS0_RANGE_V1_1_BYTES: usize = 24;

/// Serialized size of one `RTS0` static sampler descriptor (`D3D12_STATIC_SAMPLER_DESC`, 13 x `u32`).
pub(super) const RTS0_STATIC_SAMPLER_BYTES: usize = 52;

/// Minimum size of an `ISG1`/`OSG1`/`ISGN`/`OSGN` signature chunk header in bytes (2 x `u32`).
pub(super) const SIG_HEADER_BYTES: usize = 8;

/// Element stride for `ISG1`/`OSG1`/`PSG1` signature chunks (8 x `u32`).
pub(super) const SIG_V1_ELEMENT_BYTES: usize = 32;

/// Element stride for legacy `ISGN`/`OSGN`/`PCSG` signature chunks (6 x `u32`).
pub(super) const SIG_V0_ELEMENT_BYTES: usize = 24;

/// Maximum byte length allowed for a NUL-terminated signature semantic name.
pub(super) const MAX_SEMANTIC_NAME_LEN: usize = 256;

/// Minimum `DxilProgramHeader` size in bytes (6 x `u32`).
pub(super) const DXIL_PROGRAM_HEADER_BYTES: usize = 24;

/// Minimum legacy `SHDR`/`SHEX` header size in bytes (version token + dword count).
pub(super) const LEGACY_SHADER_HEADER_BYTES: usize = 8;

/// Minimum `PSVRuntimeInfo0` payload size in bytes (`sizeof(PSVRuntimeInfo0)`).
pub(super) const PSV_MIN_RUNTIME_INFO_BYTES: usize = 24;

/// Upper bound on total descriptor ranges parsed across all tables in a single `RTS0` chunk
/// (defends against pointer-aliasing amplification from crafted inputs).
pub(super) const MAX_TOTAL_DESCRIPTOR_RANGES: usize = 65_536;

/// Maximum contiguous descriptor-table range size expanded into individual WebGPU bindings.
/// Larger bounded ranges (and `u32::MAX` unbounded ranges) are reported under `requires_lowering`.
pub const MAX_EXPANDED_RANGE_DESCRIPTORS: u32 = 64;

/// `D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS`.
pub const RTS0_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS: u32 = 0x0000_0002;
/// `D3D12_ROOT_SIGNATURE_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS`.
pub const RTS0_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS: u32 = 0x0000_0020;

/// `D3D_NAME_TARGET` system value type (`SV_Target`).
pub(super) const D3D_NAME_TARGET: u32 = 64;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Errors produced when parsing `DXBC`/`DXIL` `RTS0`/`ISG1`/`OSG1`/`PSV0` chunks or
/// lowering them into S6 WebGPU bind group layouts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DxilReflectError {
    Dxbc(DxbcError),
    TruncatedChunk {
        fourcc: &'static str,
        actual: usize,
        expected_min: usize,
    },
    Overflow {
        fourcc: &'static str,
        detail: String,
    },
    OutOfBounds {
        fourcc: &'static str,
        offset: usize,
        length: usize,
        chunk_len: usize,
    },
    UnsupportedRootSignatureVersion(u32),
    InvalidRootParameterType {
        index: usize,
        raw: u32,
    },
    InvalidDescriptorRangeType {
        param_index: usize,
        range_index: usize,
        raw: u32,
    },
    InvalidShaderVisibility {
        context: &'static str,
        index: usize,
        raw: u32,
    },
    TooManyDescriptorRanges {
        count: usize,
        max: usize,
    },
    InvalidSignatureString {
        fourcc: &'static str,
        element_index: usize,
        offset: u32,
    },
    InvalidResourceBounds {
        fourcc: &'static str,
        index: usize,
        lower_bound: u32,
        upper_bound: u32,
    },
    DuplicateRegister {
        register: D3dRegister,
        detail: String,
    },
    BindingSpaceExhausted {
        group: u32,
    },
    HashCollision {
        table: &'static str,
        hash: u64,
    },
}

impl fmt::Display for DxilReflectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dxbc(err) => write!(f, "{err}"),
            Self::TruncatedChunk {
                fourcc,
                actual,
                expected_min,
            } => write!(
                f,
                "{fourcc} chunk truncated: {actual} bytes (minimum required: {expected_min})"
            ),
            Self::Overflow { fourcc, detail } => {
                write!(f, "{fourcc} offset/size overflow: {detail}")
            }
            Self::OutOfBounds {
                fourcc,
                offset,
                length,
                chunk_len,
            } => write!(
                f,
                "{fourcc} slice [{offset}..+{length}] exceeds chunk length ({chunk_len} bytes)"
            ),
            Self::UnsupportedRootSignatureVersion(v) => write!(
                f,
                "unsupported RTS0 root signature version {v} (expected 1 for v1.0 or 2 for v1.1)"
            ),
            Self::InvalidRootParameterType { index, raw } => {
                write!(f, "RTS0 parameter {index} has unknown type {raw}")
            }
            Self::InvalidDescriptorRangeType {
                param_index,
                range_index,
                raw,
            } => write!(
                f,
                "RTS0 parameter {param_index} descriptor range {range_index} has unknown type {raw}"
            ),
            Self::InvalidShaderVisibility {
                context,
                index,
                raw,
            } => write!(
                f,
                "RTS0 {context} {index} has unknown D3D12 shader visibility {raw}"
            ),
            Self::TooManyDescriptorRanges { count, max } => write!(
                f,
                "RTS0 total descriptor range count ({count}) exceeds safety limit ({max})"
            ),
            Self::InvalidSignatureString {
                fourcc,
                element_index,
                offset,
            } => write!(
                f,
                "{fourcc} element {element_index} has invalid/unterminated semantic name at offset {offset}"
            ),
            Self::InvalidResourceBounds {
                fourcc,
                index,
                lower_bound,
                upper_bound,
            } => write!(
                f,
                "{fourcc} resource binding {index} has inverted register bounds [{lower_bound}..={upper_bound}]"
            ),
            Self::DuplicateRegister { register, detail } => write!(
                f,
                "duplicate or conflicting D3D12 register {}{} space{}: {detail}",
                register.class.as_str(),
                register.index,
                register.space
            ),
            Self::BindingSpaceExhausted { group } => write!(
                f,
                "WebGPU bind group {group} has no remaining allocatable binding indices"
            ),
            Self::HashCollision { table, hash } => write!(
                f,
                "content hash collision in {table} for id {}",
                format_shader_hash(*hash)
            ),
        }
    }
}

impl std::error::Error for DxilReflectError {}

impl From<DxbcError> for DxilReflectError {
    fn from(err: DxbcError) -> Self {
        Self::Dxbc(err)
    }
}

// ---------------------------------------------------------------------------
// RTS0 Root Signature Model (v1.0 & v1.1)
// ---------------------------------------------------------------------------

/// `D3D_ROOT_SIGNATURE_VERSION`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RootSignatureVersion {
    /// `D3D_ROOT_SIGNATURE_VERSION_1_0` (`1`).
    V1_0,
    /// `D3D_ROOT_SIGNATURE_VERSION_1_1` (`2`).
    V1_1,
}

impl RootSignatureVersion {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::V1_0 => "1.0",
            Self::V1_1 => "1.1",
        }
    }
}

/// `D3D12_SHADER_VISIBILITY`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum D3dShaderVisibility {
    All = 0,
    Vertex = 1,
    Hull = 2,
    Domain = 3,
    Geometry = 4,
    Pixel = 5,
    Amplification = 6,
    Mesh = 7,
}

impl D3dShaderVisibility {
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::All),
            1 => Some(Self::Vertex),
            2 => Some(Self::Hull),
            3 => Some(Self::Domain),
            4 => Some(Self::Geometry),
            5 => Some(Self::Pixel),
            6 => Some(Self::Amplification),
            7 => Some(Self::Mesh),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Vertex => "vertex",
            Self::Hull => "hull",
            Self::Domain => "domain",
            Self::Geometry => "geometry",
            Self::Pixel => "pixel",
            Self::Amplification => "amplification",
            Self::Mesh => "mesh",
        }
    }

    /// Bitmask of D3D12 shader stages covered by this visibility value.
    /// Used to detect illegal overlapping register declarations within the same D3D12 stage
    /// while permitting valid disjoint cross-stage sharing (e.g. Vertex + Pixel).
    pub(super) const fn d3d_stage_mask(self) -> u8 {
        match self {
            Self::Vertex => 1 << 0,
            Self::Hull => 1 << 1,
            Self::Domain => 1 << 2,
            Self::Geometry => 1 << 3,
            Self::Pixel => 1 << 4,
            Self::Amplification => 1 << 5,
            Self::Mesh => 1 << 6,
            Self::All => 0x7F,
        }
    }
}

/// `D3D12_DESCRIPTOR_RANGE_TYPE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DescriptorRangeType {
    /// Shader Resource View (`t#`).
    Srv = 0,
    /// Unordered Access View (`u#`).
    Uav = 1,
    /// Constant Buffer View (`b#`).
    Cbv = 2,
    /// Sampler (`s#`).
    Sampler = 3,
}

impl DescriptorRangeType {
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Srv),
            1 => Some(Self::Uav),
            2 => Some(Self::Cbv),
            3 => Some(Self::Sampler),
            _ => None,
        }
    }

    pub const fn register_class(self) -> RegisterClass {
        match self {
            Self::Srv => RegisterClass::T,
            Self::Uav => RegisterClass::U,
            Self::Cbv => RegisterClass::B,
            Self::Sampler => RegisterClass::S,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Srv => "srv",
            Self::Uav => "uav",
            Self::Cbv => "cbv",
            Self::Sampler => "sampler",
        }
    }
}

/// One descriptor range inside a `D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DescriptorRange {
    pub range_type: DescriptorRangeType,
    /// Number of descriptors (`u32::MAX` denotes an unbounded range).
    pub num_descriptors: u32,
    pub base_shader_register: u32,
    pub register_space: u32,
    /// `D3D12_DESCRIPTOR_RANGE_FLAGS` (always `0` for `RTS0` v1.0).
    pub flags: u32,
    pub offset_in_descriptors_from_table_start: u32,
}

/// Decoded payload of a single `D3D12_ROOT_PARAMETER` / `D3D12_ROOT_PARAMETER1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RootParameterKind {
    DescriptorTable(Vec<DescriptorRange>),
    Constants32Bit {
        shader_register: u32,
        register_space: u32,
        num_32bit_values: u32,
    },
    Cbv {
        shader_register: u32,
        register_space: u32,
        flags: u32,
    },
    Srv {
        shader_register: u32,
        register_space: u32,
        flags: u32,
    },
    Uav {
        shader_register: u32,
        register_space: u32,
        flags: u32,
    },
}

/// One entry in a root signature's parameter table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RootParameter {
    pub visibility: D3dShaderVisibility,
    pub kind: RootParameterKind,
}

/// Decoded `D3D12_STATIC_SAMPLER_DESC`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StaticSamplerDesc {
    pub filter: u32,
    pub address_u: u32,
    pub address_v: u32,
    pub address_w: u32,
    pub mip_lod_bias_bits: u32,
    pub max_anisotropy: u32,
    pub comparison_func: u32,
    pub border_color: u32,
    pub min_lod_bits: u32,
    pub max_lod_bits: u32,
    pub shader_register: u32,
    pub register_space: u32,
    pub shader_visibility: D3dShaderVisibility,
}

impl StaticSamplerDesc {
    /// Returns `true` when `D3D12_FILTER` selects `D3D12_FILTER_REDUCTION_TYPE_COMPARISON`
    /// (`((filter >> 7) & 0x3) == 1`).
    pub const fn is_comparison(&self) -> bool {
        ((self.filter >> 7) & 0x3) == 1
    }

    pub const fn sampler_binding_type(&self) -> SamplerBindingType {
        if self.is_comparison() {
            SamplerBindingType::Comparison
        } else {
            SamplerBindingType::Filtering
        }
    }
}

/// Parsed `RTS0` serialized root signature (v1.0 or v1.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RootSignature {
    pub version: RootSignatureVersion,
    pub flags: u32,
    pub parameters: Vec<RootParameter>,
    pub static_samplers: Vec<StaticSamplerDesc>,
}

// ---------------------------------------------------------------------------
// ISG1 / OSG1 Stage Signature Model
// ---------------------------------------------------------------------------

/// `D3D_REGISTER_COMPONENT_TYPE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SignatureComponentType {
    Unknown,
    Uint32,
    Sint32,
    Float32,
    Uint16,
    Sint16,
    Float16,
    Uint64,
    Sint64,
    Float64,
    Other(u32),
}

impl SignatureComponentType {
    pub const fn from_u32(raw: u32) -> Self {
        match raw {
            0 => Self::Unknown,
            1 => Self::Uint32,
            2 => Self::Sint32,
            3 => Self::Float32,
            4 => Self::Uint16,
            5 => Self::Sint16,
            6 => Self::Float16,
            7 => Self::Uint64,
            8 => Self::Sint64,
            9 => Self::Float64,
            other => Self::Other(other),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Uint32 => "uint32",
            Self::Sint32 => "sint32",
            Self::Float32 => "float32",
            Self::Uint16 => "uint16",
            Self::Sint16 => "sint16",
            Self::Float16 => "float16",
            Self::Uint64 => "uint64",
            Self::Sint64 => "sint64",
            Self::Float64 => "float64",
            Self::Other(_) => "other",
        }
    }
}

/// One parsed element from an `ISG1`/`OSG1` (or legacy `ISGN`/`OSGN`) chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignatureElement {
    pub stream: u32,
    pub semantic_name: String,
    pub semantic_index: u32,
    pub system_value_type: u32,
    pub component_type: SignatureComponentType,
    pub register: u32,
    pub mask: u8,
    pub rw_mask: u8,
    pub min_precision: u32,
}

impl SignatureElement {
    /// Returns `true` if this element is a DirectX system value (`SV_*`).
    pub fn is_system_value(&self) -> bool {
        self.system_value_type != 0
            || self
                .semantic_name
                .get(..3)
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case("SV_"))
    }

    /// Returns `true` if this output element is a pixel shader color render target (`SV_Target*`).
    pub fn is_render_target(&self) -> bool {
        self.system_value_type == D3D_NAME_TARGET
            || self.semantic_name.eq_ignore_ascii_case("SV_TARGET")
    }

    /// Number of active 32-bit/16-bit components in the 4-bit channel mask (`0..=4`).
    pub const fn component_count(&self) -> u32 {
        (self.mask & 0x0F).count_ones()
    }

    /// Convert `(component_type, component_count)` into `(wgsl_type, Option<GPUVertexFormat>)`,
    /// matching [`crate::reflect`] and `web/workers/reflection_loader.js`.
    pub fn to_wgsl_io_type(&self) -> (String, Option<&'static str>) {
        let components = self.component_count();
        if components == 0 {
            return ("unknown".to_string(), None);
        }
        let scalar = match self.component_type {
            SignatureComponentType::Float32 => "f32",
            SignatureComponentType::Uint32 => "u32",
            SignatureComponentType::Sint32 => "i32",
            SignatureComponentType::Float16 => "f16",
            _ => return ("unknown".to_string(), None),
        };
        let wgsl_type = if components == 1 {
            scalar.to_string()
        } else {
            format!("vec{components}<{scalar}>")
        };
        let format = match (scalar, components) {
            ("f32", 1) => Some("float32"),
            ("f32", 2) => Some("float32x2"),
            ("f32", 3) => Some("float32x3"),
            ("f32", 4) => Some("float32x4"),
            ("f16", 2) => Some("float16x2"),
            ("f16", 4) => Some("float16x4"),
            ("u32", 1) => Some("uint32"),
            ("u32", 2) => Some("uint32x2"),
            ("u32", 3) => Some("uint32x3"),
            ("u32", 4) => Some("uint32x4"),
            ("i32", 1) => Some("sint32"),
            ("i32", 2) => Some("sint32x2"),
            ("i32", 3) => Some("sint32x3"),
            ("i32", 4) => Some("sint32x4"),
            _ => None,
        };
        (wgsl_type, format)
    }
}

/// Parsed stage input or output signature chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageSignature {
    pub fourcc: [u8; 4],
    pub elements: Vec<SignatureElement>,
}

// ---------------------------------------------------------------------------
// PSV0 Pipeline State Validation Model (optional refinement)
// ---------------------------------------------------------------------------

/// One resource binding record parsed from `PSV0` (`PSVResourceBindInfo0`/`1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PsvResourceBinding {
    /// `PSVResourceType` (1=Sampler, 2=CBV, 3=SRVTyped, 4=SRVRaw, 5=SRVStructured,
    /// 6=UAVTyped, 7=UAVRaw, 8=UAVStructured, 9=UAVStructuredWithCounter, ...).
    pub res_type: u32,
    pub space: u32,
    pub lower_bound: u32,
    pub upper_bound: u32,
    /// `PSVResourceKind` when `PSVResourceBindInfo1` (>= 24 bytes) is present.
    pub res_kind: Option<u32>,
    pub res_flags: Option<u32>,
}

impl PsvResourceBinding {
    pub(super) fn matches(&self, class: RegisterClass, index: u32, space: u32) -> bool {
        if self.space != space || index < self.lower_bound || index > self.upper_bound {
            return false;
        }
        match class {
            RegisterClass::S => self.res_type == 1,
            RegisterClass::B => self.res_type == 2,
            RegisterClass::T => matches!(self.res_type, 3 | 4 | 5 | 10),
            RegisterClass::U => matches!(self.res_type, 6 | 7 | 8 | 9 | 11),
        }
    }

    pub(super) fn is_buffer_srv(&self) -> bool {
        matches!(self.res_type, 4 | 5) || matches!(self.res_kind, Some(10..=12))
    }

    pub(super) fn view_dimension(&self) -> TextureViewDimension {
        match self.res_kind {
            Some(1) => TextureViewDimension::D1,
            Some(2 | 3) => TextureViewDimension::D2,
            Some(4) => TextureViewDimension::D3,
            Some(5) => TextureViewDimension::Cube,
            Some(7 | 8) => TextureViewDimension::D2Array,
            Some(9) => TextureViewDimension::CubeArray,
            _ => TextureViewDimension::D2,
        }
    }

    pub(super) fn is_multisampled(&self) -> bool {
        matches!(self.res_kind, Some(3 | 8))
    }
}

/// Optional metadata decoded from a `PSV0` chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PsvInfo {
    pub runtime_info_size: u32,
    pub shader_stage: Option<DxilShaderKind>,
    pub sig_input_elements: Option<u8>,
    pub sig_output_elements: Option<u8>,
    pub workgroup_size: Option<[u32; 3]>,
    pub resources: Vec<PsvResourceBinding>,
}

// ---------------------------------------------------------------------------
// Reflection & Manifest Output Model
// ---------------------------------------------------------------------------

/// Record of a D3D12 `register_space >= 4` resource remapped into WebGPU `groups[0..4]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DxilBindGroupRemap {
    pub register: D3dRegister,
    pub original_space: u32,
    pub webgpu_group: u32,
    pub webgpu_binding: u32,
}

/// Complete sanitized reflection result for a single `DXBC`/`DXIL` container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxilShaderReflection {
    /// Sanitized relative path or basename (never an absolute host path).
    pub source: Option<String>,
    /// Deterministic 64-bit FNV-1a hash of the container bytes.
    pub hash: u64,
    /// Lowercase hex of the 16-byte DXBC container digest.
    pub container_digest: String,
    /// Lowercase hex of the 16-byte `HASH` chunk digest, if present.
    pub shader_hash_digest: Option<String>,
    pub shader_kind: Option<DxilShaderKind>,
    pub shader_model: Option<(u8, u8)>,
    pub root_signature: Option<RootSignature>,
    pub input_signature: Option<StageSignature>,
    pub output_signature: Option<StageSignature>,
    pub psv: Option<PsvInfo>,
    /// S6-compatible entry point reflection matching [`crate::reflect::EntryPointReflection`].
    pub entry: EntryPointReflection,
    /// S6-compatible WebGPU pipeline layout (`0..=4` bind groups, exact per-parameter visibility).
    pub pipeline_layout: PipelineLayoutDesc,
    pub limit_violations: Vec<LimitViolation>,
    pub bind_group_remaps: Vec<DxilBindGroupRemap>,
}

impl DxilShaderReflection {
    /// Return a copy with all reflected bindings, bind group layout entries, remaps, and
    /// stage IO collections in canonical deterministic order.
    pub fn canonicalized(&self) -> Self {
        let mut out = self.clone();
        out.entry = out.entry.canonicalized();
        out.pipeline_layout = PipelineLayoutDesc {
            bind_group_layouts: out
                .pipeline_layout
                .bind_group_layouts
                .iter()
                .map(BindGroupLayoutDesc::canonicalized)
                .collect(),
        };
        out.bind_group_remaps.sort();
        out.bind_group_remaps.dedup();
        out
    }
}

/// Sanitized error record for batch directory reflection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DxilReflectionErrorRecord {
    pub source: String,
    pub error: String,
}

/// Deduplicated S6-compatible reflection manifest produced from one or more `DXBC`/`DXIL` files.
///
/// The emitted JSON validates directly against `web/workers/reflection_loader.js`
/// (`parseReflectionManifest`) and uses identical FNV-1a 64 content hashes to
/// [`crate::reflect::LayoutManifest`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DxilReflectionManifest {
    pub register_convention: RegisterConvention,
    pub bind_group_layouts: BTreeMap<u64, BindGroupLayoutDesc>,
    pub pipeline_layouts: BTreeMap<u64, Vec<u64>>,
    pub shaders: BTreeMap<u64, DxilShaderReflection>,
    pub errors: Vec<DxilReflectionErrorRecord>,
}
