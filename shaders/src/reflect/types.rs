//! Core WebGPU bind group layout model, reflection types, D3D register convention, and errors.

use std::fmt::{self, Write as _};

use crate::convert::{
    ConversionError, Fnv1a64Hasher, ShaderStage, fnv1a_64, format_shader_hash,
};
use crate::pack::write_json_string;

/// Layout manifest schema version (`schema_version`).
pub const LAYOUT_MANIFEST_SCHEMA_VERSION: u32 = 1;

/// File name of the layout cache manifest, written next to `shader-index.json`.
pub const LAYOUT_MANIFEST_FILE_NAME: &str = "layout-manifest.json";

/// WebGPU baseline default `maxSampledTexturesPerShaderStage`.
pub const WEBGPU_MAX_SAMPLED_TEXTURES_PER_SHADER_STAGE: usize = 16;

/// WebGPU baseline default `maxSamplersPerShaderStage`.
pub const WEBGPU_MAX_SAMPLERS_PER_SHADER_STAGE: usize = 16;

/// WebGPU baseline default `maxStorageTexturesPerShaderStage`.
pub const WEBGPU_MAX_STORAGE_TEXTURES_PER_SHADER_STAGE: usize = 4;

/// WebGPU baseline default `maxDynamicUniformBuffersPerPipelineLayout`.
pub const WEBGPU_MAX_DYNAMIC_UNIFORM_BUFFERS_PER_PIPELINE_LAYOUT: usize = 8;

/// WebGPU baseline default `maxDynamicStorageBuffersPerPipelineLayout`.
pub const WEBGPU_MAX_DYNAMIC_STORAGE_BUFFERS_PER_PIPELINE_LAYOUT: usize = 4;

/// WebGPU baseline default `maxUniformBufferBindingSize`.
pub const WEBGPU_MAX_UNIFORM_BUFFER_BINDING_SIZE: u64 = 65_536;

/// WebGPU baseline default `maxStorageBufferBindingSize`.
pub const WEBGPU_MAX_STORAGE_BUFFER_BINDING_SIZE: u64 = 134_217_728;

/// WebGPU baseline default `maxVertexAttributes`.
pub const WEBGPU_MAX_VERTEX_ATTRIBUTES: u32 = 16;

/// WebGPU baseline default `maxColorAttachments`.
pub const WEBGPU_MAX_COLOR_ATTACHMENTS: u32 = 8;

/// `GPUShaderStage.VERTEX`.
pub const VISIBILITY_VERTEX: u32 = 0x1;
/// `GPUShaderStage.FRAGMENT`.
pub const VISIBILITY_FRAGMENT: u32 = 0x2;
/// `GPUShaderStage.COMPUTE`.
pub const VISIBILITY_COMPUTE: u32 = 0x4;

/// Sanity bound on reflected group indices so a corrupt `DescriptorSet` cannot allocate a huge
/// dense pipeline layout (WebGPU itself only allows `0..4`).
pub(super) const MAX_REFLECTED_GROUPS: u32 = 64;

/// `GPUShaderStage` visibility bit for a pipeline stage.
pub const fn stage_visibility(stage: ShaderStage) -> u32 {
    match stage {
        ShaderStage::Vertex => VISIBILITY_VERTEX,
        ShaderStage::Fragment => VISIBILITY_FRAGMENT,
        ShaderStage::Compute => VISIBILITY_COMPUTE,
    }
}

// ---------------------------------------------------------------------------
// WebGPU bind group layout model
// ---------------------------------------------------------------------------

/// `GPUBufferBindingType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BufferBindingType {
    Uniform,
    Storage,
    ReadOnlyStorage,
}

impl BufferBindingType {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Uniform => "uniform",
            Self::Storage => "storage",
            Self::ReadOnlyStorage => "read-only-storage",
        }
    }
}

/// `GPUSamplerBindingType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SamplerBindingType {
    Filtering,
    NonFiltering,
    Comparison,
}

impl SamplerBindingType {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Filtering => "filtering",
            Self::NonFiltering => "non-filtering",
            Self::Comparison => "comparison",
        }
    }
}

/// `GPUTextureSampleType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TextureSampleType {
    Float,
    UnfilterableFloat,
    Depth,
    Sint,
    Uint,
}

impl TextureSampleType {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Float => "float",
            Self::UnfilterableFloat => "unfilterable-float",
            Self::Depth => "depth",
            Self::Sint => "sint",
            Self::Uint => "uint",
        }
    }
}

/// `GPUTextureViewDimension`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TextureViewDimension {
    D1,
    D2,
    D2Array,
    Cube,
    CubeArray,
    D3,
}

impl TextureViewDimension {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::D1 => "1d",
            Self::D2 => "2d",
            Self::D2Array => "2d-array",
            Self::Cube => "cube",
            Self::CubeArray => "cube-array",
            Self::D3 => "3d",
        }
    }
}

/// `GPUStorageTextureAccess`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StorageTextureAccess {
    WriteOnly,
    ReadOnly,
    ReadWrite,
}

impl StorageTextureAccess {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WriteOnly => "write-only",
            Self::ReadOnly => "read-only",
            Self::ReadWrite => "read-write",
        }
    }
}

/// The typed half of a `GPUBindGroupLayoutEntry` (exactly one of its four layout members).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BindingLayout {
    Buffer {
        ty: BufferBindingType,
        has_dynamic_offset: bool,
        min_binding_size: u64,
    },
    Sampler {
        ty: SamplerBindingType,
    },
    Texture {
        sample_type: TextureSampleType,
        view_dimension: TextureViewDimension,
        multisampled: bool,
    },
    StorageTexture {
        access: StorageTextureAccess,
        format: &'static str,
        view_dimension: TextureViewDimension,
    },
}

impl BindingLayout {
    /// The `GPUBindGroupLayoutEntry` member name this layout occupies.
    pub const fn member_name(&self) -> &'static str {
        match self {
            Self::Buffer { .. } => "buffer",
            Self::Sampler { .. } => "sampler",
            Self::Texture { .. } => "texture",
            Self::StorageTexture { .. } => "storageTexture",
        }
    }

    /// Write compact canonical JSON `"<member>":{...}` fragment directly into `out`.
    pub(crate) fn write_member_json(&self, out: &mut String) {
        match *self {
            Self::Buffer {
                ty,
                has_dynamic_offset,
                min_binding_size,
            } => {
                let _ = write!(
                    out,
                    "\"buffer\":{{\"type\":\"{}\",\"hasDynamicOffset\":{has_dynamic_offset},\"minBindingSize\":{min_binding_size}}}",
                    ty.as_str()
                );
            }
            Self::Sampler { ty } => {
                out.push_str("\"sampler\":{\"type\":\"");
                out.push_str(ty.as_str());
                out.push_str("\"}");
            }
            Self::Texture {
                sample_type,
                view_dimension,
                multisampled,
            } => {
                let _ = write!(
                    out,
                    "\"texture\":{{\"sampleType\":\"{}\",\"viewDimension\":\"{}\",\"multisampled\":{multisampled}}}",
                    sample_type.as_str(),
                    view_dimension.as_str()
                );
            }
            Self::StorageTexture {
                access,
                format,
                view_dimension,
            } => {
                out.push_str("\"storageTexture\":{\"access\":\"");
                out.push_str(access.as_str());
                out.push_str("\",\"format\":\"");
                out.push_str(format);
                out.push_str("\",\"viewDimension\":\"");
                out.push_str(view_dimension.as_str());
                out.push_str("\"}");
            }
        }
    }

    /// Compact canonical JSON `"<member>":{...}` fragment.
    pub fn member_json(&self) -> String {
        let mut out = String::with_capacity(96);
        self.write_member_json(&mut out);
        out
    }
}

/// One `GPUBindGroupLayoutEntry`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LayoutEntry {
    pub binding: u32,
    /// `GPUShaderStage` bit set ([`VISIBILITY_VERTEX`] | [`VISIBILITY_FRAGMENT`] | [`VISIBILITY_COMPUTE`]).
    pub visibility: u32,
    pub layout: BindingLayout,
}

impl LayoutEntry {
    /// Write compact canonical JSON in exact `GPUBindGroupLayoutEntry` shape directly into `out`.
    pub(crate) fn write_json(&self, out: &mut String) {
        let _ = write!(
            out,
            "{{\"binding\":{},\"visibility\":{},",
            self.binding, self.visibility
        );
        self.layout.write_member_json(out);
        out.push('}');
    }

    /// Compact canonical JSON in exact `GPUBindGroupLayoutEntry` shape.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(128);
        self.write_json(&mut out);
        out
    }
}

/// A `GPUBindGroupLayoutDescriptor` with entries in canonical (ascending `binding`) order.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BindGroupLayoutDesc {
    pub entries: Vec<LayoutEntry>,
}

impl BindGroupLayoutDesc {
    /// Return a copy with entries in canonical ascending `(binding, visibility, layout)` order.
    pub fn canonicalized(&self) -> Self {
        let mut entries = self.entries.clone();
        if !entries.is_sorted() {
            entries.sort();
        }
        Self { entries }
    }

    /// Canonical compact JSON of the `entries` array (invariant to input entry order).
    pub fn canonical_json(&self) -> String {
        let mut out = String::with_capacity(self.entries.len().saturating_mul(128).saturating_add(2));
        self.write_canonical_json(&mut out);
        out
    }

    fn write_canonical_json(&self, out: &mut String) {
        out.push('[');
        if self.entries.is_sorted() {
            for (i, entry) in self.entries.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                entry.write_json(out);
            }
        } else {
            let mut sorted: Vec<&LayoutEntry> = self.entries.iter().collect();
            sorted.sort();
            for (i, entry) in sorted.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                entry.write_json(out);
            }
        }
        out.push(']');
    }

    /// Stable content hash (layout id): FNV-1a 64 over `"bgl:" + canonical_json()`.
    pub fn content_hash(&self) -> u64 {
        let mut buf = String::with_capacity(self.entries.len().saturating_mul(128).saturating_add(6));
        buf.push_str("bgl:");
        self.write_canonical_json(&mut buf);
        fnv1a_64(buf.as_bytes())
    }
}

/// A pipeline layout: one bind group layout per group index `0..n` (holes are empty layouts).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PipelineLayoutDesc {
    pub bind_group_layouts: Vec<BindGroupLayoutDesc>,
}

impl PipelineLayoutDesc {
    /// Bind group layout ids in group order.
    pub fn bind_group_layout_ids(&self) -> Vec<u64> {
        self.bind_group_layouts
            .iter()
            .map(BindGroupLayoutDesc::content_hash)
            .collect()
    }

    /// Stable content hash (pipeline layout id): FNV-1a 64 over `"pl:[<bgl ids>]"`.
    pub fn content_hash(&self) -> u64 {
        let mut hasher = Fnv1a64Hasher::new();
        hasher.update(b"pl:[");
        for (i, bgl) in self.bind_group_layouts.iter().enumerate() {
            if i > 0 {
                hasher.update_byte(b',');
            }
            hasher.update_shader_hash(bgl.content_hash());
        }
        hasher.update_byte(b']');
        hasher.finish()
    }
}

pub(crate) fn pipeline_layout_hash(bgl_ids: &[u64]) -> u64 {
    let mut hasher = Fnv1a64Hasher::new();
    hasher.update(b"pl:[");
    for (i, &id) in bgl_ids.iter().enumerate() {
        if i > 0 {
            hasher.update_byte(b',');
        }
        hasher.update_shader_hash(id);
    }
    hasher.update_byte(b']');
    hasher.finish()
}

// ---------------------------------------------------------------------------
// Reflection model
// ---------------------------------------------------------------------------

/// D3D12 register class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RegisterClass {
    /// Constant buffer view (`b`).
    B,
    /// Shader resource view (`t`).
    T,
    /// Unordered access view (`u`).
    U,
    /// Sampler (`s`).
    S,
}

impl RegisterClass {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::B => "b",
            Self::T => "t",
            Self::U => "u",
            Self::S => "s",
        }
    }
}

/// DXC `-spirv` register mapping (`Binding = register + shift(class)`, `DescriptorSet = space`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RegisterConvention {
    pub shift_b: u32,
    pub shift_t: u32,
    pub shift_u: u32,
    pub shift_s: u32,
}

impl RegisterConvention {
    pub const fn shift(&self, class: RegisterClass) -> u32 {
        match class {
            RegisterClass::B => self.shift_b,
            RegisterClass::T => self.shift_t,
            RegisterClass::U => self.shift_u,
            RegisterClass::S => self.shift_s,
        }
    }

    /// Set a shift from a `<class>=<n>` CLI argument (for example `t=1000`).
    pub fn set_shift_arg(&mut self, arg: &str) -> Result<(), String> {
        let (class, value) = arg
            .split_once('=')
            .ok_or_else(|| format!("invalid register shift '{arg}' (expected <b|t|u|s>=<n>)"))?;
        let value: u32 = value
            .trim()
            .parse()
            .map_err(|_| format!("invalid register shift value in '{arg}'"))?;
        match class.trim() {
            "b" => self.shift_b = value,
            "t" => self.shift_t = value,
            "u" => self.shift_u = value,
            "s" => self.shift_s = value,
            other => {
                return Err(format!(
                    "unknown register class '{other}' (expected b, t, u or s)"
                ));
            }
        }
        Ok(())
    }

    /// Recover the D3D register from a SPIR-V `DescriptorSet`/`Binding` pair, if the binding is
    /// consistent with this convention's shift for `class`.
    pub fn register_for(
        &self,
        class: RegisterClass,
        set: u32,
        binding: u32,
    ) -> Option<D3dRegister> {
        Some(D3dRegister {
            class,
            index: binding.checked_sub(self.shift(class))?,
            space: set,
        })
    }

    pub(super) fn to_json(self) -> String {
        format!(
            "{{\"source\":\"dxc-spirv\",\"shifts\":{{\"b\":{},\"t\":{},\"u\":{},\"s\":{}}}}}",
            self.shift_b, self.shift_t, self.shift_u, self.shift_s
        )
    }
}

/// Original D3D register (`register(<class><index>, space<space>)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct D3dRegister {
    pub class: RegisterClass,
    pub index: u32,
    pub space: u32,
}

/// Original SPIR-V `DescriptorSet` / `Binding` decorations (before S4 group remapping).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpirvBinding {
    pub set: u32,
    pub binding: u32,
}

/// Kind of resource behind a binding (including kinds WebGPU cannot express).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ResourceKind {
    Buffer,
    Sampler,
    Texture,
    StorageTexture,
    ExternalTexture,
    AccelerationStructure,
}

impl ResourceKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Buffer => "buffer",
            Self::Sampler => "sampler",
            Self::Texture => "texture",
            Self::StorageTexture => "storageTexture",
            Self::ExternalTexture => "externalTexture",
            Self::AccelerationStructure => "accelerationStructure",
        }
    }
}

/// Size of a `binding_array`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BindingArraySize {
    Fixed(u32),
    /// Runtime-sized (or override-sized) array.
    Unbounded,
}

/// Why a reflected item has no valid baseline WebGPU representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LoweringKind {
    BindingArray,
    UnboundedBindingArray,
    PushConstants,
    UnsupportedResource,
    UnsupportedViewDimension,
    StorageTextureFormat,
    VertexInputFormat,
    OverridableWorkgroupSize,
}

impl LoweringKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BindingArray => "BindingArray",
            Self::UnboundedBindingArray => "UnboundedBindingArray",
            Self::PushConstants => "PushConstants",
            Self::UnsupportedResource => "UnsupportedResource",
            Self::UnsupportedViewDimension => "UnsupportedViewDimension",
            Self::StorageTextureFormat => "StorageTextureFormat",
            Self::VertexInputFormat => "VertexInputFormat",
            Self::OverridableWorkgroupSize => "OverridableWorkgroupSize",
        }
    }
}

/// Something the offline pipeline must still lower before the manifest layout is usable.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LoweringNeed {
    pub kind: LoweringKind,
    pub group: Option<u32>,
    pub binding: Option<u32>,
    pub detail: String,
}

impl LoweringNeed {
    pub(crate) fn write_json(&self, out: &mut String) {
        out.push_str("{\"kind\":\"");
        out.push_str(self.kind.as_str());
        out.push_str("\",\"group\":");
        write_json_opt_u32(out, self.group);
        out.push_str(",\"binding\":");
        write_json_opt_u32(out, self.binding);
        out.push_str(",\"detail\":");
        write_json_string(out, &self.detail);
        out.push('}');
    }
}

/// One resource binding statically used by an entry point.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ReflectedBinding {
    /// Final WGSL `@group`.
    pub group: u32,
    /// Final WGSL `@binding`.
    pub binding: u32,
    pub name: Option<String>,
    pub resource: ResourceKind,
    /// The WebGPU layout, or `None` when the binding is listed in `requires_lowering`.
    pub layout: Option<BindingLayout>,
    pub binding_array: Option<BindingArraySize>,
    /// D3D register join key (see module docs), when recoverable.
    pub register: Option<D3dRegister>,
    /// Original SPIR-V set/binding, or `None` for lowered root constants.
    pub spirv: Option<SpirvBinding>,
    /// `true` for a push-constant / root-constant block S4 lowered into a uniform buffer.
    pub root_constants: bool,
}

impl ReflectedBinding {
    pub(crate) fn write_json(&self, out: &mut String) {
        let _ = write!(
            out,
            "{{\"group\":{},\"binding\":{},\"name\":",
            self.group, self.binding
        );
        match &self.name {
            Some(name) => write_json_string(out, name),
            None => out.push_str("null"),
        }
        let _ = write!(
            out,
            ",\"resource\":\"{}\",\"in_layout\":{},\"register\":",
            self.resource.as_str(),
            self.layout.is_some()
        );
        match self.register {
            Some(reg) => {
                let _ = write!(
                    out,
                    "{{\"class\":\"{}\",\"index\":{},\"space\":{}}}",
                    reg.class.as_str(),
                    reg.index,
                    reg.space
                );
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"spirv\":");
        match self.spirv {
            Some(s) => {
                let _ = write!(out, "{{\"set\":{},\"binding\":{}}}", s.set, s.binding);
            }
            None => out.push_str("null"),
        }
        let _ = write!(
            out,
            ",\"root_constants\":{},\"binding_array\":",
            self.root_constants
        );
        match self.binding_array {
            Some(BindingArraySize::Fixed(n)) => {
                let _ = write!(out, "{{\"count\":{n}}}");
            }
            Some(BindingArraySize::Unbounded) => out.push_str("{\"count\":null}"),
            None => out.push_str("null"),
        }
        out.push('}');
    }
}

/// A vertex input or fragment output at a `@location`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ShaderIo {
    pub location: u32,
    /// WGSL type, e.g. `vec4<f32>`.
    pub wgsl_type: String,
    /// Natural `GPUVertexFormat` for the type (vertex inputs only). The D3D input layout may pick
    /// any format of the same base type (for example `unorm8x4` for `vec4<f32>`).
    pub vertex_format: Option<&'static str>,
}

/// Reflection of one entry point.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntryPointReflection {
    pub name: String,
    pub stage: ShaderStage,
    /// Statically used bindings, sorted by `(group, binding)`.
    pub bindings: Vec<ReflectedBinding>,
    pub vertex_inputs: Vec<ShaderIo>,
    pub fragment_outputs: Vec<ShaderIo>,
    pub workgroup_size: Option<[u32; 3]>,
    pub requires_lowering: Vec<LoweringNeed>,
}

impl EntryPointReflection {
    /// `true` when every used binding has a WebGPU layout entry.
    pub fn layout_complete(&self) -> bool {
        self.bindings.iter().all(|b| b.layout.is_some())
    }

    /// Return a copy with all reflection collections in deterministic canonical order.
    pub fn canonicalized(&self) -> Self {
        let mut out = self.clone();
        out.bindings.sort();
        out.vertex_inputs.sort();
        out.fragment_outputs.sort();
        out.requires_lowering.sort();
        out.requires_lowering.dedup();
        out
    }
}

/// Reflection of one converted shader, keyed by its `shader-index.json` hash.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderReflection {
    pub hash: u64,
    pub entry: EntryPointReflection,
}

/// One side of a pipeline binding conflict.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BindingSide {
    pub stage: ShaderStage,
    pub entry_point: String,
    pub name: Option<String>,
    /// Canonical `"<member>":{...}` layout JSON.
    pub layout: String,
}

impl fmt::Display for BindingSide {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} '{}' ({}) {{{}}}",
            self.stage,
            self.entry_point,
            self.name.as_deref().unwrap_or("<unnamed>"),
            self.layout
        )
    }
}

/// Errors produced by reflection, pipeline merging and manifest building.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReflectError {
    /// The shader did not convert (same classification as `convert`).
    Conversion(ConversionError),
    /// The SPIR-V front end failed after `convert` succeeded (should not happen).
    FrontEnd(String),
    EntryPointIndexOutOfRange {
        index: usize,
        count: usize,
    },
    UnsupportedStage {
        entry_point: String,
        stage: String,
    },
    InvalidPipelineStages {
        stages: Vec<ShaderStage>,
    },
    BindingConflict {
        group: u32,
        binding: u32,
        first: Box<BindingSide>,
        second: Box<BindingSide>,
    },
    GroupIndexTooLarge {
        group: u32,
        max: u32,
    },
    HashCollision {
        table: &'static str,
        hash: u64,
    },
    DuplicateShader(u64),
    UnknownShader(u64),
}

impl fmt::Display for ReflectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Conversion(err) => write!(f, "shader conversion failed: {err}"),
            Self::FrontEnd(detail) => {
                write!(f, "SPIR-V front end failed during reflection: {detail}")
            }
            Self::EntryPointIndexOutOfRange { index, count } => write!(
                f,
                "entry point index {index} is out of range for module with {count} entry point(s)"
            ),
            Self::UnsupportedStage { entry_point, stage } => write!(
                f,
                "entry point '{entry_point}' uses stage {stage}, which has no WebGPU pipeline"
            ),
            Self::InvalidPipelineStages { stages } => {
                let names: Vec<&str> = stages.iter().map(|s| s.as_str()).collect();
                write!(
                    f,
                    "invalid pipeline stage combination [{}] (expected compute, vertex, or vertex+fragment)",
                    names.join(", ")
                )
            }
            Self::BindingConflict {
                group,
                binding,
                first,
                second,
            } => write!(
                f,
                "@group({group}) @binding({binding}) has incompatible layouts: {first} vs {second}"
            ),
            Self::GroupIndexTooLarge { group, max } => write!(
                f,
                "bind group index {group} exceeds the reflection bound of {max} groups"
            ),
            Self::HashCollision { table, hash } => write!(
                f,
                "content hash collision in {table} for id {}",
                format_shader_hash(*hash)
            ),
            Self::DuplicateShader(hash) => write!(
                f,
                "shader {} was reflected twice with different results",
                format_shader_hash(*hash)
            ),
            Self::UnknownShader(hash) => write!(
                f,
                "pipeline references unknown shader {}",
                format_shader_hash(*hash)
            ),
        }
    }
}

impl std::error::Error for ReflectError {}

pub(super) fn binding_side_for(stage: ShaderStage, entry_point: &str, b: &ReflectedBinding) -> BindingSide {
    let layout = match b.layout {
        Some(layout) => layout.member_json(),
        None => format!("\"{}\":null", b.resource.as_str()),
    };
    BindingSide {
        stage,
        entry_point: entry_point.to_string(),
        name: b.name.clone(),
        layout,
    }
}

fn write_json_opt_u32(out: &mut String, value: Option<u32>) {
    match value {
        Some(v) => {
            let _ = write!(out, "{v}");
        }
        None => out.push_str("null"),
    }
}
