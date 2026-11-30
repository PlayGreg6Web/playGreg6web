use std::fmt;

use crate::convert::{SPIRV_HEADER_BYTES, SPIRV_MAGIC};

// ---------------------------------------------------------------------------
// WebGPU Baseline Default Limits (GPUSupportedLimits defaults)
// ---------------------------------------------------------------------------

/// WebGPU baseline default `maxComputeWorkgroupSizeX`.
pub const WEBGPU_MAX_COMPUTE_WORKGROUP_SIZE_X: u32 = 256;

/// WebGPU baseline default `maxComputeWorkgroupSizeY`.
pub const WEBGPU_MAX_COMPUTE_WORKGROUP_SIZE_Y: u32 = 256;

/// WebGPU baseline default `maxComputeWorkgroupSizeZ`.
pub const WEBGPU_MAX_COMPUTE_WORKGROUP_SIZE_Z: u32 = 64;

/// WebGPU baseline default `maxComputeInvocationsPerWorkgroup`.
pub const WEBGPU_MAX_COMPUTE_INVOCATIONS_PER_WORKGROUP: u32 = 256;

/// WebGPU baseline default `maxComputeWorkgroupStorageSize` (bytes).
pub const WEBGPU_MAX_COMPUTE_WORKGROUP_STORAGE_SIZE: u32 = 16_384;

/// WebGPU baseline default `maxBindGroups` (valid bind group indices are `0..4`).
pub const WEBGPU_MAX_BIND_GROUPS: u32 = 4;

/// WebGPU baseline default `maxBindingsPerBindGroup`.
pub const WEBGPU_MAX_BINDINGS_PER_BIND_GROUP: usize = 1000;

/// WebGPU baseline default `maxDynamicUniformBuffersPerPipelineLayout`.
pub const WEBGPU_MAX_DYNAMIC_UNIFORM_BUFFERS_PER_PIPELINE_LAYOUT: usize = 8;

/// WebGPU baseline default `maxDynamicStorageBuffersPerPipelineLayout`.
pub const WEBGPU_MAX_DYNAMIC_STORAGE_BUFFERS_PER_PIPELINE_LAYOUT: usize = 4;

/// WebGPU baseline default `maxStorageBuffersPerShaderStage`.
pub const WEBGPU_MAX_STORAGE_BUFFERS_PER_SHADER_STAGE: usize = 8;

/// WebGPU baseline default `maxUniformBuffersPerShaderStage`.
pub const WEBGPU_MAX_UNIFORM_BUFFERS_PER_SHADER_STAGE: usize = 12;

/// WebGPU baseline default `maxSampledTexturesPerShaderStage`.
pub const WEBGPU_MAX_SAMPLED_TEXTURES_PER_SHADER_STAGE: usize = 16;

/// WebGPU baseline default `maxSamplersPerShaderStage`.
pub const WEBGPU_MAX_SAMPLERS_PER_SHADER_STAGE: usize = 16;

/// WebGPU baseline default `maxStorageTexturesPerShaderStage`.
pub const WEBGPU_MAX_STORAGE_TEXTURES_PER_SHADER_STAGE: usize = 4;

/// WebGPU baseline default `maxColorAttachments` (8 MRTs for deferred G-buffer passes).
pub const WEBGPU_MAX_COLOR_ATTACHMENTS: u32 = 8;

/// WebGPU baseline default `maxInterStageShaderVariables`.
pub const WEBGPU_MAX_INTER_STAGE_SHADER_VARIABLES: u32 = 16;

/// WebGPU baseline default `maxVertexAttributes`.
pub const WEBGPU_MAX_VERTEX_ATTRIBUTES: u32 = 16;

/// WebGPU baseline default `maxUniformBufferBindingSize` (64 KiB).
pub const WEBGPU_MAX_UNIFORM_BUFFER_BINDING_SIZE: u64 = 65_536;

/// WebGPU baseline default `maxStorageBufferBindingSize` (128 MiB).
pub const WEBGPU_MAX_STORAGE_BUFFER_BINDING_SIZE: u64 = 134_217_728;


// ---------------------------------------------------------------------------
// Public Types
// ---------------------------------------------------------------------------

/// Controls which safe SPIR-V pre-passes run before Naga lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SanitizeOptions {
    /// Strip `SPV_KHR_float_controls` extension, float-control capabilities, and
    /// float-control execution modes (`SignedZeroInfNanPreserve`, `DenormFlushToZero`,
    /// `DenormPreserve`, `RoundingModeRTE/RTZ`).
    pub strip_float_controls: bool,
    /// Strip `SPV_KHR_non_semantic_info`, `NonSemantic.*` `OpExtInstImport`s, and
    /// associated non-semantic `OpExtInst` calls.
    pub strip_non_semantic: bool,
}

impl Default for SanitizeOptions {
    fn default() -> Self {
        Self {
            strip_float_controls: true,
            strip_non_semantic: true,
        }
    }
}

impl SanitizeOptions {
    /// Leave the SPIR-V stream untouched (audit-only mode).
    pub const fn disabled() -> Self {
        Self {
            strip_float_controls: false,
            strip_non_semantic: false,
        }
    }
}

/// Severity of a WebGPU compatibility finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CompatSeverity {
    /// Safely rewritten or stripped by a pre-pass so WebGPU lowering can continue.
    Rewritten,
    /// Exceeds WebGPU default limits or requires runtime attention, but may still lower.
    Warning,
    /// Hard WebGPU baseline incompatibility requiring upstream shader/compiler lowering.
    Blocker,
}

impl CompatSeverity {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rewritten => "Rewritten",
            Self::Warning => "Warning",
            Self::Blocker => "Blocker",
        }
    }
}

impl fmt::Display for CompatSeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Structured category for a WebGPU compatibility finding or rewrite.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CompatIssueKind {
    // Rewritten constructs
    FloatControlsStripped,
    NonSemanticStripped,
    // Unstripped constructs (when sanitization is disabled)
    FloatControlsUnsupported,
    NonSemanticExtensionPresent,
    // Hard WebGPU blockers
    MeshShader,
    RayTracing,
    Float64,
    Int64,
    SubgroupWave64,
    BindlessDescriptorIndexing,
    PushConstants,
    GeometryShader,
    Tessellation,
    PhysicalStorageBuffer,
    WorkgroupSizeLimitExceeded,
    WorkgroupStorageLimitExceeded,
    BindGroupLimitExceeded,
    BindingsPerBindGroupLimitExceeded,
    RequiredFeatureMissing,
    // WebGPU baseline limit warnings
    StorageBufferLimitExceeded,
    UniformBufferLimitExceeded,
    DynamicUniformBufferLimitExceeded,
    DynamicStorageBufferLimitExceeded,
    SampledTextureLimitExceeded,
    SamplerLimitExceeded,
    StorageTextureLimitExceeded,
    OverrideWorkgroupSize,
    // 3D scene / MRT / interface / RT arena compatibility findings (S71)
    ColorAttachmentLimitExceeded,
    InterStageVariablesLimitExceeded,
    VertexAttributeLimitExceeded,
    UniformBufferBindingSizeExceeded,
    StorageBufferBindingSizeExceeded,
    RtArenaUnsupported,
}

impl CompatIssueKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FloatControlsStripped => "FloatControlsStripped",
            Self::NonSemanticStripped => "NonSemanticStripped",
            Self::FloatControlsUnsupported => "FloatControlsUnsupported",
            Self::NonSemanticExtensionPresent => "NonSemanticExtensionPresent",
            Self::MeshShader => "MeshShader",
            Self::RayTracing => "RayTracing",
            Self::Float64 => "Float64",
            Self::Int64 => "Int64",
            Self::SubgroupWave64 => "SubgroupWave64",
            Self::BindlessDescriptorIndexing => "BindlessDescriptorIndexing",
            Self::PushConstants => "PushConstants",
            Self::GeometryShader => "GeometryShader",
            Self::Tessellation => "Tessellation",
            Self::PhysicalStorageBuffer => "PhysicalStorageBuffer",
            Self::WorkgroupSizeLimitExceeded => "WorkgroupSizeLimitExceeded",
            Self::WorkgroupStorageLimitExceeded => "WorkgroupStorageLimitExceeded",
            Self::BindGroupLimitExceeded => "BindGroupLimitExceeded",
            Self::BindingsPerBindGroupLimitExceeded => "BindingsPerBindGroupLimitExceeded",
            Self::RequiredFeatureMissing => "RequiredFeatureMissing",
            Self::StorageBufferLimitExceeded => "StorageBufferLimitExceeded",
            Self::UniformBufferLimitExceeded => "UniformBufferLimitExceeded",
            Self::DynamicUniformBufferLimitExceeded => "DynamicUniformBufferLimitExceeded",
            Self::DynamicStorageBufferLimitExceeded => "DynamicStorageBufferLimitExceeded",
            Self::SampledTextureLimitExceeded => "SampledTextureLimitExceeded",
            Self::SamplerLimitExceeded => "SamplerLimitExceeded",
            Self::StorageTextureLimitExceeded => "StorageTextureLimitExceeded",
            Self::OverrideWorkgroupSize => "OverrideWorkgroupSize",
            Self::ColorAttachmentLimitExceeded => "ColorAttachmentLimitExceeded",
            Self::InterStageVariablesLimitExceeded => "InterStageVariablesLimitExceeded",
            Self::VertexAttributeLimitExceeded => "VertexAttributeLimitExceeded",
            Self::UniformBufferBindingSizeExceeded => "UniformBufferBindingSizeExceeded",
            Self::StorageBufferBindingSizeExceeded => "StorageBufferBindingSizeExceeded",
            Self::RtArenaUnsupported => "RtArenaUnsupported",
        }
    }
}

impl fmt::Display for CompatIssueKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A single compatibility rewrite, warning, or blocker detected during SPIR-V/Naga auditing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompatIssue {
    pub severity: CompatSeverity,
    pub kind: CompatIssueKind,
    pub message: String,
    pub hint: Option<String>,
}

/// Aggregated WebGPU compatibility audit for a single shader.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CompatAudit {
    pub issues: Vec<CompatIssue>,
    pub rewritten_instructions: usize,
    pub original_word_count: usize,
    pub sanitized_word_count: usize,
}

impl CompatAudit {
    pub fn has_blockers(&self) -> bool {
        self.issues
            .iter()
            .any(|issue| issue.severity == CompatSeverity::Blocker)
    }

    pub fn blocker_count(&self) -> usize {
        self.issues
            .iter()
            .filter(|issue| issue.severity == CompatSeverity::Blocker)
            .count()
    }

    pub fn warning_count(&self) -> usize {
        self.issues
            .iter()
            .filter(|issue| issue.severity == CompatSeverity::Warning)
            .count()
    }

    pub fn rewritten_count(&self) -> usize {
        self.issues
            .iter()
            .filter(|issue| issue.severity == CompatSeverity::Rewritten)
            .count()
    }

    pub fn blockers(&self) -> impl Iterator<Item = &CompatIssue> {
        self.issues
            .iter()
            .filter(|issue| issue.severity == CompatSeverity::Blocker)
    }

    pub fn warnings(&self) -> impl Iterator<Item = &CompatIssue> {
        self.issues
            .iter()
            .filter(|issue| issue.severity == CompatSeverity::Warning)
    }

    pub fn rewrites(&self) -> impl Iterator<Item = &CompatIssue> {
        self.issues
            .iter()
            .filter(|issue| issue.severity == CompatSeverity::Rewritten)
    }

    /// Push an issue if an identical `(severity, kind, message)` has not already been recorded.
    pub fn push_unique(&mut self, issue: CompatIssue) {
        if !self.issues.iter().any(|existing| {
            existing.severity == issue.severity
                && existing.kind == issue.kind
                && existing.message == issue.message
        }) {
            self.issues.push(issue);
        }
    }

    /// Returns `true` if an issue with the given `(severity, kind)` has already been recorded.
    #[inline]
    pub(super) fn has_issue_kind(&self, severity: CompatSeverity, kind: CompatIssueKind) -> bool {
        self.issues
            .iter()
            .any(|existing| existing.severity == severity && existing.kind == kind)
    }

    /// Push a blocker/warning only if no issue of the same `(severity, kind)` exists yet.
    pub(super) fn push_once_per_kind(&mut self, issue: CompatIssue) {
        if !self.has_issue_kind(issue.severity, issue.kind) {
            self.issues.push(issue);
        }
    }

    /// Lazily construct and push a blocker/warning only if no issue of `(severity, kind)` exists
    /// yet, avoiding wasted `format!` allocations for duplicate findings.
    #[inline]
    pub(super) fn push_once_per_kind_with(
        &mut self,
        severity: CompatSeverity,
        kind: CompatIssueKind,
        make_issue: impl FnOnce() -> CompatIssue,
    ) {
        if !self.has_issue_kind(severity, kind) {
            self.issues.push(make_issue());
        }
    }

    /// Sort recorded issues into canonical deterministic order:
    /// severity (`Blocker` -> `Warning` -> `Rewritten`), then `kind`, `message`, and `hint`.
    pub fn sort_deterministic(&mut self) {
        if self.issues.len() <= 1 {
            return;
        }
        self.issues.sort_by(|a, b| {
            severity_rank(a.severity)
                .cmp(&severity_rank(b.severity))
                .then_with(|| a.kind.cmp(&b.kind))
                .then_with(|| a.message.cmp(&b.message))
                .then_with(|| a.hint.cmp(&b.hint))
        });
    }

    /// Merge another audit (for example, post-Naga limits audit) into this one.
    ///
    /// Deduplicates overlapping `(severity, kind)` findings that were already caught during the
    /// SPIR-V pre-pass so single-shader issue counts stay accurate, and sorts deterministically.
    pub fn merge(&mut self, other: CompatAudit) {
        self.rewritten_instructions = self
            .rewritten_instructions
            .saturating_add(other.rewritten_instructions);
        for issue in other.issues {
            if issue.severity == CompatSeverity::Rewritten
                || issue.kind == CompatIssueKind::RequiredFeatureMissing
            {
                self.push_unique(issue);
            } else {
                self.push_once_per_kind(issue);
            }
        }
        self.sort_deterministic();
    }
}

/// Output of [`sanitize_spirv_words`]: the rewritten SPIR-V word stream plus its audit record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SanitizedSpirv {
    pub words: Vec<u32>,
    pub audit: CompatAudit,
}

/// Errors produced by low-level SPIR-V header or instruction-stream framing validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpirvStreamError {
    TooShort {
        actual_words: usize,
        min_words: usize,
    },
    UnalignedByteLength {
        byte_len: usize,
    },
    InvalidMagic {
        magic: u32,
        is_big_endian: bool,
    },
    InvalidWordCount {
        word_offset: usize,
        opcode: u16,
    },
    TruncatedInstruction {
        word_offset: usize,
        opcode: u16,
        declared_words: usize,
        available_words: usize,
    },
}

impl fmt::Display for SpirvStreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort {
                actual_words,
                min_words,
            } => write!(
                f,
                "SPIR-V input too short: {actual_words} words (minimum {min_words} words / {SPIRV_HEADER_BYTES} bytes)"
            ),
            Self::UnalignedByteLength { byte_len } => write!(
                f,
                "SPIR-V byte length {byte_len} is not a multiple of 4 bytes"
            ),
            Self::InvalidMagic {
                magic,
                is_big_endian: true,
            } => write!(
                f,
                "big-endian SPIR-V magic 0x{magic:08x} is unsupported (expected little-endian 0x{SPIRV_MAGIC:08x})"
            ),
            Self::InvalidMagic {
                magic,
                is_big_endian: false,
            } => write!(
                f,
                "invalid SPIR-V magic 0x{magic:08x} (expected 0x{SPIRV_MAGIC:08x})"
            ),
            Self::InvalidWordCount {
                word_offset,
                opcode,
            } => write!(
                f,
                "invalid SPIR-V instruction at word offset {word_offset} (opcode {opcode}): word_count is 0"
            ),
            Self::TruncatedInstruction {
                word_offset,
                opcode,
                declared_words,
                available_words,
            } => write!(
                f,
                "truncated SPIR-V instruction at word offset {word_offset} (opcode {opcode}): declared {declared_words} words, only {available_words} remaining"
            ),
        }
    }
}

impl std::error::Error for SpirvStreamError {}

/// WebGPU `GPUSupportedLimits` subset enforced by shader compatibility guards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WebGpuLimits {
    pub max_bind_groups: u32,
    pub max_bindings_per_bind_group: usize,
    pub max_dynamic_uniform_buffers_per_pipeline_layout: usize,
    pub max_dynamic_storage_buffers_per_pipeline_layout: usize,
    pub max_storage_buffers_per_shader_stage: usize,
    pub max_uniform_buffers_per_shader_stage: usize,
    pub max_sampled_textures_per_shader_stage: usize,
    pub max_samplers_per_shader_stage: usize,
    pub max_storage_textures_per_shader_stage: usize,
    pub max_compute_workgroup_size_x: u32,
    pub max_compute_workgroup_size_y: u32,
    pub max_compute_workgroup_size_z: u32,
    pub max_compute_invocations_per_workgroup: u32,
    pub max_compute_workgroup_storage_size: u32,
}

impl WebGpuLimits {
    /// WebGPU specification baseline default limits (`GPUSupportedLimits` defaults).
    pub const fn webgpu_baseline() -> Self {
        Self {
            max_bind_groups: WEBGPU_MAX_BIND_GROUPS,
            max_bindings_per_bind_group: WEBGPU_MAX_BINDINGS_PER_BIND_GROUP,
            max_dynamic_uniform_buffers_per_pipeline_layout:
                WEBGPU_MAX_DYNAMIC_UNIFORM_BUFFERS_PER_PIPELINE_LAYOUT,
            max_dynamic_storage_buffers_per_pipeline_layout:
                WEBGPU_MAX_DYNAMIC_STORAGE_BUFFERS_PER_PIPELINE_LAYOUT,
            max_storage_buffers_per_shader_stage: WEBGPU_MAX_STORAGE_BUFFERS_PER_SHADER_STAGE,
            max_uniform_buffers_per_shader_stage: WEBGPU_MAX_UNIFORM_BUFFERS_PER_SHADER_STAGE,
            max_sampled_textures_per_shader_stage: WEBGPU_MAX_SAMPLED_TEXTURES_PER_SHADER_STAGE,
            max_samplers_per_shader_stage: WEBGPU_MAX_SAMPLERS_PER_SHADER_STAGE,
            max_storage_textures_per_shader_stage: WEBGPU_MAX_STORAGE_TEXTURES_PER_SHADER_STAGE,
            max_compute_workgroup_size_x: WEBGPU_MAX_COMPUTE_WORKGROUP_SIZE_X,
            max_compute_workgroup_size_y: WEBGPU_MAX_COMPUTE_WORKGROUP_SIZE_Y,
            max_compute_workgroup_size_z: WEBGPU_MAX_COMPUTE_WORKGROUP_SIZE_Z,
            max_compute_invocations_per_workgroup: WEBGPU_MAX_COMPUTE_INVOCATIONS_PER_WORKGROUP,
            max_compute_workgroup_storage_size: WEBGPU_MAX_COMPUTE_WORKGROUP_STORAGE_SIZE,
        }
    }

    /// WebGPU / Dawn D3D12 hardware per-stage binding ceilings (12 uniform buffers, 16 storage
    /// buffers, 8 storage textures, 16 sampled textures, 16 samplers per shader stage).
    pub const fn webgpu_d3d12() -> Self {
        let mut limits = Self::webgpu_baseline();
        limits.max_uniform_buffers_per_shader_stage =
            crate::binding_pack::WEBGPU_D3D12_MAX_UNIFORM_BUFFERS_PER_STAGE;
        limits.max_storage_buffers_per_shader_stage =
            crate::binding_pack::WEBGPU_D3D12_MAX_STORAGE_BUFFERS_PER_STAGE;
        limits.max_storage_textures_per_shader_stage =
            crate::binding_pack::WEBGPU_D3D12_MAX_STORAGE_TEXTURES_PER_STAGE;
        limits.max_sampled_textures_per_shader_stage =
            crate::binding_pack::WEBGPU_D3D12_MAX_SAMPLED_TEXTURES_PER_STAGE;
        limits.max_samplers_per_shader_stage =
            crate::binding_pack::WEBGPU_D3D12_MAX_SAMPLERS_PER_STAGE;
        limits
    }
}

impl Default for WebGpuLimits {
    fn default() -> Self {
        Self::webgpu_baseline()
    }
}

pub(super) const fn severity_rank(severity: CompatSeverity) -> u8 {
    match severity {
        CompatSeverity::Blocker => 0,
        CompatSeverity::Warning => 1,
        CompatSeverity::Rewritten => 2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compat_audit_lazy_once_per_kind_and_merge_order() {
        let mut audit = CompatAudit::default();
        let mut constructed = 0usize;
        for _ in 0..5 {
            audit.push_once_per_kind_with(
                CompatSeverity::Blocker,
                CompatIssueKind::Float64,
                || {
                    constructed += 1;
                    CompatIssue {
                        severity: CompatSeverity::Blocker,
                        kind: CompatIssueKind::Float64,
                        message: "f64".to_string(),
                        hint: None,
                    }
                },
            );
        }
        assert_eq!(constructed, 1, "lazy constructor must only fire once per kind");
        assert_eq!(audit.blocker_count(), 1);

        let mut other = CompatAudit {
            rewritten_instructions: 3,
            ..CompatAudit::default()
        };
        other.push_unique(CompatIssue {
            severity: CompatSeverity::Rewritten,
            kind: CompatIssueKind::FloatControlsStripped,
            message: "stripped".to_string(),
            hint: None,
        });
        other.push_once_per_kind(CompatIssue {
            severity: CompatSeverity::Warning,
            kind: CompatIssueKind::StorageBufferLimitExceeded,
            message: "storage".to_string(),
            hint: None,
        });
        other.push_once_per_kind(CompatIssue {
            severity: CompatSeverity::Blocker,
            kind: CompatIssueKind::Float64,
            message: "duplicate f64".to_string(),
            hint: None,
        });

        audit.merge(other);
        assert_eq!(audit.rewritten_instructions, 3);
        assert_eq!(audit.issues.len(), 3);
        assert_eq!(audit.issues[0].severity, CompatSeverity::Blocker);
        assert_eq!(audit.issues[1].severity, CompatSeverity::Warning);
        assert_eq!(audit.issues[2].severity, CompatSeverity::Rewritten);
    }
}
