//! Per-stage WebGPU/D3D12 resource-binding limits, counting, auditing, and summary stats.

use std::fmt::Write as _;

use naga::{AddressSpace, ImageClass, Module, TypeInner};

use crate::rdna2_to_wgsl::WgslBindingInfo;
use crate::reflect::{SidecarBinding, SidecarBindingKind};

/// WebGPU/D3D12 hardware ceiling for `maxUniformBuffersPerShaderStage`.
pub const WEBGPU_D3D12_MAX_UNIFORM_BUFFERS_PER_STAGE: usize = 12;

/// WebGPU/D3D12 hardware ceiling for `maxStorageBuffersPerShaderStage`.
pub const WEBGPU_D3D12_MAX_STORAGE_BUFFERS_PER_STAGE: usize = 16;

/// WebGPU/D3D12 hardware ceiling for `maxStorageTexturesPerShaderStage`.
pub const WEBGPU_D3D12_MAX_STORAGE_TEXTURES_PER_STAGE: usize = 8;

/// WebGPU/D3D12 hardware ceiling for `maxSampledTexturesPerShaderStage`.
pub const WEBGPU_D3D12_MAX_SAMPLED_TEXTURES_PER_STAGE: usize = 16;

/// WebGPU/D3D12 hardware ceiling for `maxSamplersPerShaderStage`.
pub const WEBGPU_D3D12_MAX_SAMPLERS_PER_STAGE: usize = 16;

/// Runtime-owned RT arena prelude storage buffers (`@group(3) @binding(16..21)`):
/// `pg6_arena0..3`, `pg6_arena_dir`, and `pg6_rt_stats`.
pub const RT_ARENA_STORAGE_BUFFER_COUNT: usize = 6;

/// Runtime-owned mesh compute output buffer (`@group(3) @binding(0)` `ms_out`).
pub const MESH_OUTPUT_STORAGE_BUFFER_COUNT: usize = 1;

/// Group index reserved for runtime-owned bindings (`ms_out` and `rt_arena`).
pub(super) const RUNTIME_OWNED_GROUP: u32 = 3;

/// Per-stage WebGPU resource binding limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageBindingLimits {
    pub max_uniform_buffers: usize,
    pub max_storage_buffers: usize,
    pub max_storage_textures: usize,
    pub max_sampled_textures: usize,
    pub max_samplers: usize,
}

impl StageBindingLimits {
    /// D3D12 / Dawn hardware per-stage binding ceilings (12 / 16 / 8 / 16 / 16).
    pub const fn webgpu_d3d12() -> Self {
        Self {
            max_uniform_buffers: WEBGPU_D3D12_MAX_UNIFORM_BUFFERS_PER_STAGE,
            max_storage_buffers: WEBGPU_D3D12_MAX_STORAGE_BUFFERS_PER_STAGE,
            max_storage_textures: WEBGPU_D3D12_MAX_STORAGE_TEXTURES_PER_STAGE,
            max_sampled_textures: WEBGPU_D3D12_MAX_SAMPLED_TEXTURES_PER_STAGE,
            max_samplers: WEBGPU_D3D12_MAX_SAMPLERS_PER_STAGE,
        }
    }

    /// Strict WebGPU 1.0 baseline default per-stage binding limits (12 / 8 / 4 / 16 / 16).
    pub const fn webgpu_baseline() -> Self {
        Self {
            max_uniform_buffers: 12,
            max_storage_buffers: 8,
            max_storage_textures: 4,
            max_sampled_textures: 16,
            max_samplers: 16,
        }
    }
}

impl Default for StageBindingLimits {
    fn default() -> Self {
        Self::webgpu_d3d12()
    }
}

/// Resource kind for per-stage WebGPU binding-limit diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StageBindingLimitKind {
    UniformBuffers,
    StorageBuffers,
    StorageTextures,
    SampledTextures,
    Samplers,
}

impl StageBindingLimitKind {
    /// Exact WebGPU `GPUSupportedLimits` limit name.
    pub const fn as_limit_name(self) -> &'static str {
        match self {
            Self::UniformBuffers => "maxUniformBuffersPerShaderStage",
            Self::StorageBuffers => "maxStorageBuffersPerShaderStage",
            Self::StorageTextures => "maxStorageTexturesPerShaderStage",
            Self::SampledTextures => "maxSampledTexturesPerShaderStage",
            Self::Samplers => "maxSamplersPerShaderStage",
        }
    }

    /// Short sanitized JSON key name for this resource kind.
    pub const fn as_kind_key(self) -> &'static str {
        match self {
            Self::UniformBuffers => "uniform_buffers",
            Self::StorageBuffers => "storage_buffers",
            Self::StorageTextures => "storage_textures",
            Self::SampledTextures => "sampled_textures",
            Self::Samplers => "samplers",
        }
    }
}

/// Per-stage binding counts broken down by WebGPU resource class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StageBindingCounts {
    pub uniform_buffers: usize,
    pub storage_buffers: usize,
    pub storage_textures: usize,
    pub sampled_textures: usize,
    pub samplers: usize,
}

impl StageBindingCounts {
    /// Total bindings across all five per-stage resource classes.
    pub const fn total(&self) -> usize {
        self.uniform_buffers
            + self.storage_buffers
            + self.storage_textures
            + self.sampled_textures
            + self.samplers
    }

    /// Count per-stage resource bindings from translated [`WgslBindingInfo`] metadata,
    /// including runtime-owned group-3 `rt_arena` (6 storage buffers) and `ms_out` (1 storage buffer)
    /// bindings that count against the hardware stage limit.
    pub fn from_wgsl_bindings(
        bindings: &[WgslBindingInfo],
        rt_arena: bool,
        has_mesh_output: bool,
    ) -> Self {
        let mut counts = Self::default();
        for b in bindings {
            match b.kind {
                "uniform" => counts.uniform_buffers += 1,
                "storage" | "read-only-storage" => counts.storage_buffers += 1,
                "storage-texture" => counts.storage_textures += 1,
                "texture_1d" | "texture_2d" | "texture_2d_array" | "texture_3d" | "texture_cube"
                | "texture_cube_array" | "texture_depth_2d" | "texture_depth_2d_array"
                | "texture_depth_cube" | "texture_depth_cube_array" | "texture_multisampled_2d"
                | "texture_depth_multisampled_2d" | "texture" => {
                    counts.sampled_textures += 1;
                }
                "sampler" | "sampler_comparison" => counts.samplers += 1,
                _ => {}
            }
        }
        if rt_arena {
            counts.storage_buffers += RT_ARENA_STORAGE_BUFFER_COUNT;
        }
        if has_mesh_output {
            counts.storage_buffers += MESH_OUTPUT_STORAGE_BUFFER_COUNT;
        }
        counts
    }

    /// Count per-stage resource bindings from [`SidecarBinding`] entries (including runtime-owned
    /// `rt_arena` and `mesh_output` storage buffers).
    pub fn from_sidecar_bindings(
        bindings: &[SidecarBinding],
        rt_arena: bool,
        has_mesh_output: bool,
    ) -> Self {
        let mut counts = Self::default();
        for b in bindings {
            match b.kind {
                SidecarBindingKind::Uniform => counts.uniform_buffers += 1,
                SidecarBindingKind::Storage | SidecarBindingKind::ReadOnlyStorage => {
                    counts.storage_buffers += 1;
                }
                SidecarBindingKind::StorageTexture => counts.storage_textures += 1,
                SidecarBindingKind::Texture => counts.sampled_textures += 1,
                SidecarBindingKind::Sampler | SidecarBindingKind::ComparisonSampler => {
                    counts.samplers += 1;
                }
            }
        }
        if rt_arena {
            counts.storage_buffers += RT_ARENA_STORAGE_BUFFER_COUNT;
        }
        if has_mesh_output {
            counts.storage_buffers += MESH_OUTPUT_STORAGE_BUFFER_COUNT;
        }
        counts
    }

    /// Count all `@group/@binding` global resource declarations in a [`naga::Module`].
    pub fn from_naga_module(module: &Module) -> Self {
        let mut counts = Self::default();
        for (_, var) in module.global_variables.iter() {
            if var.binding.is_none() {
                continue;
            }
            match var.space {
                AddressSpace::Uniform => counts.uniform_buffers += 1,
                AddressSpace::Storage { .. } => counts.storage_buffers += 1,
                AddressSpace::Handle => match module.types[var.ty].inner {
                    TypeInner::Image {
                        class: ImageClass::Storage { .. },
                        ..
                    } => counts.storage_textures += 1,
                    TypeInner::Image { .. } => counts.sampled_textures += 1,
                    TypeInner::Sampler { .. } => counts.samplers += 1,
                    _ => {}
                },
                _ => {}
            }
        }
        counts
    }
}

/// One per-stage binding-limit overflow finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageBindingLimitOverflow {
    pub kind: StageBindingLimitKind,
    pub count: usize,
    pub limit: usize,
}

/// Per-stage binding-limit audit result against [`StageBindingLimits`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageBindingLimitAudit {
    pub counts: StageBindingCounts,
    pub limits: StageBindingLimits,
    pub overflows: Vec<StageBindingLimitOverflow>,
}

impl StageBindingLimitAudit {
    /// Evaluate `counts` against `limits`.
    pub fn from_counts(counts: StageBindingCounts, limits: StageBindingLimits) -> Self {
        let mut overflows = Vec::new();
        let checks = [
            (
                StageBindingLimitKind::UniformBuffers,
                counts.uniform_buffers,
                limits.max_uniform_buffers,
            ),
            (
                StageBindingLimitKind::StorageBuffers,
                counts.storage_buffers,
                limits.max_storage_buffers,
            ),
            (
                StageBindingLimitKind::StorageTextures,
                counts.storage_textures,
                limits.max_storage_textures,
            ),
            (
                StageBindingLimitKind::SampledTextures,
                counts.sampled_textures,
                limits.max_sampled_textures,
            ),
            (
                StageBindingLimitKind::Samplers,
                counts.samplers,
                limits.max_samplers,
            ),
        ];
        for (kind, count, limit) in checks {
            if count > limit {
                overflows.push(StageBindingLimitOverflow { kind, count, limit });
            }
        }
        Self {
            counts,
            limits,
            overflows,
        }
    }

    /// Audit translated [`WgslBindingInfo`] declarations against `limits`.
    pub fn audit_wgsl_bindings(
        bindings: &[WgslBindingInfo],
        rt_arena: bool,
        has_mesh_output: bool,
        limits: StageBindingLimits,
    ) -> Self {
        let counts = StageBindingCounts::from_wgsl_bindings(bindings, rt_arena, has_mesh_output);
        Self::from_counts(counts, limits)
    }

    /// Audit [`SidecarBinding`] declarations against `limits`.
    pub fn audit_sidecar_bindings(
        bindings: &[SidecarBinding],
        rt_arena: bool,
        has_mesh_output: bool,
        limits: StageBindingLimits,
    ) -> Self {
        let counts = StageBindingCounts::from_sidecar_bindings(bindings, rt_arena, has_mesh_output);
        Self::from_counts(counts, limits)
    }

    /// Audit all `@group/@binding` declarations in a [`naga::Module`] against `limits`.
    pub fn audit_naga_module(module: &Module, limits: StageBindingLimits) -> Self {
        let counts = StageBindingCounts::from_naga_module(module);
        Self::from_counts(counts, limits)
    }

    /// `true` when every resource class fits within `self.limits`.
    pub fn within_limits(&self) -> bool {
        self.overflows.is_empty()
    }
}

/// Sanitized per-stage binding-compaction counters produced during RDNA2 -> WGSL lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BindingPackStats {
    /// Unreferenced `@group/@binding` globals pruned from the module & reflection.
    pub dead_bindings_pruned: usize,
    /// Duplicate/aliased bindings folded onto a single `@group/@binding` global.
    pub duplicate_bindings_folded: usize,
    /// CBV uniform bindings merged into an existing storage buffer with the exact same source.
    pub cbv_merged_into_storage: usize,
    /// Excess non-root-constant uniform buffers (`> 12`) promoted to `var<storage, read>`.
    pub uniform_promoted_to_storage: usize,
}

impl BindingPackStats {
    /// Total bindings eliminated or re-packed by compaction passes.
    pub const fn total_reduced(&self) -> usize {
        self.dead_bindings_pruned
            + self.duplicate_bindings_folded
            + self.cbv_merged_into_storage
    }

    /// `true` when no compaction action fired for this stage.
    pub const fn is_zero(&self) -> bool {
        self.dead_bindings_pruned == 0
            && self.duplicate_bindings_folded == 0
            && self.cbv_merged_into_storage == 0
            && self.uniform_promoted_to_storage == 0
    }

    /// Accumulate another [`BindingPackStats`] into `self`.
    pub fn merge_from(&mut self, other: Self) {
        self.dead_bindings_pruned += other.dead_bindings_pruned;
        self.duplicate_bindings_folded += other.duplicate_bindings_folded;
        self.cbv_merged_into_storage += other.cbv_merged_into_storage;
        self.uniform_promoted_to_storage += other.uniform_promoted_to_storage;
    }
}

/// Sanitized aggregate binding-limit & compaction summary across a batch of shader stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PackBindingLimitSummary {
    pub stages_within_limits: usize,
    pub stages_over_limit: usize,
    pub over_uniform_buffers: usize,
    pub over_storage_buffers: usize,
    pub over_storage_textures: usize,
    pub over_sampled_textures: usize,
    pub over_samplers: usize,
    pub max_uniform_buffers: usize,
    pub max_storage_buffers: usize,
    pub max_storage_textures: usize,
    pub max_sampled_textures: usize,
    pub max_samplers: usize,
    pub total_dead_bindings_pruned: usize,
    pub total_duplicate_bindings_folded: usize,
    pub total_cbv_merged_into_storage: usize,
    pub total_uniform_promoted_to_storage: usize,
}

impl PackBindingLimitSummary {
    /// Record one stage's audit and compaction stats into the aggregate summary.
    pub fn record_audit(&mut self, audit: &StageBindingLimitAudit, stats: BindingPackStats) {
        if audit.within_limits() {
            self.stages_within_limits += 1;
        } else {
            self.stages_over_limit += 1;
            for ov in &audit.overflows {
                match ov.kind {
                    StageBindingLimitKind::UniformBuffers => self.over_uniform_buffers += 1,
                    StageBindingLimitKind::StorageBuffers => self.over_storage_buffers += 1,
                    StageBindingLimitKind::StorageTextures => self.over_storage_textures += 1,
                    StageBindingLimitKind::SampledTextures => self.over_sampled_textures += 1,
                    StageBindingLimitKind::Samplers => self.over_samplers += 1,
                }
            }
        }
        self.max_uniform_buffers = self.max_uniform_buffers.max(audit.counts.uniform_buffers);
        self.max_storage_buffers = self.max_storage_buffers.max(audit.counts.storage_buffers);
        self.max_storage_textures = self.max_storage_textures.max(audit.counts.storage_textures);
        self.max_sampled_textures = self.max_sampled_textures.max(audit.counts.sampled_textures);
        self.max_samplers = self.max_samplers.max(audit.counts.samplers);
        self.total_dead_bindings_pruned += stats.dead_bindings_pruned;
        self.total_duplicate_bindings_folded += stats.duplicate_bindings_folded;
        self.total_cbv_merged_into_storage += stats.cbv_merged_into_storage;
        self.total_uniform_promoted_to_storage += stats.uniform_promoted_to_storage;
    }

    /// Record one translated stage directly from its [`WgslBindingInfo`] slice.
    pub fn record_wgsl_stage(
        &mut self,
        bindings: &[WgslBindingInfo],
        rt_arena: bool,
        has_mesh_output: bool,
        stats: BindingPackStats,
        limits: StageBindingLimits,
    ) {
        let audit =
            StageBindingLimitAudit::audit_wgsl_bindings(bindings, rt_arena, has_mesh_output, limits);
        self.record_audit(&audit, stats);
    }

    /// Render a strictly sanitized deterministic JSON object (no paths, no raw bytes).
    pub fn write_json(&self, out: &mut String, indent: &str) {
        out.reserve(512);
        let _ = writeln!(out, "{{");
        let _ = writeln!(
            out,
            "{indent}  \"stages_within_limits\": {},",
            self.stages_within_limits
        );
        let _ = writeln!(
            out,
            "{indent}  \"stages_over_limit\": {},",
            self.stages_over_limit
        );
        let _ = writeln!(
            out,
            "{indent}  \"over_uniform_buffers\": {},",
            self.over_uniform_buffers
        );
        let _ = writeln!(
            out,
            "{indent}  \"over_storage_buffers\": {},",
            self.over_storage_buffers
        );
        let _ = writeln!(
            out,
            "{indent}  \"over_storage_textures\": {},",
            self.over_storage_textures
        );
        let _ = writeln!(
            out,
            "{indent}  \"over_sampled_textures\": {},",
            self.over_sampled_textures
        );
        let _ = writeln!(out, "{indent}  \"over_samplers\": {},", self.over_samplers);
        let _ = writeln!(
            out,
            "{indent}  \"max_uniform_buffers\": {},",
            self.max_uniform_buffers
        );
        let _ = writeln!(
            out,
            "{indent}  \"max_storage_buffers\": {},",
            self.max_storage_buffers
        );
        let _ = writeln!(
            out,
            "{indent}  \"max_storage_textures\": {},",
            self.max_storage_textures
        );
        let _ = writeln!(
            out,
            "{indent}  \"max_sampled_textures\": {},",
            self.max_sampled_textures
        );
        let _ = writeln!(out, "{indent}  \"max_samplers\": {},", self.max_samplers);
        let _ = writeln!(
            out,
            "{indent}  \"dead_bindings_pruned\": {},",
            self.total_dead_bindings_pruned
        );
        let _ = writeln!(
            out,
            "{indent}  \"duplicate_bindings_folded\": {},",
            self.total_duplicate_bindings_folded
        );
        let _ = writeln!(
            out,
            "{indent}  \"cbv_merged_into_storage\": {},",
            self.total_cbv_merged_into_storage
        );
        let _ = writeln!(
            out,
            "{indent}  \"uniform_promoted_to_storage\": {}",
            self.total_uniform_promoted_to_storage
        );
        let _ = write!(out, "{indent}}}");
    }

    /// Append strictly sanitized plain-text binding-limit diagnostics to `out`.
    pub fn write_text(&self, out: &mut String) {
        out.reserve(160);
        let _ = writeln!(
            out,
            "  d3d12_limits_ok:   {} (over: {}, ub: {}, sb: {}, st: {}, tex: {}, smp: {})",
            self.stages_within_limits,
            self.stages_over_limit,
            self.over_uniform_buffers,
            self.over_storage_buffers,
            self.over_storage_textures,
            self.over_sampled_textures,
            self.over_samplers
        );
        let _ = writeln!(
            out,
            "  binding_pack:      pruned={}, deduped={}, cbv_merged={}, ub_promoted={}",
            self.total_dead_bindings_pruned,
            self.total_duplicate_bindings_folded,
            self.total_cbv_merged_into_storage,
            self.total_uniform_promoted_to_storage
        );
    }
}

// ---------------------------------------------------------------------------
// Canonical binding-source normalization
// ---------------------------------------------------------------------------


/// Sanitized counters returned by standalone Naga IR stage-binding compaction
/// ([`compact_naga_stage_bindings`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct NagaStageBindingCompactStats {
    pub dead_bindings_pruned: usize,
    pub uniform_promoted_to_storage: usize,
    pub storage_demoted_to_uniform: usize,
    pub storage_texture_demoted_to_sampled: usize,
}

impl NagaStageBindingCompactStats {
    pub const fn is_zero(&self) -> bool {
        self.dead_bindings_pruned == 0
            && self.uniform_promoted_to_storage == 0
            && self.storage_demoted_to_uniform == 0
            && self.storage_texture_demoted_to_sampled == 0
    }
}
