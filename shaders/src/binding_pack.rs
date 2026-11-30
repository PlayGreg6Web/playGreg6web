#![forbid(unsafe_code)]

//! WebGPU/D3D12 per-stage binding-limit auditing and semantics-preserving WGSL binding
//! compaction/packing (`#2110`, Refs `#663`, `#482`).
//!
//! D3D12/Dawn hardware per-stage resource limits cannot be raised past:
//! * `maxUniformBuffersPerShaderStage`  = 12
//! * `maxStorageBuffersPerShaderStage`  = 16
//! * `maxStorageTexturesPerShaderStage` = 8
//! * `maxSampledTexturesPerShaderStage` = 16
//! * `maxSamplersPerShaderStage`        = 16
//!
//! This module provides:
//! 1. Per-stage binding counting & overflow auditing across `WgslBindingInfo`, `SidecarBinding`,
//!    and `naga::Module` IR (including runtime-owned group-3 `rt_arena` and `ms_out` bindings).
//! 2. Canonical descriptor-source normalization so duplicate/aliased descriptor bindings collapse
//!    to a single `@group/@binding` global while keeping reflection metadata 100% in sync.
//! 3. Post-lowering Naga IR dead/unreferenced binding pruning and duplicate binding deduplication
//!    with full `Handle<GlobalVariable>` remapping across entry points and helper functions.

use std::collections::{BTreeSet, HashSet};
use std::fmt::Write as _;

use naga::{
    AddressSpace, Arena, Block, Expression, Function, GlobalVariable, Handle, ImageClass, Module,
    Span, Statement, StorageAccess, TypeInner,
};

use crate::rdna2_to_wgsl::{
    CbvIndexedHeapSource, CbvRefSource, LaneIndexedHeapSource, WgslBindingInfo, WgslBindingSource,
};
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
const RUNTIME_OWNED_GROUP: u32 = 3;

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
                "texture_2d" | "texture_2d_array" | "texture_3d" | "texture_cube"
                | "texture_cube_array" | "texture_depth_2d" | "texture_depth_2d_array"
                | "texture_depth_cube" | "texture_depth_cube_array" | "texture" => {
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

/// Canonicalize a [`CbvIndexedHeapSource`] for alias comparison.
///
/// Matches `runtime/gpu/stage_reflection.cpp`:
/// * When `shift == 0` and `stride` is a power of two (`1 << k`), normalizes to `shift = k, stride = 0`.
/// * When `stride == (1 << shift)` (with `shift < 32`), normalizes `stride` to `0`.
pub const fn canonicalize_cbv_indexed_heap(mut h: CbvIndexedHeapSource) -> CbvIndexedHeapSource {
    if h.shift == 0 && h.stride != 0 && h.stride.is_power_of_two() {
        h.shift = h.stride.trailing_zeros();
        h.stride = 0;
    } else if h.shift < 32 && h.stride == (1u32 << h.shift) {
        h.stride = 0;
    }
    h
}

/// Canonicalize a [`LaneIndexedHeapSource`] for alias comparison.
///
/// Matches `runtime/gpu/stage_reflection.cpp`:
/// * When `shift == 0` and `stride` is a power of two (`1 << k`), normalizes to `shift = k, stride = 0`.
/// * When `stride == (1 << shift)` (with `shift < 32`), normalizes `stride` to `0`.
pub const fn canonicalize_lane_indexed_heap(mut h: LaneIndexedHeapSource) -> LaneIndexedHeapSource {
    if h.shift == 0 && h.stride != 0 && h.stride.is_power_of_two() {
        h.shift = h.stride.trailing_zeros();
        h.stride = 0;
    } else if h.shift < 32 && h.stride == (1u32 << h.shift) {
        h.stride = 0;
    }
    h
}

/// Fast bitset for user-data SGPRs proven to hold descriptor-table pointers.
/// SGPRs `0..64` (all RDNA2 user SGPRs) are tracked in a stack `u64` with zero heap allocations.
#[derive(Default)]
struct KnownTableSgprs {
    low_mask: u64,
    high: Vec<u32>,
}

impl KnownTableSgprs {
    #[inline]
    fn insert_sgpr(&mut self, sgpr: u32) {
        if sgpr < 64 {
            self.low_mask |= 1u64 << sgpr;
        } else if !self.high.contains(&sgpr) {
            self.high.push(sgpr);
        }
    }

    #[inline]
    fn insert_source(&mut self, src: WgslBindingSource) {
        match src {
            WgslBindingSource::Table { user_sgpr, .. } => self.insert_sgpr(user_sgpr),
            WgslBindingSource::CbvIndexedResourceHeap(h)
            | WgslBindingSource::CbvIndexedSamplerHeap(h) => {
                if let CbvRefSource::Table { user_sgpr, .. } = h.cbv {
                    self.insert_sgpr(user_sgpr);
                }
            }
            WgslBindingSource::LaneIndexedResourceHeap(h)
            | WgslBindingSource::LaneIndexedSamplerHeap(h) => {
                if let Some(wb) = h.window_base
                    && let CbvRefSource::Table { user_sgpr, .. } = wb.cbv
                {
                    self.insert_sgpr(user_sgpr);
                }
            }
            _ => {}
        }
    }

    fn from_bindings(bindings: &[WgslBindingInfo]) -> Self {
        let mut set = Self::default();
        for b in bindings {
            if let Some(src) = b.source {
                set.insert_source(src);
            }
        }
        set
    }

    #[inline]
    fn contains(&self, sgpr: u32) -> bool {
        if sgpr < 64 {
            (self.low_mask & (1u64 << sgpr)) != 0
        } else {
            self.high.contains(&sgpr)
        }
    }
}

#[inline]
fn canonicalize_cbv_ref_with(cbv: CbvRefSource, is_table_sgpr: &impl Fn(u32) -> bool) -> CbvRefSource {
    match cbv {
        CbvRefSource::RootDescriptor { user_sgpr } if is_table_sgpr(user_sgpr) => {
            CbvRefSource::Table {
                user_sgpr,
                table_byte_offset: 0,
            }
        }
        other => other,
    }
}

#[inline]
fn canonicalize_binding_source_with(
    src: WgslBindingSource,
    is_table_sgpr: &impl Fn(u32) -> bool,
) -> WgslBindingSource {
    match src {
        WgslBindingSource::RootDescriptor {
            user_sgpr,
            table_byte_offset,
        } => {
            if is_table_sgpr(user_sgpr) {
                WgslBindingSource::Table {
                    user_sgpr,
                    table_byte_offset: table_byte_offset.unwrap_or(0),
                }
            } else {
                let norm_off = table_byte_offset.filter(|&off| off != 0);
                WgslBindingSource::RootDescriptor {
                    user_sgpr,
                    table_byte_offset: norm_off,
                }
            }
        }
        WgslBindingSource::CbvIndexedResourceHeap(h) => {
            let mut h = canonicalize_cbv_indexed_heap(h);
            h.cbv = canonicalize_cbv_ref_with(h.cbv, is_table_sgpr);
            WgslBindingSource::CbvIndexedResourceHeap(h)
        }
        WgslBindingSource::CbvIndexedSamplerHeap(h) => {
            let mut h = canonicalize_cbv_indexed_heap(h);
            h.cbv = canonicalize_cbv_ref_with(h.cbv, is_table_sgpr);
            WgslBindingSource::CbvIndexedSamplerHeap(h)
        }
        WgslBindingSource::LaneIndexedResourceHeap(h) => {
            let mut h = canonicalize_lane_indexed_heap(h);
            if let Some(ref mut wb) = h.window_base {
                wb.cbv = canonicalize_cbv_ref_with(wb.cbv, is_table_sgpr);
            }
            WgslBindingSource::LaneIndexedResourceHeap(h)
        }
        WgslBindingSource::LaneIndexedSamplerHeap(h) => {
            let mut h = canonicalize_lane_indexed_heap(h);
            if let Some(ref mut wb) = h.window_base {
                wb.cbv = canonicalize_cbv_ref_with(wb.cbv, is_table_sgpr);
            }
            WgslBindingSource::LaneIndexedSamplerHeap(h)
        }
        other => other,
    }
}

/// Canonicalize a [`WgslBindingSource`] so semantically identical console descriptor origins
/// compare equal for deduplication and cross-kind CBV/storage folding:
/// * Power-of-two `stride` in `CbvIndexed*Heap` / `LaneIndexed*Heap` normalizes to
///   `(shift, stride = 0)` (exact runtime equivalence in `stage_reflection.cpp`).
/// * `RootDescriptor { user_sgpr, table_byte_offset: Some(0) }` normalizes to
///   `RootDescriptor { user_sgpr, table_byte_offset: None }`.
/// * When `user_sgpr` is proven to be a descriptor table pointer in the same stage (present in
///   `known_table_sgprs`), `RootDescriptor { user_sgpr, table_byte_offset }` (both top-level and
///   nested `CbvRefSource::RootDescriptor`) normalizes to
///   `Table { user_sgpr, table_byte_offset: table_byte_offset.unwrap_or(0) }`.
pub fn canonicalize_binding_source(
    src: WgslBindingSource,
    known_table_sgprs: &BTreeSet<u32>,
) -> WgslBindingSource {
    canonicalize_binding_source_with(src, &|sgpr| known_table_sgprs.contains(&sgpr))
}

/// Record any user-data SGPR proven to hold a descriptor-table pointer in `src` (both top-level
/// [`WgslBindingSource::Table`] and nested [`CbvRefSource::Table`] inside CBV/lane-indexed heaps).
pub fn insert_known_table_sgpr(src: WgslBindingSource, set: &mut BTreeSet<u32>) {
    match src {
        WgslBindingSource::Table { user_sgpr, .. } => {
            set.insert(user_sgpr);
        }
        WgslBindingSource::CbvIndexedResourceHeap(h)
        | WgslBindingSource::CbvIndexedSamplerHeap(h) => {
            if let CbvRefSource::Table { user_sgpr, .. } = h.cbv {
                set.insert(user_sgpr);
            }
        }
        WgslBindingSource::LaneIndexedResourceHeap(h)
        | WgslBindingSource::LaneIndexedSamplerHeap(h) => {
            if let Some(wb) = h.window_base
                && let CbvRefSource::Table { user_sgpr, .. } = wb.cbv
            {
                set.insert(user_sgpr);
            }
        }
        _ => {}
    }
}

/// Collect all user-data SGPRs proven to hold descriptor-table pointers from a slice of bindings.
pub fn collect_known_table_sgprs(bindings: &[WgslBindingInfo]) -> BTreeSet<u32> {
    let mut set = BTreeSet::new();
    for b in bindings {
        if let Some(src) = b.source {
            insert_known_table_sgpr(src, &mut set);
        }
    }
    set
}

// ---------------------------------------------------------------------------
// Naga IR reachability, dead-binding pruning & duplicate-binding folding
// ---------------------------------------------------------------------------

#[inline]
const fn pack_slot(group: u32, binding: u32) -> u64 {
    ((group as u64) << 32) | (binding as u64)
}

/// Fast `(group, binding) -> index` lookup over a `WgslBindingInfo` slice with last-wins semantics.
/// Zero allocations when `bindings` is already in strictly ascending `(group, binding)` order.
enum SlotIndex<'a> {
    SortedRef(&'a [WgslBindingInfo]),
    Indexed(Vec<(u64, usize)>),
}

impl<'a> SlotIndex<'a> {
    fn new(bindings: &'a [WgslBindingInfo]) -> Self {
        let mut strictly_sorted = true;
        let mut prev = 0u64;
        for (i, b) in bindings.iter().enumerate() {
            let key = pack_slot(b.group, b.binding);
            if i > 0 && key <= prev {
                strictly_sorted = false;
                break;
            }
            prev = key;
        }
        if strictly_sorted {
            return Self::SortedRef(bindings);
        }
        let mut pairs: Vec<(u64, usize)> = bindings
            .iter()
            .enumerate()
            .map(|(i, b)| (pack_slot(b.group, b.binding), i))
            .collect();
        // Stable sort preserves last-wins order for duplicate `(group, binding)` slots.
        pairs.sort_by_key(|&(k, _)| k);
        Self::Indexed(pairs)
    }

    #[inline]
    fn get(&self, group: u32, binding: u32) -> Option<usize> {
        let key = pack_slot(group, binding);
        match self {
            Self::SortedRef(bindings) => bindings
                .binary_search_by_key(&key, |b| pack_slot(b.group, b.binding))
                .ok(),
            Self::Indexed(pairs) => {
                let pos = pairs.partition_point(|&(k, _)| k <= key);
                if pos > 0 && pairs[pos - 1].0 == key {
                    Some(pairs[pos - 1].1)
                } else {
                    None
                }
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GlobalAction {
    Keep,
    Prune,
    Redirect(Handle<GlobalVariable>),
}

#[inline]
fn mark_expr_globals(
    expr_handle: Handle<Expression>,
    func: &Function,
    visited_exprs: &mut [bool],
    referenced_globals: &mut [bool],
    stack: &mut Vec<Handle<Expression>>,
) {
    let root_idx = expr_handle.index();
    if root_idx >= visited_exprs.len() || visited_exprs[root_idx] {
        return;
    }
    stack.clear();
    stack.push(expr_handle);
    while let Some(h) = stack.pop() {
        let idx = h.index();
        if idx >= visited_exprs.len() || visited_exprs[idx] {
            continue;
        }
        visited_exprs[idx] = true;
        let Ok(expr) = func.expressions.try_get(h) else {
            continue;
        };
        match expr {
            Expression::GlobalVariable(g) => {
                let gi = g.index();
                if gi < referenced_globals.len() {
                    referenced_globals[gi] = true;
                }
            }
            Expression::Access { base, index } => {
                stack.push(*base);
                stack.push(*index);
            }
            Expression::AccessIndex { base, .. }
            | Expression::Splat { value: base, .. }
            | Expression::Swizzle { vector: base, .. }
            | Expression::Load { pointer: base }
            | Expression::Unary { expr: base, .. }
            | Expression::As { expr: base, .. }
            | Expression::Derivative { expr: base, .. }
            | Expression::ArrayLength(base)
            | Expression::RayQueryGetIntersection { query: base, .. }
            | Expression::RayQueryVertexPositions { query: base, .. } => {
                stack.push(*base);
            }
            Expression::Compose { components, .. } => {
                stack.extend(components.iter().copied());
            }
            Expression::ImageSample {
                image,
                sampler,
                coordinate,
                array_index,
                offset,
                level,
                depth_ref,
                ..
            } => {
                stack.push(*image);
                stack.push(*sampler);
                stack.push(*coordinate);
                if let Some(a) = array_index {
                    stack.push(*a);
                }
                if let Some(o) = offset {
                    stack.push(*o);
                }
                match level {
                    naga::SampleLevel::Exact(e) | naga::SampleLevel::Bias(e) => stack.push(*e),
                    naga::SampleLevel::Gradient { x, y } => {
                        stack.push(*x);
                        stack.push(*y);
                    }
                    naga::SampleLevel::Auto | naga::SampleLevel::Zero => {}
                }
                if let Some(d) = depth_ref {
                    stack.push(*d);
                }
            }
            Expression::ImageLoad {
                image,
                coordinate,
                array_index,
                sample,
                level,
            } => {
                stack.push(*image);
                stack.push(*coordinate);
                if let Some(a) = array_index {
                    stack.push(*a);
                }
                if let Some(s) = sample {
                    stack.push(*s);
                }
                if let Some(l) = level {
                    stack.push(*l);
                }
            }
            Expression::ImageQuery { image, query } => {
                stack.push(*image);
                if let naga::ImageQuery::Size { level: Some(l) } = query {
                    stack.push(*l);
                }
            }
            Expression::Binary { left, right, .. } => {
                stack.push(*left);
                stack.push(*right);
            }
            Expression::Select {
                condition,
                accept,
                reject,
            } => {
                stack.push(*condition);
                stack.push(*accept);
                stack.push(*reject);
            }
            Expression::Relational { argument, .. } => {
                stack.push(*argument);
            }
            Expression::Math {
                arg,
                arg1,
                arg2,
                arg3,
                ..
            } => {
                stack.push(*arg);
                if let Some(a1) = arg1 {
                    stack.push(*a1);
                }
                if let Some(a2) = arg2 {
                    stack.push(*a2);
                }
                if let Some(a3) = arg3 {
                    stack.push(*a3);
                }
            }
            Expression::CooperativeLoad { data, .. } => {
                stack.push(data.pointer);
                stack.push(data.stride);
            }
            Expression::CooperativeMultiplyAdd { a, b, c } => {
                stack.push(*a);
                stack.push(*b);
                stack.push(*c);
            }
            Expression::Literal(_)
            | Expression::Constant(_)
            | Expression::Override(_)
            | Expression::ZeroValue(_)
            | Expression::FunctionArgument(_)
            | Expression::LocalVariable(_)
            | Expression::CallResult(_)
            | Expression::AtomicResult { .. }
            | Expression::WorkGroupUniformLoadResult { .. }
            | Expression::SubgroupBallotResult
            | Expression::SubgroupOperationResult { .. }
            | Expression::RayQueryProceedResult => {}
        }
    }
}

fn mark_block_globals<'a>(
    root_block: &'a Block,
    func: &'a Function,
    visited_exprs: &mut [bool],
    referenced_globals: &mut [bool],
    called_functions: &mut Vec<Handle<Function>>,
    expr_stack: &mut Vec<Handle<Expression>>,
    block_stack: &mut Vec<&'a Block>,
) {
    block_stack.clear();
    let mut current = root_block;
    loop {
        for stmt in current.iter() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        mark_expr_globals(h, func, visited_exprs, referenced_globals, expr_stack);
                    }
                }
                Statement::Block(inner) => {
                    if !inner.is_empty() {
                        block_stack.push(inner);
                    }
                }
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    mark_expr_globals(
                        *condition,
                        func,
                        visited_exprs,
                        referenced_globals,
                        expr_stack,
                    );
                    if !reject.is_empty() {
                        block_stack.push(reject);
                    }
                    if !accept.is_empty() {
                        block_stack.push(accept);
                    }
                }
                Statement::Switch { selector, cases } => {
                    mark_expr_globals(
                        *selector,
                        func,
                        visited_exprs,
                        referenced_globals,
                        expr_stack,
                    );
                    for case in cases.iter().rev() {
                        if !case.body.is_empty() {
                            block_stack.push(&case.body);
                        }
                    }
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    if let Some(cond) = break_if {
                        mark_expr_globals(
                            *cond,
                            func,
                            visited_exprs,
                            referenced_globals,
                            expr_stack,
                        );
                    }
                    if !continuing.is_empty() {
                        block_stack.push(continuing);
                    }
                    if !body.is_empty() {
                        block_stack.push(body);
                    }
                }
                Statement::Return { value } => {
                    if let Some(v) = value {
                        mark_expr_globals(*v, func, visited_exprs, referenced_globals, expr_stack);
                    }
                }
                Statement::Store { pointer, value } => {
                    mark_expr_globals(
                        *pointer,
                        func,
                        visited_exprs,
                        referenced_globals,
                        expr_stack,
                    );
                    mark_expr_globals(*value, func, visited_exprs, referenced_globals, expr_stack);
                }
                Statement::ImageStore {
                    image,
                    coordinate,
                    array_index,
                    value,
                } => {
                    mark_expr_globals(*image, func, visited_exprs, referenced_globals, expr_stack);
                    mark_expr_globals(
                        *coordinate,
                        func,
                        visited_exprs,
                        referenced_globals,
                        expr_stack,
                    );
                    if let Some(a) = array_index {
                        mark_expr_globals(*a, func, visited_exprs, referenced_globals, expr_stack);
                    }
                    mark_expr_globals(*value, func, visited_exprs, referenced_globals, expr_stack);
                }
                Statement::ImageAtomic {
                    image,
                    coordinate,
                    array_index,
                    value,
                    ..
                } => {
                    mark_expr_globals(*image, func, visited_exprs, referenced_globals, expr_stack);
                    mark_expr_globals(
                        *coordinate,
                        func,
                        visited_exprs,
                        referenced_globals,
                        expr_stack,
                    );
                    if let Some(a) = array_index {
                        mark_expr_globals(*a, func, visited_exprs, referenced_globals, expr_stack);
                    }
                    mark_expr_globals(*value, func, visited_exprs, referenced_globals, expr_stack);
                }
                Statement::Atomic {
                    pointer,
                    fun,
                    value,
                    ..
                } => {
                    mark_expr_globals(
                        *pointer,
                        func,
                        visited_exprs,
                        referenced_globals,
                        expr_stack,
                    );
                    mark_expr_globals(*value, func, visited_exprs, referenced_globals, expr_stack);
                    if let naga::AtomicFunction::Exchange {
                        compare: Some(cmp),
                    } = fun
                    {
                        mark_expr_globals(
                            *cmp,
                            func,
                            visited_exprs,
                            referenced_globals,
                            expr_stack,
                        );
                    }
                }
                Statement::WorkGroupUniformLoad { pointer, .. } => {
                    mark_expr_globals(
                        *pointer,
                        func,
                        visited_exprs,
                        referenced_globals,
                        expr_stack,
                    );
                }
                Statement::Call {
                    function,
                    arguments,
                    ..
                } => {
                    called_functions.push(*function);
                    for arg in arguments {
                        mark_expr_globals(
                            *arg,
                            func,
                            visited_exprs,
                            referenced_globals,
                            expr_stack,
                        );
                    }
                }
                Statement::RayQuery { query, fun } => {
                    mark_expr_globals(*query, func, visited_exprs, referenced_globals, expr_stack);
                    match fun {
                        naga::RayQueryFunction::Initialize {
                            acceleration_structure,
                            descriptor,
                        } => {
                            mark_expr_globals(
                                *acceleration_structure,
                                func,
                                visited_exprs,
                                referenced_globals,
                                expr_stack,
                            );
                            mark_expr_globals(
                                *descriptor,
                                func,
                                visited_exprs,
                                referenced_globals,
                                expr_stack,
                            );
                        }
                        naga::RayQueryFunction::GenerateIntersection { hit_t } => {
                            mark_expr_globals(
                                *hit_t,
                                func,
                                visited_exprs,
                                referenced_globals,
                                expr_stack,
                            );
                        }
                        naga::RayQueryFunction::Proceed { .. }
                        | naga::RayQueryFunction::ConfirmIntersection
                        | naga::RayQueryFunction::Terminate => {}
                    }
                }
                Statement::SubgroupBallot { predicate, .. } => {
                    if let Some(p) = predicate {
                        mark_expr_globals(*p, func, visited_exprs, referenced_globals, expr_stack);
                    }
                }
                Statement::SubgroupCollectiveOperation { argument, .. } => {
                    mark_expr_globals(
                        *argument,
                        func,
                        visited_exprs,
                        referenced_globals,
                        expr_stack,
                    );
                }
                Statement::SubgroupGather { mode, argument, .. } => {
                    mark_expr_globals(
                        *argument,
                        func,
                        visited_exprs,
                        referenced_globals,
                        expr_stack,
                    );
                    match mode {
                        naga::GatherMode::Broadcast(idx)
                        | naga::GatherMode::Shuffle(idx)
                        | naga::GatherMode::ShuffleDown(idx)
                        | naga::GatherMode::ShuffleUp(idx)
                        | naga::GatherMode::ShuffleXor(idx)
                        | naga::GatherMode::QuadBroadcast(idx) => {
                            mark_expr_globals(
                                *idx,
                                func,
                                visited_exprs,
                                referenced_globals,
                                expr_stack,
                            );
                        }
                        naga::GatherMode::BroadcastFirst | naga::GatherMode::QuadSwap(_) => {}
                    }
                }
                Statement::CooperativeStore { target, data } => {
                    mark_expr_globals(
                        *target,
                        func,
                        visited_exprs,
                        referenced_globals,
                        expr_stack,
                    );
                    mark_expr_globals(
                        data.pointer,
                        func,
                        visited_exprs,
                        referenced_globals,
                        expr_stack,
                    );
                    mark_expr_globals(
                        data.stride,
                        func,
                        visited_exprs,
                        referenced_globals,
                        expr_stack,
                    );
                }
                Statement::RayPipelineFunction(naga::RayPipelineFunction::TraceRay {
                    acceleration_structure,
                    descriptor,
                    payload,
                }) => {
                    mark_expr_globals(
                        *acceleration_structure,
                        func,
                        visited_exprs,
                        referenced_globals,
                        expr_stack,
                    );
                    mark_expr_globals(
                        *descriptor,
                        func,
                        visited_exprs,
                        referenced_globals,
                        expr_stack,
                    );
                    mark_expr_globals(
                        *payload,
                        func,
                        visited_exprs,
                        referenced_globals,
                        expr_stack,
                    );
                }
                Statement::Break
                | Statement::Continue
                | Statement::Kill
                | Statement::ControlBarrier(_)
                | Statement::MemoryBarrier(_) => {}
            }
        }
        let Some(next) = block_stack.pop() else {
            break;
        };
        current = next;
    }
}

fn collect_referenced_globals_bits(module: &Module) -> Vec<bool> {
    let mut referenced = vec![false; module.global_variables.len()];
    if referenced.is_empty() {
        return referenced;
    }
    let mut visited_funcs = vec![false; module.functions.len()];
    let mut worklist: Vec<Handle<Function>> = Vec::new();
    let mut visited_exprs: Vec<bool> = Vec::new();
    let mut expr_stack: Vec<Handle<Expression>> = Vec::new();
    let mut block_stack: Vec<&Block> = Vec::new();

    for ep in &module.entry_points {
        visited_exprs.clear();
        visited_exprs.resize(ep.function.expressions.len(), false);
        mark_block_globals(
            &ep.function.body,
            &ep.function,
            &mut visited_exprs,
            &mut referenced,
            &mut worklist,
            &mut expr_stack,
            &mut block_stack,
        );
    }

    while let Some(fh) = worklist.pop() {
        let fi = fh.index();
        if fi >= visited_funcs.len() || visited_funcs[fi] {
            continue;
        }
        visited_funcs[fi] = true;
        if let Ok(func) = module.functions.try_get(fh) {
            visited_exprs.clear();
            visited_exprs.resize(func.expressions.len(), false);
            mark_block_globals(
                &func.body,
                func,
                &mut visited_exprs,
                &mut referenced,
                &mut worklist,
                &mut expr_stack,
                &mut block_stack,
            );
        }
    }

    referenced
}

/// Collect the exact set of [`GlobalVariable`] handles transitively referenced by all entry points
/// and their reachable callee functions in `module`.
pub fn collect_referenced_globals(module: &Module) -> HashSet<Handle<GlobalVariable>> {
    let bits = collect_referenced_globals_bits(module);
    let count = bits.iter().filter(|&&b| b).count();
    let mut referenced = HashSet::with_capacity(count);
    for (h, _) in module.global_variables.iter() {
        if bits[h.index()] {
            referenced.insert(h);
        }
    }
    referenced
}

/// Rebuild `module.global_variables`, retaining only globals marked [`GlobalAction::Keep`] (or
/// redirecting aliases to another surviving handle) and remapping every
/// `Expression::GlobalVariable` across all entry points and functions.
fn rebuild_globals_with_remap(module: &mut Module, actions: &[GlobalAction]) {
    let mut new_globals: Arena<GlobalVariable> = Arena::new();
    let mut full_map: Vec<Option<Handle<GlobalVariable>>> = vec![None; actions.len()];

    // Pass 1: append every kept (non-redirected, non-removed) global variable.
    for (old_handle, var) in module.global_variables.iter() {
        if matches!(actions[old_handle.index()], GlobalAction::Keep) {
            let new_h = new_globals.append(var.clone(), Span::UNDEFINED);
            full_map[old_handle.index()] = Some(new_h);
        }
    }

    // Pass 2: resolve redirected aliases into `full_map`.
    for (idx, &action) in actions.iter().enumerate() {
        if let GlobalAction::Redirect(target) = action {
            full_map[idx] = full_map[target.index()];
        }
    }

    let remap_expr_arena = |exprs: &mut Arena<Expression>| {
        for (_, expr) in exprs.iter_mut() {
            if let Expression::GlobalVariable(ref mut h) = *expr {
                let idx = h.index();
                if let Some(&Some(mapped)) = full_map.get(idx) {
                    *h = mapped;
                } else if matches!(actions.get(idx), Some(GlobalAction::Prune)) {
                    // Replace unreferenced expressions pointing at a pruned global with a benign
                    // pre-emitted literal so `naga::valid::Validator` never sees a dangling handle.
                    *expr = Expression::Literal(naga::Literal::U32(0));
                }
            }
        }
    };

    for ep in &mut module.entry_points {
        remap_expr_arena(&mut ep.function.expressions);
    }
    for (_, func) in module.functions.iter_mut() {
        remap_expr_arena(&mut func.expressions);
    }
    remap_expr_arena(&mut module.global_expressions);

    module.global_variables = new_globals;
}

/// Synchronize `bindings` to contain only `(group, binding)` pairs still declared in `module`.
fn sync_bindings_with_module(module: &Module, bindings: &mut Vec<WgslBindingInfo>) {
    let mut live_slots: Vec<u64> = Vec::with_capacity(module.global_variables.len());
    for (_, var) in module.global_variables.iter() {
        if let Some(rb) = var.binding {
            live_slots.push(pack_slot(rb.group, rb.binding));
        }
    }
    if live_slots.len() <= 16 {
        bindings.retain(|b| live_slots.contains(&pack_slot(b.group, b.binding)));
    } else {
        live_slots.sort_unstable();
        bindings.retain(|b| live_slots.binary_search(&pack_slot(b.group, b.binding)).is_ok());
    }
}

/// Prune unreferenced `@group/@binding` resource declarations from `module` and `bindings`.
///
/// Never removes:
/// * Non-binding globals (e.g. `var<workgroup> lds`).
/// * Runtime-owned group-3 bindings (`@group(3)` such as `ms_out` or `rt_arena`).
/// * Slots explicitly listed in `preserve_slots`.
///
/// Returns the number of pruned resource bindings.
pub fn prune_unused_module_bindings(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    preserve_slots: &BTreeSet<(u32, u32)>,
) -> usize {
    if module.global_variables.is_empty() {
        return 0;
    }
    let referenced = collect_referenced_globals_bits(module);
    let mut actions: Vec<GlobalAction> = Vec::new();
    let mut pruned = 0usize;

    for (h, var) in module.global_variables.iter() {
        let Some(rb) = var.binding else {
            continue;
        };
        if rb.group == RUNTIME_OWNED_GROUP || preserve_slots.contains(&(rb.group, rb.binding)) {
            continue;
        }
        if !referenced[h.index()] {
            if actions.is_empty() {
                actions.resize(module.global_variables.len(), GlobalAction::Keep);
            }
            actions[h.index()] = GlobalAction::Prune;
            pruned += 1;
        }
    }

    if pruned > 0 {
        rebuild_globals_with_remap(module, &actions);
        sync_bindings_with_module(module, bindings);
    }
    pruned
}

/// Structural element-type key for deduplicating storage buffer bindings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum StorageElemKey {
    /// `struct Rdna2Cbv* { data: array<vec4<u32>, N> }` (promoted CBV layout).
    CbvVec4U32Struct,
    /// Exact Naga type handle (e.g. `array<u32>`, `array<atomic<u32>>`).
    TypeHandle(Handle<naga::Type>),
}

/// Deduplication key for compatible bound [`GlobalVariable`] declarations in a [`naga::Module`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ModuleDedupKey {
    Uniform {
        source: WgslBindingSource,
        elem_is_vec4_u32_struct: bool,
    },
    Storage {
        source: WgslBindingSource,
        elem_key: StorageElemKey,
    },
    SampledImage {
        source: WgslBindingSource,
        dim: naga::ImageDimension,
        arrayed: bool,
        class: ImageClass,
    },
    StorageImage {
        source: WgslBindingSource,
        dim: naga::ImageDimension,
        arrayed: bool,
        format: naga::StorageFormat,
    },
    Sampler {
        source: WgslBindingSource,
        comparison: bool,
    },
}

fn is_rdna2_cbv_vec4_u32_struct(module: &Module, ty: Handle<naga::Type>) -> Option<u32> {
    let TypeInner::Struct { members, .. } = &module.types[ty].inner else {
        return None;
    };
    if members.len() != 1 || members[0].offset != 0 {
        return None;
    }
    let TypeInner::Array {
        base,
        size: naga::ArraySize::Constant(count),
        stride: 16,
    } = module.types[members[0].ty].inner
    else {
        return None;
    };
    match module.types[base].inner {
        TypeInner::Vector {
            size: naga::VectorSize::Quad,
            scalar: naga::Scalar::U32,
        } => Some(count.get()),
        _ => None,
    }
}

struct DedupEntry {
    key: ModuleDedupKey,
    slot: (u32, u32),
    handle: Handle<GlobalVariable>,
    b_idx: usize,
    storage_access: StorageAccess,
    ty: Handle<naga::Type>,
    cbv_vec4_count: u32,
}

/// Deduplicate bound `@group/@binding` globals in `module` (and matching `bindings`) that refer
/// to the exact same canonical [`WgslBindingSource`] and have compatible WGSL resource types.
///
/// * Never merges unresolved (`source: None`) bindings.
/// * Never merges runtime-owned group-3 bindings.
/// * For duplicate storage buffers with the same source and element type, upgrades the surviving
///   global to `LOAD | STORE` (`kind: "storage"`) if either copy is writable.
/// * For duplicate `Rdna2Cbv` uniform structs with the same source, keeps the larger `vec4`
///   array type and max `min_binding_size_bytes` / `highest_vec4_offset`.
///
/// Returns the number of folded duplicate bindings.
pub fn deduplicate_module_bindings(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
) -> usize {
    if bindings.len() < 2 || module.global_variables.len() < 2 {
        return 0;
    }

    let known_table_sgprs = KnownTableSgprs::from_bindings(bindings);
    let mut entries: Vec<DedupEntry> = Vec::with_capacity(module.global_variables.len());
    {
        let slot_index = SlotIndex::new(bindings);
        for (handle, var) in module.global_variables.iter() {
            let Some(rb) = var.binding else {
                continue;
            };
            if rb.group == RUNTIME_OWNED_GROUP {
                continue;
            }
            let Some(b_idx) = slot_index.get(rb.group, rb.binding) else {
                continue;
            };
            let Some(raw_src) = bindings[b_idx].source else {
                continue;
            };
            let canon_src =
                canonicalize_binding_source_with(raw_src, &|sgpr| known_table_sgprs.contains(sgpr));
            let (dedup_key, storage_access, cbv_vec4_count) = match var.space {
                AddressSpace::Uniform => {
                    if let Some(cnt) = is_rdna2_cbv_vec4_u32_struct(module, var.ty) {
                        (
                            Some(ModuleDedupKey::Uniform {
                                source: canon_src,
                                elem_is_vec4_u32_struct: true,
                            }),
                            StorageAccess::empty(),
                            cnt,
                        )
                    } else {
                        (None, StorageAccess::empty(), 0)
                    }
                }
                AddressSpace::Storage { access } => {
                    let (elem_key, cnt) =
                        if let Some(cnt) = is_rdna2_cbv_vec4_u32_struct(module, var.ty) {
                            (StorageElemKey::CbvVec4U32Struct, cnt)
                        } else {
                            (StorageElemKey::TypeHandle(var.ty), 0)
                        };
                    (
                        Some(ModuleDedupKey::Storage {
                            source: canon_src,
                            elem_key,
                        }),
                        access,
                        cnt,
                    )
                }
                AddressSpace::Handle => {
                    let key = match module.types[var.ty].inner {
                        TypeInner::Image {
                            dim,
                            arrayed,
                            class: ImageClass::Storage { format, .. },
                        } => Some(ModuleDedupKey::StorageImage {
                            source: canon_src,
                            dim,
                            arrayed,
                            format,
                        }),
                        TypeInner::Image {
                            dim,
                            arrayed,
                            class,
                        } => Some(ModuleDedupKey::SampledImage {
                            source: canon_src,
                            dim,
                            arrayed,
                            class,
                        }),
                        TypeInner::Sampler { comparison } => Some(ModuleDedupKey::Sampler {
                            source: canon_src,
                            comparison,
                        }),
                        _ => None,
                    };
                    (key, StorageAccess::empty(), 0)
                }
                _ => (None, StorageAccess::empty(), 0),
            };
            let Some(key) = dedup_key else {
                continue;
            };
            entries.push(DedupEntry {
                key,
                slot: (rb.group, rb.binding),
                handle,
                b_idx,
                storage_access,
                ty: var.ty,
                cbv_vec4_count,
            });
        }
    }

    if entries.len() < 2 {
        return 0;
    }

    // Group identical keys with ascending `(group, binding)` so the first entry of each run is
    // deterministically the lowest-slot primary.
    entries.sort_unstable_by(|a, b| a.key.cmp(&b.key).then_with(|| a.slot.cmp(&b.slot)));

    let mut actions: Vec<GlobalAction> = Vec::new();
    let mut folded = 0usize;
    let mut primary_idx = 0usize;

    for i in 1..entries.len() {
        let (left, right) = entries.split_at_mut(i);
        let primary = &mut left[primary_idx];
        let dup = &right[0];
        if dup.key != primary.key {
            primary_idx = i;
            continue;
        }

        if actions.is_empty() {
            actions.resize(module.global_variables.len(), GlobalAction::Keep);
        }
        actions[dup.handle.index()] = GlobalAction::Redirect(primary.handle);
        folded += 1;

        match primary.key {
            ModuleDedupKey::Storage { elem_key, .. } => {
                let merged = primary.storage_access | dup.storage_access;
                if merged != primary.storage_access {
                    primary.storage_access = merged;
                    if let AddressSpace::Storage {
                        access: ref mut cur,
                    } = module.global_variables[primary.handle].space
                    {
                        *cur = merged;
                    }
                }
                if merged.contains(StorageAccess::STORE) {
                    bindings[primary.b_idx].kind = "storage";
                }
                if elem_key == StorageElemKey::CbvVec4U32Struct
                    && dup.cbv_vec4_count > primary.cbv_vec4_count
                {
                    primary.cbv_vec4_count = dup.cbv_vec4_count;
                    primary.ty = dup.ty;
                    module.global_variables[primary.handle].ty = dup.ty;
                }
            }
            ModuleDedupKey::Uniform { .. } => {
                if dup.cbv_vec4_count > primary.cbv_vec4_count {
                    primary.cbv_vec4_count = dup.cbv_vec4_count;
                    primary.ty = dup.ty;
                    module.global_variables[primary.handle].ty = dup.ty;
                }
                let dup_min = bindings[dup.b_idx].min_binding_size_bytes;
                let dup_high = bindings[dup.b_idx].highest_vec4_offset;
                if let Some(d_min) = dup_min {
                    let p_min = bindings[primary.b_idx].min_binding_size_bytes.unwrap_or(0);
                    bindings[primary.b_idx].min_binding_size_bytes = Some(p_min.max(d_min));
                }
                if let Some(d_hi) = dup_high {
                    let p_hi = bindings[primary.b_idx].highest_vec4_offset.unwrap_or(0);
                    bindings[primary.b_idx].highest_vec4_offset = Some(p_hi.max(d_hi));
                }
            }
            _ => {}
        }
    }

    if folded > 0 {
        rebuild_globals_with_remap(module, &actions);
        sync_bindings_with_module(module, bindings);
    }

    folded
}

/// Run the full post-lowering binding compaction pipeline on `module` and `bindings`:
/// 1. Deduplicate any bound globals sharing an identical canonical descriptor source and type.
/// 2. Prune unreferenced bound globals (excluding `preserve_when_within_limits` while within limits).
/// 3. If the stage still exceeds `limits.max_storage_buffers` and has unreferenced bindings in
///    `preserve_when_within_limits` (e.g., unlowered `buffer_atomic_*`-only UAV placeholders),
///    prune those unreferenced placeholders from highest binding downward until the stage fits
///    within `limits.max_storage_buffers` (or none remain).
/// 4. If the stage still exceeds `limits.max_uniform_buffers` and has storage-buffer headroom
///    (`counts.storage_buffers < limits.max_storage_buffers`), promote remaining excess
///    non-`RootConstants` `var<uniform>` bindings (highest binding downward) to
///    `var<storage, read>` without altering their struct access syntax (`#2340`).
pub fn compact_module_bindings(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    rt_arena: bool,
    has_mesh_output: bool,
    preserve_when_within_limits: &BTreeSet<(u32, u32)>,
    limits: StageBindingLimits,
) -> BindingPackStats {
    let mut stats = BindingPackStats::default();
    stats.duplicate_bindings_folded += deduplicate_module_bindings(module, bindings);

    // Steps 2 & 3 share a single IR reachability pass and at most one global arena rebuild.
    if !module.global_variables.is_empty() {
        let referenced = collect_referenced_globals_bits(module);
        let mut actions: Vec<GlobalAction> = Vec::new();
        let mut pruned_step2 = 0usize;

        for (h, var) in module.global_variables.iter() {
            let Some(rb) = var.binding else {
                continue;
            };
            if rb.group == RUNTIME_OWNED_GROUP
                || preserve_when_within_limits.contains(&(rb.group, rb.binding))
            {
                continue;
            }
            if !referenced[h.index()] {
                if actions.is_empty() {
                    actions.resize(module.global_variables.len(), GlobalAction::Keep);
                }
                actions[h.index()] = GlobalAction::Prune;
                pruned_step2 += 1;
            }
        }
        stats.dead_bindings_pruned += pruned_step2;

        if !preserve_when_within_limits.is_empty() {
            // Compute exact post-Step-2 counts without rebuilding the module twice.
            let (counts, promotable_ub) = if pruned_step2 == 0 {
                let c = StageBindingCounts::from_wgsl_bindings(bindings, rt_arena, has_mesh_output);
                let p = if c.uniform_buffers > limits.max_uniform_buffers {
                    bindings
                        .iter()
                        .filter(|b| {
                            b.group != RUNTIME_OWNED_GROUP
                                && b.kind == "uniform"
                                && !matches!(b.source, Some(WgslBindingSource::RootConstants { .. }))
                        })
                        .count()
                } else {
                    0
                };
                (c, p)
            } else {
                let mut surviving_slots: Vec<u64> =
                    Vec::with_capacity(module.global_variables.len() - pruned_step2);
                for (h, var) in module.global_variables.iter() {
                    if actions[h.index()] == GlobalAction::Keep
                        && let Some(rb) = var.binding
                    {
                        surviving_slots.push(pack_slot(rb.group, rb.binding));
                    }
                }
                let use_binary = surviving_slots.len() > 16;
                if use_binary {
                    surviving_slots.sort_unstable();
                }
                let mut c = StageBindingCounts::default();
                let mut p = 0usize;
                for b in bindings.iter() {
                    let key = pack_slot(b.group, b.binding);
                    let live = if use_binary {
                        surviving_slots.binary_search(&key).is_ok()
                    } else {
                        surviving_slots.contains(&key)
                    };
                    if !live {
                        continue;
                    }
                    match b.kind {
                        "uniform" => {
                            c.uniform_buffers += 1;
                            if b.group != RUNTIME_OWNED_GROUP
                                && !matches!(b.source, Some(WgslBindingSource::RootConstants { .. }))
                            {
                                p += 1;
                            }
                        }
                        "storage" | "read-only-storage" => c.storage_buffers += 1,
                        "storage-texture" => c.storage_textures += 1,
                        "texture_2d" | "texture_2d_array" | "texture_3d" | "texture_cube"
                        | "texture_cube_array" | "texture_depth_2d" | "texture_depth_2d_array"
                        | "texture_depth_cube" | "texture_depth_cube_array" | "texture" => {
                            c.sampled_textures += 1;
                        }
                        "sampler" | "sampler_comparison" => c.samplers += 1,
                        _ => {}
                    }
                }
                if rt_arena {
                    c.storage_buffers += RT_ARENA_STORAGE_BUFFER_COUNT;
                }
                if has_mesh_output {
                    c.storage_buffers += MESH_OUTPUT_STORAGE_BUFFER_COUNT;
                }
                (c, p)
            };

            let excess_sb = counts
                .storage_buffers
                .saturating_sub(limits.max_storage_buffers);
            let promotable_excess_ub = if counts.uniform_buffers > limits.max_uniform_buffers {
                (counts.uniform_buffers - limits.max_uniform_buffers).min(promotable_ub)
            } else {
                0
            };
            let needed_for_spill = counts
                .storage_buffers
                .saturating_add(promotable_excess_ub)
                .saturating_sub(limits.max_storage_buffers);
            let needed_prune = excess_sb.max(needed_for_spill);

            if needed_prune > 0 {
                let mut candidates: Vec<((u32, u32), Handle<GlobalVariable>)> = module
                    .global_variables
                    .iter()
                    .filter_map(|(h, var)| {
                        if !matches!(var.space, AddressSpace::Storage { .. }) {
                            return None;
                        }
                        let rb = var.binding?;
                        let slot = (rb.group, rb.binding);
                        if preserve_when_within_limits.contains(&slot) && !referenced[h.index()] {
                            Some((slot, h))
                        } else {
                            None
                        }
                    })
                    .collect();
                // Prune highest binding indices first for determinism.
                candidates.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                for (_, h) in candidates.into_iter().take(needed_prune) {
                    if actions.is_empty() {
                        actions.resize(module.global_variables.len(), GlobalAction::Keep);
                    }
                    actions[h.index()] = GlobalAction::Prune;
                    stats.dead_bindings_pruned += 1;
                }
            }
        }

        if !actions.is_empty() {
            rebuild_globals_with_remap(module, &actions);
            sync_bindings_with_module(module, bindings);
        }
    }

    // Step 4: Post-compaction uniform -> read-only-storage spillover (#2340).
    // If dead/duplicate binding pruning freed storage-buffer headroom, promote any remaining
    // non-RootConstants uniform buffers above `limits.max_uniform_buffers` in-place.
    let post_counts = StageBindingCounts::from_wgsl_bindings(bindings, rt_arena, has_mesh_output);
    if post_counts.uniform_buffers > limits.max_uniform_buffers
        && post_counts.storage_buffers < limits.max_storage_buffers
    {
        let promote_budget = (post_counts.uniform_buffers - limits.max_uniform_buffers)
            .min(limits.max_storage_buffers - post_counts.storage_buffers);
        let mut candidates: Vec<((u32, u32), Handle<GlobalVariable>, usize)> = {
            let slot_index = SlotIndex::new(bindings);
            module
                .global_variables
                .iter()
                .filter_map(|(h, var)| {
                    if var.space != AddressSpace::Uniform {
                        return None;
                    }
                    let rb = var.binding?;
                    if rb.group == RUNTIME_OWNED_GROUP {
                        return None;
                    }
                    let b_idx = slot_index.get(rb.group, rb.binding)?;
                    if bindings[b_idx].kind != "uniform"
                        || matches!(
                            bindings[b_idx].source,
                            Some(WgslBindingSource::RootConstants { .. })
                        )
                    {
                        return None;
                    }
                    Some(((rb.group, rb.binding), h, b_idx))
                })
                .collect()
        };
        // Promote highest binding indices first for deterministic layout.
        candidates.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        for (_, h, b_idx) in candidates.into_iter().take(promote_budget) {
            module.global_variables[h].space = AddressSpace::Storage {
                access: StorageAccess::LOAD,
            };
            bindings[b_idx].kind = "read-only-storage";
            bindings[b_idx].min_binding_size_bytes = None;
            bindings[b_idx].highest_vec4_offset = None;
            stats.uniform_promoted_to_storage += 1;
        }
    }

    stats
}

fn mark_non_switch_image_store_globals<'a>(
    root_block: &'a Block,
    func: &'a Function,
    visited_exprs: &mut [bool],
    non_switch_globals: &mut [bool],
    expr_stack: &mut Vec<Handle<Expression>>,
    block_stack: &mut Vec<(&'a Block, bool)>,
) {
    block_stack.clear();
    let mut current = (root_block, false);
    loop {
        let (block, inside_switch_case) = current;
        for stmt in block.iter() {
            match stmt {
                Statement::ImageStore {
                    image,
                    coordinate,
                    array_index,
                    value,
                } if inside_switch_case
                    && matches!(
                        func.expressions.try_get(*image).ok(),
                        Some(Expression::GlobalVariable(_))
                    ) =>
                {
                    mark_expr_globals(
                        *coordinate,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                    if let Some(a) = array_index {
                        mark_expr_globals(*a, func, visited_exprs, non_switch_globals, expr_stack);
                    }
                    mark_expr_globals(*value, func, visited_exprs, non_switch_globals, expr_stack);
                }
                Statement::Switch { selector, cases } => {
                    mark_expr_globals(
                        *selector,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                    for case in cases.iter().rev() {
                        if !case.body.is_empty() {
                            block_stack.push((&case.body, true));
                        }
                    }
                }
                Statement::Block(inner) => {
                    if !inner.is_empty() {
                        block_stack.push((inner, inside_switch_case));
                    }
                }
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    mark_expr_globals(
                        *condition,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                    if !reject.is_empty() {
                        block_stack.push((reject, inside_switch_case));
                    }
                    if !accept.is_empty() {
                        block_stack.push((accept, inside_switch_case));
                    }
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    if let Some(cond) = break_if {
                        mark_expr_globals(
                            *cond,
                            func,
                            visited_exprs,
                            non_switch_globals,
                            expr_stack,
                        );
                    }
                    if !continuing.is_empty() {
                        block_stack.push((continuing, inside_switch_case));
                    }
                    if !body.is_empty() {
                        block_stack.push((body, inside_switch_case));
                    }
                }
                Statement::Emit(range) => {
                    for h in range.clone() {
                        mark_expr_globals(h, func, visited_exprs, non_switch_globals, expr_stack);
                    }
                }
                Statement::Return { value } => {
                    if let Some(v) = value {
                        mark_expr_globals(*v, func, visited_exprs, non_switch_globals, expr_stack);
                    }
                }
                Statement::Store { pointer, value } => {
                    mark_expr_globals(
                        *pointer,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                    mark_expr_globals(*value, func, visited_exprs, non_switch_globals, expr_stack);
                }
                Statement::ImageStore {
                    image,
                    coordinate,
                    array_index,
                    value,
                } => {
                    mark_expr_globals(*image, func, visited_exprs, non_switch_globals, expr_stack);
                    mark_expr_globals(
                        *coordinate,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                    if let Some(a) = array_index {
                        mark_expr_globals(*a, func, visited_exprs, non_switch_globals, expr_stack);
                    }
                    mark_expr_globals(*value, func, visited_exprs, non_switch_globals, expr_stack);
                }
                Statement::ImageAtomic {
                    image,
                    coordinate,
                    array_index,
                    value,
                    ..
                } => {
                    mark_expr_globals(*image, func, visited_exprs, non_switch_globals, expr_stack);
                    mark_expr_globals(
                        *coordinate,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                    if let Some(a) = array_index {
                        mark_expr_globals(*a, func, visited_exprs, non_switch_globals, expr_stack);
                    }
                    mark_expr_globals(*value, func, visited_exprs, non_switch_globals, expr_stack);
                }
                Statement::Atomic {
                    pointer,
                    fun,
                    value,
                    ..
                } => {
                    mark_expr_globals(
                        *pointer,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                    mark_expr_globals(*value, func, visited_exprs, non_switch_globals, expr_stack);
                    if let naga::AtomicFunction::Exchange {
                        compare: Some(cmp),
                    } = fun
                    {
                        mark_expr_globals(
                            *cmp,
                            func,
                            visited_exprs,
                            non_switch_globals,
                            expr_stack,
                        );
                    }
                }
                Statement::WorkGroupUniformLoad { pointer, .. } => {
                    mark_expr_globals(
                        *pointer,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                }
                Statement::Call { arguments, .. } => {
                    for arg in arguments {
                        mark_expr_globals(
                            *arg,
                            func,
                            visited_exprs,
                            non_switch_globals,
                            expr_stack,
                        );
                    }
                }
                Statement::RayQuery { query, fun } => {
                    mark_expr_globals(*query, func, visited_exprs, non_switch_globals, expr_stack);
                    match fun {
                        naga::RayQueryFunction::Initialize {
                            acceleration_structure,
                            descriptor,
                        } => {
                            mark_expr_globals(
                                *acceleration_structure,
                                func,
                                visited_exprs,
                                non_switch_globals,
                                expr_stack,
                            );
                            mark_expr_globals(
                                *descriptor,
                                func,
                                visited_exprs,
                                non_switch_globals,
                                expr_stack,
                            );
                        }
                        naga::RayQueryFunction::GenerateIntersection { hit_t } => {
                            mark_expr_globals(
                                *hit_t,
                                func,
                                visited_exprs,
                                non_switch_globals,
                                expr_stack,
                            );
                        }
                        naga::RayQueryFunction::Proceed { .. }
                        | naga::RayQueryFunction::ConfirmIntersection
                        | naga::RayQueryFunction::Terminate => {}
                    }
                }
                Statement::SubgroupBallot { predicate, .. } => {
                    if let Some(p) = predicate {
                        mark_expr_globals(*p, func, visited_exprs, non_switch_globals, expr_stack);
                    }
                }
                Statement::SubgroupCollectiveOperation { argument, .. } => {
                    mark_expr_globals(
                        *argument,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                }
                Statement::SubgroupGather { mode, argument, .. } => {
                    mark_expr_globals(
                        *argument,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                    match mode {
                        naga::GatherMode::Broadcast(idx)
                        | naga::GatherMode::Shuffle(idx)
                        | naga::GatherMode::ShuffleDown(idx)
                        | naga::GatherMode::ShuffleUp(idx)
                        | naga::GatherMode::ShuffleXor(idx)
                        | naga::GatherMode::QuadBroadcast(idx) => {
                            mark_expr_globals(
                                *idx,
                                func,
                                visited_exprs,
                                non_switch_globals,
                                expr_stack,
                            );
                        }
                        naga::GatherMode::BroadcastFirst | naga::GatherMode::QuadSwap(_) => {}
                    }
                }
                Statement::CooperativeStore { target, data } => {
                    mark_expr_globals(
                        *target,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                    mark_expr_globals(
                        data.pointer,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                    mark_expr_globals(
                        data.stride,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                }
                Statement::RayPipelineFunction(naga::RayPipelineFunction::TraceRay {
                    acceleration_structure,
                    descriptor,
                    payload,
                }) => {
                    mark_expr_globals(
                        *acceleration_structure,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                    mark_expr_globals(
                        *descriptor,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                    mark_expr_globals(
                        *payload,
                        func,
                        visited_exprs,
                        non_switch_globals,
                        expr_stack,
                    );
                }
                Statement::Break
                | Statement::Continue
                | Statement::Kill
                | Statement::ControlBarrier(_)
                | Statement::MemoryBarrier(_) => {}
            }
        }
        let Some(next) = block_stack.pop() else {
            break;
        };
        current = next;
    }
}

#[inline]
fn is_trimmed_image_store(
    stmt: &Statement,
    exprs: &Arena<Expression>,
    trim_handles: &[bool],
) -> bool {
    matches!(
        stmt,
        Statement::ImageStore { image, .. }
            if matches!(
                exprs.try_get(*image).ok(),
                Some(Expression::GlobalVariable(g)) if trim_handles.get(g.index()).copied().unwrap_or(false)
            )
    )
}

fn prune_switch_image_stores_in_block(
    block: &mut Block,
    exprs: &Arena<Expression>,
    inside_switch_case: bool,
    trim_handles: &[bool],
) -> bool {
    let has_direct_removal = inside_switch_case
        && block
            .iter()
            .any(|s| is_trimmed_image_store(s, exprs, trim_handles));

    if !has_direct_removal {
        let mut removed_any = false;
        for stmt in block.iter_mut() {
            match stmt {
                Statement::Switch { cases, .. } => {
                    let has_default = cases
                        .iter()
                        .any(|c| matches!(c.value, naga::SwitchValue::Default));
                    cases.retain_mut(|case| {
                        let removed_here = prune_switch_image_stores_in_block(
                            &mut case.body,
                            exprs,
                            true,
                            trim_handles,
                        );
                        if has_default
                            && removed_here
                            && !case.fall_through
                            && !matches!(case.value, naga::SwitchValue::Default)
                            && case.body.is_empty()
                        {
                            removed_any = true;
                            return false;
                        }
                        removed_any |= removed_here;
                        true
                    });
                }
                Statement::Block(inner) => {
                    removed_any |= prune_switch_image_stores_in_block(
                        inner,
                        exprs,
                        inside_switch_case,
                        trim_handles,
                    );
                }
                Statement::If { accept, reject, .. } => {
                    removed_any |= prune_switch_image_stores_in_block(
                        accept,
                        exprs,
                        inside_switch_case,
                        trim_handles,
                    );
                    removed_any |= prune_switch_image_stores_in_block(
                        reject,
                        exprs,
                        inside_switch_case,
                        trim_handles,
                    );
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    removed_any |= prune_switch_image_stores_in_block(
                        body,
                        exprs,
                        inside_switch_case,
                        trim_handles,
                    );
                    removed_any |= prune_switch_image_stores_in_block(
                        continuing,
                        exprs,
                        inside_switch_case,
                        trim_handles,
                    );
                }
                _ => {}
            }
        }
        return removed_any;
    }

    let old = std::mem::replace(block, Block::new());
    let mut removed_any = false;
    for (mut stmt, span) in old.span_into_iter() {
        if is_trimmed_image_store(&stmt, exprs, trim_handles) {
            removed_any = true;
            continue;
        }
        match &mut stmt {
            Statement::Switch { cases, .. } => {
                let has_default = cases
                    .iter()
                    .any(|c| matches!(c.value, naga::SwitchValue::Default));
                cases.retain_mut(|case| {
                    let removed_here = prune_switch_image_stores_in_block(
                        &mut case.body,
                        exprs,
                        true,
                        trim_handles,
                    );
                    if has_default
                        && removed_here
                        && !case.fall_through
                        && !matches!(case.value, naga::SwitchValue::Default)
                        && case.body.is_empty()
                    {
                        removed_any = true;
                        return false;
                    }
                    removed_any |= removed_here;
                    true
                });
            }
            Statement::Block(inner) => {
                removed_any |= prune_switch_image_stores_in_block(
                    inner,
                    exprs,
                    inside_switch_case,
                    trim_handles,
                );
            }
            Statement::If { accept, reject, .. } => {
                removed_any |= prune_switch_image_stores_in_block(
                    accept,
                    exprs,
                    inside_switch_case,
                    trim_handles,
                );
                removed_any |= prune_switch_image_stores_in_block(
                    reject,
                    exprs,
                    inside_switch_case,
                    trim_handles,
                );
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                removed_any |= prune_switch_image_stores_in_block(
                    body,
                    exprs,
                    inside_switch_case,
                    trim_handles,
                );
                removed_any |= prune_switch_image_stores_in_block(
                    continuing,
                    exprs,
                    inside_switch_case,
                    trim_handles,
                );
            }
            _ => {}
        }
        block.push(stmt, span);
    }
    removed_any
}

/// Trim excess speculative `BoundedIndexed` storage-texture dispatch arms after `ir_opt` and
/// dead-binding pruning ONLY when live `storage_textures` still exceed `limits.max_storage_textures`
/// (`#2382`, Refs `#663`).
///
/// Never touches any shader within `limits.max_storage_textures` (8), never drops a direct or
/// 2-way storage texture, and only trims highest-index `bounded_only_slots` whose sole references
/// in the module are `Statement::ImageStore` inside `Statement::Switch` cases.
pub fn trim_speculative_bounded_storage_textures(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    bounded_only_slots: &BTreeSet<(u32, u32)>,
    limits: StageBindingLimits,
) -> usize {
    if bounded_only_slots.is_empty() {
        return 0;
    }
    let counts = StageBindingCounts::from_wgsl_bindings(bindings, false, false);
    if counts.storage_textures <= limits.max_storage_textures {
        return 0;
    }
    let excess = counts.storage_textures - limits.max_storage_textures;
    let num_globals = module.global_variables.len();

    let mut non_switch_globals = vec![false; num_globals];
    let mut visited_exprs: Vec<bool> = Vec::new();
    let mut expr_stack: Vec<Handle<Expression>> = Vec::new();
    let mut block_stack: Vec<(&Block, bool)> = Vec::new();

    for ep in &module.entry_points {
        visited_exprs.clear();
        visited_exprs.resize(ep.function.expressions.len(), false);
        mark_non_switch_image_store_globals(
            &ep.function.body,
            &ep.function,
            &mut visited_exprs,
            &mut non_switch_globals,
            &mut expr_stack,
            &mut block_stack,
        );
    }
    for (_, func) in module.functions.iter() {
        visited_exprs.clear();
        visited_exprs.resize(func.expressions.len(), false);
        mark_non_switch_image_store_globals(
            &func.body,
            func,
            &mut visited_exprs,
            &mut non_switch_globals,
            &mut expr_stack,
            &mut block_stack,
        );
    }

    let mut candidates: Vec<((u32, u32), Handle<GlobalVariable>)> = module
        .global_variables
        .iter()
        .filter_map(|(h, var)| {
            let rb = var.binding?;
            if rb.group == RUNTIME_OWNED_GROUP {
                return None;
            }
            if !matches!(
                module.types[var.ty].inner,
                TypeInner::Image {
                    class: ImageClass::Storage { .. },
                    ..
                }
            ) {
                return None;
            }
            let slot = (rb.group, rb.binding);
            if bounded_only_slots.contains(&slot) && !non_switch_globals[h.index()] {
                Some((slot, h))
            } else {
                None
            }
        })
        .collect();
    if candidates.is_empty() {
        return 0;
    }

    // Trim highest binding indices first (highest `BoundedIndexed` array indices) for determinism.
    candidates.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let mut trim_handles = vec![false; num_globals];
    for &(_, h) in candidates.iter().take(excess) {
        trim_handles[h.index()] = true;
    }

    for ep in &mut module.entry_points {
        prune_switch_image_stores_in_block(
            &mut ep.function.body,
            &ep.function.expressions,
            false,
            &trim_handles,
        );
    }
    for (_, func) in module.functions.iter_mut() {
        prune_switch_image_stores_in_block(&mut func.body, &func.expressions, false, &trim_handles);
    }

    let referenced = collect_referenced_globals_bits(module);
    let mut actions: Vec<GlobalAction> = Vec::new();
    let mut trimmed = 0usize;
    for &(_, h) in candidates.iter().take(excess) {
        if !referenced[h.index()] {
            if actions.is_empty() {
                actions.resize(num_globals, GlobalAction::Keep);
            }
            actions[h.index()] = GlobalAction::Prune;
            trimmed += 1;
        }
    }
    if trimmed > 0 {
        rebuild_globals_with_remap(module, &actions);
        sync_bindings_with_module(module, bindings);
    }
    trimmed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rdna2_to_wgsl::{CbvDwordSource, WGPU_STORAGE_FORMAT_RGBA8_UNORM};
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    fn validate_and_roundtrip(module: &Module) -> String {
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
        let info = validator
            .validate(module)
            .unwrap_or_else(|e| panic!("naga validate failed:\n{}", e.emit_to_string("")));
        let wgsl = naga::back::wgsl::write_string(
            module,
            &info,
            naga::back::wgsl::WriterFlags::empty(),
        )
        .expect("naga WGSL emit failed");
        let reparsed = naga::front::wgsl::parse_str(&wgsl)
            .unwrap_or_else(|e| panic!("WGSL reparse failed:\n{}\nWGSL:\n{wgsl}", e.emit_to_string(&wgsl)));
        let mut rev = Validator::new(ValidationFlags::all(), Capabilities::empty());
        rev.validate(&reparsed)
            .unwrap_or_else(|e| panic!("WGSL revalidate failed:\n{}\nWGSL:\n{wgsl}", e.emit_to_string(&wgsl)));
        wgsl
    }

    #[test]
    fn canonicalizes_nested_cbv_ref_and_pow2_stride_aliases() {
        let h_shift_only = CbvIndexedHeapSource {
            cbv: CbvRefSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0,
            },
            byte_offset: 16,
            shift: 5,
            bit_offset: 0,
            mask: u32::MAX,
            stride: 0,
        };
        let h_mul_pow2 = CbvIndexedHeapSource {
            cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
            byte_offset: 16,
            shift: 0,
            bit_offset: 0,
            mask: u32::MAX,
            stride: 32,
        };
        let h_redundant_stride = CbvIndexedHeapSource {
            cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
            byte_offset: 16,
            shift: 5,
            bit_offset: 0,
            mask: u32::MAX,
            stride: 32,
        };
        let h_non_pow2 = CbvIndexedHeapSource {
            cbv: CbvRefSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0,
            },
            byte_offset: 16,
            shift: 0,
            bit_offset: 0,
            mask: u32::MAX,
            stride: 24,
        };

        // Nested `CbvRefSource::Table` must populate `known_table_sgprs` even without a top-level Table binding.
        let bindings = vec![WgslBindingInfo {
            group: 0,
            binding: 0,
            kind: "storage-texture",
            name: "uav_tex0".to_string(),
            view_dimension: Some("2d"),
            storage_format: Some(WGPU_STORAGE_FORMAT_RGBA8_UNORM),
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::CbvIndexedResourceHeap(h_shift_only)),
            unresolved_reason: None,
        }];
        let known = collect_known_table_sgprs(&bindings);
        assert!(known.contains(&4));

        let c_shift = canonicalize_binding_source(
            WgslBindingSource::CbvIndexedResourceHeap(h_shift_only),
            &known,
        );
        let c_mul = canonicalize_binding_source(
            WgslBindingSource::CbvIndexedResourceHeap(h_mul_pow2),
            &known,
        );
        let c_red = canonicalize_binding_source(
            WgslBindingSource::CbvIndexedResourceHeap(h_redundant_stride),
            &known,
        );
        assert_eq!(c_shift, c_mul);
        assert_eq!(c_shift, c_red);

        // Non-power-of-two stride must stay intact.
        assert_eq!(
            canonicalize_binding_source(
                WgslBindingSource::CbvIndexedResourceHeap(h_non_pow2),
                &known
            ),
            WgslBindingSource::CbvIndexedResourceHeap(h_non_pow2)
        );

        // Lane-indexed heap window_base + power-of-two stride canonicalization.
        let l_a = LaneIndexedHeapSource {
            max_count: 16,
            shift: 5,
            stride: 0,
            window_base: Some(CbvDwordSource {
                cbv: CbvRefSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0,
                },
                byte_offset: 8,
                bit_offset: 0,
                mask: u32::MAX,
            }),
        };
        let l_b = LaneIndexedHeapSource {
            max_count: 16,
            shift: 0,
            stride: 32,
            window_base: Some(CbvDwordSource {
                cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
                byte_offset: 8,
                bit_offset: 0,
                mask: u32::MAX,
            }),
        };
        assert_eq!(
            canonicalize_binding_source(WgslBindingSource::LaneIndexedResourceHeap(l_a), &known),
            canonicalize_binding_source(WgslBindingSource::LaneIndexedResourceHeap(l_b), &known)
        );
    }

    #[test]
    fn deduplicates_readonly_and_readwrite_storage_aliases_freeing_headroom_for_uniform_spillover() {
        let mut wgsl = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 4> }\n");
        let mut bindings = Vec::new();
        // 13 live uniform buffers (1 over D3D12 limit of 12).
        for i in 0..13u32 {
            let _ = writeln!(wgsl, "@group(0) @binding({i}) var<uniform> cb{i}: Rdna2Cbv;");
            bindings.push(WgslBindingInfo {
                group: 0,
                binding: i,
                kind: "uniform",
                name: format!("cb{i}"),
                view_dimension: None,
                storage_format: None,
                min_binding_size_bytes: Some(64),
                highest_vec4_offset: Some(0),
                source: Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: i * 32,
                }),
                unresolved_reason: None,
            });
        }
        // 16 live storage buffers where binding 20 (read) and binding 21 (read_write) share the
        // exact same canonical source (`RootDescriptor { 4, Some(0x400) }` vs `Table { 4, 0x400 }`).
        for i in 0..16u32 {
            let b = 20 + i;
            let is_rw = i >= 1;
            let access = if is_rw { "read_write" } else { "read" };
            let _ = writeln!(wgsl, "@group(0) @binding({b}) var<storage, {access}> sb{i}: array<u32>;");
            let source = if i == 0 {
                WgslBindingSource::RootDescriptor {
                    user_sgpr: 4,
                    table_byte_offset: Some(0x400),
                }
            } else if i == 1 {
                WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0x400,
                }
            } else {
                WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0x400 + i * 32,
                }
            };
            bindings.push(WgslBindingInfo {
                group: 0,
                binding: b,
                kind: if is_rw { "storage" } else { "read-only-storage" },
                name: format!("sb{i}"),
                view_dimension: None,
                storage_format: None,
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                source: Some(source),
                unresolved_reason: None,
            });
        }
        wgsl.push_str("@compute @workgroup_size(1, 1, 1)\nfn main() {\n  var acc: u32 = 0u;\n");
        for i in 0..13u32 {
            let _ = writeln!(wgsl, "  acc = acc + cb{i}.data[0].x;");
        }
        for i in 0..16u32 {
            let _ = writeln!(wgsl, "  acc = acc + sb{i}[0];");
        }
        wgsl.push_str("  sb1[0] = acc;\n}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse input WGSL");
        let limits = StageBindingLimits::webgpu_d3d12();
        let stats = compact_module_bindings(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );

        assert_eq!(stats.duplicate_bindings_folded, 1);
        assert_eq!(stats.uniform_promoted_to_storage, 1);
        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
        assert!(audit.within_limits(), "audit must pass: {audit:?}");
        assert_eq!(audit.counts.uniform_buffers, 12);
        assert_eq!(audit.counts.storage_buffers, 16);
        // The surviving folded binding at slot (0, 20) must have been upgraded to writable `"storage"`.
        let folded_sb = bindings
            .iter()
            .find(|b| b.group == 0 && b.binding == 20)
            .expect("folded primary storage buffer must survive");
        assert_eq!(folded_sb.kind, "storage");
        validate_and_roundtrip(&module);
    }

    #[test]
    fn compact_prunes_unreferenced_atomic_placeholder_to_open_uniform_spillover_headroom() {
        let mut wgsl = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 4> }\n");
        let mut bindings = Vec::new();
        let mut preserve = BTreeSet::new();
        for i in 0..13u32 {
            let _ = writeln!(wgsl, "@group(0) @binding({i}) var<uniform> cb{i}: Rdna2Cbv;");
            bindings.push(WgslBindingInfo {
                group: 0,
                binding: i,
                kind: "uniform",
                name: format!("cb{i}"),
                view_dimension: None,
                storage_format: None,
                min_binding_size_bytes: Some(64),
                highest_vec4_offset: Some(0),
                source: Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: i * 32,
                }),
                unresolved_reason: None,
            });
        }
        // 15 live storage buffers + 1 unreferenced atomic-only placeholder in `preserve` = 16.
        for i in 0..16u32 {
            let b = 20 + i;
            let _ = writeln!(wgsl, "@group(0) @binding({b}) var<storage, read_write> uav{i}: array<u32>;");
            bindings.push(WgslBindingInfo {
                group: 0,
                binding: b,
                kind: "storage",
                name: format!("uav{i}"),
                view_dimension: None,
                storage_format: None,
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                source: Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0x400 + i * 32,
                }),
                unresolved_reason: None,
            });
            if i == 15 {
                preserve.insert((0, b));
            }
        }
        wgsl.push_str("@compute @workgroup_size(1, 1, 1)\nfn main() {\n  var acc: u32 = 0u;\n");
        for i in 0..13u32 {
            let _ = writeln!(wgsl, "  acc = acc + cb{i}.data[0].x;");
        }
        for i in 0..15u32 {
            let _ = writeln!(wgsl, "  uav{i}[0] = acc;");
        }
        wgsl.push_str("}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse input WGSL");
        let limits = StageBindingLimits::webgpu_d3d12();
        let stats = compact_module_bindings(&mut module, &mut bindings, false, false, &preserve, limits);
        assert_eq!(stats.dead_bindings_pruned, 1);
        assert_eq!(stats.uniform_promoted_to_storage, 1);
        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
        assert!(audit.within_limits(), "audit must pass: {audit:?}");
        assert_eq!(audit.counts.uniform_buffers, 12);
        assert_eq!(audit.counts.storage_buffers, 16);
        validate_and_roundtrip(&module);
    }

    #[test]
    fn deduplicates_storage_textures_with_pow2_stride_and_nested_table_aliases() {
        let mut wgsl = String::new();
        let mut bindings = Vec::new();
        // 9 storage textures where slots 7 and 8 alias slots 0 and 1 via stride=32 / RootDescriptor.
        for i in 0..9u32 {
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({i}) var uav_tex{i}: texture_storage_2d<rgba8unorm, write>;"
            );
            let source = match i {
                0..=6 => WgslBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
                    cbv: CbvRefSource::Table {
                        user_sgpr: 4,
                        table_byte_offset: 0,
                    },
                    byte_offset: i * 4,
                    shift: 5,
                    bit_offset: 0,
                    mask: u32::MAX,
                    stride: 0,
                }),
                7 => WgslBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
                    cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
                    byte_offset: 0,
                    shift: 0,
                    bit_offset: 0,
                    mask: u32::MAX,
                    stride: 32,
                }),
                _ => WgslBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
                    cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
                    byte_offset: 4,
                    shift: 5,
                    bit_offset: 0,
                    mask: u32::MAX,
                    stride: 32,
                }),
            };
            bindings.push(WgslBindingInfo {
                group: 0,
                binding: i,
                kind: "storage-texture",
                name: format!("uav_tex{i}"),
                view_dimension: Some("2d"),
                storage_format: Some(WGPU_STORAGE_FORMAT_RGBA8_UNORM),
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                source: Some(source),
                unresolved_reason: None,
            });
        }
        wgsl.push_str("@compute @workgroup_size(1, 1, 1)\nfn main() {\n");
        for i in 0..9u32 {
            let _ = writeln!(
                wgsl,
                "  textureStore(uav_tex{i}, vec2<i32>(0, 0), vec4<f32>(1.0));"
            );
        }
        wgsl.push_str("}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse input WGSL");
        let limits = StageBindingLimits::webgpu_d3d12();
        let stats = compact_module_bindings(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );
        assert_eq!(stats.duplicate_bindings_folded, 2);
        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
        assert!(audit.within_limits(), "audit must pass: {audit:?}");
        assert_eq!(audit.counts.storage_textures, 7);
        validate_and_roundtrip(&module);
    }

    #[test]
    fn trim_speculative_bounded_storage_textures_caps_only_over_limit_switch_arms() {
        let build_case = |bounded_count: u32| -> (Module, Vec<WgslBindingInfo>, BTreeSet<(u32, u32)>) {
            let mut wgsl = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 1> }\n");
            let mut bindings = Vec::new();
            let mut bounded_slots = BTreeSet::new();
            wgsl.push_str("@group(0) @binding(0) var<uniform> cb0: Rdna2Cbv;\n");
            bindings.push(WgslBindingInfo {
                group: 0,
                binding: 0,
                kind: "uniform",
                name: "cb0".to_string(),
                view_dimension: None,
                storage_format: None,
                min_binding_size_bytes: Some(16),
                highest_vec4_offset: Some(0),
                source: Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0,
                }),
                unresolved_reason: None,
            });
            // 2 direct storage textures at bindings 1 and 2.
            for d in 0..2u32 {
                let b = 1 + d;
                let _ = writeln!(
                    wgsl,
                    "@group(0) @binding({b}) var dir_tex{d}: texture_storage_2d<rgba8unorm, write>;"
                );
                bindings.push(WgslBindingInfo {
                    group: 0,
                    binding: b,
                    kind: "storage-texture",
                    name: format!("dir_tex{d}"),
                    view_dimension: Some("2d"),
                    storage_format: Some(WGPU_STORAGE_FORMAT_RGBA8_UNORM),
                    min_binding_size_bytes: None,
                    highest_vec4_offset: None,
                    source: Some(WgslBindingSource::Table {
                        user_sgpr: 4,
                        table_byte_offset: 32 + d * 32,
                    }),
                    unresolved_reason: None,
                });
            }
            // `bounded_count` speculative BoundedIndexed storage textures at bindings 10..
            for k in 0..bounded_count {
                let b = 10 + k;
                let _ = writeln!(
                    wgsl,
                    "@group(0) @binding({b}) var bnd_tex{k}: texture_storage_2d<rgba8unorm, write>;"
                );
                bounded_slots.insert((0, b));
                bindings.push(WgslBindingInfo {
                    group: 0,
                    binding: b,
                    kind: "storage-texture",
                    name: format!("bnd_tex{k}"),
                    view_dimension: Some("2d"),
                    storage_format: Some(WGPU_STORAGE_FORMAT_RGBA8_UNORM),
                    min_binding_size_bytes: None,
                    highest_vec4_offset: None,
                    source: Some(WgslBindingSource::CbvIndexedResourceHeap(
                        CbvIndexedHeapSource {
                            cbv: CbvRefSource::Table {
                                user_sgpr: 4,
                                table_byte_offset: 0,
                            },
                            byte_offset: k * 4,
                            shift: 5,
                            bit_offset: 0,
                            mask: u32::MAX,
                            stride: 32,
                        },
                    )),
                    unresolved_reason: None,
                });
            }
            wgsl.push_str(
                "@compute @workgroup_size(1, 1, 1)\nfn main() {\n\
                 textureStore(dir_tex0, vec2<i32>(0, 0), vec4<f32>(1.0));\n\
                 textureStore(dir_tex1, vec2<i32>(1, 0), vec4<f32>(1.0));\n\
                 switch (cb0.data[0].x) {\n",
            );
            for k in 0..bounded_count {
                let _ = writeln!(
                    wgsl,
                    "  case {k}u: {{ textureStore(bnd_tex{k}, vec2<i32>(0, 0), vec4<f32>(1.0)); }}"
                );
            }
            wgsl.push_str("  default: {}\n }\n}\n");
            let module = naga::front::wgsl::parse_str(&wgsl).expect("parse switch WGSL");
            (module, bindings, bounded_slots)
        };

        let limits = StageBindingLimits::webgpu_d3d12();

        // Case A: 2 direct + 6 bounded = 8 (within limit) -> 0 trimmed!
        let (mut m_ok, mut b_ok, slots_ok) = build_case(6);
        let trimmed_ok =
            trim_speculative_bounded_storage_textures(&mut m_ok, &mut b_ok, &slots_ok, limits);
        assert_eq!(trimmed_ok, 0);
        assert_eq!(
            StageBindingCounts::from_wgsl_bindings(&b_ok, false, false).storage_textures,
            8
        );
        validate_and_roundtrip(&m_ok);

        // Case B: 2 direct + 8 bounded = 10 (over limit by 2) -> trims highest 2 bounded slots!
        let (mut m_over, mut b_over, slots_over) = build_case(8);
        let trimmed_over =
            trim_speculative_bounded_storage_textures(&mut m_over, &mut b_over, &slots_over, limits);
        assert_eq!(trimmed_over, 2);
        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&b_over, false, false, limits);
        assert!(audit.within_limits(), "audit must pass: {audit:?}");
        assert_eq!(audit.counts.storage_textures, 8);
        assert!(b_over.iter().any(|b| b.name == "dir_tex0"));
        assert!(b_over.iter().any(|b| b.name == "dir_tex1"));
        assert!(b_over.iter().any(|b| b.name == "bnd_tex5"));
        assert!(!b_over.iter().any(|b| b.name == "bnd_tex6"));
        assert!(!b_over.iter().any(|b| b.name == "bnd_tex7"));
        validate_and_roundtrip(&m_over);
    }

    #[test]
    fn deduplicates_unsorted_bindings_and_upgrades_uniform_struct_size_deterministically() {
        let wgsl = r#"
struct Rdna2CbvSmall { data: array<vec4<u32>, 2> }
struct Rdna2CbvLarge { data: array<vec4<u32>, 8> }
@group(0) @binding(1) var<uniform> cb_small: Rdna2CbvSmall;
@group(0) @binding(5) var<uniform> cb_large: Rdna2CbvLarge;
@group(0) @binding(9) var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn main() {
    out_buf[0] = cb_small.data[1].x + cb_large.data[7].y;
}
"#;
        let mut module = naga::front::wgsl::parse_str(wgsl).expect("parse wgsl");
        // Intentionally supply unsorted bindings + SGPR >= 64 overflow test.
        let mut bindings = vec![
            WgslBindingInfo {
                group: 0,
                binding: 9,
                kind: "storage",
                name: "out_buf".to_string(),
                view_dimension: None,
                storage_format: None,
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                source: Some(WgslBindingSource::Table {
                    user_sgpr: 72,
                    table_byte_offset: 64,
                }),
                unresolved_reason: None,
            },
            WgslBindingInfo {
                group: 0,
                binding: 5,
                kind: "uniform",
                name: "cb_large".to_string(),
                view_dimension: None,
                storage_format: None,
                min_binding_size_bytes: Some(128),
                highest_vec4_offset: Some(7),
                source: Some(WgslBindingSource::Table {
                    user_sgpr: 72,
                    table_byte_offset: 0,
                }),
                unresolved_reason: None,
            },
            WgslBindingInfo {
                group: 0,
                binding: 1,
                kind: "uniform",
                name: "cb_small".to_string(),
                view_dimension: None,
                storage_format: None,
                min_binding_size_bytes: Some(32),
                highest_vec4_offset: Some(1),
                source: Some(WgslBindingSource::RootDescriptor {
                    user_sgpr: 72,
                    table_byte_offset: None,
                }),
                unresolved_reason: None,
            },
        ];

        let folded = deduplicate_module_bindings(&mut module, &mut bindings);
        assert_eq!(folded, 1);
        assert_eq!(bindings.len(), 2);
        let survivor = bindings
            .iter()
            .find(|b| b.group == 0 && b.binding == 1)
            .expect("lowest-slot primary (0, 1) must survive");
        assert_eq!(survivor.min_binding_size_bytes, Some(128));
        assert_eq!(survivor.highest_vec4_offset, Some(7));
        // Validate + WGSL round-trip ensures `cb_small` was upgraded to `Rdna2CbvLarge` so index 7 is valid!
        validate_and_roundtrip(&module);
    }

    #[test]
    fn compact_combines_dead_prune_preserved_prune_and_uniform_spillover_in_single_pass() {
        let mut wgsl = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 2> }\n");
        let mut bindings = Vec::new();
        let mut preserve = BTreeSet::new();

        // 13 live uniforms + 1 dead uniform (binding 13) -> Step 2 prunes binding 13, leaving 13? Wait:
        // 13 live uniforms (0..13) + 1 dead uniform (13) = 14 declared; Step 2 prunes 13 -> 13 live (1 over limit).
        for i in 0..14u32 {
            let _ = writeln!(wgsl, "@group(0) @binding({i}) var<uniform> cb{i}: Rdna2Cbv;");
            bindings.push(WgslBindingInfo {
                group: 0,
                binding: i,
                kind: "uniform",
                name: format!("cb{i}"),
                view_dimension: None,
                storage_format: None,
                min_binding_size_bytes: Some(32),
                highest_vec4_offset: Some(0),
                source: Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: i * 32,
                }),
                unresolved_reason: None,
            });
        }
        // 15 live storage buffers (20..35) + 1 dead unpreserved (35) + 1 dead preserved (36).
        // Step 2 prunes 35; Step 3 sees 15 live + 1 preserved = 16 SB and 13 UB -> needs 1 SB headroom -> prunes 36!
        // Step 4 promotes cb12 to read-only-storage -> 12 UB, 16 SB!
        for i in 0..17u32 {
            let b = 20 + i;
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({b}) var<storage, read_write> sb{i}: array<u32>;"
            );
            bindings.push(WgslBindingInfo {
                group: 0,
                binding: b,
                kind: "storage",
                name: format!("sb{i}"),
                view_dimension: None,
                storage_format: None,
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                source: Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0x400 + i * 32,
                }),
                unresolved_reason: None,
            });
            if i == 16 {
                preserve.insert((0, b));
            }
        }
        wgsl.push_str(
            "fn helper() -> u32 { return sb14[0]; }\n\
             @compute @workgroup_size(1, 1, 1)\nfn main() {\n  var acc: u32 = helper();\n",
        );
        for i in 0..13u32 {
            let _ = writeln!(wgsl, "  acc = acc + cb{i}.data[0].x;");
        }
        for i in 0..14u32 {
            let _ = writeln!(wgsl, "  sb{i}[0] = acc;");
        }
        wgsl.push_str("}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse wgsl");
        let limits = StageBindingLimits::webgpu_d3d12();
        let stats =
            compact_module_bindings(&mut module, &mut bindings, false, false, &preserve, limits);

        assert_eq!(stats.dead_bindings_pruned, 3); // cb13, sb15, preserved sb16
        assert_eq!(stats.uniform_promoted_to_storage, 1); // cb12
        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
        assert!(audit.within_limits(), "audit must pass: {audit:?}");
        assert_eq!(audit.counts.uniform_buffers, 12);
        assert_eq!(audit.counts.storage_buffers, 16);
        // sb14 is referenced ONLY via `helper()`, so it MUST survive!
        assert!(bindings.iter().any(|b| b.name == "sb14"));
        assert!(!bindings.iter().any(|b| b.name == "cb13"));
        assert!(!bindings.iter().any(|b| b.name == "sb15"));
        assert!(!bindings.iter().any(|b| b.name == "sb16"));
        validate_and_roundtrip(&module);
    }
}
