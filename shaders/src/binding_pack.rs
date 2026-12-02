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

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt::Write as _;
use std::num::NonZeroU32;

use naga::{
    AddressSpace, Arena, ArraySize, BinaryOperator, Block, Expression, FastIndexMap, Function,
    GlobalVariable, Handle, ImageClass, ImageDimension, Literal, LocalVariable, MathFunction,
    Module, Range, Scalar, ScalarKind, Span, Statement, StorageAccess, StorageFormat,
    StructMember, SwitchValue, Type, TypeInner, VectorSize,
};

use crate::rdna2_to_wgsl::{
    CbvDwordSource, CbvIndexedHeapSource, CbvRefSource, LaneIndexedHeapSource, MAX_CBV_VEC4_COUNT,
    WgslBindingInfo, WgslBindingSource,
};
use crate::reflect::{SidecarBinding, SidecarBindingKind, StageRoPack, StageStSpill};

#[path = "binding_pack_ro_pack.rs"]
mod ro_pack;
#[path = "binding_pack_st_spill.rs"]
mod st_spill;
#[path = "binding_pack_unresolved.rs"]
mod unresolved;

pub use self::ro_pack::{RO_PACK_FN_LEN, RO_PACK_FN_U32, RO_PACK_FN_VEC4, RO_PACK_GLOBAL_NAME};
pub use self::st_spill::{ST_SPILL_FN_STORE_RAW, ST_SPILL_GLOBAL_NAME};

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

/// Normalize `(stride, shift)` for heap-indexed binding sources matching
/// `runtime/gpu/stage_reflection.cpp`:
/// * When `shift == 0` and `stride` is a power of two (`1 << k`), normalizes to `(0, k)`.
/// * When `shift < 32` and `stride == (1 << shift)`, normalizes `stride` to `0`.
#[inline]
const fn canonicalize_heap_stride_shift(stride: u32, shift: u32) -> (u32, u32) {
    if shift == 0 && stride != 0 && stride.is_power_of_two() {
        (0, stride.trailing_zeros())
    } else if shift < 32 && stride == (1u32 << shift) {
        (0, shift)
    } else {
        (stride, shift)
    }
}

/// Normalize the effective mask of `((dword >> bit_offset) & mask)` for alias comparison:
/// bits above `32 - bit_offset` are always zero after a 32-bit unsigned right shift.
#[inline]
const fn canonicalize_shift_mask(bit_offset: u32, mask: u32) -> u32 {
    if bit_offset >= 32 {
        0
    } else {
        mask & (u32::MAX >> bit_offset)
    }
}

/// Canonicalize a [`CbvIndexedHeapSource`] for alias comparison.
///
/// Matches `runtime/gpu/stage_reflection.cpp`:
/// * When `shift == 0` and `stride` is a power of two (`1 << k`), normalizes to `shift = k, stride = 0`.
/// * When `stride == (1 << shift)` (with `shift < 32`), normalizes `stride` to `0`.
/// * Masks off dead high bits above `32 - bit_offset` so `s_lshr_b32` and `s_bfe_u32` match.
/// * Drops zero-stride `index_offset` (`byte_offset + rc * 0 == byte_offset`).
/// * Folds dword-aligned `byte_offset` into `CbvRefSource::RootConstants { user_sgpr }`
///   (`stage_reflection.cpp` computes `eff = byte_offset + (user_sgpr - param_start) * 4`).
pub const fn canonicalize_cbv_indexed_heap(mut h: CbvIndexedHeapSource) -> CbvIndexedHeapSource {
    let (stride, shift) = canonicalize_heap_stride_shift(h.stride, h.shift);
    h.stride = stride;
    h.shift = shift;
    h.mask = canonicalize_shift_mask(h.bit_offset, h.mask);
    if let Some(idx) = h.index_offset {
        if idx.stride == 0 {
            h.index_offset = None;
        }
    }
    if let CbvRefSource::RootConstants { user_sgpr } = h.cbv {
        if h.byte_offset > 0 && h.byte_offset.is_multiple_of(4) {
            if let Some(shifted) = user_sgpr.checked_add(h.byte_offset / 4) {
                h.cbv = CbvRefSource::RootConstants { user_sgpr: shifted };
                h.byte_offset = 0;
            }
        }
    }
    h
}

/// Canonicalize a [`CbvDwordSource`] (shared between `window_base` and `cbv_index_offset`).
const fn canonicalize_cbv_dword(mut d: CbvDwordSource) -> CbvDwordSource {
    d.mask = canonicalize_shift_mask(d.bit_offset, d.mask);
    if let Some(idx) = d.index_offset {
        if idx.stride == 0 {
            d.index_offset = None;
        }
    }
    if let CbvRefSource::RootConstants { user_sgpr } = d.cbv {
        if d.byte_offset > 0 && d.byte_offset.is_multiple_of(4) {
            if let Some(shifted) = user_sgpr.checked_add(d.byte_offset / 4) {
                d.cbv = CbvRefSource::RootConstants { user_sgpr: shifted };
                d.byte_offset = 0;
            }
        }
    }
    d
}

/// Canonicalize a [`LaneIndexedHeapSource`] for alias comparison.
///
/// Matches `runtime/gpu/stage_reflection.cpp`:
/// * When `shift == 0` and `stride` is a power of two (`1 << k`), normalizes to `shift = k, stride = 0`.
/// * When `stride == (1 << shift)` (with `shift < 32`), normalizes `stride` to `0`.
/// * Masks off dead high bits in `window_base` above `32 - bit_offset`.
/// * Drops zero-stride `window_base.index_offset` and folds dword-aligned `byte_offset` into
///   `window_base.cbv` when `CbvRefSource::RootConstants`.
pub const fn canonicalize_lane_indexed_heap(mut h: LaneIndexedHeapSource) -> LaneIndexedHeapSource {
    let (stride, shift) = canonicalize_heap_stride_shift(h.stride, h.shift);
    h.stride = stride;
    h.shift = shift;
    if let Some(mut wb) = h.window_base {
        wb.mask = canonicalize_shift_mask(wb.bit_offset, wb.mask);
        if let Some(idx) = wb.index_offset {
            if idx.stride == 0 {
                wb.index_offset = None;
            }
        }
        if let CbvRefSource::RootConstants { user_sgpr } = wb.cbv {
            if wb.byte_offset > 0 && wb.byte_offset.is_multiple_of(4) {
                if let Some(shifted) = user_sgpr.checked_add(wb.byte_offset / 4) {
                    wb.cbv = CbvRefSource::RootConstants { user_sgpr: shifted };
                    wb.byte_offset = 0;
                }
            }
        }
        h.window_base = Some(wb);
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
            WgslBindingSource::RootDescriptor {
                user_sgpr,
                table_byte_offset: Some(off),
            } if off > 0 => self.insert_sgpr(user_sgpr),
            WgslBindingSource::CbvIndexedResourceHeap(h)
            | WgslBindingSource::CbvIndexedSamplerHeap(h) => {
                if let CbvRefSource::Table { user_sgpr, .. } = h.cbv {
                    self.insert_sgpr(user_sgpr);
                }
            }
            WgslBindingSource::Cbv2IndexedResourceHeap {
                heap: h,
                cbv_index_offset,
                ..
            }
            | WgslBindingSource::Cbv2IndexedSamplerHeap {
                heap: h,
                cbv_index_offset,
                ..
            } => {
                if let CbvRefSource::Table { user_sgpr, .. } = h.cbv {
                    self.insert_sgpr(user_sgpr);
                }
                if let CbvRefSource::Table { user_sgpr, .. } = cbv_index_offset.cbv {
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
            WgslBindingSource::LaneIndexedResourceHeapWithCbvOffset {
                heap: h,
                cbv_index_offset,
                ..
            }
            | WgslBindingSource::LaneIndexedSamplerHeapWithCbvOffset {
                heap: h,
                cbv_index_offset,
                ..
            } => {
                if let Some(wb) = h.window_base
                    && let CbvRefSource::Table { user_sgpr, .. } = wb.cbv
                {
                    self.insert_sgpr(user_sgpr);
                }
                if let CbvRefSource::Table { user_sgpr, .. } = cbv_index_offset.cbv {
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
        WgslBindingSource::ResourceHeap {
            base_user_sgpr,
            stride,
            index_user_sgpr,
            index_shift,
        } => {
            let (stride, index_shift) = canonicalize_heap_stride_shift(stride, index_shift);
            WgslBindingSource::ResourceHeap {
                base_user_sgpr,
                stride,
                index_user_sgpr,
                index_shift,
            }
        }
        WgslBindingSource::SamplerHeap {
            base_user_sgpr,
            stride,
            index_user_sgpr,
            index_shift,
        } => {
            let (stride, index_shift) = canonicalize_heap_stride_shift(stride, index_shift);
            WgslBindingSource::SamplerHeap {
                base_user_sgpr,
                stride,
                index_user_sgpr,
                index_shift,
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
        WgslBindingSource::Cbv2IndexedResourceHeap {
            heap,
            cbv_index_offset,
            cbv_index_stride,
        } => {
            let mut heap = canonicalize_cbv_indexed_heap(heap);
            heap.cbv = canonicalize_cbv_ref_with(heap.cbv, is_table_sgpr);
            let mut outer = canonicalize_cbv_dword(cbv_index_offset);
            outer.cbv = canonicalize_cbv_ref_with(outer.cbv, is_table_sgpr);
            WgslBindingSource::Cbv2IndexedResourceHeap {
                heap,
                cbv_index_offset: outer,
                cbv_index_stride,
            }
        }
        WgslBindingSource::Cbv2IndexedSamplerHeap {
            heap,
            cbv_index_offset,
            cbv_index_stride,
        } => {
            let mut heap = canonicalize_cbv_indexed_heap(heap);
            heap.cbv = canonicalize_cbv_ref_with(heap.cbv, is_table_sgpr);
            let mut outer = canonicalize_cbv_dword(cbv_index_offset);
            outer.cbv = canonicalize_cbv_ref_with(outer.cbv, is_table_sgpr);
            WgslBindingSource::Cbv2IndexedSamplerHeap {
                heap,
                cbv_index_offset: outer,
                cbv_index_stride,
            }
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
        WgslBindingSource::LaneIndexedResourceHeapWithCbvOffset {
            heap,
            cbv_index_offset,
            cbv_index_stride,
        } => {
            let mut heap = canonicalize_lane_indexed_heap(heap);
            if let Some(ref mut wb) = heap.window_base {
                wb.cbv = canonicalize_cbv_ref_with(wb.cbv, is_table_sgpr);
            }
            let mut outer = canonicalize_cbv_dword(cbv_index_offset);
            outer.cbv = canonicalize_cbv_ref_with(outer.cbv, is_table_sgpr);
            WgslBindingSource::LaneIndexedResourceHeapWithCbvOffset {
                heap,
                cbv_index_offset: outer,
                cbv_index_stride,
            }
        }
        WgslBindingSource::LaneIndexedSamplerHeapWithCbvOffset {
            heap,
            cbv_index_offset,
            cbv_index_stride,
        } => {
            let mut heap = canonicalize_lane_indexed_heap(heap);
            if let Some(ref mut wb) = heap.window_base {
                wb.cbv = canonicalize_cbv_ref_with(wb.cbv, is_table_sgpr);
            }
            let mut outer = canonicalize_cbv_dword(cbv_index_offset);
            outer.cbv = canonicalize_cbv_ref_with(outer.cbv, is_table_sgpr);
            WgslBindingSource::LaneIndexedSamplerHeapWithCbvOffset {
                heap,
                cbv_index_offset: outer,
                cbv_index_stride,
            }
        }
        other => other,
    }
}

/// Preserve the larger `max_count` window when folding a duplicate `LaneIndexed*Heap` binding
/// into a surviving primary binding (lossless in both scalar and `binding_arrays` modes).
#[inline]
fn merge_lane_max_count(
    target: &mut Option<WgslBindingSource>,
    source: Option<WgslBindingSource>,
) {
    match (target, source) {
        (
            Some(WgslBindingSource::LaneIndexedResourceHeap(p)),
            Some(WgslBindingSource::LaneIndexedResourceHeap(d)),
        )
        | (
            Some(WgslBindingSource::LaneIndexedSamplerHeap(p)),
            Some(WgslBindingSource::LaneIndexedSamplerHeap(d)),
        )
        | (
            Some(WgslBindingSource::LaneIndexedResourceHeapWithCbvOffset { heap: p, .. }),
            Some(WgslBindingSource::LaneIndexedResourceHeapWithCbvOffset { heap: d, .. }),
        )
        | (
            Some(WgslBindingSource::LaneIndexedSamplerHeapWithCbvOffset { heap: p, .. }),
            Some(WgslBindingSource::LaneIndexedSamplerHeapWithCbvOffset { heap: d, .. }),
        ) => {
            p.max_count = p.max_count.max(d.max_count);
        }
        _ => {}
    }
}

/// Canonical alias key for module-level binding deduplication and cross-kind CBV/storage folding.
///
/// Extends [`canonicalize_binding_source_with`] by:
/// * Equating `ResourceHeap` / `SamplerHeap` with `CbvIndexed*Heap { cbv: RootConstants {
///   index_user_sgpr }, byte_offset: 0, bit_offset: 0, mask: u32::MAX, stride, shift: index_shift,
///   index_offset: None }` (both read the exact same root-constant dword and index the single
///   active D3D12 resource/sampler descriptor heap).
/// * Ignoring `LaneIndexedHeapSource.max_count` during alias comparison (callers merge the larger
///   `max_count` onto the surviving primary via [`merge_lane_max_count`], which is lossless in
///   both scalar and `binding_arrays` modes).
#[inline]
fn dedup_alias_source(
    src: WgslBindingSource,
    is_table_sgpr: &impl Fn(u32) -> bool,
) -> WgslBindingSource {
    match canonicalize_binding_source_with(src, is_table_sgpr) {
        WgslBindingSource::ResourceHeap {
            stride,
            index_user_sgpr,
            index_shift,
            ..
        } => WgslBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
            cbv: CbvRefSource::RootConstants {
                user_sgpr: index_user_sgpr,
            },
            byte_offset: 0,
            shift: index_shift,
            bit_offset: 0,
            mask: u32::MAX,
            stride,
            index_offset: None,
        }),
        WgslBindingSource::SamplerHeap {
            stride,
            index_user_sgpr,
            index_shift,
            ..
        } => WgslBindingSource::CbvIndexedSamplerHeap(CbvIndexedHeapSource {
            cbv: CbvRefSource::RootConstants {
                user_sgpr: index_user_sgpr,
            },
            byte_offset: 0,
            shift: index_shift,
            bit_offset: 0,
            mask: u32::MAX,
            stride,
            index_offset: None,
        }),
        WgslBindingSource::LaneIndexedResourceHeap(mut h) => {
            h.max_count = 0;
            WgslBindingSource::LaneIndexedResourceHeap(h)
        }
        WgslBindingSource::LaneIndexedSamplerHeap(mut h) => {
            h.max_count = 0;
            WgslBindingSource::LaneIndexedSamplerHeap(h)
        }
        WgslBindingSource::LaneIndexedResourceHeapWithCbvOffset {
            mut heap,
            cbv_index_offset,
            cbv_index_stride,
        } => {
            heap.max_count = 0;
            WgslBindingSource::LaneIndexedResourceHeapWithCbvOffset {
                heap,
                cbv_index_offset,
                cbv_index_stride,
            }
        }
        WgslBindingSource::LaneIndexedSamplerHeapWithCbvOffset {
            mut heap,
            cbv_index_offset,
            cbv_index_stride,
        } => {
            heap.max_count = 0;
            WgslBindingSource::LaneIndexedSamplerHeapWithCbvOffset {
                heap,
                cbv_index_offset,
                cbv_index_stride,
            }
        }
        other => other,
    }
}

/// Canonicalize a [`WgslBindingSource`] so semantically identical console descriptor origins
/// compare equal for deduplication and cross-kind CBV/storage folding:
/// * Power-of-two `stride` in `ResourceHeap` / `SamplerHeap` / `CbvIndexed*Heap` /
///   `LaneIndexed*Heap` normalizes to `(shift, stride = 0)` (exact runtime equivalence in
///   `stage_reflection.cpp`).
/// * High-bit masks above `32 - bit_offset` normalize so `s_lshr_b32` and `s_bfe_u32` match.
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

/// Record any user-data SGPR proven to hold a descriptor-table pointer in `src` (top-level
/// [`WgslBindingSource::Table`], non-zero v2 `RootDescriptor.table_byte_offset`, and nested
/// [`CbvRefSource::Table`] inside CBV/lane-indexed heaps).
pub fn insert_known_table_sgpr(src: WgslBindingSource, set: &mut BTreeSet<u32>) {
    match src {
        WgslBindingSource::Table { user_sgpr, .. } => {
            set.insert(user_sgpr);
        }
        WgslBindingSource::RootDescriptor {
            user_sgpr,
            table_byte_offset: Some(off),
        } if off > 0 => {
            set.insert(user_sgpr);
        }
        WgslBindingSource::CbvIndexedResourceHeap(h)
        | WgslBindingSource::CbvIndexedSamplerHeap(h) => {
            if let CbvRefSource::Table { user_sgpr, .. } = h.cbv {
                set.insert(user_sgpr);
            }
        }
        WgslBindingSource::Cbv2IndexedResourceHeap {
            heap: h,
            cbv_index_offset,
            ..
        }
        | WgslBindingSource::Cbv2IndexedSamplerHeap {
            heap: h,
            cbv_index_offset,
            ..
        } => {
            if let CbvRefSource::Table { user_sgpr, .. } = h.cbv {
                set.insert(user_sgpr);
            }
            if let CbvRefSource::Table { user_sgpr, .. } = cbv_index_offset.cbv {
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
        WgslBindingSource::LaneIndexedResourceHeapWithCbvOffset {
            heap: h,
            cbv_index_offset,
            ..
        }
        | WgslBindingSource::LaneIndexedSamplerHeapWithCbvOffset {
            heap: h,
            cbv_index_offset,
            ..
        } => {
            if let Some(wb) = h.window_base
                && let CbvRefSource::Table { user_sgpr, .. } = wb.cbv
            {
                set.insert(user_sgpr);
            }
            if let CbvRefSource::Table { user_sgpr, .. } = cbv_index_offset.cbv {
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

/// Structural element-type key for deduplicating uniform buffer bindings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum UniformElemKey {
    /// `struct Rdna2Cbv* { data: array<vec4<u32>, N> }`.
    CbvVec4U32Struct,
    /// Exact Naga type handle for general uniform buffers.
    TypeHandle(Handle<naga::Type>),
}

/// Structural element-type key for deduplicating storage buffer bindings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum StorageElemKey {
    /// `struct Rdna2Cbv* { data: array<vec4<u32>, N> }` (promoted CBV layout).
    CbvVec4U32Struct,
    /// `struct S* { data: array<u32> }` (runtime-sized single-field `u32` buffer struct).
    RuntimeU32Struct,
    /// Exact Naga type handle (e.g. `array<u32>`, `array<atomic<u32>>`).
    TypeHandle(Handle<naga::Type>),
}

/// Deduplication key for compatible bound [`GlobalVariable`] declarations in a [`naga::Module`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ModuleDedupKey {
    Uniform {
        source: WgslBindingSource,
        elem_key: UniformElemKey,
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
        access: StorageAccess,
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

fn is_runtime_u32_struct(module: &Module, ty: Handle<naga::Type>) -> bool {
    let TypeInner::Struct { members, .. } = &module.types[ty].inner else {
        return false;
    };
    if members.len() != 1 || members[0].offset != 0 {
        return false;
    }
    is_runtime_u32_storage_array(module, members[0].ty)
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
                dedup_alias_source(raw_src, &|sgpr| known_table_sgprs.contains(sgpr));
            let (dedup_key, storage_access, cbv_vec4_count) = match var.space {
                AddressSpace::Uniform => {
                    let (elem_key, cnt) =
                        if let Some(cnt) = is_rdna2_cbv_vec4_u32_struct(module, var.ty) {
                            (UniformElemKey::CbvVec4U32Struct, cnt)
                        } else {
                            (UniformElemKey::TypeHandle(var.ty), 0)
                        };
                    (
                        Some(ModuleDedupKey::Uniform {
                            source: canon_src,
                            elem_key,
                        }),
                        StorageAccess::empty(),
                        cnt,
                    )
                }
                AddressSpace::Storage { access } => {
                    let (elem_key, cnt) =
                        if let Some(cnt) = is_rdna2_cbv_vec4_u32_struct(module, var.ty) {
                            (StorageElemKey::CbvVec4U32Struct, cnt)
                        } else if is_runtime_u32_struct(module, var.ty) {
                            (StorageElemKey::RuntimeU32Struct, 0)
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
                            class: ImageClass::Storage { format, access },
                        } => Some(ModuleDedupKey::StorageImage {
                            source: canon_src,
                            dim,
                            arrayed,
                            format,
                            access,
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
        let dup_src = bindings[dup.b_idx].source;
        merge_lane_max_count(&mut bindings[primary.b_idx].source, dup_src);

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
            ModuleDedupKey::Uniform { elem_key, .. } => {
                if elem_key == UniformElemKey::CbvVec4U32Struct
                    && dup.cbv_vec4_count > primary.cbv_vec4_count
                {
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

#[inline]
fn is_runtime_u32_storage_array(module: &Module, ty: Handle<Type>) -> bool {
    let Some(t) = (ty.index() < module.types.len()).then(|| &module.types[ty]) else {
        return false;
    };
    let TypeInner::Array {
        base,
        size: ArraySize::Dynamic,
        stride: 4,
    } = t.inner
    else {
        return false;
    };
    base.index() < module.types.len()
        && matches!(module.types[base].inner, TypeInner::Scalar(Scalar::U32))
}

#[inline]
const fn is_pre_emitted_expr(expr: &Expression) -> bool {
    matches!(
        expr,
        Expression::Literal(_)
            | Expression::Constant(_)
            | Expression::Override(_)
            | Expression::ZeroValue(_)
            | Expression::FunctionArgument(_)
            | Expression::LocalVariable(_)
            | Expression::GlobalVariable(_)
            | Expression::CallResult(_)
            | Expression::AtomicResult { .. }
            | Expression::WorkGroupUniformLoadResult { .. }
            | Expression::SubgroupBallotResult
            | Expression::SubgroupOperationResult { .. }
            | Expression::RayQueryProceedResult
    )
}

#[inline]
const fn storage_format_to_sampled_scalar_kind(format: StorageFormat) -> Option<ScalarKind> {
    match format {
        StorageFormat::R8Uint
        | StorageFormat::R16Uint
        | StorageFormat::Rg8Uint
        | StorageFormat::R32Uint
        | StorageFormat::Rg16Uint
        | StorageFormat::Rgba8Uint
        | StorageFormat::Rg32Uint
        | StorageFormat::Rgba16Uint
        | StorageFormat::Rgba32Uint
        | StorageFormat::Rgb10a2Uint => Some(ScalarKind::Uint),
        StorageFormat::R8Sint
        | StorageFormat::R16Sint
        | StorageFormat::Rg8Sint
        | StorageFormat::R32Sint
        | StorageFormat::Rg16Sint
        | StorageFormat::Rgba8Sint
        | StorageFormat::Rg32Sint
        | StorageFormat::Rgba16Sint
        | StorageFormat::Rgba32Sint => Some(ScalarKind::Sint),
        StorageFormat::R64Uint => None,
        _ => Some(ScalarKind::Float),
    }
}

#[inline]
const fn sampled_texture_kind_str(dim: ImageDimension, arrayed: bool) -> &'static str {
    match (dim, arrayed) {
        (ImageDimension::D1, _) => "texture_1d",
        (ImageDimension::D2, false) => "texture_2d",
        (ImageDimension::D2, true) => "texture_2d_array",
        (ImageDimension::D3, _) => "texture_3d",
        (ImageDimension::Cube, false) => "texture_cube",
        (ImageDimension::Cube, true) => "texture_cube_array",
    }
}

fn remap_expr_handles(
    expr: &mut Expression,
    map: &mut impl FnMut(Handle<Expression>) -> Handle<Expression>,
) {
    match expr {
        Expression::Compose { components, .. } => {
            for c in components {
                *c = map(*c);
            }
        }
        Expression::Access { base, index } => {
            *base = map(*base);
            *index = map(*index);
        }
        Expression::AccessIndex { base, .. }
        | Expression::Splat { value: base, .. }
        | Expression::Swizzle { vector: base, .. }
        | Expression::Load { pointer: base }
        | Expression::Unary { expr: base, .. }
        | Expression::As { expr: base, .. }
        | Expression::Derivative { expr: base, .. }
        | Expression::ArrayLength(base)
        | Expression::Relational { argument: base, .. }
        | Expression::RayQueryGetIntersection { query: base, .. }
        | Expression::RayQueryVertexPositions { query: base, .. } => {
            *base = map(*base);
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
            *image = map(*image);
            *sampler = map(*sampler);
            *coordinate = map(*coordinate);
            if let Some(a) = array_index {
                *a = map(*a);
            }
            if let Some(o) = offset {
                *o = map(*o);
            }
            match level {
                naga::SampleLevel::Exact(e) | naga::SampleLevel::Bias(e) => *e = map(*e),
                naga::SampleLevel::Gradient { x, y } => {
                    *x = map(*x);
                    *y = map(*y);
                }
                naga::SampleLevel::Auto | naga::SampleLevel::Zero => {}
            }
            if let Some(d) = depth_ref {
                *d = map(*d);
            }
        }
        Expression::ImageLoad {
            image,
            coordinate,
            array_index,
            sample,
            level,
        } => {
            *image = map(*image);
            *coordinate = map(*coordinate);
            if let Some(a) = array_index {
                *a = map(*a);
            }
            if let Some(s) = sample {
                *s = map(*s);
            }
            if let Some(l) = level {
                *l = map(*l);
            }
        }
        Expression::ImageQuery { image, query } => {
            *image = map(*image);
            if let naga::ImageQuery::Size { level: Some(l) } = query {
                *l = map(*l);
            }
        }
        Expression::Binary { left, right, .. } => {
            *left = map(*left);
            *right = map(*right);
        }
        Expression::Select {
            condition,
            accept,
            reject,
        } => {
            *condition = map(*condition);
            *accept = map(*accept);
            *reject = map(*reject);
        }
        Expression::Math {
            arg,
            arg1,
            arg2,
            arg3,
            ..
        } => {
            *arg = map(*arg);
            if let Some(a1) = arg1 {
                *a1 = map(*a1);
            }
            if let Some(a2) = arg2 {
                *a2 = map(*a2);
            }
            if let Some(a3) = arg3 {
                *a3 = map(*a3);
            }
        }
        Expression::CooperativeLoad { data, .. } => {
            data.pointer = map(data.pointer);
            data.stride = map(data.stride);
        }
        Expression::CooperativeMultiplyAdd { a, b, c } => {
            *a = map(*a);
            *b = map(*b);
            *c = map(*c);
        }
        Expression::Literal(_)
        | Expression::Constant(_)
        | Expression::Override(_)
        | Expression::ZeroValue(_)
        | Expression::FunctionArgument(_)
        | Expression::LocalVariable(_)
        | Expression::GlobalVariable(_)
        | Expression::CallResult(_)
        | Expression::AtomicResult { .. }
        | Expression::WorkGroupUniformLoadResult { .. }
        | Expression::SubgroupBallotResult
        | Expression::SubgroupOperationResult { .. }
        | Expression::RayQueryProceedResult => {}
    }
}

fn remap_block_with_emit(
    block: &mut Block,
    map: &impl Fn(Handle<Expression>) -> Handle<Expression>,
    emit_fn: &impl Fn(Range<Expression>, &mut Block, Span),
) {
    let old = std::mem::replace(block, Block::new());
    for (mut stmt, span) in old.span_into_iter() {
        match &mut stmt {
            Statement::Emit(range) => {
                emit_fn(range.clone(), block, span);
                continue;
            }
            Statement::Block(inner) => remap_block_with_emit(inner, map, emit_fn),
            Statement::If {
                condition,
                accept,
                reject,
            } => {
                *condition = map(*condition);
                remap_block_with_emit(accept, map, emit_fn);
                remap_block_with_emit(reject, map, emit_fn);
            }
            Statement::Switch { selector, cases } => {
                *selector = map(*selector);
                for case in cases {
                    remap_block_with_emit(&mut case.body, map, emit_fn);
                }
            }
            Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                if let Some(c) = break_if {
                    *c = map(*c);
                }
                remap_block_with_emit(body, map, emit_fn);
                remap_block_with_emit(continuing, map, emit_fn);
            }
            Statement::Return { value } => {
                if let Some(v) = value {
                    *v = map(*v);
                }
            }
            Statement::Store { pointer, value } => {
                *pointer = map(*pointer);
                *value = map(*value);
            }
            Statement::ImageStore {
                image,
                coordinate,
                array_index,
                value,
            } => {
                *image = map(*image);
                *coordinate = map(*coordinate);
                if let Some(a) = array_index {
                    *a = map(*a);
                }
                *value = map(*value);
            }
            Statement::ImageAtomic {
                image,
                coordinate,
                array_index,
                fun,
                value,
            } => {
                *image = map(*image);
                *coordinate = map(*coordinate);
                if let Some(a) = array_index {
                    *a = map(*a);
                }
                if let naga::AtomicFunction::Exchange { compare: Some(c) } = fun {
                    *c = map(*c);
                }
                *value = map(*value);
            }
            Statement::Atomic {
                pointer,
                fun,
                value,
                result,
            } => {
                *pointer = map(*pointer);
                if let naga::AtomicFunction::Exchange { compare: Some(c) } = fun {
                    *c = map(*c);
                }
                *value = map(*value);
                if let Some(r) = result {
                    *r = map(*r);
                }
            }
            Statement::WorkGroupUniformLoad { pointer, result } => {
                *pointer = map(*pointer);
                *result = map(*result);
            }
            Statement::Call {
                arguments, result, ..
            } => {
                for arg in arguments {
                    *arg = map(*arg);
                }
                if let Some(r) = result {
                    *r = map(*r);
                }
            }
            Statement::RayQuery { query, fun } => {
                *query = map(*query);
                match fun {
                    naga::RayQueryFunction::Initialize {
                        acceleration_structure,
                        descriptor,
                    } => {
                        *acceleration_structure = map(*acceleration_structure);
                        *descriptor = map(*descriptor);
                    }
                    naga::RayQueryFunction::GenerateIntersection { hit_t } => {
                        *hit_t = map(*hit_t);
                    }
                    naga::RayQueryFunction::Proceed { result } => {
                        *result = map(*result);
                    }
                    naga::RayQueryFunction::ConfirmIntersection
                    | naga::RayQueryFunction::Terminate => {}
                }
            }
            Statement::SubgroupBallot { result, predicate } => {
                *result = map(*result);
                if let Some(p) = predicate {
                    *p = map(*p);
                }
            }
            Statement::SubgroupCollectiveOperation {
                argument, result, ..
            } => {
                *argument = map(*argument);
                *result = map(*result);
            }
            Statement::SubgroupGather {
                mode,
                argument,
                result,
            } => {
                *argument = map(*argument);
                *result = map(*result);
                match mode {
                    naga::GatherMode::Broadcast(idx)
                    | naga::GatherMode::Shuffle(idx)
                    | naga::GatherMode::ShuffleDown(idx)
                    | naga::GatherMode::ShuffleUp(idx)
                    | naga::GatherMode::ShuffleXor(idx)
                    | naga::GatherMode::QuadBroadcast(idx) => {
                        *idx = map(*idx);
                    }
                    naga::GatherMode::BroadcastFirst | naga::GatherMode::QuadSwap(_) => {}
                }
            }
            Statement::CooperativeStore { target, data } => {
                *target = map(*target);
                data.pointer = map(data.pointer);
                data.stride = map(data.stride);
            }
            Statement::RayPipelineFunction(naga::RayPipelineFunction::TraceRay {
                acceleration_structure,
                descriptor,
                payload,
            }) => {
                *acceleration_structure = map(*acceleration_structure);
                *descriptor = map(*descriptor);
                *payload = map(*payload);
            }
            Statement::Break
            | Statement::Continue
            | Statement::Kill
            | Statement::ControlBarrier(_)
            | Statement::MemoryBarrier(_) => {}
        }
        block.push(stmt, span);
    }
}

#[derive(Clone, Copy)]
enum CbvIdx {
    Const(u32),
    Dyn(Handle<Expression>),
}

#[derive(Clone, Copy)]
enum CbvChain {
    Global(Handle<GlobalVariable>),
    DataPtr(Handle<GlobalVariable>),
    VecPtr {
        cb: Handle<GlobalVariable>,
        vec_idx: CbvIdx,
    },
    CompPtr {
        cb: Handle<GlobalVariable>,
        vec_idx: CbvIdx,
        comp: CbvIdx,
    },
}

fn classify_cbv_chains_in_function(
    func: &Function,
    candidates: &[bool],
    disqualified: &mut [bool],
) -> Vec<Option<CbvChain>> {
    let n = func.expressions.len();
    let mut chains: Vec<Option<CbvChain>> = vec![None; n];

    let mark_bad = |h: Handle<Expression>, chains: &[Option<CbvChain>], disq: &mut [bool]| {
        if let Some(ch) = chains.get(h.index()).copied().flatten() {
            let cb = match ch {
                CbvChain::Global(g)
                | CbvChain::DataPtr(g)
                | CbvChain::VecPtr { cb: g, .. }
                | CbvChain::CompPtr { cb: g, .. } => g,
            };
            disq[cb.index()] = true;
        }
    };

    for (h, expr) in func.expressions.iter() {
        match *expr {
            Expression::GlobalVariable(g) if candidates.get(g.index()).copied().unwrap_or(false) => {
                chains[h.index()] = Some(CbvChain::Global(g));
            }
            Expression::AccessIndex { base, index } => {
                match chains.get(base.index()).copied().flatten() {
                    Some(CbvChain::Global(cb)) if index == 0 => {
                        chains[h.index()] = Some(CbvChain::DataPtr(cb));
                    }
                    Some(CbvChain::DataPtr(cb)) => {
                        chains[h.index()] = Some(CbvChain::VecPtr {
                            cb,
                            vec_idx: CbvIdx::Const(index),
                        });
                    }
                    Some(CbvChain::VecPtr { cb, vec_idx }) if index < 4 => {
                        chains[h.index()] = Some(CbvChain::CompPtr {
                            cb,
                            vec_idx,
                            comp: CbvIdx::Const(index),
                        });
                    }
                    Some(_) => mark_bad(base, &chains, disqualified),
                    None => {}
                }
            }
            Expression::Access { base, index } => {
                mark_bad(index, &chains, disqualified);
                match chains.get(base.index()).copied().flatten() {
                    Some(CbvChain::DataPtr(cb)) => {
                        chains[h.index()] = Some(CbvChain::VecPtr {
                            cb,
                            vec_idx: CbvIdx::Dyn(index),
                        });
                    }
                    Some(CbvChain::VecPtr { cb, vec_idx }) => {
                        chains[h.index()] = Some(CbvChain::CompPtr {
                            cb,
                            vec_idx,
                            comp: CbvIdx::Dyn(index),
                        });
                    }
                    Some(_) => mark_bad(base, &chains, disqualified),
                    None => {}
                }
            }
            Expression::Load { pointer } => {
                match chains.get(pointer.index()).copied().flatten() {
                    Some(CbvChain::VecPtr { .. } | CbvChain::CompPtr { .. }) => {
                        // Supported load site!
                    }
                    Some(_) => mark_bad(pointer, &chains, disqualified),
                    None => {}
                }
            }
            _ => {
                // Any other expression referencing a CbvChain pointer disqualifies that CBV.
                let mut tmp = expr.clone();
                remap_expr_handles(&mut tmp, &mut |child| {
                    mark_bad(child, &chains, disqualified);
                    child
                });
            }
        }
    }

    // Disqualify any CBV whose pointer handle appears directly in any statement or local init.
    for (_, lv) in func.local_variables.iter() {
        if let Some(init) = lv.init {
            mark_bad(init, &chains, disqualified);
        }
    }
    fn check_stmt_block(
        block: &Block,
        chains: &[Option<CbvChain>],
        disq: &mut [bool],
        mark_bad: &impl Fn(Handle<Expression>, &[Option<CbvChain>], &mut [bool]),
    ) {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(_) => {}
                Statement::Block(inner) => check_stmt_block(inner, chains, disq, mark_bad),
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    mark_bad(*condition, chains, disq);
                    check_stmt_block(accept, chains, disq, mark_bad);
                    check_stmt_block(reject, chains, disq, mark_bad);
                }
                Statement::Switch { selector, cases } => {
                    mark_bad(*selector, chains, disq);
                    for case in cases {
                        check_stmt_block(&case.body, chains, disq, mark_bad);
                    }
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    if let Some(c) = break_if {
                        mark_bad(*c, chains, disq);
                    }
                    check_stmt_block(body, chains, disq, mark_bad);
                    check_stmt_block(continuing, chains, disq, mark_bad);
                }
                Statement::Return { value } => {
                    if let Some(v) = value {
                        mark_bad(*v, chains, disq);
                    }
                }
                Statement::Store { pointer, value } => {
                    mark_bad(*pointer, chains, disq);
                    mark_bad(*value, chains, disq);
                }
                Statement::Atomic {
                    pointer,
                    fun,
                    value,
                    ..
                } => {
                    mark_bad(*pointer, chains, disq);
                    mark_bad(*value, chains, disq);
                    if let naga::AtomicFunction::Exchange { compare: Some(c) } = fun {
                        mark_bad(*c, chains, disq);
                    }
                }
                Statement::WorkGroupUniformLoad { pointer, .. } => {
                    mark_bad(*pointer, chains, disq);
                }
                Statement::Call { arguments, .. } => {
                    for &arg in arguments {
                        mark_bad(arg, chains, disq);
                    }
                }
                Statement::ImageStore {
                    image,
                    coordinate,
                    array_index,
                    value,
                } => {
                    mark_bad(*image, chains, disq);
                    mark_bad(*coordinate, chains, disq);
                    if let Some(a) = array_index {
                        mark_bad(*a, chains, disq);
                    }
                    mark_bad(*value, chains, disq);
                }
                Statement::ImageAtomic {
                    image,
                    coordinate,
                    array_index,
                    value,
                    ..
                } => {
                    mark_bad(*image, chains, disq);
                    mark_bad(*coordinate, chains, disq);
                    if let Some(a) = array_index {
                        mark_bad(*a, chains, disq);
                    }
                    mark_bad(*value, chains, disq);
                }
                _ => {}
            }
        }
    }
    check_stmt_block(&func.body, &chains, disqualified, &mark_bad);

    chains
}

fn rewrite_folded_cbvs_in_function(
    func: &mut Function,
    cb_to_sbuf: &[Option<(Handle<GlobalVariable>, u32)>],
    vec4_u32_ty: Handle<Type>,
) {
    let active: Vec<bool> = cb_to_sbuf.iter().map(Option::is_some).collect();
    let mut disq = vec![false; active.len()];
    let chains = classify_cbv_chains_in_function(func, &active, &mut disq);
    if chains.iter().all(Option::is_none) {
        return;
    }

    let old_len = func.expressions.len();
    let mut new_exprs: Arena<Expression> = Arena::new();
    let mut old_to_new: Vec<Option<Handle<Expression>>> = vec![None; old_len];
    let mut extra_emits: Vec<Option<Range<Expression>>> = vec![None; old_len];

    let append_guarded_word_load = |new_exprs: &mut Arena<Expression>,
                                    sbuf_ptr: Handle<Expression>,
                                    buf_len: Handle<Expression>,
                                    max_idx: Handle<Expression>,
                                    zero: Handle<Expression>,
                                    word_idx: Handle<Expression>|
     -> Handle<Expression> {
        let in_bounds = new_exprs.append(
            Expression::Binary {
                op: BinaryOperator::Less,
                left: word_idx,
                right: buf_len,
            },
            Span::UNDEFINED,
        );
        let safe_idx = new_exprs.append(
            Expression::Math {
                fun: MathFunction::Min,
                arg: word_idx,
                arg1: Some(max_idx),
                arg2: None,
                arg3: None,
            },
            Span::UNDEFINED,
        );
        let elem_ptr = new_exprs.append(
            Expression::Access {
                base: sbuf_ptr,
                index: safe_idx,
            },
            Span::UNDEFINED,
        );
        let raw_val = new_exprs.append(Expression::Load { pointer: elem_ptr }, Span::UNDEFINED);
        new_exprs.append(
            Expression::Select {
                condition: in_bounds,
                accept: raw_val,
                reject: zero,
            },
            Span::UNDEFINED,
        )
    };

    for (old_h, expr) in func.expressions.iter() {
        let old_idx = old_h.index();
        if chains[old_idx].is_some() {
            // Pointer expression into a folded CBV: elide completely.
            continue;
        }
        if let Expression::Load { pointer } = *expr
            && let Some(chain) = chains[pointer.index()]
        {
            match chain {
                CbvChain::CompPtr { cb, vec_idx, comp } => {
                    let (sbuf, word_offset) =
                        cb_to_sbuf[cb.index()].expect("folded CBV must have target sbuf");
                    // Append all pre-emitted expressions FIRST so all emitted ops stay contiguous.
                    let sbuf_ptr =
                        new_exprs.append(Expression::GlobalVariable(sbuf), Span::UNDEFINED);
                    let zero =
                        new_exprs.append(Expression::Literal(Literal::U32(0)), Span::UNDEFINED);
                    let one =
                        new_exprs.append(Expression::Literal(Literal::U32(1)), Span::UNDEFINED);
                    let const_four = matches!(vec_idx, CbvIdx::Dyn(_))
                        .then(|| new_exprs.append(Expression::Literal(Literal::U32(4)), Span::UNDEFINED));
                    let const_word_lit = match (vec_idx, comp) {
                        (CbvIdx::Const(k), CbvIdx::Const(c)) => Some(new_exprs.append(
                            Expression::Literal(Literal::U32(
                                word_offset
                                    .saturating_add(k.saturating_mul(4))
                                    .saturating_add(c),
                            )),
                            Span::UNDEFINED,
                        )),
                        (CbvIdx::Const(k), CbvIdx::Dyn(_)) => Some(new_exprs.append(
                            Expression::Literal(Literal::U32(
                                word_offset.saturating_add(k.saturating_mul(4)),
                            )),
                            Span::UNDEFINED,
                        )),
                        (CbvIdx::Dyn(_), CbvIdx::Const(c)) => {
                            let add = word_offset.saturating_add(c);
                            (add > 0).then(|| {
                                new_exprs.append(
                                    Expression::Literal(Literal::U32(add)),
                                    Span::UNDEFINED,
                                )
                            })
                        }
                        (CbvIdx::Dyn(_), CbvIdx::Dyn(_)) => (word_offset > 0).then(|| {
                            new_exprs.append(
                                Expression::Literal(Literal::U32(word_offset)),
                                Span::UNDEFINED,
                            )
                        }),
                    };

                    let buf_len =
                        new_exprs.append(Expression::ArrayLength(sbuf_ptr), Span::UNDEFINED);
                    let clamped_len = new_exprs.append(
                        Expression::Math {
                            fun: MathFunction::Max,
                            arg: buf_len,
                            arg1: Some(one),
                            arg2: None,
                            arg3: None,
                        },
                        Span::UNDEFINED,
                    );
                    let max_idx = new_exprs.append(
                        Expression::Binary {
                            op: BinaryOperator::Subtract,
                            left: clamped_len,
                            right: one,
                        },
                        Span::UNDEFINED,
                    );
                    let word_idx = match (vec_idx, comp) {
                        (CbvIdx::Const(_), CbvIdx::Const(_)) => {
                            const_word_lit.expect("const word lit")
                        }
                        (CbvIdx::Const(_), CbvIdx::Dyn(c_h)) => {
                            let c_mapped = old_to_new[c_h.index()].expect("mapped comp idx");
                            let c_u32 = new_exprs.append(
                                Expression::As {
                                    expr: c_mapped,
                                    kind: ScalarKind::Uint,
                                    convert: Some(4),
                                },
                                Span::UNDEFINED,
                            );
                            let base_lit = const_word_lit.expect("const base lit");
                            new_exprs.append(
                                Expression::Binary {
                                    op: BinaryOperator::Add,
                                    left: base_lit,
                                    right: c_u32,
                                },
                                Span::UNDEFINED,
                            )
                        }
                        (CbvIdx::Dyn(v_h), CbvIdx::Const(_)) => {
                            let v_mapped = old_to_new[v_h.index()].expect("mapped vec idx");
                            let v_u32 = new_exprs.append(
                                Expression::As {
                                    expr: v_mapped,
                                    kind: ScalarKind::Uint,
                                    convert: Some(4),
                                },
                                Span::UNDEFINED,
                            );
                            let base_w = new_exprs.append(
                                Expression::Binary {
                                    op: BinaryOperator::Multiply,
                                    left: v_u32,
                                    right: const_four.expect("const four"),
                                },
                                Span::UNDEFINED,
                            );
                            if let Some(add_lit) = const_word_lit {
                                new_exprs.append(
                                    Expression::Binary {
                                        op: BinaryOperator::Add,
                                        left: base_w,
                                        right: add_lit,
                                    },
                                    Span::UNDEFINED,
                                )
                            } else {
                                base_w
                            }
                        }
                        (CbvIdx::Dyn(v_h), CbvIdx::Dyn(c_h)) => {
                            let v_mapped = old_to_new[v_h.index()].expect("mapped vec idx");
                            let c_mapped = old_to_new[c_h.index()].expect("mapped comp idx");
                            let v_u32 = new_exprs.append(
                                Expression::As {
                                    expr: v_mapped,
                                    kind: ScalarKind::Uint,
                                    convert: Some(4),
                                },
                                Span::UNDEFINED,
                            );
                            let c_u32 = new_exprs.append(
                                Expression::As {
                                    expr: c_mapped,
                                    kind: ScalarKind::Uint,
                                    convert: Some(4),
                                },
                                Span::UNDEFINED,
                            );
                            let base_w = new_exprs.append(
                                Expression::Binary {
                                    op: BinaryOperator::Multiply,
                                    left: v_u32,
                                    right: const_four.expect("const four"),
                                },
                                Span::UNDEFINED,
                            );
                            let sum = new_exprs.append(
                                Expression::Binary {
                                    op: BinaryOperator::Add,
                                    left: base_w,
                                    right: c_u32,
                                },
                                Span::UNDEFINED,
                            );
                            if let Some(off_lit) = const_word_lit {
                                new_exprs.append(
                                    Expression::Binary {
                                        op: BinaryOperator::Add,
                                        left: sum,
                                        right: off_lit,
                                    },
                                    Span::UNDEFINED,
                                )
                            } else {
                                sum
                            }
                        }
                    };
                    let val = append_guarded_word_load(
                        &mut new_exprs,
                        sbuf_ptr,
                        buf_len,
                        max_idx,
                        zero,
                        word_idx,
                    );
                    extra_emits[old_idx] = Some(Range::new_from_bounds(buf_len, val));
                    old_to_new[old_idx] = Some(val);
                    continue;
                }
                CbvChain::VecPtr { cb, vec_idx } => {
                    let (sbuf, word_offset) =
                        cb_to_sbuf[cb.index()].expect("folded CBV must have target sbuf");
                    // Append all pre-emitted expressions FIRST so all emitted ops stay contiguous.
                    let sbuf_ptr =
                        new_exprs.append(Expression::GlobalVariable(sbuf), Span::UNDEFINED);
                    let zero =
                        new_exprs.append(Expression::Literal(Literal::U32(0)), Span::UNDEFINED);
                    let one =
                        new_exprs.append(Expression::Literal(Literal::U32(1)), Span::UNDEFINED);
                    let (const_four, lane_lits) = match vec_idx {
                        CbvIdx::Const(k) => {
                            let base = word_offset.saturating_add(k.saturating_mul(4));
                            let lits = [
                                new_exprs.append(
                                    Expression::Literal(Literal::U32(base)),
                                    Span::UNDEFINED,
                                ),
                                new_exprs.append(
                                    Expression::Literal(Literal::U32(base.saturating_add(1))),
                                    Span::UNDEFINED,
                                ),
                                new_exprs.append(
                                    Expression::Literal(Literal::U32(base.saturating_add(2))),
                                    Span::UNDEFINED,
                                ),
                                new_exprs.append(
                                    Expression::Literal(Literal::U32(base.saturating_add(3))),
                                    Span::UNDEFINED,
                                ),
                            ];
                            (None, lits)
                        }
                        CbvIdx::Dyn(_) => {
                            let four = new_exprs
                                .append(Expression::Literal(Literal::U32(4)), Span::UNDEFINED);
                            let lits = [
                                if word_offset == 0 {
                                    zero
                                } else {
                                    new_exprs.append(
                                        Expression::Literal(Literal::U32(word_offset)),
                                        Span::UNDEFINED,
                                    )
                                },
                                new_exprs.append(
                                    Expression::Literal(Literal::U32(word_offset.saturating_add(1))),
                                    Span::UNDEFINED,
                                ),
                                new_exprs.append(
                                    Expression::Literal(Literal::U32(word_offset.saturating_add(2))),
                                    Span::UNDEFINED,
                                ),
                                new_exprs.append(
                                    Expression::Literal(Literal::U32(word_offset.saturating_add(3))),
                                    Span::UNDEFINED,
                                ),
                            ];
                            (Some(four), lits)
                        }
                    };

                    let buf_len =
                        new_exprs.append(Expression::ArrayLength(sbuf_ptr), Span::UNDEFINED);
                    let clamped_len = new_exprs.append(
                        Expression::Math {
                            fun: MathFunction::Max,
                            arg: buf_len,
                            arg1: Some(one),
                            arg2: None,
                            arg3: None,
                        },
                        Span::UNDEFINED,
                    );
                    let max_idx = new_exprs.append(
                        Expression::Binary {
                            op: BinaryOperator::Subtract,
                            left: clamped_len,
                            right: one,
                        },
                        Span::UNDEFINED,
                    );
                    let dyn_base = match vec_idx {
                        CbvIdx::Const(_) => None,
                        CbvIdx::Dyn(v_h) => {
                            let v_mapped = old_to_new[v_h.index()].expect("mapped vec idx");
                            let v_u32 = new_exprs.append(
                                Expression::As {
                                    expr: v_mapped,
                                    kind: ScalarKind::Uint,
                                    convert: Some(4),
                                },
                                Span::UNDEFINED,
                            );
                            Some(new_exprs.append(
                                Expression::Binary {
                                    op: BinaryOperator::Multiply,
                                    left: v_u32,
                                    right: const_four.expect("const four"),
                                },
                                Span::UNDEFINED,
                            ))
                        }
                    };
                    let mut comps = Vec::with_capacity(4);
                    for (lane, &lit) in lane_lits.iter().enumerate() {
                        let word_idx = match dyn_base {
                            None => lit,
                            Some(bw) if lane == 0 && word_offset == 0 => bw,
                            Some(bw) => new_exprs.append(
                                Expression::Binary {
                                    op: BinaryOperator::Add,
                                    left: bw,
                                    right: lit,
                                },
                                Span::UNDEFINED,
                            ),
                        };
                        comps.push(append_guarded_word_load(
                            &mut new_exprs,
                            sbuf_ptr,
                            buf_len,
                            max_idx,
                            zero,
                            word_idx,
                        ));
                    }
                    let composed = new_exprs.append(
                        Expression::Compose {
                            ty: vec4_u32_ty,
                            components: comps,
                        },
                        Span::UNDEFINED,
                    );
                    extra_emits[old_idx] = Some(Range::new_from_bounds(buf_len, composed));
                    old_to_new[old_idx] = Some(composed);
                    continue;
                }
                _ => {}
            }
        }

        let mut cloned = expr.clone();
        remap_expr_handles(&mut cloned, &mut |child| {
            old_to_new[child.index()].expect("referenced expression must be mapped")
        });
        let new_h = new_exprs.append(cloned, func.expressions.get_span(old_h));
        old_to_new[old_idx] = Some(new_h);
    }

    let map_h = |h: Handle<Expression>| old_to_new[h.index()].expect("mapped handle");
    let emit_fn = |range: Range<Expression>, out_block: &mut Block, span: Span| {
        let mut run: Option<(Handle<Expression>, Handle<Expression>)> = None;
        let flush = |run: &mut Option<(Handle<Expression>, Handle<Expression>)>,
                     out_block: &mut Block| {
            if let Some((first, last)) = run.take() {
                out_block.push(Statement::Emit(Range::new_from_bounds(first, last)), span);
            }
        };
        for old_h in range {
            if let Some(sub) = extra_emits[old_h.index()].clone() {
                flush(&mut run, out_block);
                out_block.push(Statement::Emit(sub), span);
                continue;
            }
            if let Some(new_h) = old_to_new[old_h.index()] {
                if is_pre_emitted_expr(&new_exprs[new_h]) {
                    continue;
                }
                match run {
                    Some((first, last)) if last.index() + 1 == new_h.index() => {
                        run = Some((first, new_h));
                    }
                    Some(_) => {
                        flush(&mut run, out_block);
                        run = Some((new_h, new_h));
                    }
                    None => {
                        run = Some((new_h, new_h));
                    }
                }
            }
        }
        flush(&mut run, out_block);
    };

    remap_block_with_emit(&mut func.body, &map_h, &emit_fn);

    for (_, lv) in func.local_variables.iter_mut() {
        if let Some(ref mut init) = lv.init {
            *init = map_h(*init);
        }
    }
    if !func.named_expressions.is_empty() {
        let old_named = std::mem::take(&mut func.named_expressions);
        let mut new_named = FastIndexMap::default();
        for (old_h, name) in old_named {
            if let Some(new_h) = old_to_new.get(old_h.index()).copied().flatten() {
                new_named.insert(new_h, name);
            }
        }
        func.named_expressions = new_named;
    }
    func.expressions = new_exprs;
}

/// Fold `Rdna2Cbv` (`struct { data: array<vec4<u32>, N> }`) globals into an existing non-atomic
/// `array<u32>` storage buffer that shares the exact same canonical [`WgslBindingSource`]:
/// * Always folds `var<storage, read> cb: Rdna2Cbv` into `array<u32>` (`-1` storage buffer).
/// * When `uniform_buffers > limits.max_uniform_buffers`, also folds non-`RootConstants`
///   `var<uniform> cb: Rdna2Cbv` into `array<u32>` (`-1` uniform buffer, `0` storage buffers added).
///
/// Returns `(storage_folded, cbv_uniform_merged)`.
fn fold_cbv_into_existing_storage_buffers(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    rt_arena: bool,
    has_mesh_output: bool,
    limits: StageBindingLimits,
) -> (usize, usize) {
    if module.global_variables.len() < 2 || bindings.len() < 2 {
        return (0, 0);
    }
    let known_table_sgprs = KnownTableSgprs::from_bindings(bindings);
    let counts = StageBindingCounts::from_wgsl_bindings(bindings, rt_arena, has_mesh_output);
    let need_uniform_fold = counts.uniform_buffers > limits.max_uniform_buffers
        || counts.storage_buffers > limits.max_storage_buffers;

    let num_globals = module.global_variables.len();
    let mut candidate_targets: Vec<Option<(Handle<GlobalVariable>, usize, usize, bool)>> =
        vec![None; num_globals];
    let mut any_candidate = false;
    {
        let slot_index = SlotIndex::new(bindings);
        // Collect lowest-slot non-atomic dynamic `array<u32>` storage buffer per canonical source.
        let mut sbuf_by_src: BTreeMap<
            WgslBindingSource,
            ((u32, u32), Handle<GlobalVariable>, usize),
        > = BTreeMap::new();
        for (h, var) in module.global_variables.iter() {
            if !matches!(var.space, AddressSpace::Storage { .. }) {
                continue;
            }
            let Some(rb) = var.binding else {
                continue;
            };
            if rb.group == RUNTIME_OWNED_GROUP || !is_runtime_u32_storage_array(module, var.ty) {
                continue;
            }
            let Some(b_idx) = slot_index.get(rb.group, rb.binding) else {
                continue;
            };
            let Some(raw_src) = bindings[b_idx].source else {
                continue;
            };
            let canon = dedup_alias_source(raw_src, &|sgpr| known_table_sgprs.contains(sgpr));
            let slot = (rb.group, rb.binding);
            sbuf_by_src
                .entry(canon)
                .and_modify(|cur| {
                    if slot < cur.0 {
                        *cur = (slot, h, b_idx);
                    }
                })
                .or_insert((slot, h, b_idx));
        }
        if sbuf_by_src.is_empty() {
            return (0, 0);
        }

        for (h, var) in module.global_variables.iter() {
            let Some(rb) = var.binding else {
                continue;
            };
            if rb.group == RUNTIME_OWNED_GROUP
                || is_rdna2_cbv_vec4_u32_struct(module, var.ty).is_none()
            {
                continue;
            }
            let is_uniform = match var.space {
                AddressSpace::Uniform if need_uniform_fold => true,
                AddressSpace::Storage { access } if !access.contains(StorageAccess::STORE) => false,
                _ => continue,
            };
            let Some(b_idx) = slot_index.get(rb.group, rb.binding) else {
                continue;
            };
            let Some(raw_src) = bindings[b_idx].source else {
                continue;
            };
            if is_uniform && matches!(raw_src, WgslBindingSource::RootConstants { .. }) {
                continue;
            }
            let canon = dedup_alias_source(raw_src, &|sgpr| known_table_sgprs.contains(sgpr));
            if let Some(&(_, target_sbuf, target_bidx)) = sbuf_by_src.get(&canon)
                && target_sbuf != h
            {
                candidate_targets[h.index()] = Some((target_sbuf, target_bidx, b_idx, is_uniform));
                any_candidate = true;
            }
        }
    }
    if !any_candidate {
        return (0, 0);
    }

    let candidate_bits: Vec<bool> = candidate_targets.iter().map(Option::is_some).collect();
    let mut disqualified = vec![false; num_globals];
    for ep in &module.entry_points {
        let _ = classify_cbv_chains_in_function(&ep.function, &candidate_bits, &mut disqualified);
    }
    for (_, func) in module.functions.iter() {
        let _ = classify_cbv_chains_in_function(func, &candidate_bits, &mut disqualified);
    }

    let mut cb_to_sbuf: Vec<Option<(Handle<GlobalVariable>, u32)>> = vec![None; num_globals];
    let mut actions: Vec<GlobalAction> = Vec::new();
    let mut storage_folded = 0usize;
    let mut uniform_merged = 0usize;

    for (idx, target) in candidate_targets.into_iter().enumerate() {
        let Some((sbuf_h, target_bidx, src_bidx, is_uniform)) = target else {
            continue;
        };
        if disqualified[idx] {
            continue;
        }
        if actions.is_empty() {
            actions.resize(num_globals, GlobalAction::Keep);
        }
        let src = bindings[src_bidx].source;
        merge_lane_max_count(&mut bindings[target_bidx].source, src);
        cb_to_sbuf[idx] = Some((sbuf_h, 0));
        actions[idx] = GlobalAction::Prune;
        if is_uniform {
            uniform_merged += 1;
        } else {
            storage_folded += 1;
        }
    }

    if storage_folded == 0 && uniform_merged == 0 {
        return (0, 0);
    }

    let vec4_u32_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Vector {
                size: VectorSize::Quad,
                scalar: Scalar::U32,
            },
        },
        Span::UNDEFINED,
    );

    for ep in &mut module.entry_points {
        rewrite_folded_cbvs_in_function(&mut ep.function, &cb_to_sbuf, vec4_u32_ty);
    }
    for (_, func) in module.functions.iter_mut() {
        rewrite_folded_cbvs_in_function(func, &cb_to_sbuf, vec4_u32_ty);
    }

    rebuild_globals_with_remap(module, &actions);
    sync_bindings_with_module(module, bindings);

    (storage_folded, uniform_merged)
}

/// Fold `Rdna2Cbv` bindings across `AddressSpace::Uniform` and `AddressSpace::Storage(LOAD)` when
/// both share the exact same canonical alias source:
/// * When `uniform_buffers > limits.max_uniform_buffers`, folds non-`RootConstants`
///   `var<uniform> Rdna2Cbv` into an existing `var<storage, read> Rdna2Cbv` (`-1` UB, `0` SB).
/// * When `storage_buffers > limits.max_storage_buffers`, folds `var<storage, read> Rdna2Cbv`
///   (`vec4_count <= 4096`) into an existing `var<uniform> Rdna2Cbv` (`-1` SB, `0` UB).
///
/// Returns `(storage_folded, uniform_merged)`.
fn fold_same_source_cbv_across_address_spaces(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    rt_arena: bool,
    has_mesh_output: bool,
    limits: StageBindingLimits,
) -> (usize, usize) {
    if module.global_variables.len() < 2 || bindings.len() < 2 {
        return (0, 0);
    }
    let counts = StageBindingCounts::from_wgsl_bindings(bindings, rt_arena, has_mesh_output);
    let over_ub = counts.uniform_buffers > limits.max_uniform_buffers;
    let over_sb = counts.storage_buffers > limits.max_storage_buffers;
    if !over_ub && !over_sb {
        return (0, 0);
    }
    if module_has_local_pointer_in_space(module, |s| {
        s == AddressSpace::Uniform || matches!(s, AddressSpace::Storage { .. })
    }) {
        return (0, 0);
    }

    let known_table_sgprs = KnownTableSgprs::from_bindings(bindings);
    let call_args = collect_call_arg_globals(module);
    let slot_index = SlotIndex::new(bindings);

    let mut uniform_by_src: BTreeMap<
        WgslBindingSource,
        ((u32, u32), Handle<GlobalVariable>, usize, u32, Handle<Type>),
    > = BTreeMap::new();
    let mut storage_by_src: BTreeMap<
        WgslBindingSource,
        ((u32, u32), Handle<GlobalVariable>, usize, u32, Handle<Type>),
    > = BTreeMap::new();

    for (h, var) in module.global_variables.iter() {
        let Some(rb) = var.binding else {
            continue;
        };
        if rb.group == RUNTIME_OWNED_GROUP || call_args[h.index()] {
            continue;
        }
        let Some(cnt) = is_rdna2_cbv_vec4_u32_struct(module, var.ty) else {
            continue;
        };
        let Some(b_idx) = slot_index.get(rb.group, rb.binding) else {
            continue;
        };
        let Some(raw_src) = bindings[b_idx].source else {
            continue;
        };
        let canon = dedup_alias_source(raw_src, &|sgpr| known_table_sgprs.contains(sgpr));
        let slot = (rb.group, rb.binding);
        match var.space {
            AddressSpace::Uniform if bindings[b_idx].kind == "uniform" => {
                uniform_by_src
                    .entry(canon)
                    .and_modify(|cur| {
                        if slot < cur.0 {
                            *cur = (slot, h, b_idx, cnt, var.ty);
                        }
                    })
                    .or_insert((slot, h, b_idx, cnt, var.ty));
            }
            AddressSpace::Storage { access }
                if access == StorageAccess::LOAD && bindings[b_idx].kind == "read-only-storage" =>
            {
                storage_by_src
                    .entry(canon)
                    .and_modify(|cur| {
                        if slot < cur.0 {
                            *cur = (slot, h, b_idx, cnt, var.ty);
                        }
                    })
                    .or_insert((slot, h, b_idx, cnt, var.ty));
            }
            _ => {}
        }
    }

    if uniform_by_src.is_empty() || storage_by_src.is_empty() {
        return (0, 0);
    }

    let num_globals = module.global_variables.len();
    let mut actions: Vec<GlobalAction> = Vec::new();
    let mut storage_folded = 0usize;
    let mut uniform_merged = 0usize;
    let mut rem_ub = counts.uniform_buffers;
    let mut rem_sb = counts.storage_buffers;

    for (src, &(_, u_h, u_bidx, u_cnt, u_ty)) in &uniform_by_src {
        let Some(&(_, s_h, s_bidx, s_cnt, s_ty)) = storage_by_src.get(src) else {
            continue;
        };
        if u_h == s_h {
            continue;
        }
        // Prefer reducing whichever resource class is over limit.
        if rem_ub > limits.max_uniform_buffers
            && !matches!(bindings[u_bidx].source, Some(WgslBindingSource::RootConstants { .. }))
        {
            if actions.is_empty() {
                actions.resize(num_globals, GlobalAction::Keep);
            }
            if u_cnt > s_cnt {
                module.global_variables[s_h].ty = u_ty;
            }
            let u_src = bindings[u_bidx].source;
            merge_lane_max_count(&mut bindings[s_bidx].source, u_src);
            actions[u_h.index()] = GlobalAction::Redirect(s_h);
            uniform_merged += 1;
            rem_ub -= 1;
        } else if rem_sb > limits.max_storage_buffers && s_cnt > 0 && s_cnt <= 4096 {
            if actions.is_empty() {
                actions.resize(num_globals, GlobalAction::Keep);
            }
            if s_cnt > u_cnt {
                module.global_variables[u_h].ty = s_ty;
                bindings[u_bidx].min_binding_size_bytes = Some(s_cnt * 16);
                bindings[u_bidx].highest_vec4_offset = Some(s_cnt - 1);
            }
            let s_src = bindings[s_bidx].source;
            merge_lane_max_count(&mut bindings[u_bidx].source, s_src);
            actions[s_h.index()] = GlobalAction::Redirect(u_h);
            storage_folded += 1;
            rem_sb -= 1;
        }
    }

    if storage_folded > 0 || uniform_merged > 0 {
        rebuild_globals_with_remap(module, &actions);
        sync_bindings_with_module(module, bindings);
    }

    (storage_folded, uniform_merged)
}

/// Rewrite `Access` / `AccessIndex` expressions targeting read-only `array<u32>` storage globals
/// listed in `sbuf_to_base` (`Some((base_global, word_offset))`) to index `base_global` with
/// `+ word_offset` added.
fn rewrite_offset_u32_sbufs_in_function(
    func: &mut Function,
    sbuf_to_base: &[Option<(Handle<GlobalVariable>, u32)>],
) {
    let mut has_any = false;
    for (_, expr) in func.expressions.iter() {
        if let Expression::GlobalVariable(g) = *expr
            && sbuf_to_base.get(g.index()).copied().flatten().is_some()
        {
            has_any = true;
            break;
        }
    }
    if !has_any {
        return;
    }

    let old_len = func.expressions.len();
    let mut new_exprs: Arena<Expression> = Arena::new();
    let mut old_to_new: Vec<Option<Handle<Expression>>> = vec![None; old_len];
    let mut extra_emits: Vec<Option<Range<Expression>>> = vec![None; old_len];
    let mut ptr_source: Vec<Option<(Handle<GlobalVariable>, u32)>> = vec![None; old_len];

    for (old_h, expr) in func.expressions.iter() {
        let old_idx = old_h.index();
        if let Expression::GlobalVariable(g) = *expr
            && let Some((base_g, word_offset)) = sbuf_to_base.get(g.index()).copied().flatten()
        {
            let new_g = new_exprs.append(
                Expression::GlobalVariable(base_g),
                func.expressions.get_span(old_h),
            );
            old_to_new[old_idx] = Some(new_g);
            ptr_source[old_idx] = Some((base_g, word_offset));
            continue;
        }
        match *expr {
            Expression::AccessIndex { base, index }
                if ptr_source[base.index()].is_some() =>
            {
                let (_, word_offset) = ptr_source[base.index()].expect("mapped sbuf ptr");
                let new_base = old_to_new[base.index()].expect("mapped base");
                let new_h = new_exprs.append(
                    Expression::AccessIndex {
                        base: new_base,
                        index: index.saturating_add(word_offset),
                    },
                    func.expressions.get_span(old_h),
                );
                old_to_new[old_idx] = Some(new_h);
                continue;
            }
            Expression::Access { base, index }
                if ptr_source[base.index()].is_some() =>
            {
                let (_, word_offset) = ptr_source[base.index()].expect("mapped sbuf ptr");
                let new_base = old_to_new[base.index()].expect("mapped base");
                let new_idx_raw = old_to_new[index.index()].expect("mapped index");
                if word_offset == 0 {
                    let new_h = new_exprs.append(
                        Expression::Access {
                            base: new_base,
                            index: new_idx_raw,
                        },
                        func.expressions.get_span(old_h),
                    );
                    old_to_new[old_idx] = Some(new_h);
                    continue;
                }
                let off_lit = new_exprs.append(
                    Expression::Literal(Literal::U32(word_offset)),
                    Span::UNDEFINED,
                );
                let idx_u32 = new_exprs.append(
                    Expression::As {
                        expr: new_idx_raw,
                        kind: ScalarKind::Uint,
                        convert: Some(4),
                    },
                    Span::UNDEFINED,
                );
                let shifted_idx = new_exprs.append(
                    Expression::Binary {
                        op: BinaryOperator::Add,
                        left: idx_u32,
                        right: off_lit,
                    },
                    Span::UNDEFINED,
                );
                let access = new_exprs.append(
                    Expression::Access {
                        base: new_base,
                        index: shifted_idx,
                    },
                    func.expressions.get_span(old_h),
                );
                extra_emits[old_idx] = Some(Range::new_from_bounds(idx_u32, access));
                old_to_new[old_idx] = Some(access);
                continue;
            }
            _ => {}
        }

        let mut cloned = expr.clone();
        remap_expr_handles(&mut cloned, &mut |child| {
            old_to_new[child.index()].expect("referenced expression must be mapped")
        });
        let new_h = new_exprs.append(cloned, func.expressions.get_span(old_h));
        old_to_new[old_idx] = Some(new_h);
    }

    let map_h = |h: Handle<Expression>| old_to_new[h.index()].expect("mapped handle");
    let emit_fn = |range: Range<Expression>, out_block: &mut Block, span: Span| {
        let mut run: Option<(Handle<Expression>, Handle<Expression>)> = None;
        let flush = |run: &mut Option<(Handle<Expression>, Handle<Expression>)>,
                     out_block: &mut Block| {
            if let Some((first, last)) = run.take() {
                out_block.push(Statement::Emit(Range::new_from_bounds(first, last)), span);
            }
        };
        for old_h in range {
            if let Some(sub) = extra_emits[old_h.index()].clone() {
                flush(&mut run, out_block);
                out_block.push(Statement::Emit(sub), span);
                continue;
            }
            if let Some(new_h) = old_to_new[old_h.index()] {
                if is_pre_emitted_expr(&new_exprs[new_h]) {
                    continue;
                }
                match run {
                    Some((first, last)) if last.index() + 1 == new_h.index() => {
                        run = Some((first, new_h));
                    }
                    Some(_) => {
                        flush(&mut run, out_block);
                        run = Some((new_h, new_h));
                    }
                    None => {
                        run = Some((new_h, new_h));
                    }
                }
            }
        }
        flush(&mut run, out_block);
    };

    remap_block_with_emit(&mut func.body, &map_h, &emit_fn);

    for (_, lv) in func.local_variables.iter_mut() {
        if let Some(ref mut init) = lv.init {
            *init = map_h(*init);
        }
    }
    if !func.named_expressions.is_empty() {
        let old_named = std::mem::take(&mut func.named_expressions);
        let mut new_named = FastIndexMap::default();
        for (old_h, name) in old_named {
            if let Some(new_h) = old_to_new.get(old_h.index()).copied().flatten() {
                new_named.insert(new_h, name);
            }
        }
        func.named_expressions = new_named;
    }
    func.expressions = new_exprs;
}

/// Losslessly coalesce read-only storage buffer bindings (`dup_slot`) into a target `array<u32>`
/// storage buffer (`base_slot`) with constant `word_offset` addition (`dup[i] -> base[i + offset]`,
/// `dup.data[v].c -> base[v * 4 + c + offset]`).
///
/// Each entry in `merges` is `(dup_slot, base_slot, word_offset)`. Only coalesces read-only,
/// non-runtime-owned globals that are not passed as pointer `Call` arguments (and for `array<u32>`
/// sources, do not depend on `arrayLength`). Prunes every coalesced global from `module` and
/// `bindings`.
///
/// Returns the number of coalesced storage buffer bindings.
pub fn coalesce_readonly_storage_buffers_with_offsets(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    merges: &[((u32, u32), (u32, u32), u32)],
) -> usize {
    if merges.is_empty() || module.global_variables.len() < 2 {
        return 0;
    }
    let num_globals = module.global_variables.len();
    let call_args = collect_call_arg_globals(module);
    let array_len_globals = collect_array_length_globals(module);

    let mut handle_by_slot: BTreeMap<(u32, u32), Handle<GlobalVariable>> = BTreeMap::new();
    for (h, var) in module.global_variables.iter() {
        if let Some(rb) = var.binding {
            handle_by_slot.insert((rb.group, rb.binding), h);
        }
    }

    let mut cbv_targets: Vec<Option<(Handle<GlobalVariable>, u32)>> = vec![None; num_globals];
    let mut u32_targets: Vec<Option<(Handle<GlobalVariable>, u32)>> = vec![None; num_globals];
    let mut any_cbv = false;
    let mut any_u32 = false;

    for &(dup_slot, base_slot, word_offset) in merges {
        if dup_slot == base_slot
            || dup_slot.0 == RUNTIME_OWNED_GROUP
            || base_slot.0 == RUNTIME_OWNED_GROUP
        {
            continue;
        }
        let (Some(&dup_h), Some(&base_h)) = (
            handle_by_slot.get(&dup_slot),
            handle_by_slot.get(&base_slot),
        ) else {
            continue;
        };
        if dup_h == base_h || call_args[dup_h.index()] {
            continue;
        }
        let base_var = &module.global_variables[base_h];
        if !matches!(base_var.space, AddressSpace::Storage { .. })
            || !is_runtime_u32_storage_array(module, base_var.ty)
        {
            continue;
        }
        let dup_var = &module.global_variables[dup_h];
        if !matches!(
            dup_var.space,
            AddressSpace::Storage { access } if access == StorageAccess::LOAD
        ) {
            continue;
        }
        if is_rdna2_cbv_vec4_u32_struct(module, dup_var.ty).is_some() {
            cbv_targets[dup_h.index()] = Some((base_h, word_offset));
            any_cbv = true;
        } else if is_runtime_u32_storage_array(module, dup_var.ty)
            && !array_len_globals[dup_h.index()]
        {
            u32_targets[dup_h.index()] = Some((base_h, word_offset));
            any_u32 = true;
        }
    }

    if !any_cbv && !any_u32 {
        return 0;
    }

    // Disqualify any Rdna2Cbv candidate used in an unsupported pointer form.
    if any_cbv {
        let cand_bits: Vec<bool> = cbv_targets.iter().map(Option::is_some).collect();
        let mut disq = vec![false; num_globals];
        for ep in &module.entry_points {
            let _ = classify_cbv_chains_in_function(&ep.function, &cand_bits, &mut disq);
        }
        for (_, func) in module.functions.iter() {
            let _ = classify_cbv_chains_in_function(func, &cand_bits, &mut disq);
        }
        any_cbv = false;
        for (i, slot) in cbv_targets.iter_mut().enumerate() {
            if disq[i] {
                *slot = None;
            } else if slot.is_some() {
                any_cbv = true;
            }
        }
    }

    // Disqualify any `array<u32>` candidate whose pointer is used outside `Access`/`AccessIndex` -> `Load`.
    if any_u32 {
        let mut disq = vec![false; num_globals];
        let check_fn = |func: &Function, disq: &mut [bool]| {
            let mut is_cand_ptr: Vec<Option<Handle<GlobalVariable>>> =
                vec![None; func.expressions.len()];
            for (h, expr) in func.expressions.iter() {
                match *expr {
                    Expression::GlobalVariable(g) if u32_targets[g.index()].is_some() => {
                        is_cand_ptr[h.index()] = Some(g);
                    }
                    Expression::Access { base, index } => {
                        if let Some(g) = is_cand_ptr[index.index()] {
                            disq[g.index()] = true;
                        }
                        if is_cand_ptr[base.index()].is_some() {
                            // Element pointer; only `Load` may consume it.
                        }
                    }
                    Expression::AccessIndex { .. } => {}
                    _ => {
                        let mut tmp = expr.clone();
                        remap_expr_handles(&mut tmp, &mut |c| {
                            if let Some(g) = is_cand_ptr[c.index()] {
                                disq[g.index()] = true;
                            }
                            c
                        });
                    }
                }
            }
        };
        for ep in &module.entry_points {
            check_fn(&ep.function, &mut disq);
        }
        for (_, func) in module.functions.iter() {
            check_fn(func, &mut disq);
        }
        any_u32 = false;
        for (i, slot) in u32_targets.iter_mut().enumerate() {
            if disq[i] {
                *slot = None;
            } else if slot.is_some() {
                any_u32 = true;
            }
        }
    }

    if !any_cbv && !any_u32 {
        return 0;
    }

    let mut actions = vec![GlobalAction::Keep; num_globals];
    let mut coalesced = 0usize;
    for i in 0..num_globals {
        if cbv_targets[i].is_some() || u32_targets[i].is_some() {
            actions[i] = GlobalAction::Prune;
            coalesced += 1;
        }
    }
    if coalesced == 0 {
        return 0;
    }

    if any_cbv {
        let vec4_u32_ty = module.types.insert(
            Type {
                name: None,
                inner: TypeInner::Vector {
                    size: VectorSize::Quad,
                    scalar: Scalar::U32,
                },
            },
            Span::UNDEFINED,
        );
        for ep in &mut module.entry_points {
            rewrite_folded_cbvs_in_function(&mut ep.function, &cbv_targets, vec4_u32_ty);
        }
        for (_, func) in module.functions.iter_mut() {
            rewrite_folded_cbvs_in_function(func, &cbv_targets, vec4_u32_ty);
        }
    }
    if any_u32 {
        for ep in &mut module.entry_points {
            rewrite_offset_u32_sbufs_in_function(&mut ep.function, &u32_targets);
        }
        for (_, func) in module.functions.iter_mut() {
            rewrite_offset_u32_sbufs_in_function(func, &u32_targets);
        }
    }

    rebuild_globals_with_remap(module, &actions);
    sync_bindings_with_module(module, bindings);
    coalesced
}

/// When `storage_buffers > limits.max_storage_buffers`, coalesce multiple read-only storage CBVs
/// sourced from the same contiguous `RootConstants` user-data block (`user_sgpr` offsets) into
/// the lowest-SGPR `array<u32>` storage buffer with `+ (sgpr - base_sgpr)` word-offset addition.
fn coalesce_root_constant_readonly_storage_buffers(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    rt_arena: bool,
    has_mesh_output: bool,
    limits: StageBindingLimits,
) -> usize {
    let counts = StageBindingCounts::from_wgsl_bindings(bindings, rt_arena, has_mesh_output);
    if counts.storage_buffers <= limits.max_storage_buffers {
        return 0;
    }
    let slot_index = SlotIndex::new(bindings);
    let mut rc_sbufs: Vec<(u32, (u32, u32), bool)> = Vec::new();
    for (_, var) in module.global_variables.iter() {
        let AddressSpace::Storage { access } = var.space else {
            continue;
        };
        if access != StorageAccess::LOAD {
            continue;
        }
        let Some(rb) = var.binding else {
            continue;
        };
        if rb.group == RUNTIME_OWNED_GROUP {
            continue;
        }
        let Some(b_idx) = slot_index.get(rb.group, rb.binding) else {
            continue;
        };
        let Some(WgslBindingSource::RootConstants { user_sgpr }) = bindings[b_idx].source else {
            continue;
        };
        let is_u32_arr = is_runtime_u32_storage_array(module, var.ty);
        let is_cbv = is_rdna2_cbv_vec4_u32_struct(module, var.ty).is_some();
        if is_u32_arr || is_cbv {
            rc_sbufs.push((user_sgpr, (rb.group, rb.binding), is_u32_arr));
        }
    }
    if rc_sbufs.len() < 2 {
        return 0;
    }
    // Sort by ascending `(user_sgpr, slot)` preferring an existing `array<u32>` base at the
    // lowest `user_sgpr`.
    rc_sbufs.sort_unstable_by_key(|&(sgpr, slot, is_arr)| (sgpr, !is_arr, slot));
    let (base_sgpr, base_slot, base_is_arr) = rc_sbufs[0];
    if !base_is_arr {
        // Convert the lowest-SGPR `Rdna2Cbv` base in place to `array<u32>` so all subsequent
        // constant-offset `RootConstants` CBVs can coalesce into it with `+ (sgpr - base_sgpr)`.
        let base_h = module
            .global_variables
            .iter()
            .find_map(|(h, v)| (v.binding.map(|rb| (rb.group, rb.binding)) == Some(base_slot)).then_some(h));
        let Some(base_h) = base_h else {
            return 0;
        };
        let num_globals = module.global_variables.len();
        let mut cand_bits = vec![false; num_globals];
        cand_bits[base_h.index()] = true;
        let mut disq = vec![false; num_globals];
        for ep in &module.entry_points {
            let _ = classify_cbv_chains_in_function(&ep.function, &cand_bits, &mut disq);
        }
        for (_, func) in module.functions.iter() {
            let _ = classify_cbv_chains_in_function(func, &cand_bits, &mut disq);
        }
        if disq[base_h.index()] {
            return 0;
        }
        let u32_ty = module.types.insert(
            Type {
                name: None,
                inner: TypeInner::Scalar(Scalar::U32),
            },
            Span::UNDEFINED,
        );
        let arr_u32_ty = module.types.insert(
            Type {
                name: None,
                inner: TypeInner::Array {
                    base: u32_ty,
                    size: ArraySize::Dynamic,
                    stride: 4,
                },
            },
            Span::UNDEFINED,
        );
        let vec4_u32_ty = module.types.insert(
            Type {
                name: None,
                inner: TypeInner::Vector {
                    size: VectorSize::Quad,
                    scalar: Scalar::U32,
                },
            },
            Span::UNDEFINED,
        );
        let mut base_self: Vec<Option<(Handle<GlobalVariable>, u32)>> = vec![None; num_globals];
        base_self[base_h.index()] = Some((base_h, 0));
        module.global_variables[base_h].ty = arr_u32_ty;
        for ep in &mut module.entry_points {
            rewrite_folded_cbvs_in_function(&mut ep.function, &base_self, vec4_u32_ty);
        }
        for (_, func) in module.functions.iter_mut() {
            rewrite_folded_cbvs_in_function(func, &base_self, vec4_u32_ty);
        }
    }
    let mut merges = Vec::new();
    for &(sgpr, slot, _) in &rc_sbufs[1..] {
        if let Some(word_off) = sgpr.checked_sub(base_sgpr) {
            merges.push((slot, base_slot, word_off));
        }
    }
    coalesce_readonly_storage_buffers_with_offsets(module, bindings, &merges)
}

fn trace_root_global_in_func(
    func: &Function,
    mut expr: Handle<Expression>,
) -> Option<Handle<GlobalVariable>> {
    for _ in 0..64 {
        let Ok(e) = func.expressions.try_get(expr) else {
            return None;
        };
        match *e {
            Expression::GlobalVariable(g) => return Some(g),
            Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => {
                expr = base;
            }
            _ => return None,
        }
    }
    None
}

/// Returns `true` iff any `LocalVariable` in `module` has a pointer type in `check_space`.
/// (Function pointer arguments are checked per-global via [`collect_call_arg_globals`] so a helper
/// taking `ptr<uniform, ...>` for one binding never blocks promoting unrelated bindings.)
fn module_has_local_pointer_in_space(
    module: &Module,
    check_space: impl Fn(AddressSpace) -> bool,
) -> bool {
    let type_uses_space = |ty: Handle<Type>| -> bool {
        if ty.index() >= module.types.len() {
            return false;
        }
        match module.types[ty].inner {
            TypeInner::Pointer { space, .. } | TypeInner::ValuePointer { space, .. } => {
                check_space(space)
            }
            _ => false,
        }
    };
    for (_, func) in module.functions.iter() {
        if func
            .local_variables
            .iter()
            .any(|(_, lv)| type_uses_space(lv.ty))
        {
            return true;
        }
    }
    for ep in &module.entry_points {
        if ep
            .function
            .local_variables
            .iter()
            .any(|(_, lv)| type_uses_space(lv.ty))
        {
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Transitive dead-read / dead-expression / dead-local-store pruning
// ---------------------------------------------------------------------------

#[inline]
fn visit_expr_children_bp(expr: &Expression, mut f: impl FnMut(Handle<Expression>)) {
    match expr {
        Expression::Access { base, index } => {
            f(*base);
            f(*index);
        }
        Expression::AccessIndex { base, .. }
        | Expression::Splat { value: base, .. }
        | Expression::Swizzle { vector: base, .. }
        | Expression::Load { pointer: base }
        | Expression::Unary { expr: base, .. }
        | Expression::As { expr: base, .. }
        | Expression::Derivative { expr: base, .. }
        | Expression::Relational { argument: base, .. }
        | Expression::ArrayLength(base)
        | Expression::RayQueryGetIntersection { query: base, .. }
        | Expression::RayQueryVertexPositions { query: base, .. } => {
            f(*base);
        }
        Expression::Compose { components, .. } => {
            for &c in components {
                f(c);
            }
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
            f(*image);
            f(*sampler);
            f(*coordinate);
            if let Some(a) = *array_index {
                f(a);
            }
            if let Some(o) = *offset {
                f(o);
            }
            match *level {
                naga::SampleLevel::Exact(e) | naga::SampleLevel::Bias(e) => f(e),
                naga::SampleLevel::Gradient { x, y } => {
                    f(x);
                    f(y);
                }
                naga::SampleLevel::Auto | naga::SampleLevel::Zero => {}
            }
            if let Some(d) = *depth_ref {
                f(d);
            }
        }
        Expression::ImageLoad {
            image,
            coordinate,
            array_index,
            sample,
            level,
        } => {
            f(*image);
            f(*coordinate);
            if let Some(a) = *array_index {
                f(a);
            }
            if let Some(s) = *sample {
                f(s);
            }
            if let Some(l) = *level {
                f(l);
            }
        }
        Expression::ImageQuery { image, query } => {
            f(*image);
            if let naga::ImageQuery::Size { level: Some(l) } = *query {
                f(l);
            }
        }
        Expression::Binary { left, right, .. } => {
            f(*left);
            f(*right);
        }
        Expression::Select {
            condition,
            accept,
            reject,
        } => {
            f(*condition);
            f(*accept);
            f(*reject);
        }
        Expression::Math {
            arg,
            arg1,
            arg2,
            arg3,
            ..
        } => {
            f(*arg);
            if let Some(a1) = *arg1 {
                f(a1);
            }
            if let Some(a2) = *arg2 {
                f(a2);
            }
            if let Some(a3) = *arg3 {
                f(a3);
            }
        }
        Expression::CooperativeLoad { data, .. } => {
            f(data.pointer);
            f(data.stride);
        }
        Expression::CooperativeMultiplyAdd { a, b, c } => {
            f(*a);
            f(*b);
            f(*c);
        }
        Expression::Literal(_)
        | Expression::Constant(_)
        | Expression::Override(_)
        | Expression::ZeroValue(_)
        | Expression::FunctionArgument(_)
        | Expression::LocalVariable(_)
        | Expression::GlobalVariable(_)
        | Expression::CallResult(_)
        | Expression::AtomicResult { .. }
        | Expression::WorkGroupUniformLoadResult { .. }
        | Expression::SubgroupBallotResult
        | Expression::SubgroupOperationResult { .. }
        | Expression::RayQueryProceedResult => {}
    }
}

fn compute_local_origins_bp(func: &Function) -> Vec<Option<Handle<LocalVariable>>> {
    let mut origins: Vec<Option<Handle<LocalVariable>>> = vec![None; func.expressions.len()];
    for (h, expr) in func.expressions.iter() {
        match *expr {
            Expression::LocalVariable(lv) => origins[h.index()] = Some(lv),
            Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => {
                origins[h.index()] = origins[base.index()];
            }
            _ => {}
        }
    }
    origins
}

fn compute_escaped_locals_bp(
    func: &Function,
    local_origins: &[Option<Handle<LocalVariable>>],
) -> Vec<bool> {
    let mut escaped = vec![false; func.local_variables.len()];
    let mark = |h: Handle<Expression>, escaped: &mut [bool]| {
        if let Some(lv) = local_origins.get(h.index()).copied().flatten() {
            escaped[lv.index()] = true;
        }
    };
    for (_, expr) in func.expressions.iter() {
        match *expr {
            Expression::Access { index, .. } => mark(index, &mut escaped),
            Expression::AccessIndex { .. } | Expression::Load { .. } => {}
            _ => visit_expr_children_bp(expr, |c| mark(c, &mut escaped)),
        }
    }
    fn scan_block(
        block: &Block,
        local_origins: &[Option<Handle<LocalVariable>>],
        escaped: &mut [bool],
    ) {
        let mark = |h: Handle<Expression>, escaped: &mut [bool]| {
            if let Some(lv) = local_origins.get(h.index()).copied().flatten() {
                escaped[lv.index()] = true;
            }
        };
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(_)
                | Statement::Break
                | Statement::Continue
                | Statement::Kill
                | Statement::ControlBarrier(_)
                | Statement::MemoryBarrier(_) => {}
                Statement::Block(inner) => scan_block(inner, local_origins, escaped),
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    mark(*condition, escaped);
                    scan_block(accept, local_origins, escaped);
                    scan_block(reject, local_origins, escaped);
                }
                Statement::Switch { selector, cases } => {
                    mark(*selector, escaped);
                    for c in cases {
                        scan_block(&c.body, local_origins, escaped);
                    }
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    if let Some(c) = break_if {
                        mark(*c, escaped);
                    }
                    scan_block(body, local_origins, escaped);
                    scan_block(continuing, local_origins, escaped);
                }
                Statement::Return { value } => {
                    if let Some(v) = value {
                        mark(*v, escaped);
                    }
                }
                Statement::Store { value, .. } => mark(*value, escaped),
                Statement::ImageStore {
                    image,
                    coordinate,
                    array_index,
                    value,
                } => {
                    mark(*image, escaped);
                    mark(*coordinate, escaped);
                    if let Some(a) = array_index {
                        mark(*a, escaped);
                    }
                    mark(*value, escaped);
                }
                Statement::ImageAtomic {
                    image,
                    coordinate,
                    array_index,
                    fun,
                    value,
                } => {
                    mark(*image, escaped);
                    mark(*coordinate, escaped);
                    if let Some(a) = array_index {
                        mark(*a, escaped);
                    }
                    if let naga::AtomicFunction::Exchange { compare: Some(c) } = fun {
                        mark(*c, escaped);
                    }
                    mark(*value, escaped);
                }
                Statement::Atomic {
                    pointer,
                    fun,
                    value,
                    ..
                } => {
                    mark(*pointer, escaped);
                    if let naga::AtomicFunction::Exchange { compare: Some(c) } = fun {
                        mark(*c, escaped);
                    }
                    mark(*value, escaped);
                }
                Statement::WorkGroupUniformLoad { pointer, .. } => mark(*pointer, escaped),
                Statement::Call { arguments, .. } => {
                    for &arg in arguments {
                        mark(arg, escaped);
                    }
                }
                Statement::RayQuery { query, fun } => {
                    mark(*query, escaped);
                    match fun {
                        naga::RayQueryFunction::Initialize {
                            acceleration_structure,
                            descriptor,
                        } => {
                            mark(*acceleration_structure, escaped);
                            mark(*descriptor, escaped);
                        }
                        naga::RayQueryFunction::GenerateIntersection { hit_t } => {
                            mark(*hit_t, escaped);
                        }
                        naga::RayQueryFunction::Proceed { .. }
                        | naga::RayQueryFunction::ConfirmIntersection
                        | naga::RayQueryFunction::Terminate => {}
                    }
                }
                Statement::SubgroupBallot { predicate, .. } => {
                    if let Some(p) = predicate {
                        mark(*p, escaped);
                    }
                }
                Statement::SubgroupCollectiveOperation { argument, .. } => {
                    mark(*argument, escaped);
                }
                Statement::SubgroupGather { mode, argument, .. } => {
                    mark(*argument, escaped);
                    match mode {
                        naga::GatherMode::Broadcast(idx)
                        | naga::GatherMode::Shuffle(idx)
                        | naga::GatherMode::ShuffleDown(idx)
                        | naga::GatherMode::ShuffleUp(idx)
                        | naga::GatherMode::ShuffleXor(idx)
                        | naga::GatherMode::QuadBroadcast(idx) => mark(*idx, escaped),
                        naga::GatherMode::BroadcastFirst | naga::GatherMode::QuadSwap(_) => {}
                    }
                }
                Statement::CooperativeStore { target, data } => {
                    mark(*target, escaped);
                    mark(data.pointer, escaped);
                    mark(data.stride, escaped);
                }
                Statement::RayPipelineFunction(naga::RayPipelineFunction::TraceRay {
                    acceleration_structure,
                    descriptor,
                    payload,
                }) => {
                    mark(*acceleration_structure, escaped);
                    mark(*descriptor, escaped);
                    mark(*payload, escaped);
                }
            }
        }
    }
    scan_block(&func.body, local_origins, &mut escaped);
    escaped
}

/// Returns `true` iff `module` has at least one observable output or side effect in any entry
/// point (returned value, non-local memory store, image store, atomic, helper call, `discard`,
/// barrier-synchronized load, subgroup op, or ray query). Synthetic store-less unit shaders with
/// zero outputs return `false` so their diagnostic bindings stay intact.
fn module_has_observable_output(module: &Module) -> bool {
    fn block_has_effect(block: &Block, local_origins: &[Option<Handle<LocalVariable>>]) -> bool {
        for stmt in block.iter() {
            match stmt {
                Statement::Return { value: Some(_) }
                | Statement::ImageStore { .. }
                | Statement::ImageAtomic { .. }
                | Statement::Atomic { .. }
                | Statement::WorkGroupUniformLoad { .. }
                | Statement::Call { .. }
                | Statement::Kill
                | Statement::RayQuery { .. }
                | Statement::SubgroupBallot { .. }
                | Statement::SubgroupCollectiveOperation { .. }
                | Statement::SubgroupGather { .. }
                | Statement::CooperativeStore { .. }
                | Statement::RayPipelineFunction(_) => return true,
                Statement::Store { pointer, .. } => {
                    if local_origins
                        .get(pointer.index())
                        .copied()
                        .flatten()
                        .is_none()
                    {
                        return true;
                    }
                }
                Statement::Block(inner) => {
                    if block_has_effect(inner, local_origins) {
                        return true;
                    }
                }
                Statement::If { accept, reject, .. } => {
                    if block_has_effect(accept, local_origins)
                        || block_has_effect(reject, local_origins)
                    {
                        return true;
                    }
                }
                Statement::Switch { cases, .. } => {
                    if cases
                        .iter()
                        .any(|c| block_has_effect(&c.body, local_origins))
                    {
                        return true;
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    if block_has_effect(body, local_origins)
                        || block_has_effect(continuing, local_origins)
                    {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }
    for ep in &module.entry_points {
        let local_origins = compute_local_origins_bp(&ep.function);
        if block_has_effect(&ep.function.body, &local_origins) {
            return true;
        }
    }
    false
}

#[derive(Clone, PartialEq, Eq)]
struct LocalLiveBits {
    words: Vec<u64>,
}

impl LocalLiveBits {
    fn new(num_locals: usize) -> Self {
        Self {
            words: vec![0u64; num_locals.div_ceil(64)],
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.words.fill(0);
    }

    #[inline]
    fn insert(&mut self, lv: Handle<LocalVariable>) {
        let i = lv.index();
        self.words[i >> 6] |= 1u64 << (i & 63);
    }

    #[inline]
    fn remove(&mut self, lv: Handle<LocalVariable>) {
        let i = lv.index();
        self.words[i >> 6] &= !(1u64 << (i & 63));
    }

    #[inline]
    fn contains(&self, lv: Handle<LocalVariable>) -> bool {
        let i = lv.index();
        (self.words[i >> 6] & (1u64 << (i & 63))) != 0
    }

    #[inline]
    fn union_with(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (d, &s) in self.words.iter_mut().zip(&other.words) {
            let next = *d | s;
            if next != *d {
                *d = next;
                changed = true;
            }
        }
        changed
    }
}

/// Fold `If(Literal(Bool(b)))` and drop completely empty `Block`/`If`/`Switch` statements.
fn prune_unreachable_and_empty_cf_in_block(block: &mut Block, exprs: &Arena<Expression>) -> bool {
    let old = std::mem::replace(block, Block::new());
    let mut changed = false;
    for (mut stmt, span) in old.span_into_iter() {
        match &mut stmt {
            Statement::Block(inner) => {
                changed |= prune_unreachable_and_empty_cf_in_block(inner, exprs);
                if inner.is_empty() {
                    changed = true;
                    continue;
                }
            }
            Statement::If {
                condition,
                accept,
                reject,
            } => {
                changed |= prune_unreachable_and_empty_cf_in_block(accept, exprs);
                changed |= prune_unreachable_and_empty_cf_in_block(reject, exprs);
                if let Ok(Expression::Literal(Literal::Bool(b))) = exprs.try_get(*condition) {
                    changed = true;
                    let chosen = if *b {
                        std::mem::replace(accept, Block::new())
                    } else {
                        std::mem::replace(reject, Block::new())
                    };
                    for (sub_stmt, sub_span) in chosen.span_into_iter() {
                        block.push(sub_stmt, sub_span);
                    }
                    continue;
                }
                if accept.is_empty() && reject.is_empty() {
                    changed = true;
                    continue;
                }
            }
            Statement::Switch { cases, .. } => {
                for c in cases.iter_mut() {
                    changed |= prune_unreachable_and_empty_cf_in_block(&mut c.body, exprs);
                }
                if cases.iter().all(|c| c.body.is_empty()) {
                    changed = true;
                    continue;
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                changed |= prune_unreachable_and_empty_cf_in_block(body, exprs);
                changed |= prune_unreachable_and_empty_cf_in_block(continuing, exprs);
            }
            _ => {}
        }
        block.push(stmt, span);
    }
    changed
}

/// Collect expressions transitively required by live statements, local variable initializers,
/// and non-droppable opaque/cooperative expressions. Pure expressions AND side-effect-free reads
/// (`Load`, `ImageSample`, `ImageLoad`, `ImageQuery`, `Derivative`) are kept ONLY if reachable.
fn collect_strictly_live_exprs_bp(func: &Function) -> Vec<bool> {
    let n = func.expressions.len();
    let mut live = vec![false; n];
    let mut worklist: Vec<Handle<Expression>> = Vec::new();

    let mark = |h: Handle<Expression>, live: &mut [bool], wl: &mut Vec<Handle<Expression>>| {
        let i = h.index();
        if i < live.len() && !live[i] {
            live[i] = true;
            wl.push(h);
        }
    };

    for (_, lv) in func.local_variables.iter() {
        if let Some(init) = lv.init {
            mark(init, &mut live, &mut worklist);
        }
    }

    fn seed_block(
        block: &Block,
        func: &Function,
        live: &mut [bool],
        wl: &mut Vec<Handle<Expression>>,
        mark: &impl Fn(Handle<Expression>, &mut [bool], &mut Vec<Handle<Expression>>),
    ) {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        if let Ok(
                            Expression::RayQueryGetIntersection { .. }
                            | Expression::RayQueryVertexPositions { .. }
                            | Expression::CooperativeLoad { .. }
                            | Expression::CooperativeMultiplyAdd { .. },
                        ) = func.expressions.try_get(h)
                        {
                            mark(h, live, wl);
                        }
                    }
                }
                Statement::Block(inner) => seed_block(inner, func, live, wl, mark),
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    mark(*condition, live, wl);
                    seed_block(accept, func, live, wl, mark);
                    seed_block(reject, func, live, wl, mark);
                }
                Statement::Switch { selector, cases } => {
                    mark(*selector, live, wl);
                    for c in cases {
                        seed_block(&c.body, func, live, wl, mark);
                    }
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    seed_block(body, func, live, wl, mark);
                    seed_block(continuing, func, live, wl, mark);
                    if let Some(cond) = break_if {
                        mark(*cond, live, wl);
                    }
                }
                Statement::Return { value } => {
                    if let Some(v) = value {
                        mark(*v, live, wl);
                    }
                }
                Statement::Store { pointer, value } => {
                    mark(*pointer, live, wl);
                    mark(*value, live, wl);
                }
                Statement::ImageStore {
                    image,
                    coordinate,
                    array_index,
                    value,
                } => {
                    mark(*image, live, wl);
                    mark(*coordinate, live, wl);
                    if let Some(a) = array_index {
                        mark(*a, live, wl);
                    }
                    mark(*value, live, wl);
                }
                Statement::ImageAtomic {
                    image,
                    coordinate,
                    array_index,
                    fun,
                    value,
                } => {
                    mark(*image, live, wl);
                    mark(*coordinate, live, wl);
                    if let Some(a) = array_index {
                        mark(*a, live, wl);
                    }
                    if let naga::AtomicFunction::Exchange { compare: Some(c) } = fun {
                        mark(*c, live, wl);
                    }
                    mark(*value, live, wl);
                }
                Statement::Atomic {
                    pointer,
                    fun,
                    value,
                    result,
                } => {
                    mark(*pointer, live, wl);
                    if let naga::AtomicFunction::Exchange { compare: Some(c) } = fun {
                        mark(*c, live, wl);
                    }
                    mark(*value, live, wl);
                    if let Some(r) = result {
                        mark(*r, live, wl);
                    }
                }
                Statement::WorkGroupUniformLoad { pointer, result } => {
                    mark(*pointer, live, wl);
                    mark(*result, live, wl);
                }
                Statement::Call {
                    arguments, result, ..
                } => {
                    for &arg in arguments {
                        mark(arg, live, wl);
                    }
                    if let Some(r) = result {
                        mark(*r, live, wl);
                    }
                }
                Statement::RayQuery { query, fun } => {
                    mark(*query, live, wl);
                    match fun {
                        naga::RayQueryFunction::Initialize {
                            acceleration_structure,
                            descriptor,
                        } => {
                            mark(*acceleration_structure, live, wl);
                            mark(*descriptor, live, wl);
                        }
                        naga::RayQueryFunction::GenerateIntersection { hit_t } => {
                            mark(*hit_t, live, wl);
                        }
                        naga::RayQueryFunction::Proceed { result } => {
                            mark(*result, live, wl);
                        }
                        naga::RayQueryFunction::ConfirmIntersection
                        | naga::RayQueryFunction::Terminate => {}
                    }
                }
                Statement::SubgroupBallot { result, predicate } => {
                    mark(*result, live, wl);
                    if let Some(p) = predicate {
                        mark(*p, live, wl);
                    }
                }
                Statement::SubgroupCollectiveOperation {
                    argument, result, ..
                } => {
                    mark(*argument, live, wl);
                    mark(*result, live, wl);
                }
                Statement::SubgroupGather {
                    mode,
                    argument,
                    result,
                } => {
                    mark(*argument, live, wl);
                    mark(*result, live, wl);
                    match mode {
                        naga::GatherMode::Broadcast(idx)
                        | naga::GatherMode::Shuffle(idx)
                        | naga::GatherMode::ShuffleDown(idx)
                        | naga::GatherMode::ShuffleUp(idx)
                        | naga::GatherMode::ShuffleXor(idx)
                        | naga::GatherMode::QuadBroadcast(idx) => mark(*idx, live, wl),
                        naga::GatherMode::BroadcastFirst | naga::GatherMode::QuadSwap(_) => {}
                    }
                }
                Statement::CooperativeStore { target, data } => {
                    mark(*target, live, wl);
                    mark(data.pointer, live, wl);
                    mark(data.stride, live, wl);
                }
                Statement::RayPipelineFunction(naga::RayPipelineFunction::TraceRay {
                    acceleration_structure,
                    descriptor,
                    payload,
                }) => {
                    mark(*acceleration_structure, live, wl);
                    mark(*descriptor, live, wl);
                    mark(*payload, live, wl);
                }
                Statement::Break
                | Statement::Continue
                | Statement::Kill
                | Statement::ControlBarrier(_)
                | Statement::MemoryBarrier(_) => {}
            }
        }
    }

    seed_block(&func.body, func, &mut live, &mut worklist, &mark);

    while let Some(h) = worklist.pop() {
        if let Ok(expr) = func.expressions.try_get(h) {
            visit_expr_children_bp(expr, |c| mark(c, &mut live, &mut worklist));
        }
    }
    live
}

fn trim_dead_emits_in_block(block: &mut Block, live: &[bool]) -> bool {
    let old = std::mem::replace(block, Block::new());
    let mut changed = false;
    for (mut stmt, span) in old.span_into_iter() {
        match &mut stmt {
            Statement::Emit(range) => {
                let mut all_live = true;
                for h in range.clone() {
                    if !live.get(h.index()).copied().unwrap_or(false) {
                        all_live = false;
                        break;
                    }
                }
                if all_live {
                    block.push(stmt, span);
                    continue;
                }
                changed = true;
                let mut run: Option<(Handle<Expression>, Handle<Expression>)> = None;
                for h in range.clone() {
                    if live.get(h.index()).copied().unwrap_or(false) {
                        match run {
                            Some((first, last)) if last.index() + 1 == h.index() => {
                                run = Some((first, h));
                            }
                            Some((first, last)) => {
                                block.push(
                                    Statement::Emit(Range::new_from_bounds(first, last)),
                                    span,
                                );
                                run = Some((h, h));
                            }
                            None => run = Some((h, h)),
                        }
                    }
                }
                if let Some((first, last)) = run {
                    block.push(Statement::Emit(Range::new_from_bounds(first, last)), span);
                }
                continue;
            }
            Statement::Block(inner) => changed |= trim_dead_emits_in_block(inner, live),
            Statement::If { accept, reject, .. } => {
                changed |= trim_dead_emits_in_block(accept, live);
                changed |= trim_dead_emits_in_block(reject, live);
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    changed |= trim_dead_emits_in_block(&mut c.body, live);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                changed |= trim_dead_emits_in_block(body, live);
                changed |= trim_dead_emits_in_block(continuing, live);
            }
            _ => {}
        }
        block.push(stmt, span);
    }
    changed
}

struct BpDseCtx<'a> {
    exprs: &'a Arena<Expression>,
    local_origins: &'a [Option<Handle<LocalVariable>>],
    escaped: &'a [bool],
    num_locals: usize,
}

impl BpDseCtx<'_> {
    #[inline]
    fn non_escaped(&self, expr: Handle<Expression>) -> Option<Handle<LocalVariable>> {
        self.local_origins
            .get(expr.index())
            .copied()
            .flatten()
            .filter(|lv| !self.escaped[lv.index()])
    }

    fn mark_all_non_escaped(&self, out: &mut LocalLiveBits) {
        for (i, &esc) in self.escaped.iter().enumerate() {
            if !esc {
                out.words[i >> 6] |= 1u64 << (i & 63);
            }
        }
    }

    fn collect_all_reads(&self, block: &Block, out: &mut LocalLiveBits) {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        if let Ok(Expression::Load { pointer }) = self.exprs.try_get(h)
                            && let Some(lv) = self.non_escaped(*pointer)
                        {
                            out.insert(lv);
                        }
                    }
                }
                Statement::Block(inner) => self.collect_all_reads(inner, out),
                Statement::If { accept, reject, .. } => {
                    self.collect_all_reads(accept, out);
                    self.collect_all_reads(reject, out);
                }
                Statement::Switch { cases, .. } => {
                    for c in cases {
                        self.collect_all_reads(&c.body, out);
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    self.collect_all_reads(body, out);
                    self.collect_all_reads(continuing, out);
                }
                _ => {}
            }
        }
    }

    fn compute_loop_fixpoint(
        &self,
        body: &Block,
        continuing: &Block,
        has_break_if: bool,
        live_after: &LocalLiveBits,
    ) -> (LocalLiveBits, LocalLiveBits) {
        const MAX_ITERS: usize = 64;
        let mut live_body_entry = LocalLiveBits::new(self.num_locals);
        let mut live_cont_entry = LocalLiveBits::new(self.num_locals);
        for _ in 0..MAX_ITERS {
            let mut cont_live = live_body_entry.clone();
            if has_break_if {
                cont_live.union_with(live_after);
            }
            self.analyze_block(continuing, &mut cont_live, Some(live_after), None);
            let mut body_live = cont_live.clone();
            self.analyze_block(body, &mut body_live, Some(live_after), Some(&cont_live));
            let changed_cont = live_cont_entry.union_with(&cont_live);
            let changed_body = live_body_entry.union_with(&body_live);
            if !changed_cont && !changed_body {
                return (live_body_entry, live_cont_entry);
            }
        }
        let mut fallback = live_after.clone();
        self.collect_all_reads(body, &mut fallback);
        self.collect_all_reads(continuing, &mut fallback);
        live_cont_entry.union_with(&fallback);
        live_body_entry.union_with(&fallback);
        (live_body_entry, live_cont_entry)
    }

    fn analyze_block(
        &self,
        block: &Block,
        live: &mut LocalLiveBits,
        break_live: Option<&LocalLiveBits>,
        continue_live: Option<&LocalLiveBits>,
    ) {
        for stmt in block.iter().rev() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        if let Ok(Expression::Load { pointer }) = self.exprs.try_get(h)
                            && let Some(lv) = self.non_escaped(*pointer)
                        {
                            live.insert(lv);
                        }
                    }
                }
                Statement::Store { pointer, .. } => {
                    if let Ok(Expression::LocalVariable(lv)) = self.exprs.try_get(*pointer)
                        && !self.escaped[lv.index()]
                    {
                        live.remove(*lv);
                    }
                }
                Statement::Return { .. } => live.clear(),
                Statement::Break => {
                    if let Some(bl) = break_live {
                        *live = bl.clone();
                    } else {
                        self.mark_all_non_escaped(live);
                    }
                }
                Statement::Continue => {
                    if let Some(cl) = continue_live {
                        *live = cl.clone();
                    } else {
                        self.mark_all_non_escaped(live);
                    }
                }
                Statement::Block(inner) => {
                    self.analyze_block(inner, live, break_live, continue_live);
                }
                Statement::If { accept, reject, .. } => {
                    let mut la = live.clone();
                    let mut lr = live.clone();
                    self.analyze_block(accept, &mut la, break_live, continue_live);
                    self.analyze_block(reject, &mut lr, break_live, continue_live);
                    la.union_with(&lr);
                    *live = la;
                }
                Statement::Switch { cases, .. } => {
                    let live_after = live.clone();
                    let has_default = cases.iter().any(|c| matches!(c.value, SwitchValue::Default));
                    let mut joined = if has_default {
                        LocalLiveBits::new(self.num_locals)
                    } else {
                        live_after.clone()
                    };
                    let mut next_case_entry = live_after.clone();
                    for (idx, c) in cases.iter().enumerate().rev() {
                        let mut case_live = if c.fall_through && idx + 1 < cases.len() {
                            next_case_entry.clone()
                        } else {
                            live_after.clone()
                        };
                        self.analyze_block(
                            &c.body,
                            &mut case_live,
                            Some(&live_after),
                            continue_live,
                        );
                        joined.union_with(&case_live);
                        next_case_entry = case_live;
                    }
                    *live = joined;
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    let live_after = live.clone();
                    let (live_body_entry, _) =
                        self.compute_loop_fixpoint(body, continuing, break_if.is_some(), &live_after);
                    *live = live_body_entry;
                }
                _ => {}
            }
        }
    }

    fn rewrite_block(
        &self,
        block: &mut Block,
        live: &mut LocalLiveBits,
        break_live: Option<&LocalLiveBits>,
        continue_live: Option<&LocalLiveBits>,
    ) -> bool {
        let old = std::mem::replace(block, Block::new());
        let stmts: Vec<(Statement, Span)> = old.span_into_iter().collect();
        let mut kept_rev: Vec<(Statement, Span)> = Vec::with_capacity(stmts.len());
        let mut removed = false;

        for (mut stmt, span) in stmts.into_iter().rev() {
            match &mut stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        if let Ok(Expression::Load { pointer }) = self.exprs.try_get(h)
                            && let Some(lv) = self.non_escaped(*pointer)
                        {
                            live.insert(lv);
                        }
                    }
                    kept_rev.push((stmt, span));
                }
                Statement::Store { pointer, .. } => {
                    if let Some(lv) = self.non_escaped(*pointer) {
                        if !live.contains(lv) {
                            removed = true;
                            continue;
                        }
                        if matches!(self.exprs.try_get(*pointer), Ok(Expression::LocalVariable(_)))
                        {
                            live.remove(lv);
                        }
                    }
                    kept_rev.push((stmt, span));
                }
                Statement::Return { .. } => {
                    live.clear();
                    kept_rev.push((stmt, span));
                }
                Statement::Break => {
                    if let Some(bl) = break_live {
                        *live = bl.clone();
                    } else {
                        self.mark_all_non_escaped(live);
                    }
                    kept_rev.push((stmt, span));
                }
                Statement::Continue => {
                    if let Some(cl) = continue_live {
                        *live = cl.clone();
                    } else {
                        self.mark_all_non_escaped(live);
                    }
                    kept_rev.push((stmt, span));
                }
                Statement::Block(inner) => {
                    removed |= self.rewrite_block(inner, live, break_live, continue_live);
                    kept_rev.push((stmt, span));
                }
                Statement::If { accept, reject, .. } => {
                    let mut la = live.clone();
                    let mut lr = live.clone();
                    removed |= self.rewrite_block(accept, &mut la, break_live, continue_live);
                    removed |= self.rewrite_block(reject, &mut lr, break_live, continue_live);
                    la.union_with(&lr);
                    *live = la;
                    kept_rev.push((stmt, span));
                }
                Statement::Switch { cases, .. } => {
                    let live_after = live.clone();
                    let has_default = cases.iter().any(|c| matches!(c.value, SwitchValue::Default));
                    let mut joined = if has_default {
                        LocalLiveBits::new(self.num_locals)
                    } else {
                        live_after.clone()
                    };
                    let mut next_case_entry = live_after.clone();
                    let case_count = cases.len();
                    for idx in (0..case_count).rev() {
                        let fall_through = cases[idx].fall_through;
                        let mut case_live = if fall_through && idx + 1 < case_count {
                            next_case_entry.clone()
                        } else {
                            live_after.clone()
                        };
                        removed |= self.rewrite_block(
                            &mut cases[idx].body,
                            &mut case_live,
                            Some(&live_after),
                            continue_live,
                        );
                        joined.union_with(&case_live);
                        next_case_entry = case_live;
                    }
                    *live = joined;
                    kept_rev.push((stmt, span));
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    let live_after = live.clone();
                    let (live_body_entry, live_cont_entry) =
                        self.compute_loop_fixpoint(body, continuing, break_if.is_some(), &live_after);
                    let mut cont_live = live_body_entry.clone();
                    if break_if.is_some() {
                        cont_live.union_with(&live_after);
                    }
                    removed |=
                        self.rewrite_block(continuing, &mut cont_live, Some(&live_after), None);
                    let mut body_live = live_cont_entry.clone();
                    removed |= self.rewrite_block(
                        body,
                        &mut body_live,
                        Some(&live_after),
                        Some(&live_cont_entry),
                    );
                    *live = live_body_entry;
                    kept_rev.push((stmt, span));
                }
                _ => {
                    kept_rev.push((stmt, span));
                }
            }
        }

        for (stmt, span) in kept_rev.into_iter().rev() {
            block.push(stmt, span);
        }
        removed
    }
}

fn compact_function_expressions_bp(func: &mut Function) {
    let live = collect_strictly_live_exprs_bp(func);
    let old_len = func.expressions.len();
    let mut new_exprs: Arena<Expression> = Arena::new();
    let mut old_to_new: Vec<Option<Handle<Expression>>> = vec![None; old_len];

    for (old_h, expr) in func.expressions.iter() {
        if !live[old_h.index()] {
            continue;
        }
        let mut cloned = expr.clone();
        remap_expr_handles(&mut cloned, &mut |child| {
            old_to_new[child.index()].expect("live child expression must be mapped")
        });
        let new_h = new_exprs.append(cloned, func.expressions.get_span(old_h));
        old_to_new[old_h.index()] = Some(new_h);
    }

    let map_h = |h: Handle<Expression>| old_to_new[h.index()].expect("live expression handle");
    let emit_fn = |range: Range<Expression>, out_block: &mut Block, span: Span| {
        let mut run: Option<(Handle<Expression>, Handle<Expression>)> = None;
        for old_h in range {
            if let Some(new_h) = old_to_new[old_h.index()] {
                if is_pre_emitted_expr(&new_exprs[new_h]) {
                    continue;
                }
                match run {
                    Some((first, last)) if last.index() + 1 == new_h.index() => {
                        run = Some((first, new_h));
                    }
                    Some((first, last)) => {
                        out_block.push(
                            Statement::Emit(Range::new_from_bounds(first, last)),
                            span,
                        );
                        run = Some((new_h, new_h));
                    }
                    None => run = Some((new_h, new_h)),
                }
            }
        }
        if let Some((first, last)) = run {
            out_block.push(Statement::Emit(Range::new_from_bounds(first, last)), span);
        }
    };

    remap_block_with_emit(&mut func.body, &map_h, &emit_fn);

    for (_, lv) in func.local_variables.iter_mut() {
        if let Some(ref mut init) = lv.init {
            *init = map_h(*init);
        }
    }
    if !func.named_expressions.is_empty() {
        let old_named = std::mem::take(&mut func.named_expressions);
        let mut new_named = FastIndexMap::default();
        for (old_h, name) in old_named {
            if let Some(new_h) = old_to_new.get(old_h.index()).copied().flatten() {
                new_named.insert(new_h, name);
            }
        }
        func.named_expressions = new_named;
    }
    func.expressions = new_exprs;
}

/// Losslessly eliminate transitively dead side-effect-free reads (`Load`, `ImageSample`,
/// `ImageLoad`, `ImageQuery`, `Derivative`), dead stores to non-escaped local variables,
/// unreachable post-terminator tails, and empty `If`/`Switch` branches in `func`, then compact
/// `func.expressions` so zero dangling references to newly-dead globals remain.
fn prune_dead_read_chains_in_function(func: &mut Function) -> bool {
    if func.expressions.is_empty() && func.body.is_empty() {
        return false;
    }
    let local_origins = compute_local_origins_bp(func);
    let escaped = compute_escaped_locals_bp(func, &local_origins);
    let num_locals = func.local_variables.len();

    let mut ever_changed = false;
    for _ in 0..8 {
        let mut iter_changed = false;
        iter_changed |= prune_unreachable_and_empty_cf_in_block(&mut func.body, &func.expressions);
        let live = collect_strictly_live_exprs_bp(func);
        iter_changed |= trim_dead_emits_in_block(&mut func.body, &live);
        if num_locals > 0 {
            let ctx = BpDseCtx {
                exprs: &func.expressions,
                local_origins: &local_origins,
                escaped: &escaped,
                num_locals,
            };
            let mut live_out = LocalLiveBits::new(num_locals);
            iter_changed |= ctx.rewrite_block(&mut func.body, &mut live_out, None, None);
        }
        if !iter_changed {
            break;
        }
        ever_changed = true;
    }

    if ever_changed {
        // Final trim + compact arena so zero dead expressions referencing dead globals remain.
        let _ = prune_unreachable_and_empty_cf_in_block(&mut func.body, &func.expressions);
        let live = collect_strictly_live_exprs_bp(func);
        let _ = trim_dead_emits_in_block(&mut func.body, &live);
        compact_function_expressions_bp(func);
    }
    ever_changed
}

fn prune_dead_read_chains_in_module(module: &mut Module) -> bool {
    let mut changed = false;
    for ep in &mut module.entry_points {
        changed |= prune_dead_read_chains_in_function(&mut ep.function);
    }
    for (_, func) in module.functions.iter_mut() {
        changed |= prune_dead_read_chains_in_function(func);
    }
    changed
}

// ---------------------------------------------------------------------------
// Static-only `cb_buf*: array<u32>` reverse-spillover back to `var<uniform>`
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum StaticCbBufExpr {
    Global(Handle<GlobalVariable>),
    ArrLen(Handle<GlobalVariable>),
    ClampedLen(Handle<GlobalVariable>),
    MaxIdx(Handle<GlobalVariable>),
    InBounds(Handle<GlobalVariable>, u32),
    SafeIdx(Handle<GlobalVariable>, u32),
    ElemPtr(Handle<GlobalVariable>, u32),
    RawLoad(Handle<GlobalVariable>, u32),
    GuardedVal(Handle<GlobalVariable>, u32),
    DirectLoad(Handle<GlobalVariable>, u32),
}

fn classify_static_cb_buf_in_func(
    func: &Function,
    candidates: &[bool],
    disqualified: &mut [bool],
    max_word: &mut [Option<u32>],
) -> Vec<Option<StaticCbBufExpr>> {
    let n = func.expressions.len();
    let mut kinds: Vec<Option<StaticCbBufExpr>> = vec![None; n];

    let owner = |k: StaticCbBufExpr| -> Handle<GlobalVariable> {
        match k {
            StaticCbBufExpr::Global(g)
            | StaticCbBufExpr::ArrLen(g)
            | StaticCbBufExpr::ClampedLen(g)
            | StaticCbBufExpr::MaxIdx(g)
            | StaticCbBufExpr::InBounds(g, _)
            | StaticCbBufExpr::SafeIdx(g, _)
            | StaticCbBufExpr::ElemPtr(g, _)
            | StaticCbBufExpr::RawLoad(g, _)
            | StaticCbBufExpr::GuardedVal(g, _)
            | StaticCbBufExpr::DirectLoad(g, _) => g,
        }
    };
    let is_value_result = |k: StaticCbBufExpr| -> bool {
        matches!(
            k,
            StaticCbBufExpr::GuardedVal(_, _) | StaticCbBufExpr::DirectLoad(_, _)
        )
    };
    let mark_bad = |h: Handle<Expression>,
                    kinds: &[Option<StaticCbBufExpr>],
                    disq: &mut [bool]| {
        if let Some(k) = kinds.get(h.index()).copied().flatten()
            && !is_value_result(k)
        {
            disq[owner(k).index()] = true;
        }
    };
    let lit_u32 = |h: Handle<Expression>| -> Option<u32> {
        match func.expressions.try_get(h).ok()? {
            Expression::Literal(Literal::U32(v)) => Some(*v),
            _ => None,
        }
    };

    for (h, expr) in func.expressions.iter() {
        match *expr {
            Expression::GlobalVariable(g) if candidates.get(g.index()).copied().unwrap_or(false) => {
                kinds[h.index()] = Some(StaticCbBufExpr::Global(g));
            }
            Expression::ArrayLength(base) => {
                if let Some(StaticCbBufExpr::Global(g)) = kinds[base.index()] {
                    kinds[h.index()] = Some(StaticCbBufExpr::ArrLen(g));
                } else {
                    mark_bad(base, &kinds, disqualified);
                }
            }
            Expression::Math {
                fun: MathFunction::Max,
                arg,
                arg1: Some(a1),
                arg2: None,
                arg3: None,
            } => {
                if let Some(StaticCbBufExpr::ArrLen(g)) = kinds[arg.index()]
                    && lit_u32(a1) == Some(1)
                {
                    kinds[h.index()] = Some(StaticCbBufExpr::ClampedLen(g));
                } else {
                    mark_bad(arg, &kinds, disqualified);
                    mark_bad(a1, &kinds, disqualified);
                }
            }
            Expression::Binary {
                op: BinaryOperator::Subtract,
                left,
                right,
            } => {
                if let Some(StaticCbBufExpr::ClampedLen(g)) = kinds[left.index()]
                    && lit_u32(right) == Some(1)
                {
                    kinds[h.index()] = Some(StaticCbBufExpr::MaxIdx(g));
                } else {
                    mark_bad(left, &kinds, disqualified);
                    mark_bad(right, &kinds, disqualified);
                }
            }
            Expression::Binary {
                op: BinaryOperator::Less,
                left,
                right,
            } => {
                if let (Some(k), Some(StaticCbBufExpr::ArrLen(g))) =
                    (lit_u32(left), kinds[right.index()])
                    && k < MAX_CBV_VEC4_COUNT * 4
                {
                    kinds[h.index()] = Some(StaticCbBufExpr::InBounds(g, k));
                } else {
                    mark_bad(left, &kinds, disqualified);
                    mark_bad(right, &kinds, disqualified);
                }
            }
            Expression::Math {
                fun: MathFunction::Min,
                arg,
                arg1: Some(a1),
                arg2: None,
                arg3: None,
            } => {
                if let (Some(k), Some(StaticCbBufExpr::MaxIdx(g))) =
                    (lit_u32(arg), kinds[a1.index()])
                    && k < MAX_CBV_VEC4_COUNT * 4
                {
                    kinds[h.index()] = Some(StaticCbBufExpr::SafeIdx(g, k));
                } else {
                    mark_bad(arg, &kinds, disqualified);
                    mark_bad(a1, &kinds, disqualified);
                }
            }
            Expression::Access { base, index } => {
                if let Some(StaticCbBufExpr::Global(g)) = kinds[base.index()] {
                    if let Some(StaticCbBufExpr::SafeIdx(g2, k)) = kinds[index.index()]
                        && g2 == g
                    {
                        kinds[h.index()] = Some(StaticCbBufExpr::ElemPtr(g, k));
                    } else if let Some(k) = lit_u32(index)
                        && k < MAX_CBV_VEC4_COUNT * 4
                    {
                        kinds[h.index()] = Some(StaticCbBufExpr::ElemPtr(g, k));
                    } else {
                        disqualified[g.index()] = true;
                        mark_bad(index, &kinds, disqualified);
                    }
                } else {
                    mark_bad(base, &kinds, disqualified);
                    mark_bad(index, &kinds, disqualified);
                }
            }
            Expression::AccessIndex { base, index } => {
                if let Some(StaticCbBufExpr::Global(g)) = kinds[base.index()] {
                    if index < MAX_CBV_VEC4_COUNT * 4 {
                        kinds[h.index()] = Some(StaticCbBufExpr::ElemPtr(g, index));
                    } else {
                        disqualified[g.index()] = true;
                    }
                } else {
                    mark_bad(base, &kinds, disqualified);
                }
            }
            Expression::Load { pointer } => {
                if let Some(StaticCbBufExpr::ElemPtr(g, k)) = kinds[pointer.index()] {
                    // Check whether `pointer` was built from `SafeIdx` (guarded) or direct constant.
                    let is_guarded = matches!(
                        func.expressions[pointer],
                        Expression::Access { index, .. }
                            if matches!(kinds[index.index()], Some(StaticCbBufExpr::SafeIdx(_, _)))
                    );
                    let cur = max_word[g.index()].unwrap_or(0);
                    max_word[g.index()] = Some(cur.max(k));
                    if is_guarded {
                        kinds[h.index()] = Some(StaticCbBufExpr::RawLoad(g, k));
                    } else {
                        kinds[h.index()] = Some(StaticCbBufExpr::DirectLoad(g, k));
                    }
                } else {
                    mark_bad(pointer, &kinds, disqualified);
                }
            }
            Expression::Select {
                condition,
                accept,
                reject,
            } => {
                if let (
                    Some(StaticCbBufExpr::InBounds(g1, k1)),
                    Some(StaticCbBufExpr::RawLoad(g2, k2)),
                    Some(0),
                ) = (kinds[condition.index()], kinds[accept.index()], lit_u32(reject))
                    && g1 == g2
                    && k1 == k2
                {
                    kinds[h.index()] = Some(StaticCbBufExpr::GuardedVal(g1, k1));
                } else {
                    mark_bad(condition, &kinds, disqualified);
                    mark_bad(accept, &kinds, disqualified);
                    mark_bad(reject, &kinds, disqualified);
                }
            }
            _ => {
                visit_expr_children_bp(expr, |c| mark_bad(c, &kinds, disqualified));
            }
        }
    }

    // Any intermediate helper expression referenced directly by a statement disqualifies the global.
    fn check_block_stmts(
        block: &Block,
        kinds: &[Option<StaticCbBufExpr>],
        disq: &mut [bool],
        mark_bad: &impl Fn(Handle<Expression>, &[Option<StaticCbBufExpr>], &mut [bool]),
    ) {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(_) => {}
                Statement::Block(inner) => check_block_stmts(inner, kinds, disq, mark_bad),
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    mark_bad(*condition, kinds, disq);
                    check_block_stmts(accept, kinds, disq, mark_bad);
                    check_block_stmts(reject, kinds, disq, mark_bad);
                }
                Statement::Switch { selector, cases } => {
                    mark_bad(*selector, kinds, disq);
                    for c in cases {
                        check_block_stmts(&c.body, kinds, disq, mark_bad);
                    }
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    if let Some(c) = break_if {
                        mark_bad(*c, kinds, disq);
                    }
                    check_block_stmts(body, kinds, disq, mark_bad);
                    check_block_stmts(continuing, kinds, disq, mark_bad);
                }
                Statement::Return { value } => {
                    if let Some(v) = value {
                        mark_bad(*v, kinds, disq);
                    }
                }
                Statement::Store { pointer, value } => {
                    mark_bad(*pointer, kinds, disq);
                    mark_bad(*value, kinds, disq);
                }
                Statement::Atomic {
                    pointer,
                    fun,
                    value,
                    ..
                } => {
                    mark_bad(*pointer, kinds, disq);
                    mark_bad(*value, kinds, disq);
                    if let naga::AtomicFunction::Exchange { compare: Some(c) } = fun {
                        mark_bad(*c, kinds, disq);
                    }
                }
                Statement::WorkGroupUniformLoad { pointer, .. } => mark_bad(*pointer, kinds, disq),
                Statement::Call { arguments, .. } => {
                    for &arg in arguments {
                        mark_bad(arg, kinds, disq);
                    }
                }
                Statement::ImageStore {
                    image,
                    coordinate,
                    array_index,
                    value,
                } => {
                    mark_bad(*image, kinds, disq);
                    mark_bad(*coordinate, kinds, disq);
                    if let Some(a) = array_index {
                        mark_bad(*a, kinds, disq);
                    }
                    mark_bad(*value, kinds, disq);
                }
                Statement::ImageAtomic {
                    image,
                    coordinate,
                    array_index,
                    value,
                    ..
                } => {
                    mark_bad(*image, kinds, disq);
                    mark_bad(*coordinate, kinds, disq);
                    if let Some(a) = array_index {
                        mark_bad(*a, kinds, disq);
                    }
                    mark_bad(*value, kinds, disq);
                }
                _ => {}
            }
        }
    }
    check_block_stmts(&func.body, &kinds, disqualified, &mark_bad);
    kinds
}

fn rewrite_demoted_static_cb_bufs_in_func(func: &mut Function, demoted: &[bool]) {
    let mut disq = vec![false; demoted.len()];
    let mut max_w = vec![None; demoted.len()];
    let kinds = classify_static_cb_buf_in_func(func, demoted, &mut disq, &mut max_w);
    if kinds.iter().all(Option::is_none) {
        return;
    }

    let old_len = func.expressions.len();
    let mut new_exprs: Arena<Expression> = Arena::new();
    let mut old_to_new: Vec<Option<Handle<Expression>>> = vec![None; old_len];
    let mut extra_emits: Vec<Option<Range<Expression>>> = vec![None; old_len];

    for (old_h, expr) in func.expressions.iter() {
        let old_idx = old_h.index();
        match kinds[old_idx] {
            Some(StaticCbBufExpr::GuardedVal(g, k) | StaticCbBufExpr::DirectLoad(g, k)) => {
                let cb_ptr = new_exprs.append(Expression::GlobalVariable(g), Span::UNDEFINED);
                let data_ptr = new_exprs.append(
                    Expression::AccessIndex {
                        base: cb_ptr,
                        index: 0,
                    },
                    Span::UNDEFINED,
                );
                let vec_ptr = new_exprs.append(
                    Expression::AccessIndex {
                        base: data_ptr,
                        index: k / 4,
                    },
                    Span::UNDEFINED,
                );
                let comp_ptr = new_exprs.append(
                    Expression::AccessIndex {
                        base: vec_ptr,
                        index: k % 4,
                    },
                    Span::UNDEFINED,
                );
                let val = new_exprs.append(Expression::Load { pointer: comp_ptr }, Span::UNDEFINED);
                extra_emits[old_idx] = Some(Range::new_from_bounds(data_ptr, val));
                old_to_new[old_idx] = Some(val);
                continue;
            }
            Some(_) => {
                // Elide dead intermediate `ArrayLength` / bounds-check / `Access` nodes.
                continue;
            }
            None => {}
        }

        let mut cloned = expr.clone();
        remap_expr_handles(&mut cloned, &mut |child| {
            old_to_new[child.index()].expect("referenced expression must be mapped")
        });
        let new_h = new_exprs.append(cloned, func.expressions.get_span(old_h));
        old_to_new[old_idx] = Some(new_h);
    }

    let map_h = |h: Handle<Expression>| old_to_new[h.index()].expect("mapped handle");
    let emit_fn = |range: Range<Expression>, out_block: &mut Block, span: Span| {
        let mut run: Option<(Handle<Expression>, Handle<Expression>)> = None;
        let flush = |run: &mut Option<(Handle<Expression>, Handle<Expression>)>,
                     out_block: &mut Block| {
            if let Some((first, last)) = run.take() {
                out_block.push(Statement::Emit(Range::new_from_bounds(first, last)), span);
            }
        };
        for old_h in range {
            if let Some(sub) = extra_emits[old_h.index()].clone() {
                flush(&mut run, out_block);
                out_block.push(Statement::Emit(sub), span);
                continue;
            }
            if let Some(new_h) = old_to_new[old_h.index()] {
                if is_pre_emitted_expr(&new_exprs[new_h]) {
                    continue;
                }
                match run {
                    Some((first, last)) if last.index() + 1 == new_h.index() => {
                        run = Some((first, new_h));
                    }
                    Some(_) => {
                        flush(&mut run, out_block);
                        run = Some((new_h, new_h));
                    }
                    None => run = Some((new_h, new_h)),
                }
            }
        }
        flush(&mut run, out_block);
    };

    remap_block_with_emit(&mut func.body, &map_h, &emit_fn);

    for (_, lv) in func.local_variables.iter_mut() {
        if let Some(ref mut init) = lv.init {
            *init = map_h(*init);
        }
    }
    if !func.named_expressions.is_empty() {
        let old_named = std::mem::take(&mut func.named_expressions);
        let mut new_named = FastIndexMap::default();
        for (old_h, name) in old_named {
            if let Some(new_h) = old_to_new.get(old_h.index()).copied().flatten() {
                new_named.insert(new_h, name);
            }
        }
        func.named_expressions = new_named;
    }
    func.expressions = new_exprs;
}

/// Reverse-spill static-only promoted CBV storage buffers (`cb_buf*: array<u32>`) back to
/// `var<uniform> Rdna2Cbv` when `storage_buffers > limits.max_storage_buffers` and uniform
/// buffer headroom exists.
fn demote_static_cb_buf_to_uniform(
    module: &mut Module,
    bindings: &mut [WgslBindingInfo],
    rt_arena: bool,
    has_mesh_output: bool,
    limits: StageBindingLimits,
) -> usize {
    let counts = StageBindingCounts::from_wgsl_bindings(bindings, rt_arena, has_mesh_output);
    if counts.storage_buffers <= limits.max_storage_buffers
        || counts.uniform_buffers >= limits.max_uniform_buffers
        || module_has_local_pointer_in_space(module, |s| matches!(s, AddressSpace::Storage { .. }))
    {
        return 0;
    }
    let budget = (counts.storage_buffers - limits.max_storage_buffers)
        .min(limits.max_uniform_buffers - counts.uniform_buffers);
    let num_globals = module.global_variables.len();
    let call_args = collect_call_arg_globals(module);

    let mut candidate_bits = vec![false; num_globals];
    let mut candidate_meta: Vec<((u32, u32), Handle<GlobalVariable>, usize)> = Vec::new();
    {
        let slot_index = SlotIndex::new(bindings);
        for (h, var) in module.global_variables.iter() {
            let AddressSpace::Storage { access } = var.space else {
                continue;
            };
            if access != StorageAccess::LOAD || call_args[h.index()] {
                continue;
            }
            let Some(rb) = var.binding else {
                continue;
            };
            if rb.group == RUNTIME_OWNED_GROUP || !is_runtime_u32_storage_array(module, var.ty) {
                continue;
            }
            let Some(b_idx) = slot_index.get(rb.group, rb.binding) else {
                continue;
            };
            if bindings[b_idx].kind != "read-only-storage"
                || !bindings[b_idx].name.starts_with("cb_buf")
            {
                continue;
            }
            candidate_bits[h.index()] = true;
            candidate_meta.push(((rb.group, rb.binding), h, b_idx));
        }
    }
    if candidate_meta.is_empty() {
        return 0;
    }

    let mut disqualified = vec![false; num_globals];
    let mut max_word: Vec<Option<u32>> = vec![None; num_globals];
    for ep in &module.entry_points {
        let _ = classify_static_cb_buf_in_func(
            &ep.function,
            &candidate_bits,
            &mut disqualified,
            &mut max_word,
        );
    }
    for (_, func) in module.functions.iter() {
        let _ = classify_static_cb_buf_in_func(
            func,
            &candidate_bits,
            &mut disqualified,
            &mut max_word,
        );
    }

    // Demote highest `(group, binding)` slots first for deterministic layouts.
    candidate_meta.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let mut demoted_bits = vec![false; num_globals];
    let mut demoted = 0usize;
    let vec4_u32_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Vector {
                size: VectorSize::Quad,
                scalar: Scalar::U32,
            },
        },
        Span::UNDEFINED,
    );

    for (_, h, b_idx) in candidate_meta {
        if demoted >= budget {
            break;
        }
        if disqualified[h.index()] {
            continue;
        }
        let Some(max_w) = max_word[h.index()] else {
            continue;
        };
        let vec4_count = (max_w / 4) + 1;
        if vec4_count == 0 || vec4_count > MAX_CBV_VEC4_COUNT {
            continue;
        }
        let Some(nz) = NonZeroU32::new(vec4_count) else {
            continue;
        };
        let byte_size = vec4_count * 16;
        let arr_ty = module.types.insert(
            Type {
                name: None,
                inner: TypeInner::Array {
                    base: vec4_u32_ty,
                    size: ArraySize::Constant(nz),
                    stride: 16,
                },
            },
            Span::UNDEFINED,
        );
        let struct_name = format!("Rdna2CbvDemoted_{}_{}", bindings[b_idx].group, bindings[b_idx].binding);
        let struct_ty = module.types.insert(
            Type {
                name: Some(struct_name),
                inner: TypeInner::Struct {
                    members: vec![StructMember {
                        name: Some("data".to_string()),
                        ty: arr_ty,
                        binding: None,
                        offset: 0,
                    }],
                    span: byte_size,
                },
            },
            Span::UNDEFINED,
        );
        module.global_variables[h].space = AddressSpace::Uniform;
        module.global_variables[h].ty = struct_ty;
        bindings[b_idx].kind = "uniform";
        bindings[b_idx].min_binding_size_bytes = Some(byte_size);
        bindings[b_idx].highest_vec4_offset = Some(vec4_count - 1);
        demoted_bits[h.index()] = true;
        demoted += 1;
    }

    if demoted > 0 {
        for ep in &mut module.entry_points {
            rewrite_demoted_static_cb_bufs_in_func(&mut ep.function, &demoted_bits);
        }
        for (_, func) in module.functions.iter_mut() {
            rewrite_demoted_static_cb_bufs_in_func(func, &demoted_bits);
        }
    }
    demoted
}

fn collect_call_arg_globals(module: &Module) -> Vec<bool> {
    let mut used = vec![false; module.global_variables.len()];
    fn scan_block(block: &Block, func: &Function, used: &mut [bool]) {
        for stmt in block.iter() {
            match stmt {
                Statement::Call { arguments, .. } => {
                    for &arg in arguments {
                        if let Some(g) = trace_root_global_in_func(func, arg)
                            && g.index() < used.len()
                        {
                            used[g.index()] = true;
                        }
                    }
                }
                Statement::Block(inner) => scan_block(inner, func, used),
                Statement::If { accept, reject, .. } => {
                    scan_block(accept, func, used);
                    scan_block(reject, func, used);
                }
                Statement::Switch { cases, .. } => {
                    for case in cases {
                        scan_block(&case.body, func, used);
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    scan_block(body, func, used);
                    scan_block(continuing, func, used);
                }
                _ => {}
            }
        }
    }
    for ep in &module.entry_points {
        scan_block(&ep.function.body, &ep.function, &mut used);
    }
    for (_, func) in module.functions.iter() {
        scan_block(&func.body, func, &mut used);
    }
    used
}

fn collect_array_length_globals(module: &Module) -> Vec<bool> {
    let mut used = vec![false; module.global_variables.len()];
    let mut scan_fn = |func: &Function| {
        for (_, expr) in func.expressions.iter() {
            if let Expression::ArrayLength(base) = *expr
                && let Some(g) = trace_root_global_in_func(func, base)
                && g.index() < used.len()
            {
                used[g.index()] = true;
            }
        }
    };
    for ep in &module.entry_points {
        scan_fn(&ep.function);
    }
    for (_, func) in module.functions.iter() {
        scan_fn(func);
    }
    used
}

fn collect_written_image_globals(module: &Module) -> Vec<bool> {
    let mut written = vec![false; module.global_variables.len()];
    fn scan_block(block: &Block, func: &Function, written: &mut [bool]) {
        for stmt in block.iter() {
            match stmt {
                Statement::ImageStore { image, .. } | Statement::ImageAtomic { image, .. } => {
                    if let Some(g) = trace_root_global_in_func(func, *image)
                        && g.index() < written.len()
                    {
                        written[g.index()] = true;
                    }
                }
                Statement::Block(inner) => scan_block(inner, func, written),
                Statement::If { accept, reject, .. } => {
                    scan_block(accept, func, written);
                    scan_block(reject, func, written);
                }
                Statement::Switch { cases, .. } => {
                    for case in cases {
                        scan_block(&case.body, func, written);
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    scan_block(body, func, written);
                    scan_block(continuing, func, written);
                }
                _ => {}
            }
        }
    }
    for ep in &module.entry_points {
        scan_block(&ep.function.body, &ep.function, &mut written);
    }
    for (_, func) in module.functions.iter() {
        scan_block(&func.body, func, &mut written);
    }
    written
}

/// Conservative check for whether a Naga type is 100% valid in WebGPU baseline `var<uniform>`
/// (no runtime-sized arrays, atomics, or opaque types; 16-byte array strides and struct member
/// alignment rules; total byte size `1..=65536`).
fn is_strict_uniform_compatible_type(module: &Module, ty: Handle<Type>, depth: usize) -> Option<u32> {
    const MAX_UNIFORM_BYTES: u32 = 65_536;
    if depth > 32 || ty.index() >= module.types.len() {
        return None;
    }
    match &module.types[ty].inner {
        TypeInner::Scalar(s) => match s.kind {
            ScalarKind::Float | ScalarKind::Sint | ScalarKind::Uint if s.width == 4 => Some(4),
            _ => None,
        },
        TypeInner::Vector { size, scalar } => match scalar.kind {
            ScalarKind::Float | ScalarKind::Sint | ScalarKind::Uint if scalar.width == 4 => {
                Some((*size as u32) * 4)
            }
            _ => None,
        },
        TypeInner::Matrix {
            columns,
            rows,
            scalar,
        } => {
            if scalar.kind != ScalarKind::Float || scalar.width != 4 {
                return None;
            }
            let col_stride = match rows {
                VectorSize::Bi => 8u32,
                VectorSize::Tri | VectorSize::Quad => 16u32,
            };
            let bytes = (*columns as u32).checked_mul(col_stride)?;
            (bytes <= MAX_UNIFORM_BYTES).then_some(bytes)
        }
        TypeInner::Array {
            base,
            size: ArraySize::Constant(count),
            stride,
        } => {
            if *stride == 0 || !stride.is_multiple_of(16) {
                return None;
            }
            let _ = is_strict_uniform_compatible_type(module, *base, depth + 1)?;
            let bytes = stride.checked_mul(count.get())?;
            (bytes <= MAX_UNIFORM_BYTES).then_some(bytes)
        }
        TypeInner::Struct { members, span } => {
            if members.is_empty() || *span == 0 || *span > MAX_UNIFORM_BYTES {
                return None;
            }
            for (idx, m) in members.iter().enumerate() {
                let m_size = is_strict_uniform_compatible_type(module, m.ty, depth + 1)?;
                let is_struct_or_array = matches!(
                    module.types[m.ty].inner,
                    TypeInner::Struct { .. } | TypeInner::Array { .. }
                );
                if is_struct_or_array && !m.offset.is_multiple_of(16) {
                    return None;
                }
                if matches!(module.types[m.ty].inner, TypeInner::Struct { .. }) {
                    let padded = m_size.checked_add(15)? & !15;
                    let next_off = members.get(idx + 1).map_or(*span, |n| n.offset);
                    if next_off < m.offset.checked_add(padded)? {
                        return None;
                    }
                }
            }
            Some(*span)
        }
        _ => None,
    }
}

/// Ensure a `Literal::I32(0)` expression exists in `func.expressions` at an index strictly `< min_idx`.
/// Reuses an existing `Literal::I32(0)` if one already precedes `min_idx`; otherwise inserts a new
/// `Literal::I32(0)` at index `0` and shifts all existing expression handles by `+1`.
fn ensure_i32_zero_before(func: &mut Function, min_idx: usize) -> Handle<Expression> {
    for (h, expr) in func.expressions.iter() {
        if h.index() >= min_idx {
            break;
        }
        if matches!(expr, Expression::Literal(Literal::I32(0))) {
            return h;
        }
    }

    let old_len = func.expressions.len();
    let mut new_exprs: Arena<Expression> = Arena::new();
    let zero_h = new_exprs.append(Expression::Literal(Literal::I32(0)), Span::UNDEFINED);
    let mut old_to_new: Vec<Handle<Expression>> = Vec::with_capacity(old_len);
    for (old_h, expr) in func.expressions.iter() {
        let mut cloned = expr.clone();
        remap_expr_handles(&mut cloned, &mut |child| old_to_new[child.index()]);
        let new_h = new_exprs.append(cloned, func.expressions.get_span(old_h));
        old_to_new.push(new_h);
    }

    let map_h = |h: Handle<Expression>| old_to_new[h.index()];
    let emit_fn = |range: Range<Expression>, out_block: &mut Block, span: Span| {
        if let Some((first, last)) = range.first_and_last() {
            out_block.push(
                Statement::Emit(Range::new_from_bounds(map_h(first), map_h(last))),
                span,
            );
        }
    };
    remap_block_with_emit(&mut func.body, &map_h, &emit_fn);

    for (_, lv) in func.local_variables.iter_mut() {
        if let Some(ref mut init) = lv.init {
            *init = map_h(*init);
        }
    }
    if !func.named_expressions.is_empty() {
        let old_named = std::mem::take(&mut func.named_expressions);
        let mut new_named = FastIndexMap::default();
        for (old_h, name) in old_named {
            new_named.insert(map_h(old_h), name);
        }
        func.named_expressions = new_named;
    }
    func.expressions = new_exprs;
    zero_h
}

/// Patch `ImageLoad { level: None }` on any global whose bit is set in `patched_globals` to
/// `level: Some(0i32)` across all entry points and helper functions.
fn patch_image_load_level_zero(module: &mut Module, patched_globals: &[bool]) {
    let patch_fn = |func: &mut Function| {
        let mut min_load_idx: Option<usize> = None;
        for (expr_h, expr) in func.expressions.iter() {
            if let Expression::ImageLoad {
                image,
                level: None,
                ..
            } = *expr
                && let Some(g) = trace_root_global_in_func(func, image)
                && patched_globals.get(g.index()).copied().unwrap_or(false)
            {
                min_load_idx = Some(min_load_idx.map_or(expr_h.index(), |m| m.min(expr_h.index())));
            }
        }
        let Some(earliest) = min_load_idx else {
            return;
        };
        let zero_i32 = ensure_i32_zero_before(func, earliest);
        let mut to_patch = Vec::new();
        for (expr_h, expr) in func.expressions.iter() {
            if let Expression::ImageLoad {
                image,
                level: None,
                ..
            } = *expr
                && let Some(g) = trace_root_global_in_func(func, image)
                && patched_globals.get(g.index()).copied().unwrap_or(false)
            {
                to_patch.push(expr_h);
            }
        }
        for expr_h in to_patch {
            if let Expression::ImageLoad { ref mut level, .. } = func.expressions[expr_h] {
                *level = Some(zero_i32);
            }
        }
    };
    for ep in &mut module.entry_points {
        patch_fn(&mut ep.function);
    }
    for (_, func) in module.functions.iter_mut() {
        patch_fn(func);
    }
}

/// Demote strictly read-only storage textures (`ImageClass::Storage` with zero `ImageStore` or
/// `ImageAtomic` uses) to sampled textures (`ImageClass::Sampled`) when `storage_textures` exceed
/// `limits.max_storage_textures`.
///
/// First folds any read-only storage texture whose canonical alias source + `(dim, arrayed,
/// scalar_kind)` already matches an existing sampled texture (consuming zero extra sampled
/// texture slots, even when `sampled_textures >= limits.max_sampled_textures`), then demotes
/// remaining candidates within `sampled_textures` headroom.
fn demote_readonly_storage_textures(
    module: &mut Module,
    mut bindings: Option<&mut Vec<WgslBindingInfo>>,
    skip_runtime_group: bool,
    limits: StageBindingLimits,
) -> usize {
    let mut total_reduced = 0usize;

    // Phase 1: Fold read-only storage textures into an existing compatible sampled texture
    // sharing the exact same canonical alias source (0 extra sampled texture slots).
    if let Some(bvec) = bindings.as_deref_mut() {
        let counts = StageBindingCounts::from_wgsl_bindings(bvec, false, false);
        if counts.storage_textures > limits.max_storage_textures {
            let known_table_sgprs = KnownTableSgprs::from_bindings(bvec);
            let mut sampled_by_key: BTreeMap<
                (WgslBindingSource, ImageDimension, bool, ScalarKind),
                ((u32, u32), Handle<GlobalVariable>, usize),
            > = BTreeMap::new();
            let mut lane_merges: Vec<(usize, WgslBindingSource)> = Vec::new();
            let mut actions: Vec<GlobalAction> = Vec::new();
            let mut patched_bits: Vec<bool> = Vec::new();
            let mut folded_here = 0usize;
            {
                let slot_index = SlotIndex::new(bvec);
                for (h, var) in module.global_variables.iter() {
                    if var.space != AddressSpace::Handle {
                        continue;
                    }
                    let Some(rb) = var.binding else {
                        continue;
                    };
                    if skip_runtime_group && rb.group == RUNTIME_OWNED_GROUP {
                        continue;
                    }
                    let TypeInner::Image {
                        dim,
                        arrayed,
                        class:
                            ImageClass::Sampled {
                                kind: scalar_kind,
                                multi: false,
                            },
                    } = module.types[var.ty].inner
                    else {
                        continue;
                    };
                    let Some(b_idx) = slot_index.get(rb.group, rb.binding) else {
                        continue;
                    };
                    let Some(raw_src) = bvec[b_idx].source else {
                        continue;
                    };
                    let canon =
                        dedup_alias_source(raw_src, &|sgpr| known_table_sgprs.contains(sgpr));
                    let slot = (rb.group, rb.binding);
                    sampled_by_key
                        .entry((canon, dim, arrayed, scalar_kind))
                        .and_modify(|cur| {
                            if slot < cur.0 {
                                *cur = (slot, h, b_idx);
                            }
                        })
                        .or_insert((slot, h, b_idx));
                }
                if !sampled_by_key.is_empty() {
                    let written = collect_written_image_globals(module);
                    let call_args = collect_call_arg_globals(module);
                    let num_globals = module.global_variables.len();
                    patched_bits.resize(num_globals, false);
                    for (h, var) in module.global_variables.iter() {
                        if var.space != AddressSpace::Handle
                            || written[h.index()]
                            || call_args[h.index()]
                        {
                            continue;
                        }
                        let Some(rb) = var.binding else {
                            continue;
                        };
                        if skip_runtime_group && rb.group == RUNTIME_OWNED_GROUP {
                            continue;
                        }
                        let TypeInner::Image {
                            dim,
                            arrayed,
                            class: ImageClass::Storage { format, access },
                        } = module.types[var.ty].inner
                        else {
                            continue;
                        };
                        if access.contains(StorageAccess::ATOMIC) || dim == ImageDimension::Cube {
                            continue;
                        }
                        let Some(scalar_kind) = storage_format_to_sampled_scalar_kind(format) else {
                            continue;
                        };
                        let Some(b_idx) = slot_index.get(rb.group, rb.binding) else {
                            continue;
                        };
                        let Some(raw_src) = bvec[b_idx].source else {
                            continue;
                        };
                        let canon =
                            dedup_alias_source(raw_src, &|sgpr| known_table_sgprs.contains(sgpr));
                        if let Some(&(_, target_h, target_bidx)) =
                            sampled_by_key.get(&(canon, dim, arrayed, scalar_kind))
                            && target_h != h
                        {
                            if actions.is_empty() {
                                actions.resize(num_globals, GlobalAction::Keep);
                            }
                            actions[h.index()] = GlobalAction::Redirect(target_h);
                            patched_bits[h.index()] = true;
                            lane_merges.push((target_bidx, raw_src));
                            folded_here += 1;
                        }
                    }
                }
            }
            if folded_here > 0 {
                for (target_bidx, src) in lane_merges {
                    merge_lane_max_count(&mut bvec[target_bidx].source, Some(src));
                }
                patch_image_load_level_zero(module, &patched_bits);
                rebuild_globals_with_remap(module, &actions);
                sync_bindings_with_module(module, bvec);
                total_reduced += folded_here;
            }
        }
    }

    // Phase 2: Demote remaining strictly read-only storage textures within sampled-texture headroom.
    let counts = match bindings.as_deref() {
        Some(b) => StageBindingCounts::from_wgsl_bindings(b, false, false),
        None => StageBindingCounts::from_naga_module(module),
    };
    if counts.storage_textures <= limits.max_storage_textures
        || counts.sampled_textures >= limits.max_sampled_textures
    {
        return total_reduced;
    }
    let budget = (counts.storage_textures - limits.max_storage_textures)
        .min(limits.max_sampled_textures - counts.sampled_textures);

    let written = collect_written_image_globals(module);
    let call_args = collect_call_arg_globals(module);
    let mut candidates: Vec<((u32, u32), Handle<GlobalVariable>, ImageDimension, bool, ScalarKind)> =
        Vec::new();
    for (h, var) in module.global_variables.iter() {
        if var.space != AddressSpace::Handle {
            continue;
        }
        let Some(rb) = var.binding else {
            continue;
        };
        if skip_runtime_group && rb.group == RUNTIME_OWNED_GROUP {
            continue;
        }
        if written[h.index()] || call_args[h.index()] {
            continue;
        }
        let TypeInner::Image {
            dim,
            arrayed,
            class: ImageClass::Storage { format, access },
        } = module.types[var.ty].inner
        else {
            continue;
        };
        if access.contains(StorageAccess::ATOMIC) || dim == ImageDimension::Cube {
            continue;
        }
        let Some(scalar_kind) = storage_format_to_sampled_scalar_kind(format) else {
            continue;
        };
        candidates.push(((rb.group, rb.binding), h, dim, arrayed, scalar_kind));
    }
    if candidates.is_empty() {
        return total_reduced;
    }

    // Demote highest `(group, binding)` slots first for deterministic layouts.
    candidates.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let mut demoted_bits = vec![false; module.global_variables.len()];
    let mut demoted = 0usize;

    for (slot, h, dim, arrayed, scalar_kind) in candidates.into_iter().take(budget) {
        let sampled_ty = module.types.insert(
            Type {
                name: None,
                inner: TypeInner::Image {
                    dim,
                    arrayed,
                    class: ImageClass::Sampled {
                        kind: scalar_kind,
                        multi: false,
                    },
                },
            },
            Span::UNDEFINED,
        );
        module.global_variables[h].ty = sampled_ty;
        demoted_bits[h.index()] = true;
        if let Some(ref mut bvec) = bindings {
            if let Some(b) = bvec
                .iter_mut()
                .find(|b| b.group == slot.0 && b.binding == slot.1)
            {
                b.kind = sampled_texture_kind_str(dim, arrayed);
                b.storage_format = None;
            }
        }
        demoted += 1;
    }

    if demoted > 0 {
        patch_image_load_level_zero(module, &demoted_bits);
        total_reduced += demoted;
    }

    total_reduced
}

/// Prune every unreferenced `@group/@binding` global variable from a standalone [`naga::Module`]
/// (when `module.entry_points` is non-empty).
pub fn prune_unreferenced_naga_globals(module: &mut Module) -> usize {
    if module.entry_points.is_empty() || module.global_variables.is_empty() {
        return 0;
    }
    let referenced = collect_referenced_globals_bits(module);
    let mut actions: Vec<GlobalAction> = Vec::new();
    let mut pruned = 0usize;
    for (h, var) in module.global_variables.iter() {
        if var.binding.is_none() {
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
    }
    pruned
}

/// Losslessly compact per-stage resource bindings in a standalone [`naga::Module`] (e.g. SPIR-V /
/// WGSL lowered via `crate::lower`) ONLY when the module has entry points and exceeds `limits`:
/// 1. Prunes unreferenced `@group/@binding` globals (and transitively dead side-effect-free read
///    chains when still over limit).
/// 2. Promotes excess `var<uniform>` bindings (`> limits.max_uniform_buffers`) to
///    `var<storage, read>` when storage-buffer headroom exists and no pointer types conflict.
/// 3. Demotes excess fixed-size uniform-compatible `var<storage, read>` bindings
///    (`> limits.max_storage_buffers`, no `arrayLength`) to `var<uniform>` when uniform headroom
///    exists.
/// 4. Demotes excess strictly read-only storage textures (`> limits.max_storage_textures`, zero
///    writes) to sampled textures (`textureLoad(..., 0)`) when sampled-texture headroom exists.
pub fn compact_naga_stage_bindings(
    module: &mut Module,
    limits: StageBindingLimits,
) -> NagaStageBindingCompactStats {
    let mut stats = NagaStageBindingCompactStats::default();
    if module.entry_points.is_empty() {
        return stats;
    }
    let initial_audit = StageBindingLimitAudit::audit_naga_module(module, limits);
    if initial_audit.within_limits() {
        return stats;
    }

    // 1. Prune unreferenced resource globals across all classes.
    stats.dead_bindings_pruned += prune_unreferenced_naga_globals(module);
    if !StageBindingLimitAudit::audit_naga_module(module, limits).within_limits()
        && module_has_observable_output(module)
        && prune_dead_read_chains_in_module(module)
    {
        stats.dead_bindings_pruned += prune_unreferenced_naga_globals(module);
    }

    // 2. Uniform -> read-only-storage spillover when uniform_buffers > limit and storage headroom exists.
    let counts = StageBindingCounts::from_naga_module(module);
    if counts.uniform_buffers > limits.max_uniform_buffers
        && counts.storage_buffers < limits.max_storage_buffers
        && !module_has_local_pointer_in_space(module, |s| s == AddressSpace::Uniform)
    {
        let budget = (counts.uniform_buffers - limits.max_uniform_buffers)
            .min(limits.max_storage_buffers - counts.storage_buffers);
        let call_args = collect_call_arg_globals(module);
        let mut candidates: Vec<((u32, u32), Handle<GlobalVariable>)> = module
            .global_variables
            .iter()
            .filter_map(|(h, var)| {
                if var.space != AddressSpace::Uniform || call_args[h.index()] {
                    return None;
                }
                let rb = var.binding?;
                Some(((rb.group, rb.binding), h))
            })
            .collect();
        candidates.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        for (_, h) in candidates.into_iter().take(budget) {
            module.global_variables[h].space = AddressSpace::Storage {
                access: StorageAccess::LOAD,
            };
            stats.uniform_promoted_to_storage += 1;
        }
    }

    // 3. Fixed-size read-only-storage -> uniform reverse spillover when storage_buffers > limit
    //    and uniform headroom exists.
    let counts = StageBindingCounts::from_naga_module(module);
    if counts.storage_buffers > limits.max_storage_buffers
        && counts.uniform_buffers < limits.max_uniform_buffers
        && !module_has_local_pointer_in_space(module, |s| matches!(s, AddressSpace::Storage { .. }))
    {
        let budget = (counts.storage_buffers - limits.max_storage_buffers)
            .min(limits.max_uniform_buffers - counts.uniform_buffers);
        let call_args = collect_call_arg_globals(module);
        let array_len_globals = collect_array_length_globals(module);
        let mut candidates: Vec<((u32, u32), Handle<GlobalVariable>)> = module
            .global_variables
            .iter()
            .filter_map(|(h, var)| {
                let AddressSpace::Storage { access } = var.space else {
                    return None;
                };
                if access != StorageAccess::LOAD
                    || call_args[h.index()]
                    || array_len_globals[h.index()]
                {
                    return None;
                }
                let rb = var.binding?;
                let _ = is_strict_uniform_compatible_type(module, var.ty, 0)?;
                Some(((rb.group, rb.binding), h))
            })
            .collect();
        candidates.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        for (_, h) in candidates.into_iter().take(budget) {
            module.global_variables[h].space = AddressSpace::Uniform;
            stats.storage_demoted_to_uniform += 1;
        }
    }

    // 4. Strictly read-only storage texture -> sampled texture demotion when storage_textures > limit
    //    and sampled-texture headroom exists.
    stats.storage_texture_demoted_to_sampled +=
        demote_readonly_storage_textures(module, None, false, limits);

    stats
}

fn prune_unreferenced_and_preserved_bindings(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    rt_arena: bool,
    has_mesh_output: bool,
    preserve_when_within_limits: &BTreeSet<(u32, u32)>,
    limits: StageBindingLimits,
) -> usize {
    if module.global_variables.is_empty() {
        return 0;
    }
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
    let mut total_pruned = pruned_step2;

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
                    "texture_1d" | "texture_2d" | "texture_2d_array" | "texture_3d"
                    | "texture_cube" | "texture_cube_array" | "texture_depth_2d"
                    | "texture_depth_2d_array" | "texture_depth_cube"
                    | "texture_depth_cube_array" | "texture_multisampled_2d"
                    | "texture_depth_multisampled_2d" | "texture" => {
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
                total_pruned += 1;
            }
        }
    }

    if !actions.is_empty() {
        rebuild_globals_with_remap(module, &actions);
        sync_bindings_with_module(module, bindings);
    }
    total_pruned
}

/// Run the full post-lowering binding compaction pipeline on `module` and `bindings`:
/// 1. Deduplicate any bound globals sharing an identical canonical alias descriptor source and type.
/// 2. Prune unreferenced bound globals (excluding `preserve_when_within_limits` while within limits)
///    and, if the stage still exceeds `limits` while having observable outputs, eliminate
///    transitively dead side-effect-free read/sample/query chains and dead local stores to prune
///    any newly-dead uniform, storage, texture, or sampler bindings.
/// 3. If the stage still exceeds `limits.max_storage_buffers` (or needs headroom for UB spillover)
///    and has unreferenced bindings in `preserve_when_within_limits`, prune those unreferenced
///    placeholders from highest binding downward.
/// 4. Fold `Rdna2Cbv` globals (`var<storage, read>` always; excess non-`RootConstants`
///    `var<uniform>` when over `limits.max_uniform_buffers`) into any existing `array<u32>` or
///    `Rdna2Cbv` buffer sharing the exact same canonical alias source (0 extra slots), and
///    coalesce over-limit `RootConstants` read-only storage CBVs with constant offset addition.
/// 5. If the stage still exceeds `limits.max_uniform_buffers` and has storage-buffer headroom
///    (`counts.storage_buffers < limits.max_storage_buffers`), promote remaining excess
///    non-`RootConstants` `var<uniform>` bindings (highest binding downward) to
///    `var<storage, read>` across all stages (vertex, fragment, compute) without altering their
///    struct access syntax (`#2340`).
/// 6. If the stage still exceeds `limits.max_storage_buffers` and has uniform-buffer headroom,
///    demote eligible fixed-size uniform-compatible `var<storage, read>` bindings and static-only
///    promoted `cb_buf*: array<u32>` bindings back to `var<uniform>`.
/// 7. If the stage still exceeds `limits.max_storage_textures`, fold read-only storage textures
///    into matching sampled textures (0 extra slots) and demote remaining read-only storage
///    textures (zero writes) to sampled textures within headroom.
/// 8. If the stage still exceeds `limits.max_uniform_buffers` or `limits.max_storage_buffers`,
///    losslessly pack excess read-only buffers (`var<uniform> Rdna2Cbv` and `var<storage, read>`)
///    into `@group(3) @binding(5)` (`pg6_ro_pack`, `#2419`, `#663`).
/// 9. If the stage still exceeds `limits.max_storage_textures` and has at least one free storage
///    buffer slot (`counts.storage_buffers + 1 <= limits.max_storage_buffers`), losslessly spill
///    excess write-only `2d`/`3d` storage textures into `@group(3) @binding(6)` (`pg6_st_spill`,
///    `#2419`, `#663`).
pub fn compact_module_bindings(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    rt_arena: bool,
    has_mesh_output: bool,
    preserve_when_within_limits: &BTreeSet<(u32, u32)>,
    limits: StageBindingLimits,
) -> BindingPackStats {
    compact_module_bindings_with_packs(
        module,
        bindings,
        rt_arena,
        has_mesh_output,
        preserve_when_within_limits,
        limits,
    )
    .0
}

/// Same as [`compact_module_bindings`], additionally returning the optional [`StageRoPack`] table
/// produced by Step 8 when over-limit read-only buffers were packed into `@group(3) @binding(5)`.
pub fn compact_module_bindings_with_ro_pack(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    rt_arena: bool,
    has_mesh_output: bool,
    preserve_when_within_limits: &BTreeSet<(u32, u32)>,
    limits: StageBindingLimits,
) -> (BindingPackStats, Option<StageRoPack>) {
    let (stats, ro_pack, _st_spill) = compact_module_bindings_with_packs(
        module,
        bindings,
        rt_arena,
        has_mesh_output,
        preserve_when_within_limits,
        limits,
    );
    (stats, ro_pack)
}

/// Same as [`compact_module_bindings`], additionally returning both optional [`StageRoPack`]
/// (Step 8, `@group(3) @binding(5)`) and [`StageStSpill`] (Step 9, `@group(3) @binding(6)`) tables.
pub fn compact_module_bindings_with_packs(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    rt_arena: bool,
    has_mesh_output: bool,
    preserve_when_within_limits: &BTreeSet<(u32, u32)>,
    limits: StageBindingLimits,
) -> (BindingPackStats, Option<StageRoPack>, Option<StageStSpill>) {
    let mut stats = BindingPackStats::default();
    stats.duplicate_bindings_folded += deduplicate_module_bindings(module, bindings);

    // Steps 2 & 3: Prune unreferenced bound globals (and over-limit unreferenced preserved slots).
    stats.dead_bindings_pruned += prune_unreferenced_and_preserved_bindings(
        module,
        bindings,
        rt_arena,
        has_mesh_output,
        preserve_when_within_limits,
        limits,
    );

    // Step 3b: If any resource class still exceeds `limits` and the shader has observable outputs,
    // prune transitively dead side-effect-free read/sample/query chains and dead local stores,
    // then re-prune newly-unreferenced bindings across all classes.
    if !StageBindingLimitAudit::audit_wgsl_bindings(bindings, rt_arena, has_mesh_output, limits)
        .within_limits()
        && module_has_observable_output(module)
        && prune_dead_read_chains_in_module(module)
    {
        stats.dead_bindings_pruned += prune_unreferenced_and_preserved_bindings(
            module,
            bindings,
            rt_arena,
            has_mesh_output,
            preserve_when_within_limits,
            limits,
        );
    }

    // Step 4: Fold `Rdna2Cbv` globals into same-source `array<u32>` or cross-space `Rdna2Cbv`
    // buffers, and coalesce over-limit constant-offset `RootConstants` read-only storage CBVs.
    let (sbuf_folded, cbv_merged) =
        fold_cbv_into_existing_storage_buffers(module, bindings, rt_arena, has_mesh_output, limits);
    stats.duplicate_bindings_folded += sbuf_folded;
    stats.cbv_merged_into_storage += cbv_merged;

    let (x_sbuf_folded, x_cbv_merged) = fold_same_source_cbv_across_address_spaces(
        module,
        bindings,
        rt_arena,
        has_mesh_output,
        limits,
    );
    stats.duplicate_bindings_folded += x_sbuf_folded;
    stats.cbv_merged_into_storage += x_cbv_merged;

    stats.duplicate_bindings_folded += coalesce_root_constant_readonly_storage_buffers(
        module,
        bindings,
        rt_arena,
        has_mesh_output,
        limits,
    );

    // Step 4b: When still over limit (or needing storage/uniform/sampled headroom for spillover
    // or storage-texture demotion), collapse duplicate `source: None` (unresolved) read-only
    // bindings of compatible types onto one shared unresolved primary and cross-fold unresolved
    // `Rdna2Cbv` <-> `read-only-storage` bindings. Runs BEFORE Step 5/6/7 so freed slots
    // immediately unlock uniform spillover, reverse spillover, and storage-texture demotion.
    let (unres_folded, unres_cbv_merged) = unresolved::collapse_unresolved_readonly_bindings(
        module,
        bindings,
        rt_arena,
        has_mesh_output,
        limits,
    );
    stats.duplicate_bindings_folded += unres_folded;
    stats.cbv_merged_into_storage += unres_cbv_merged;

    // Step 5: Post-compaction uniform -> read-only-storage spillover (#2340) across vertex,
    // fragment, and compute stages. Iterates when post-promotion deduplication frees more storage
    // headroom while uniform buffers remain over limit.
    if !module_has_local_pointer_in_space(module, |s| s == AddressSpace::Uniform) {
        for _ in 0..4 {
            let post_counts =
                StageBindingCounts::from_wgsl_bindings(bindings, rt_arena, has_mesh_output);
            if post_counts.uniform_buffers <= limits.max_uniform_buffers
                || post_counts.storage_buffers >= limits.max_storage_buffers
            {
                break;
            }
            let promote_budget = (post_counts.uniform_buffers - limits.max_uniform_buffers)
                .min(limits.max_storage_buffers - post_counts.storage_buffers);
            let call_args = collect_call_arg_globals(module);
            let mut candidates: Vec<((u32, u32), Handle<GlobalVariable>, usize)> = {
                let slot_index = SlotIndex::new(bindings);
                module
                    .global_variables
                    .iter()
                    .filter_map(|(h, var)| {
                        if var.space != AddressSpace::Uniform || call_args[h.index()] {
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
            if candidates.is_empty() {
                break;
            }
            // Promote highest binding indices first for deterministic layout.
            candidates.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            let mut promoted_here = 0usize;
            for (_, h, b_idx) in candidates.into_iter().take(promote_budget) {
                module.global_variables[h].space = AddressSpace::Storage {
                    access: StorageAccess::LOAD,
                };
                bindings[b_idx].kind = "read-only-storage";
                bindings[b_idx].min_binding_size_bytes = None;
                bindings[b_idx].highest_vec4_offset = None;
                stats.uniform_promoted_to_storage += 1;
                promoted_here += 1;
            }
            if promoted_here == 0 {
                break;
            }
            let folded = deduplicate_module_bindings(module, bindings);
            stats.duplicate_bindings_folded += folded;
            if folded == 0 {
                break;
            }
        }
    }

    // Step 6: Reverse spillover — if storage buffers still exceed `limits.max_storage_buffers`
    // and uniform buffers have headroom, demote fixed-size uniform-compatible `var<storage, read>`
    // globals (and static-only promoted `cb_buf*: array<u32>` globals) back to `var<uniform>`.
    let mut demoted_to_uniform = 0usize;
    let post_counts = StageBindingCounts::from_wgsl_bindings(bindings, rt_arena, has_mesh_output);
    if post_counts.storage_buffers > limits.max_storage_buffers
        && post_counts.uniform_buffers < limits.max_uniform_buffers
        && !module_has_local_pointer_in_space(module, |s| matches!(s, AddressSpace::Storage { .. }))
    {
        let demote_budget = (post_counts.storage_buffers - limits.max_storage_buffers)
            .min(limits.max_uniform_buffers - post_counts.uniform_buffers);
        let call_args = collect_call_arg_globals(module);
        let array_len_globals = collect_array_length_globals(module);
        let mut candidates: Vec<((u32, u32), Handle<GlobalVariable>, usize, u32)> = {
            let slot_index = SlotIndex::new(bindings);
            module
                .global_variables
                .iter()
                .filter_map(|(h, var)| {
                    let AddressSpace::Storage { access } = var.space else {
                        return None;
                    };
                    if access != StorageAccess::LOAD
                        || call_args[h.index()]
                        || array_len_globals[h.index()]
                    {
                        return None;
                    }
                    let rb = var.binding?;
                    if rb.group == RUNTIME_OWNED_GROUP {
                        return None;
                    }
                    let vec4_count = if let Some(cnt) = is_rdna2_cbv_vec4_u32_struct(module, var.ty)
                    {
                        cnt
                    } else {
                        let span = is_strict_uniform_compatible_type(module, var.ty, 0)?;
                        if span == 0 || !span.is_multiple_of(16) {
                            return None;
                        }
                        span / 16
                    };
                    if vec4_count == 0 || vec4_count > 4096 {
                        return None;
                    }
                    let b_idx = slot_index.get(rb.group, rb.binding)?;
                    if bindings[b_idx].kind != "read-only-storage" {
                        return None;
                    }
                    Some(((rb.group, rb.binding), h, b_idx, vec4_count))
                })
                .collect()
        };
        candidates.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        for (_, h, b_idx, vec4_count) in candidates.into_iter().take(demote_budget) {
            module.global_variables[h].space = AddressSpace::Uniform;
            bindings[b_idx].kind = "uniform";
            bindings[b_idx].min_binding_size_bytes = Some(vec4_count * 16);
            bindings[b_idx].highest_vec4_offset = Some(vec4_count - 1);
            demoted_to_uniform += 1;
        }
    }
    demoted_to_uniform +=
        demote_static_cb_buf_to_uniform(module, bindings, rt_arena, has_mesh_output, limits);
    if demoted_to_uniform > 0 {
        stats.duplicate_bindings_folded += deduplicate_module_bindings(module, bindings);
    }

    // Step 7: Fold read-only storage textures into matching sampled textures (0 extra slots) and
    // demote remaining strictly read-only storage textures (zero writes) to sampled textures.
    let st_reduced = demote_readonly_storage_textures(module, Some(bindings), true, limits);
    if st_reduced > 0 {
        stats.duplicate_bindings_folded += deduplicate_module_bindings(module, bindings);
    }

    // Step 8: Lossless over-limit read-only buffer compaction (`ro_pack`, `@group(3) @binding(5)`).
    let ro_pack =
        ro_pack::pack_over_limit_readonly_buffers(module, bindings, rt_arena, has_mesh_output, limits);

    // Step 9: Lossless over-limit write-only storage-texture spill (`st_spill`, `@group(3) @binding(6)`).
    let st_spill = st_spill::spill_over_limit_storage_textures(
        module,
        bindings,
        rt_arena,
        has_mesh_output,
        limits,
    );

    (stats, ro_pack, st_spill)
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
            index_offset: None,
        };
        let h_mul_pow2 = CbvIndexedHeapSource {
            cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
            byte_offset: 16,
            shift: 0,
            bit_offset: 0,
            mask: u32::MAX,
            stride: 32,
            index_offset: None,
        };
        let h_redundant_stride = CbvIndexedHeapSource {
            cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
            byte_offset: 16,
            shift: 5,
            bit_offset: 0,
            mask: u32::MAX,
            stride: 32,
            index_offset: None,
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
            index_offset: None,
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
            sample_type: None,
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
                index_offset: None,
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
                index_offset: None,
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
                sample_type: None,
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
                sample_type: None,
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
                sample_type: None,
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
                sample_type: None,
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
                    index_offset: None,
                }),
                7 => WgslBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
                    cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
                    byte_offset: 0,
                    shift: 0,
                    bit_offset: 0,
                    mask: u32::MAX,
                    stride: 32,
                    index_offset: None,
                }),
                _ => WgslBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
                    cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
                    byte_offset: 4,
                    shift: 5,
                    bit_offset: 0,
                    mask: u32::MAX,
                    stride: 32,
                    index_offset: None,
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
                sample_type: None,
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
                sample_type: None,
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
                    sample_type: None,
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
                            index_offset: None,
                        },
                    )),
                    unresolved_reason: None,
                    sample_type: None,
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
                sample_type: None,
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
                sample_type: None,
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
                sample_type: None,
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
                sample_type: None,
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
                sample_type: None,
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

    #[test]
    fn canonicalizes_resource_sampler_heap_pow2_stride_shift_mask_and_nonzero_root_table() {
        // Non-zero v2 RootDescriptor.table_byte_offset proves `user_sgpr` is a table pointer.
        let bindings = vec![WgslBindingInfo {
            group: 0,
            binding: 0,
            kind: "uniform",
            name: "cb0".to_string(),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: Some(16),
            highest_vec4_offset: Some(0),
            source: Some(WgslBindingSource::RootDescriptor {
                user_sgpr: 4,
                table_byte_offset: Some(32),
            }),
            unresolved_reason: None,
            sample_type: None,
        }];
        let known = collect_known_table_sgprs(&bindings);
        assert!(known.contains(&4));
        assert_eq!(
            canonicalize_binding_source(
                WgslBindingSource::RootDescriptor {
                    user_sgpr: 4,
                    table_byte_offset: None,
                },
                &known
            ),
            WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0,
            }
        );

        // ResourceHeap / SamplerHeap power-of-two stride vs shift canonicalization.
        let rh_shift = WgslBindingSource::ResourceHeap {
            base_user_sgpr: 6,
            stride: 0,
            index_user_sgpr: 8,
            index_shift: 5,
        };
        let rh_mul = WgslBindingSource::ResourceHeap {
            base_user_sgpr: 6,
            stride: 32,
            index_user_sgpr: 8,
            index_shift: 0,
        };
        let rh_red = WgslBindingSource::ResourceHeap {
            base_user_sgpr: 6,
            stride: 32,
            index_user_sgpr: 8,
            index_shift: 5,
        };
        assert_eq!(
            canonicalize_binding_source(rh_shift, &known),
            canonicalize_binding_source(rh_mul, &known)
        );
        assert_eq!(
            canonicalize_binding_source(rh_shift, &known),
            canonicalize_binding_source(rh_red, &known)
        );

        let sh_shift = WgslBindingSource::SamplerHeap {
            base_user_sgpr: 7,
            stride: 0,
            index_user_sgpr: 9,
            index_shift: 4,
        };
        let sh_mul = WgslBindingSource::SamplerHeap {
            base_user_sgpr: 7,
            stride: 16,
            index_user_sgpr: 9,
            index_shift: 0,
        };
        assert_eq!(
            canonicalize_binding_source(sh_shift, &known),
            canonicalize_binding_source(sh_mul, &known)
        );

        // `s_lshr_b32(..., 16)` (mask=u32::MAX) vs `s_bfe_u32(..., 16, 16)` (mask=0xFFFF).
        let cbv_lshr = CbvIndexedHeapSource {
            cbv: CbvRefSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0,
            },
            byte_offset: 12,
            shift: 5,
            bit_offset: 16,
            mask: u32::MAX,
            stride: 0,
            index_offset: None,
        };
        let cbv_bfe = CbvIndexedHeapSource {
            mask: 0xFFFF,
            ..cbv_lshr
        };
        assert_eq!(
            canonicalize_binding_source(WgslBindingSource::CbvIndexedResourceHeap(cbv_lshr), &known),
            canonicalize_binding_source(WgslBindingSource::CbvIndexedResourceHeap(cbv_bfe), &known)
        );
    }

    #[test]
    fn folds_uniform_and_storage_rdna2_cbv_into_existing_runtime_u32_storage_buffer() {
        let mut wgsl = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 4> }\n");
        let mut bindings = Vec::new();
        // 13 live uniform buffers (1 over D3D12 limit of 12).
        // `cb12` aliases `sb0` via ResourceHeap pow2 stride=32 vs shift=5!
        for i in 0..13u32 {
            let _ = writeln!(wgsl, "@group(0) @binding({i}) var<uniform> cb{i}: Rdna2Cbv;");
            let source = if i == 12 {
                WgslBindingSource::ResourceHeap {
                    base_user_sgpr: 6,
                    stride: 32,
                    index_user_sgpr: 8,
                    index_shift: 0,
                }
            } else {
                WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: i * 32,
                }
            };
            bindings.push(WgslBindingInfo {
                group: 0,
                binding: i,
                kind: "uniform",
                name: format!("cb{i}"),
                view_dimension: None,
                storage_format: None,
                min_binding_size_bytes: Some(64),
                highest_vec4_offset: Some(3),
                source: Some(source),
                unresolved_reason: None,
                sample_type: None,
            });
        }
        // 16 live `array<u32>` storage buffers (0 headroom!) + 1 `var<storage, read> Rdna2Cbv`
        // (`cb_ro`) aliasing `sb1` = 17 storage buffers total.
        for i in 0..16u32 {
            let b = 20 + i;
            let access = if i == 0 { "read" } else { "read_write" };
            let _ = writeln!(wgsl, "@group(0) @binding({b}) var<storage, {access}> sb{i}: array<u32>;");
            let source = if i == 0 {
                WgslBindingSource::ResourceHeap {
                    base_user_sgpr: 6,
                    stride: 0,
                    index_user_sgpr: 8,
                    index_shift: 5,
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
                kind: if i == 0 { "read-only-storage" } else { "storage" },
                name: format!("sb{i}"),
                view_dimension: None,
                storage_format: None,
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                source: Some(source),
                unresolved_reason: None,
                sample_type: None,
            });
        }
        wgsl.push_str("@group(0) @binding(40) var<storage, read> cb_ro: Rdna2Cbv;\n");
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: 40,
            kind: "read-only-storage",
            name: "cb_ro".to_string(),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0x420, // exact same source as sb1!
            }),
            unresolved_reason: None,
            sample_type: None,
        });

        wgsl.push_str(
            "@compute @workgroup_size(1, 1, 1)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
             var acc: u32 = 0u;\n",
        );
        for i in 0..12u32 {
            let _ = writeln!(wgsl, "  acc = acc + cb{i}.data[0].x;");
        }
        // Exercise BOTH static scalar/vec4 loads and dynamic-index loads on folded CBVs.
        wgsl.push_str("  let idx: u32 = gid.x & 3u;\n");
        wgsl.push_str("  let v12 = cb12.data[idx];\n");
        wgsl.push_str("  acc = acc + v12.x + v12.w + cb12.data[2].y;\n");
        wgsl.push_str("  let vro = cb_ro.data[1];\n");
        wgsl.push_str("  acc = acc + vro.z + cb_ro.data[idx].x;\n");
        for i in 0..16u32 {
            let _ = writeln!(wgsl, "  acc = acc + sb{i}[0];");
        }
        for i in 1..16u32 {
            let _ = writeln!(wgsl, "  sb{i}[0] = acc;");
        }
        wgsl.push_str("}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse input wgsl");
        let limits = StageBindingLimits::webgpu_d3d12();
        let stats = compact_module_bindings(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );

        assert_eq!(stats.cbv_merged_into_storage, 1);
        assert_eq!(stats.duplicate_bindings_folded, 1);
        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
        assert!(audit.within_limits(), "audit must pass: {audit:?}");
        assert_eq!(audit.counts.uniform_buffers, 12);
        assert_eq!(audit.counts.storage_buffers, 16);
        assert!(!bindings.iter().any(|b| b.name == "cb12"));
        assert!(!bindings.iter().any(|b| b.name == "cb_ro"));
        let emitted = validate_and_roundtrip(&module);
        assert!(!emitted.contains("cb12"));
        assert!(!emitted.contains("cb_ro"));
        assert!(emitted.contains("arrayLength"));
    }

    #[test]
    fn reverse_spills_fixed_size_readonly_storage_cbv_to_uniform_when_storage_over_limit() {
        let mut wgsl = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 4> }\n");
        let mut bindings = Vec::new();
        // 4 uniform buffers (8 slots of uniform headroom) + 16 runtime-sized storage buffers
        // + 2 fixed-size `var<storage, read> Rdna2Cbv` = 18 storage buffers (> 16).
        for i in 0..4u32 {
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
                sample_type: None,
            });
        }
        for i in 0..16u32 {
            let b = 10 + i;
            let _ = writeln!(wgsl, "@group(0) @binding({b}) var<storage, read_write> sb{i}: array<u32>;");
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
                    table_byte_offset: 0x200 + i * 32,
                }),
                unresolved_reason: None,
                sample_type: None,
            });
        }
        for i in 0..2u32 {
            let b = 30 + i;
            let _ = writeln!(wgsl, "@group(0) @binding({b}) var<storage, read> ro_cb{i}: Rdna2Cbv;");
            bindings.push(WgslBindingInfo {
                group: 0,
                binding: b,
                kind: "read-only-storage",
                name: format!("ro_cb{i}"),
                view_dimension: None,
                storage_format: None,
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                source: Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0x500 + i * 32,
                }),
                unresolved_reason: None,
                sample_type: None,
            });
        }
        wgsl.push_str("@compute @workgroup_size(1, 1, 1)\nfn main() {\n  var acc: u32 = 0u;\n");
        for i in 0..4u32 {
            let _ = writeln!(wgsl, "  acc = acc + cb{i}.data[0].x;");
        }
        wgsl.push_str("  acc = acc + ro_cb0.data[1].y + ro_cb1.data[3].w;\n");
        for i in 0..16u32 {
            let _ = writeln!(wgsl, "  sb{i}[0] = acc;");
        }
        wgsl.push_str("}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse input wgsl");
        let limits = StageBindingLimits::webgpu_d3d12();
        let _ = compact_module_bindings(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );

        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
        assert!(audit.within_limits(), "audit must pass after reverse spillover: {audit:?}");
        assert_eq!(audit.counts.uniform_buffers, 6);
        assert_eq!(audit.counts.storage_buffers, 16);
        for name in ["ro_cb0", "ro_cb1"] {
            let b = bindings.iter().find(|b| b.name == name).expect("demoted binding");
            assert_eq!(b.kind, "uniform");
            assert_eq!(b.min_binding_size_bytes, Some(64));
            assert_eq!(b.highest_vec4_offset, Some(3));
        }
        validate_and_roundtrip(&module);
    }

    #[test]
    fn demotes_readonly_storage_textures_to_sampled_textures_when_over_limit() {
        let mut wgsl = String::new();
        let mut bindings = Vec::new();
        // 8 write-only storage textures + 2 read-only storage textures (`rgba8unorm`, `r32uint`)
        // = 10 storage textures (> 8 D3D12 limit), with 2 sampled textures (14 slots headroom).
        for i in 0..8u32 {
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({i}) var uav{i}: texture_storage_2d<rgba8unorm, write>;"
            );
            bindings.push(WgslBindingInfo {
                group: 0,
                binding: i,
                kind: "storage-texture",
                name: format!("uav{i}"),
                view_dimension: Some("2d"),
                storage_format: Some(WGPU_STORAGE_FORMAT_RGBA8_UNORM),
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                source: Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: i * 32,
                }),
                unresolved_reason: None,
                sample_type: None,
            });
        }
        wgsl.push_str("@group(0) @binding(8) var ro_f: texture_storage_2d<rgba8unorm, read>;\n");
        wgsl.push_str("@group(0) @binding(9) var ro_u: texture_storage_2d<r32uint, read>;\n");
        wgsl.push_str("@group(0) @binding(10) var srv0: texture_2d<f32>;\n");
        wgsl.push_str("@group(0) @binding(11) var srv1: texture_2d<f32>;\n");
        for (b, name, kind, fmt) in [
            (8u32, "ro_f", "storage-texture", Some(WGPU_STORAGE_FORMAT_RGBA8_UNORM)),
            (9u32, "ro_u", "storage-texture", Some(32u8)),
            (10u32, "srv0", "texture_2d", None),
            (11u32, "srv1", "texture_2d", None),
        ] {
            bindings.push(WgslBindingInfo {
                group: 0,
                binding: b,
                kind,
                name: name.to_string(),
                view_dimension: Some("2d"),
                storage_format: fmt,
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                source: Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: b * 32,
                }),
                unresolved_reason: None,
                sample_type: None,
            });
        }
        wgsl.push_str(
            "@compute @workgroup_size(1, 1, 1)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
             let p = vec2<i32>(i32(gid.x), i32(gid.y));\n\
             let a = textureLoad(ro_f, p);\n\
             let b = textureLoad(ro_u, p);\n\
             let c = textureLoad(srv0, p, 0) + textureLoad(srv1, p, 0);\n\
             let out_c = a + c + vec4<f32>(f32(b.x), 0.0, 0.0, 1.0);\n",
        );
        for i in 0..8u32 {
            let _ = writeln!(wgsl, "  textureStore(uav{i}, p, out_c);");
        }
        wgsl.push_str("}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse input wgsl");
        let limits = StageBindingLimits::webgpu_d3d12();
        let _ = compact_module_bindings(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );

        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
        assert!(audit.within_limits(), "audit must pass after read-only ST demotion: {audit:?}");
        assert_eq!(audit.counts.storage_textures, 8);
        assert_eq!(audit.counts.sampled_textures, 4);
        for name in ["ro_f", "ro_u"] {
            let b = bindings.iter().find(|b| b.name == name).expect("demoted texture");
            assert_eq!(b.kind, "texture_2d");
            assert_eq!(b.storage_format, None);
        }
        let emitted = validate_and_roundtrip(&module);
        assert!(emitted.contains("texture_2d<f32>"));
        assert!(emitted.contains("texture_2d<u32>"));
    }

    #[test]
    fn preserves_incompatible_storage_image_access_during_dedup_and_dedups_general_uniforms() {
        let wgsl = r#"
struct CustomUniform {
    scale: vec4<f32>,
    bias: vec4<f32>,
}
@group(0) @binding(0) var<uniform> u_a: CustomUniform;
@group(0) @binding(1) var<uniform> u_b: CustomUniform;
@group(0) @binding(2) var img_ro: texture_storage_2d<rgba8unorm, read>;
@group(0) @binding(3) var img_wo: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(1, 1, 1)
fn main() {
    let p = vec2<i32>(0, 0);
    let c = textureLoad(img_ro, p) * u_a.scale + u_b.bias;
    textureStore(img_wo, p, c);
}
"#;
        let mut module = naga::front::wgsl::parse_str(wgsl).expect("parse wgsl");
        let mut bindings = vec![
            WgslBindingInfo {
                group: 0,
                binding: 0,
                kind: "uniform",
                name: "u_a".to_string(),
                view_dimension: None,
                storage_format: None,
                min_binding_size_bytes: Some(32),
                highest_vec4_offset: Some(1),
                source: Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0,
                }),
                unresolved_reason: None,
                sample_type: None,
            },
            WgslBindingInfo {
                group: 0,
                binding: 1,
                kind: "uniform",
                name: "u_b".to_string(),
                view_dimension: None,
                storage_format: None,
                min_binding_size_bytes: Some(32),
                highest_vec4_offset: Some(1),
                source: Some(WgslBindingSource::RootDescriptor {
                    user_sgpr: 4,
                    table_byte_offset: None,
                }),
                unresolved_reason: None,
                sample_type: None,
            },
            WgslBindingInfo {
                group: 0,
                binding: 2,
                kind: "storage-texture",
                name: "img_ro".to_string(),
                view_dimension: Some("2d"),
                storage_format: Some(WGPU_STORAGE_FORMAT_RGBA8_UNORM),
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                source: Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 64,
                }),
                unresolved_reason: None,
                sample_type: None,
            },
            WgslBindingInfo {
                group: 0,
                binding: 3,
                kind: "storage-texture",
                name: "img_wo".to_string(),
                view_dimension: Some("2d"),
                storage_format: Some(WGPU_STORAGE_FORMAT_RGBA8_UNORM),
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                source: Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 64,
                }),
                unresolved_reason: None,
                sample_type: None,
            },
        ];

        let folded = deduplicate_module_bindings(&mut module, &mut bindings);
        // Only `u_a` + `u_b` merge; `img_ro` (read) and `img_wo` (write) MUST stay distinct.
        assert_eq!(folded, 1);
        assert_eq!(bindings.len(), 3);
        assert!(bindings.iter().any(|b| b.name == "img_ro"));
        assert!(bindings.iter().any(|b| b.name == "img_wo"));
        validate_and_roundtrip(&module);
    }
}
