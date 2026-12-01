//! Stage Reflection Sidecar v1/v2/v3 (`playgta6-stage-reflection`) builder, validator, and JSON renderer.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::convert::{ShaderStage, format_shader_hash};
use crate::pack::write_json_string;
use crate::rdna2_to_wgsl::{
    CbvIndexedHeapSource, CbvRefSource, LaneIndexedHeapSource, MeshOutputLayout, WgslBindingInfo,
    WgslBindingSource, WgslStageParamInfo, WgslVertexInputInfo, write_mesh_output_json,
    write_wgsl_stage_params_json, write_wgsl_vertex_inputs_json,
};

use super::bindless::{
    BindlessHeapKind, BindlessStrideViolation, infer_resource_heap_kind, push_heap_stride_check,
    validate_bindless_array_strides, validate_bindless_binding_strides,
};
use super::manifest::write_hash_object;

/// Stage-reflection sidecar schema identifier (`runtime/gpu/stage_reflection.h`).
pub const STAGE_REFLECTION_SCHEMA: &str = "playgta6-stage-reflection";

/// Stage-reflection sidecar schema version 1 (baseline).
pub const STAGE_REFLECTION_VERSION_V1: u32 = 1;

/// Stage-reflection sidecar schema version 2 (`root_descriptor.table_byte_offset`).
pub const STAGE_REFLECTION_VERSION_V2: u32 = 2;

/// Stage-reflection sidecar schema version 3 (`unresolved` read-only binding sources).
pub const STAGE_REFLECTION_VERSION_V3: u32 = 3;

/// Binding kind vocabulary for `playgta6-stage-reflection` sidecars (`stage_reflection.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SidecarBindingKind {
    Uniform,
    Storage,
    ReadOnlyStorage,
    Texture,
    StorageTexture,
    Sampler,
    ComparisonSampler,
}

impl SidecarBindingKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Uniform => "uniform",
            Self::Storage => "storage",
            Self::ReadOnlyStorage => "read_only_storage",
            Self::Texture => "texture",
            Self::StorageTexture => "storage_texture",
            Self::Sampler => "sampler",
            Self::ComparisonSampler => "comparison_sampler",
        }
    }

    pub fn from_wgsl_kind(kind: &str) -> Option<Self> {
        match kind {
            "uniform" => Some(Self::Uniform),
            "storage" => Some(Self::Storage),
            "read_only_storage" | "read-only-storage" => Some(Self::ReadOnlyStorage),
            "texture"
            | "texture_1d"
            | "texture_2d"
            | "texture_2d_array"
            | "texture_3d"
            | "texture_cube"
            | "texture_cube_array"
            | "texture_depth_2d"
            | "texture_depth_2d_array"
            | "texture_depth_cube"
            | "texture_depth_cube_array"
            | "texture_multisampled_2d"
            | "texture_depth_multisampled_2d" => Some(Self::Texture),
            "storage_texture"
            | "storage-texture"
            | "storage_texture_1d"
            | "storage_texture_2d"
            | "storage_texture_2d_array"
            | "storage_texture_3d"
            | "storage-texture-1d"
            | "storage-texture-2d"
            | "storage-texture-2d-array"
            | "storage-texture-3d"
            | "texture_storage_1d"
            | "texture_storage_2d"
            | "texture_storage_2d_array"
            | "texture_storage_3d" => Some(Self::StorageTexture),
            "sampler" => Some(Self::Sampler),
            "comparison_sampler" | "sampler_comparison" => Some(Self::ComparisonSampler),
            _ => None,
        }
    }

    /// `true` for sampler bindings (`sampler`, `comparison_sampler`).
    pub const fn is_sampler(self) -> bool {
        matches!(self, Self::Sampler | Self::ComparisonSampler)
    }

    /// `true` for writable bindings (`storage`, `storage_texture`), which CANNOT use `unresolved`.
    pub const fn is_writable(self) -> bool {
        matches!(self, Self::Storage | Self::StorageTexture)
    }

    /// `true` for read-only bindings permitted to carry a v3 `{"unresolved": ...}` source.
    pub const fn allows_unresolved(self) -> bool {
        !self.is_writable()
    }
}

/// Binding descriptor origin for `playgta6-stage-reflection` v1/v2/v3 sidecars.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SidecarBindingSource {
    Table {
        user_sgpr: u32,
        table_byte_offset: u32,
    },
    RootConstants {
        user_sgpr: u32,
    },
    RootDescriptor {
        user_sgpr: u32,
        table_byte_offset: Option<u32>,
    },
    StaticSampler {
        index: u32,
    },
    InlineSampler {
        sdwords: [u32; 4],
    },
    SamplerHeap {
        base_user_sgpr: u32,
        stride: u32,
        index_user_sgpr: u32,
        index_shift: u32,
    },
    ResourceHeap {
        base_user_sgpr: u32,
        stride: u32,
        index_user_sgpr: u32,
        index_shift: u32,
    },
    CbvIndexedResourceHeap(CbvIndexedHeapSource),
    CbvIndexedSamplerHeap(CbvIndexedHeapSource),
    LaneIndexedResourceHeap(LaneIndexedHeapSource),
    LaneIndexedSamplerHeap(LaneIndexedHeapSource),
    RtArena,
    /// Sidecar v3 (`version >= 3`) unresolved read-only binding source.
    Unresolved {
        reason: Option<String>,
    },
}

impl From<WgslBindingSource> for SidecarBindingSource {
    fn from(src: WgslBindingSource) -> Self {
        match src {
            WgslBindingSource::Table {
                user_sgpr,
                table_byte_offset,
            } => Self::Table {
                user_sgpr,
                table_byte_offset,
            },
            WgslBindingSource::RootConstants { user_sgpr } => Self::RootConstants { user_sgpr },
            WgslBindingSource::RootDescriptor {
                user_sgpr,
                table_byte_offset,
            } => Self::RootDescriptor {
                user_sgpr,
                table_byte_offset,
            },
            WgslBindingSource::StaticSampler { index } => Self::StaticSampler { index },
            WgslBindingSource::InlineSampler { sdwords } => Self::InlineSampler { sdwords },
            WgslBindingSource::SamplerHeap {
                base_user_sgpr,
                stride,
                index_user_sgpr,
                index_shift,
            } => Self::SamplerHeap {
                base_user_sgpr,
                stride,
                index_user_sgpr,
                index_shift,
            },
            WgslBindingSource::ResourceHeap {
                base_user_sgpr,
                stride,
                index_user_sgpr,
                index_shift,
            } => Self::ResourceHeap {
                base_user_sgpr,
                stride,
                index_user_sgpr,
                index_shift,
            },
            WgslBindingSource::CbvIndexedResourceHeap(h) => Self::CbvIndexedResourceHeap(h),
            WgslBindingSource::CbvIndexedSamplerHeap(h) => Self::CbvIndexedSamplerHeap(h),
            WgslBindingSource::LaneIndexedResourceHeap(h) => Self::LaneIndexedResourceHeap(h),
            WgslBindingSource::LaneIndexedSamplerHeap(h) => Self::LaneIndexedSamplerHeap(h),
        }
    }
}

impl SidecarBindingSource {
    /// Minimum sidecar schema version required to represent this binding source (`1`, `2`, or `3`).
    pub const fn min_sidecar_version(&self) -> u32 {
        match self {
            Self::Unresolved { .. } => STAGE_REFLECTION_VERSION_V3,
            Self::RootDescriptor {
                table_byte_offset: Some(_),
                ..
            } => STAGE_REFLECTION_VERSION_V2,
            _ => STAGE_REFLECTION_VERSION_V1,
        }
    }

    pub const fn is_unresolved(&self) -> bool {
        matches!(self, Self::Unresolved { .. })
    }

    fn write_json(&self, out: &mut String) {
        match self {
            Self::Table {
                user_sgpr,
                table_byte_offset,
            } => {
                let _ = write!(
                    out,
                    "{{\"user_sgpr\": {user_sgpr}, \"table_byte_offset\": {table_byte_offset}}}"
                );
            }
            Self::RootConstants { user_sgpr } => {
                let _ = write!(
                    out,
                    "{{\"user_sgpr\": {user_sgpr}, \"root_constants\": true}}"
                );
            }
            Self::RootDescriptor {
                user_sgpr,
                table_byte_offset,
            } => {
                if let Some(off) = table_byte_offset {
                    let _ = write!(
                        out,
                        "{{\"user_sgpr\": {user_sgpr}, \"root_descriptor\": true, \"table_byte_offset\": {off}}}"
                    );
                } else {
                    let _ = write!(
                        out,
                        "{{\"user_sgpr\": {user_sgpr}, \"root_descriptor\": true}}"
                    );
                }
            }
            Self::StaticSampler { index } => {
                let _ = write!(out, "{{\"static_sampler\": {index}}}");
            }
            Self::InlineSampler { sdwords } => {
                let _ = write!(
                    out,
                    "{{\"inline_sampler\": {{\"sdwords\": [{}, {}, {}, {}]}}}}",
                    sdwords[0], sdwords[1], sdwords[2], sdwords[3]
                );
            }
            Self::SamplerHeap {
                base_user_sgpr,
                stride,
                index_user_sgpr,
                index_shift,
            } => {
                let _ = write!(
                    out,
                    "{{\"sampler_heap\": {{\"base_user_sgpr\": {base_user_sgpr}, \"stride\": {stride}, \"index\": {{\"user_sgpr\": {index_user_sgpr}, \"shift\": {index_shift}}}}}}}"
                );
            }
            Self::ResourceHeap {
                base_user_sgpr,
                stride,
                index_user_sgpr,
                index_shift,
            } => {
                let _ = write!(
                    out,
                    "{{\"resource_heap\": {{\"base_user_sgpr\": {base_user_sgpr}, \"stride\": {stride}, \"index\": {{\"user_sgpr\": {index_user_sgpr}, \"shift\": {index_shift}}}}}}}"
                );
            }
            Self::CbvIndexedResourceHeap(h) | Self::CbvIndexedSamplerHeap(h) => {
                let key = if matches!(self, Self::CbvIndexedSamplerHeap(_)) {
                    "cbv_indexed_sampler_heap"
                } else {
                    "cbv_indexed_resource_heap"
                };
                let _ = write!(out, "{{\"{key}\": {{\"cbv\": ");
                write_sidecar_cbv_ref_json(out, h.cbv);
                let _ = write!(
                    out,
                    ", \"byte_offset\": {}, \"shift\": {}",
                    h.byte_offset, h.shift
                );
                if h.bit_offset != 0 {
                    let _ = write!(out, ", \"bit_offset\": {}", h.bit_offset);
                }
                if h.mask != u32::MAX {
                    let _ = write!(out, ", \"mask\": {}", h.mask);
                }
                if h.stride != 0 {
                    let _ = write!(out, ", \"stride\": {}", h.stride);
                }
                if let Some(idx_off) = h.index_offset {
                    let _ = write!(
                        out,
                        ", \"index_offset\": {{\"user_sgpr\": {}, \"stride\": {}}}",
                        idx_off.user_sgpr, idx_off.stride
                    );
                }
                out.push_str("}}");
            }
            Self::LaneIndexedResourceHeap(h) | Self::LaneIndexedSamplerHeap(h) => {
                let key = if matches!(self, Self::LaneIndexedSamplerHeap(_)) {
                    "lane_indexed_sampler_heap"
                } else {
                    "lane_indexed_resource_heap"
                };
                let _ = write!(
                    out,
                    "{{\"{key}\": {{\"max_count\": {}, \"shift\": {}",
                    h.max_count, h.shift
                );
                if h.stride != 0 {
                    let _ = write!(out, ", \"stride\": {}", h.stride);
                }
                if let Some(base) = h.window_base {
                    out.push_str(", \"window_base\": {\"cbv\": ");
                    write_sidecar_cbv_ref_json(out, base.cbv);
                    let _ = write!(out, ", \"byte_offset\": {}", base.byte_offset);
                    if base.bit_offset != 0 {
                        let _ = write!(out, ", \"bit_offset\": {}", base.bit_offset);
                    }
                    if base.mask != u32::MAX {
                        let _ = write!(out, ", \"mask\": {}", base.mask);
                    }
                    if let Some(idx_off) = base.index_offset {
                        let _ = write!(
                            out,
                            ", \"index_offset\": {{\"user_sgpr\": {}, \"stride\": {}}}",
                            idx_off.user_sgpr, idx_off.stride
                        );
                    }
                    out.push('}');
                }
                out.push_str("}}");
            }
            Self::RtArena => {
                out.push_str("{\"rt_arena\": true}");
            }
            Self::Unresolved { reason } => {
                if let Some(label) = reason.as_deref().filter(|r| is_safe_sidecar_label(r)) {
                    out.push_str("{\"unresolved\": ");
                    write_json_string(out, label);
                    out.push('}');
                } else {
                    out.push_str("{\"unresolved\": true}");
                }
            }
        }
    }
}

fn write_sidecar_cbv_ref_json(out: &mut String, cbv: CbvRefSource) {
    match cbv {
        CbvRefSource::RootDescriptor { user_sgpr } => {
            let _ = write!(
                out,
                "{{\"user_sgpr\": {user_sgpr}, \"root_descriptor\": true}}"
            );
        }
        CbvRefSource::Table {
            user_sgpr,
            table_byte_offset,
        } => {
            let _ = write!(
                out,
                "{{\"user_sgpr\": {user_sgpr}, \"table_byte_offset\": {table_byte_offset}}}"
            );
        }
        CbvRefSource::RootConstants { user_sgpr } => {
            let _ = write!(
                out,
                "{{\"user_sgpr\": {user_sgpr}, \"root_constants\": true}}"
            );
        }
    }
}

fn is_safe_sidecar_label(text: &str) -> bool {
    !text.is_empty()
        && text.len() <= 64
        && text
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$' | b'<' | b'>' | b'[' | b']' | b'-'))
}

/// One reflected resource binding in a `playgta6-stage-reflection` sidecar stage entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SidecarBinding {
    pub group: u32,
    pub binding: u32,
    pub kind: SidecarBindingKind,
    pub view_dimension: Option<&'static str>,
    pub sample_type: Option<&'static str>,
    pub multisampled: bool,
    pub storage_format: Option<u8>,
    pub min_binding_size_bytes: Option<u32>,
    pub source: SidecarBindingSource,
}

impl SidecarBinding {
    fn write_json(&self, out: &mut String) {
        let _ = write!(
            out,
            "{{\"group\": {}, \"binding\": {}, \"kind\": \"{}\"",
            self.group,
            self.binding,
            self.kind.as_str()
        );
        if let Some(dim) = self.view_dimension {
            out.push_str(", \"view_dimension\": ");
            write_json_string(out, dim);
        }
        if let Some(st) = self.sample_type {
            out.push_str(", \"sample_type\": ");
            write_json_string(out, st);
        }
        if self.multisampled {
            out.push_str(", \"multisampled\": true");
        }
        if let Some(fmt) = self.storage_format {
            let _ = write!(out, ", \"storage_format\": {fmt}");
        }
        if let Some(min_bytes) = self.min_binding_size_bytes {
            let _ = write!(out, ", \"min_binding_size_bytes\": {min_bytes}");
        }
        out.push_str(", \"source\": ");
        self.source.write_json(out);
        out.push('}');
    }
}

/// One stage record inside a `playgta6-stage-reflection` sidecar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SidecarStageEntry {
    pub hash: u64,
    pub stage: ShaderStage,
    pub bindings: Vec<SidecarBinding>,
    pub vertex_inputs: Vec<WgslVertexInputInfo>,
    /// Optional VS inter-stage output semantic mapping (`OSG1` `semantic_reg` -> `@location(N)`).
    pub vs_outputs: Vec<WgslStageParamInfo>,
    /// Optional PS inter-stage input semantic mapping (`ISG1` `semantic_reg` -> `@location(N)`).
    pub ps_inputs: Vec<WgslStageParamInfo>,
    pub mesh_output: Option<MeshOutputLayout>,
    pub rt_arena: bool,
    /// `true` when a procedural `D3D_PRIMITIVE_TOPOLOGY_RECTLIST` vertex stage was expanded from
    /// 3 vertices per rect into 6 vertices (2 triangles) per rect (`#663`).
    pub rect_list_expanded: bool,
}

/// Borrowed input for building a `StageReflectionSidecar` from translated stages.
#[derive(Debug, Clone, Copy)]
pub struct SidecarStageInput<'a> {
    pub hash: u64,
    pub stage: ShaderStage,
    pub bindings: &'a [WgslBindingInfo],
    pub vertex_inputs: &'a [WgslVertexInputInfo],
    pub vertex_input_mode: &'a str,
    pub vs_outputs: &'a [WgslStageParamInfo],
    pub ps_inputs: &'a [WgslStageParamInfo],
    pub mesh_output: Option<MeshOutputLayout>,
    pub rt_arena: bool,
    pub rect_list_expanded: bool,
}

/// Options controlling `StageReflectionSidecar::build`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SidecarBuildOptions {
    /// Emit `{"unresolved": ...}` (schema v3) for read-only bindings whose descriptor origin was
    /// not statically traced, instead of dropping the whole stage. Writable bindings (`storage`,
    /// `storage_texture`) without a source still skip the stage to prevent silent dropped writes.
    pub allow_unresolved_readonly: bool,
    /// Run GFX10.3 bindless descriptor stride validation across every stage's heap bindings.
    pub validate_bindless_strides: bool,
    /// Optional safe diagnostic label placed in `{"unresolved": "<label>"}` instead of `true`.
    pub unresolved_reason: Option<String>,
}

impl Default for SidecarBuildOptions {
    fn default() -> Self {
        Self {
            allow_unresolved_readonly: true,
            validate_bindless_strides: true,
            unresolved_reason: None,
        }
    }
}

/// Stage-level accounting for `playgta6-stage-reflection` sidecar generation, ensuring compute
/// stages and unresolved bindings are always explicitly tracked (Refs `#482`, `#651`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SidecarStageCensus {
    pub total_input_stages: usize,
    pub emitted_stages: usize,
    pub vertex_stages: usize,
    pub fragment_stages: usize,
    pub compute_stages: usize,
    pub mesh_compute_stages: usize,
    pub stages_with_unresolved: usize,
    pub unresolved_bindings: usize,
    pub skipped_stages: usize,
    pub skipped_compute_stages: usize,
    pub skipped_writable_without_source: usize,
}

/// Complete `playgta6-stage-reflection` v1/v2/v3 sidecar document with census & stride validation.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StageReflectionSidecar {
    pub version: u32,
    pub stages: BTreeMap<u64, SidecarStageEntry>,
    pub census: SidecarStageCensus,
    pub stride_violations: Vec<BindlessStrideViolation>,
}

impl StageReflectionSidecar {
    /// Build a `playgta6-stage-reflection` sidecar (automatically choosing the minimal schema
    /// version `1`, `2`, or `3` for full v1/v2 backward compatibility) while preserving vertex,
    /// fragment, and compute stages and validating bindless descriptor strides.
    pub fn build(inputs: &[SidecarStageInput<'_>], options: &SidecarBuildOptions) -> Self {
        let mut sidecar = Self {
            version: STAGE_REFLECTION_VERSION_V1,
            stages: BTreeMap::new(),
            census: SidecarStageCensus::default(),
            stride_violations: Vec::new(),
        };

        for input in inputs {
            sidecar.census.total_input_stages += 1;

            if options.validate_bindless_strides {
                sidecar
                    .stride_violations
                    .extend(validate_bindless_binding_strides(input.bindings));
            }

            if input.stage == ShaderStage::Vertex
                && input.vertex_input_mode == "attributes"
                && input.vertex_inputs.is_empty()
            {
                sidecar.census.skipped_stages += 1;
                continue;
            }

            if let Some(mo) = input.mesh_output
                && (input.stage != ShaderStage::Compute || !mo.is_valid())
            {
                sidecar.census.skipped_stages += 1;
                if input.stage == ShaderStage::Compute {
                    sidecar.census.skipped_compute_stages += 1;
                }
                continue;
            }

            let mut sidecar_bindings = Vec::with_capacity(input.bindings.len());
            let mut stage_skipped = false;

            for b in input.bindings {
                let Some(kind) = SidecarBindingKind::from_wgsl_kind(b.kind) else {
                    stage_skipped = true;
                    break;
                };
                let source = match b.source {
                    Some(src) => SidecarBindingSource::from(src),
                    None => {
                        // Soundness invariant (matching `runtime/gpu/stage_reflection.cpp`):
                        // writable bindings (`storage` and `storage_texture`) MUST NEVER be
                        // emitted as `{"unresolved": ...}` or silently rebound to a fallback UAV.
                        // Skip the stage cleanly and track it in `skipped_writable_without_source`.
                        if !kind.allows_unresolved() {
                            sidecar.census.skipped_writable_without_source += 1;
                            stage_skipped = true;
                            break;
                        }
                        if !options.allow_unresolved_readonly {
                            stage_skipped = true;
                            break;
                        }
                        SidecarBindingSource::Unresolved {
                            reason: b
                                .unresolved_reason
                                .filter(|r| is_safe_sidecar_label(r))
                                .map(str::to_string)
                                .or_else(|| {
                                    options
                                        .unresolved_reason
                                        .as_deref()
                                        .filter(|r| is_safe_sidecar_label(r))
                                        .map(str::to_string)
                                }),
                        }
                    }
                };
                let sample_type = if b.kind.starts_with("texture_depth_") {
                    Some("depth")
                } else {
                    None
                };
                let multisampled = b.kind.contains("multisampled");
                sidecar_bindings.push(SidecarBinding {
                    group: b.group,
                    binding: b.binding,
                    kind,
                    view_dimension: b.view_dimension,
                    sample_type,
                    multisampled,
                    storage_format: b.storage_format,
                    min_binding_size_bytes: b.min_binding_size_bytes,
                    source,
                });
            }

            if stage_skipped {
                sidecar.census.skipped_stages += 1;
                if input.stage == ShaderStage::Compute {
                    sidecar.census.skipped_compute_stages += 1;
                }
                continue;
            }

            if !sidecar_bindings.is_sorted_by_key(|b| (b.group, b.binding)) {
                sidecar_bindings.sort_by_key(|b| (b.group, b.binding));
            }
            let entry = SidecarStageEntry {
                hash: input.hash,
                stage: input.stage,
                bindings: sidecar_bindings,
                vertex_inputs: if input.stage == ShaderStage::Vertex {
                    input.vertex_inputs.to_vec()
                } else {
                    Vec::new()
                },
                vs_outputs: if input.stage == ShaderStage::Vertex {
                    input.vs_outputs.to_vec()
                } else {
                    Vec::new()
                },
                ps_inputs: if input.stage == ShaderStage::Fragment {
                    input.ps_inputs.to_vec()
                } else {
                    Vec::new()
                },
                mesh_output: input.mesh_output,
                rt_arena: input.rt_arena,
                rect_list_expanded: input.stage == ShaderStage::Vertex && input.rect_list_expanded,
            };
            sidecar.stages.insert(entry.hash, entry);
        }

        sidecar.recompute_counts_from_stages();
        sidecar.stride_violations.sort();
        sidecar.stride_violations.dedup();
        sidecar.version = sidecar.required_version();
        sidecar
    }

    /// Insert or replace a single reflected stage (e.g. from DXIL fallback root-parameter
    /// matching) and recompute schema version and stage census counts cleanly.
    pub fn insert_stage(&mut self, entry: SidecarStageEntry) {
        self.census.total_input_stages = self.census.total_input_stages.max(self.stages.len() + 1);
        self.stages.insert(entry.hash, entry);
        self.recompute_counts_from_stages();
        self.version = self.required_version();
    }

    fn recompute_counts_from_stages(&mut self) {
        self.census.emitted_stages = self.stages.len();
        self.census.vertex_stages = 0;
        self.census.fragment_stages = 0;
        self.census.compute_stages = 0;
        self.census.mesh_compute_stages = 0;
        self.census.stages_with_unresolved = 0;
        self.census.unresolved_bindings = 0;

        for entry in self.stages.values() {
            match entry.stage {
                ShaderStage::Vertex => self.census.vertex_stages += 1,
                ShaderStage::Fragment => self.census.fragment_stages += 1,
                ShaderStage::Compute => {
                    self.census.compute_stages += 1;
                    if entry.mesh_output.is_some() {
                        self.census.mesh_compute_stages += 1;
                    }
                }
            }
            let unresolved = entry
                .bindings
                .iter()
                .filter(|b| b.source.is_unresolved())
                .count();
            if unresolved > 0 {
                self.census.stages_with_unresolved += 1;
                self.census.unresolved_bindings += unresolved;
            }
        }
    }

    /// Minimal `playgta6-stage-reflection` version (`1`, `2`, or `3`) needed to encode all
    /// stages in this sidecar without breaking v1/v2 readers when newer features are unused.
    pub fn required_version(&self) -> u32 {
        let mut ver = STAGE_REFLECTION_VERSION_V1;
        for entry in self.stages.values() {
            for b in &entry.bindings {
                ver = ver.max(b.source.min_sidecar_version());
            }
        }
        ver
    }

    /// Validate all v1/v2/v3 sidecar invariants (no writable `unresolved` bindings, valid
    /// `mesh_output`, valid `lane_indexed` bounds, and valid bindless descriptor strides).
    pub fn validate(&self) -> Vec<String> {
        let mut errors = Vec::new();
        let req_ver = self.required_version();
        if self.version < req_ver {
            errors.push(format!(
                "sidecar version {} is lower than required version {} for encoded sources",
                self.version, req_ver
            ));
        }

        for (&hash, entry) in &self.stages {
            let hash_hex = format_shader_hash(hash);
            if let Some(mo) = entry.mesh_output
                && (entry.stage != ShaderStage::Compute || !mo.is_valid())
            {
                errors.push(format!(
                    "stage {hash_hex}: invalid mesh_output ({mo:?}) for stage {}",
                    entry.stage.as_str()
                ));
            }
            if entry.rect_list_expanded && entry.stage != ShaderStage::Vertex {
                errors.push(format!(
                    "stage {hash_hex}: rect_list_expanded is only valid for vertex stages (got {})",
                    entry.stage.as_str()
                ));
            }
            let mut seen_slots = BTreeSet::new();
            let mut stride_specs = Vec::new();
            let mut direct_stride_violations = Vec::new();
            let validate_cbv_dword = |errors: &mut Vec<String>,
                                      label: &str,
                                      group: u32,
                                      binding: u32,
                                      byte_offset: u32,
                                      bit_offset: u32,
                                      mask: u32,
                                      index_offset: Option<crate::rdna2_to_wgsl::CbvRootIndexOffset>| {
                if byte_offset % 4 != 0 {
                    errors.push(format!(
                        "stage {hash_hex}: {label} @group({group}) @binding({binding}) byte_offset {byte_offset} is not 4-byte aligned"
                    ));
                }
                if bit_offset >= 32 {
                    errors.push(format!(
                        "stage {hash_hex}: {label} @group({group}) @binding({binding}) bit_offset {bit_offset} must be < 32"
                    ));
                }
                if mask == 0 {
                    errors.push(format!(
                        "stage {hash_hex}: {label} @group({group}) @binding({binding}) mask must be non-zero"
                    ));
                }
                if let Some(idx_off) = index_offset
                    && (idx_off.stride == 0 || idx_off.stride % 4 != 0)
                {
                    errors.push(format!(
                        "stage {hash_hex}: {label} @group({group}) @binding({binding}) index_offset stride {} must be a positive multiple of 4",
                        idx_off.stride
                    ));
                }
            };
            for b in &entry.bindings {
                if b.group >= 16 {
                    errors.push(format!(
                        "stage {hash_hex}: @group({}) @binding({}) exceeds max bind group index 15",
                        b.group, b.binding
                    ));
                }
                if !seen_slots.insert((b.group, b.binding)) {
                    errors.push(format!(
                        "stage {hash_hex}: duplicate @group({}) @binding({})",
                        b.group, b.binding
                    ));
                }
                if b.source.is_unresolved() && !b.kind.allows_unresolved() {
                    errors.push(format!(
                        "stage {hash_hex}: writable binding @group({}) @binding({}) ({}) cannot be unresolved",
                        b.group,
                        b.binding,
                        b.kind.as_str()
                    ));
                }
                match &b.source {
                    SidecarBindingSource::RootDescriptor {
                        table_byte_offset: Some(tbo),
                        ..
                    } if tbo % 32 != 0 => {
                        errors.push(format!(
                            "stage {hash_hex}: root_descriptor table_byte_offset {tbo} is not 32-byte aligned"
                        ));
                    }
                    SidecarBindingSource::StaticSampler { .. }
                    | SidecarBindingSource::InlineSampler { .. } => {
                        if !b.kind.is_sampler() {
                            errors.push(format!(
                                "stage {hash_hex}: sampler source on non-sampler binding @group({}) @binding({}) ({})",
                                b.group,
                                b.binding,
                                b.kind.as_str()
                            ));
                        }
                    }
                    SidecarBindingSource::RtArena => {
                        if b.group != 3 || !(16..=21).contains(&b.binding) {
                            errors.push(format!(
                                "stage {hash_hex}: rt_arena binding @group({}) @binding({}) must be @group(3) @binding(16..=21)",
                                b.group, b.binding
                            ));
                        }
                    }
                    SidecarBindingSource::SamplerHeap {
                        stride,
                        index_shift,
                        ..
                    } => {
                        if !b.kind.is_sampler() {
                            errors.push(format!(
                                "stage {hash_hex}: sampler_heap on non-sampler binding @group({}) @binding({}) ({})",
                                b.group,
                                b.binding,
                                b.kind.as_str()
                            ));
                        }
                        if *index_shift >= 32 {
                            errors.push(format!(
                                "stage {hash_hex}: sampler_heap @group({}) @binding({}) shift {index_shift} must be < 32",
                                b.group, b.binding
                            ));
                        }
                        push_heap_stride_check(
                            &mut stride_specs,
                            &mut direct_stride_violations,
                            b.group,
                            b.binding,
                            format!("g{}_b{}", b.group, b.binding),
                            BindlessHeapKind::Sampler,
                            *stride,
                            *index_shift,
                            false,
                            None,
                        );
                    }
                    SidecarBindingSource::ResourceHeap {
                        stride,
                        index_shift,
                        ..
                    } => {
                        if b.kind.is_sampler() {
                            errors.push(format!(
                                "stage {hash_hex}: resource_heap on sampler binding @group({}) @binding({}) ({})",
                                b.group,
                                b.binding,
                                b.kind.as_str()
                            ));
                        }
                        if *index_shift >= 32 {
                            errors.push(format!(
                                "stage {hash_hex}: resource_heap @group({}) @binding({}) shift {index_shift} must be < 32",
                                b.group, b.binding
                            ));
                        }
                        push_heap_stride_check(
                            &mut stride_specs,
                            &mut direct_stride_violations,
                            b.group,
                            b.binding,
                            format!("g{}_b{}", b.group, b.binding),
                            infer_resource_heap_kind(b.kind.as_str()),
                            *stride,
                            *index_shift,
                            false,
                            None,
                        );
                    }
                    SidecarBindingSource::CbvIndexedSamplerHeap(h) => {
                        if !b.kind.is_sampler() {
                            errors.push(format!(
                                "stage {hash_hex}: cbv_indexed_sampler_heap on non-sampler binding @group({}) @binding({}) ({})",
                                b.group,
                                b.binding,
                                b.kind.as_str()
                            ));
                        }
                        if h.shift >= 32 {
                            errors.push(format!(
                                "stage {hash_hex}: cbv_indexed_sampler_heap @group({}) @binding({}) shift {} must be < 32",
                                b.group, b.binding, h.shift
                            ));
                        }
                        validate_cbv_dword(
                            &mut errors,
                            "cbv_indexed_sampler_heap",
                            b.group,
                            b.binding,
                            h.byte_offset,
                            h.bit_offset,
                            h.mask,
                            h.index_offset,
                        );
                        push_heap_stride_check(
                            &mut stride_specs,
                            &mut direct_stride_violations,
                            b.group,
                            b.binding,
                            format!("g{}_b{}", b.group, b.binding),
                            BindlessHeapKind::Sampler,
                            h.stride,
                            h.shift,
                            true,
                            None,
                        );
                    }
                    SidecarBindingSource::CbvIndexedResourceHeap(h) => {
                        if b.kind.is_sampler() {
                            errors.push(format!(
                                "stage {hash_hex}: cbv_indexed_resource_heap on sampler binding @group({}) @binding({}) ({})",
                                b.group,
                                b.binding,
                                b.kind.as_str()
                            ));
                        }
                        if h.shift >= 32 {
                            errors.push(format!(
                                "stage {hash_hex}: cbv_indexed_resource_heap @group({}) @binding({}) shift {} must be < 32",
                                b.group, b.binding, h.shift
                            ));
                        }
                        validate_cbv_dword(
                            &mut errors,
                            "cbv_indexed_resource_heap",
                            b.group,
                            b.binding,
                            h.byte_offset,
                            h.bit_offset,
                            h.mask,
                            h.index_offset,
                        );
                        push_heap_stride_check(
                            &mut stride_specs,
                            &mut direct_stride_violations,
                            b.group,
                            b.binding,
                            format!("g{}_b{}", b.group, b.binding),
                            infer_resource_heap_kind(b.kind.as_str()),
                            h.stride,
                            h.shift,
                            true,
                            None,
                        );
                    }
                    SidecarBindingSource::LaneIndexedSamplerHeap(h) => {
                        if !b.kind.is_sampler() {
                            errors.push(format!(
                                "stage {hash_hex}: lane_indexed_sampler_heap on non-sampler binding @group({}) @binding({}) ({})",
                                b.group,
                                b.binding,
                                b.kind.as_str()
                            ));
                        }
                        if h.shift >= 32 {
                            errors.push(format!(
                                "stage {hash_hex}: lane_indexed_sampler_heap @group({}) @binding({}) shift {} must be < 32",
                                b.group, b.binding, h.shift
                            ));
                        }
                        if let Some(wb) = h.window_base {
                            validate_cbv_dword(
                                &mut errors,
                                "lane_indexed_sampler_heap.window_base",
                                b.group,
                                b.binding,
                                wb.byte_offset,
                                wb.bit_offset,
                                wb.mask,
                                wb.index_offset,
                            );
                        }
                        push_heap_stride_check(
                            &mut stride_specs,
                            &mut direct_stride_violations,
                            b.group,
                            b.binding,
                            format!("g{}_b{}", b.group, b.binding),
                            BindlessHeapKind::Sampler,
                            h.stride,
                            h.shift,
                            true,
                            Some(h.max_count),
                        );
                    }
                    SidecarBindingSource::LaneIndexedResourceHeap(h) => {
                        if b.kind.is_sampler() {
                            errors.push(format!(
                                "stage {hash_hex}: lane_indexed_resource_heap on sampler binding @group({}) @binding({}) ({})",
                                b.group,
                                b.binding,
                                b.kind.as_str()
                            ));
                        }
                        if h.shift >= 32 {
                            errors.push(format!(
                                "stage {hash_hex}: lane_indexed_resource_heap @group({}) @binding({}) shift {} must be < 32",
                                b.group, b.binding, h.shift
                            ));
                        }
                        if let Some(wb) = h.window_base {
                            validate_cbv_dword(
                                &mut errors,
                                "lane_indexed_resource_heap.window_base",
                                b.group,
                                b.binding,
                                wb.byte_offset,
                                wb.bit_offset,
                                wb.mask,
                                wb.index_offset,
                            );
                        }
                        push_heap_stride_check(
                            &mut stride_specs,
                            &mut direct_stride_violations,
                            b.group,
                            b.binding,
                            format!("g{}_b{}", b.group, b.binding),
                            infer_resource_heap_kind(b.kind.as_str()),
                            h.stride,
                            h.shift,
                            true,
                            Some(h.max_count),
                        );
                    }
                    SidecarBindingSource::Unresolved {
                        reason: Some(reason),
                    } if !is_safe_sidecar_label(reason) => {
                        errors.push(format!(
                            "stage {hash_hex}: unresolved binding @group({}) @binding({}) has invalid diagnostic label",
                            b.group, b.binding
                        ));
                    }
                    _ => {}
                }
            }
            direct_stride_violations.extend(validate_bindless_array_strides(&stride_specs));
            direct_stride_violations.sort();
            for v in direct_stride_violations {
                errors.push(format!("stage {hash_hex}: {}", v.detail));
            }
        }

        errors
    }

    /// Render deterministic `playgta6-stage-reflection` JSON compatible with
    /// `runtime/gpu/stage_reflection.cpp` (`parse_stage_reflection_json`) and
    /// `tools/stage_reflection_sidecar.py`.
    pub fn render_json(&self) -> String {
        let ver = self.version.max(self.required_version());
        let mut out = String::with_capacity(self.stages.len().saturating_mul(256).saturating_add(96));
        out.push_str("{\n");
        let _ = writeln!(out, "  \"schema\": \"{STAGE_REFLECTION_SCHEMA}\",");
        let _ = writeln!(out, "  \"version\": {ver},");
        out.push_str("  \"stages\": ");
        write_hash_object(&mut out, "  ", &self.stages, |out, entry| {
            out.push_str("{\n");
            let _ = writeln!(out, "      \"stage\": \"{}\",", entry.stage.as_str());
            if entry.bindings.is_empty() {
                out.push_str("      \"bindings\": []");
            } else {
                out.push_str("      \"bindings\": [\n");
                for (i, b) in entry.bindings.iter().enumerate() {
                    out.push_str("        ");
                    b.write_json(out);
                    out.push_str(if i + 1 < entry.bindings.len() {
                        ",\n"
                    } else {
                        "\n"
                    });
                }
                out.push_str("      ]");
            }
            if !entry.vertex_inputs.is_empty() {
                out.push_str(",\n      \"vertex_inputs\": ");
                write_wgsl_vertex_inputs_json(out, &entry.vertex_inputs, "      ");
            }
            if !entry.vs_outputs.is_empty() {
                out.push_str(",\n      \"vs_outputs\": ");
                write_wgsl_stage_params_json(out, &entry.vs_outputs, "      ");
            }
            if !entry.ps_inputs.is_empty() {
                out.push_str(",\n      \"ps_inputs\": ");
                write_wgsl_stage_params_json(out, &entry.ps_inputs, "      ");
            }
            if let Some(mo) = entry.mesh_output {
                out.push_str(",\n      \"mesh_output\": ");
                write_mesh_output_json(out, mo);
            }
            if entry.rt_arena {
                out.push_str(",\n      \"rt_arena\": true");
            }
            if entry.rect_list_expanded {
                out.push_str(",\n      \"rect_list_expanded\": true");
            }
            out.push_str("\n    }");
        });
        out.push_str("\n}\n");
        out
    }

    /// Audit every reflected stage in this sidecar against per-stage WebGPU/D3D12 binding limits,
    /// returning per-stage overflow findings and an aggregate sanitized summary.
    pub fn audit_stage_binding_limits(
        &self,
        limits: crate::binding_pack::StageBindingLimits,
    ) -> SidecarBindingLimitAudit {
        let mut per_stage_overflows: BTreeMap<u64, crate::binding_pack::StageBindingLimitAudit> =
            BTreeMap::new();
        let mut summary = crate::binding_pack::PackBindingLimitSummary::default();
        for (&hash, entry) in &self.stages {
            let audit = crate::binding_pack::StageBindingLimitAudit::audit_sidecar_bindings(
                &entry.bindings,
                entry.rt_arena,
                entry.mesh_output.is_some(),
                limits,
            );
            summary.record_audit(&audit, crate::binding_pack::BindingPackStats::default());
            if !audit.within_limits() {
                per_stage_overflows.insert(hash, audit);
            }
        }
        SidecarBindingLimitAudit {
            limits,
            summary,
            per_stage_overflows,
        }
    }
}

/// Per-stage WebGPU/D3D12 binding-limit audit across all stages in a [`StageReflectionSidecar`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SidecarBindingLimitAudit {
    pub limits: crate::binding_pack::StageBindingLimits,
    pub summary: crate::binding_pack::PackBindingLimitSummary,
    /// Stages that exceed at least one per-stage limit, keyed by 64-bit stage hash.
    pub per_stage_overflows: BTreeMap<u64, crate::binding_pack::StageBindingLimitAudit>,
}

impl SidecarBindingLimitAudit {
    /// `true` when every stage in the sidecar fits within `self.limits`.
    pub fn all_within_limits(&self) -> bool {
        self.per_stage_overflows.is_empty()
    }
}
