//! Stage Reflection Sidecar v1/v2/v3 (`playgta6-stage-reflection`) builder, validator, and JSON renderer.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::convert::{ShaderStage, format_shader_hash};
use crate::pack::write_json_string;
use crate::rdna2_to_wgsl::{
    CbvDwordSource, CbvIndexedHeapSource, CbvRefSource, CbvRootIndexOffset, LaneIndexedHeapSource,
    MeshOutputLayout, WgslBindingInfo, WgslBindingSource, WgslStageParamInfo, WgslVertexInputInfo,
    write_mesh_output_json, write_wgsl_stage_params_json, write_wgsl_vertex_inputs_json,
};

use super::address_sources::{
    RtAddressSource, dedup_and_sort_address_sources, parse_sidecar_address_sources,
    validate_stage_address_sources, write_address_sources_json,
};
use super::bindless::{
    BindlessHeapKind, BindlessStrideViolation, infer_resource_heap_kind, push_heap_stride_check,
    validate_bindless_array_strides, validate_bindless_binding_strides,
};
use super::dynamic_sources::{SidecarDynamicSources, try_parse_dynamic_source};
use super::manifest::write_hash_object;
use super::sbuf_strides::{StageSbufStrides, parse_stage_sbuf_strides, validate_stage_sbuf_strides};
use super::tex_bank::{TexBankKind, parse_tex_bank_source_json, validate_tex_bank_lut_binding, validate_tex_bank_slot_binding};

/// Stage-reflection sidecar schema identifier (`runtime/gpu/stage_reflection.h`).
pub const STAGE_REFLECTION_SCHEMA: &str = "playgta6-stage-reflection";

/// Stage-reflection sidecar schema version 1 (baseline).
pub const STAGE_REFLECTION_VERSION_V1: u32 = 1;

/// Stage-reflection sidecar schema version 2 (`root_descriptor.table_byte_offset`).
pub const STAGE_REFLECTION_VERSION_V2: u32 = 2;

/// Stage-reflection sidecar schema version 3 (`unresolved` read-only binding sources).
pub const STAGE_REFLECTION_VERSION_V3: u32 = 3;

/// Reserved WebGPU bind group for the read-only buffer compaction arena (`@group(3) @binding(5)`).
pub const RO_PACK_BIND_GROUP: u32 = 3;

/// Reserved WebGPU binding index for the read-only buffer compaction arena (`@group(3) @binding(5)`).
pub const RO_PACK_BINDING: u32 = 5;

/// First `@group(3)` binding of `ro_pack` direct alternates (`pg6_ro_direct_j` at `40 + j`), max 15.
pub const RO_PACK_DIRECT_BINDING_BASE: u32 = 40;
pub const RO_PACK_MAX_DIRECT: u32 = 15;

/// Reserved WebGPU bind group for the over-limit storage-texture spill arena (`@group(3) @binding(6)`).
pub const ST_SPILL_BIND_GROUP: u32 = 3;

/// Reserved WebGPU binding index for the over-limit storage-texture spill arena (`@group(3) @binding(6)`).
pub const ST_SPILL_BINDING: u32 = 6;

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
    /// SM 6.6 2-level CBV-to-CBV indexed `ResourceDescriptorHeap` binding (`cbv_index_offset`,
    /// #663, #2419). Mutually exclusive with `heap.index_offset`; strictly max depth 1.
    Cbv2IndexedResourceHeap {
        heap: CbvIndexedHeapSource,
        cbv_index_offset: CbvDwordSource,
        cbv_index_stride: u32,
    },
    /// SM 6.6 2-level CBV-to-CBV indexed `SamplerDescriptorHeap` binding (`cbv_index_offset`,
    /// #663, #2419). Mutually exclusive with `heap.index_offset`; strictly max depth 1.
    Cbv2IndexedSamplerHeap {
        heap: CbvIndexedHeapSource,
        cbv_index_offset: CbvDwordSource,
        cbv_index_stride: u32,
    },
    LaneIndexedResourceHeap(LaneIndexedHeapSource),
    LaneIndexedSamplerHeap(LaneIndexedHeapSource),
    /// SM 6.6 per-lane `ResourceDescriptorHeap` binding whose `window_base` uses 2-level
    /// CBV-to-CBV indirection (`cbv_index_offset`, #663, #2419).
    LaneIndexedResourceHeapWithCbvOffset {
        heap: LaneIndexedHeapSource,
        cbv_index_offset: CbvDwordSource,
        cbv_index_stride: u32,
    },
    /// SM 6.6 per-lane `SamplerDescriptorHeap` binding whose `window_base` uses 2-level
    /// CBV-to-CBV indirection (`cbv_index_offset`, #663, #2419).
    LaneIndexedSamplerHeapWithCbvOffset {
        heap: LaneIndexedHeapSource,
        cbv_index_offset: CbvDwordSource,
        cbv_index_stride: u32,
    },
    RtArena,
    RoPack,
    StSpill,
    CubeArrayLut, SbufStrideTable, TexBankLut(TexBankKind), TexBankSlot { kind: TexBankKind, slot: u32 },
    Unresolved { reason: Option<String> },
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
            WgslBindingSource::Cbv2IndexedResourceHeap {
                heap,
                cbv_index_offset,
                cbv_index_stride,
            } => Self::Cbv2IndexedResourceHeap {
                heap,
                cbv_index_offset,
                cbv_index_stride,
            },
            WgslBindingSource::Cbv2IndexedSamplerHeap {
                heap,
                cbv_index_offset,
                cbv_index_stride,
            } => Self::Cbv2IndexedSamplerHeap {
                heap,
                cbv_index_offset,
                cbv_index_stride,
            },
            WgslBindingSource::LaneIndexedResourceHeap(h) => Self::LaneIndexedResourceHeap(h),
            WgslBindingSource::LaneIndexedSamplerHeap(h) => Self::LaneIndexedSamplerHeap(h),
            WgslBindingSource::LaneIndexedResourceHeapWithCbvOffset {
                heap,
                cbv_index_offset,
                cbv_index_stride,
            } => Self::LaneIndexedResourceHeapWithCbvOffset {
                heap,
                cbv_index_offset,
                cbv_index_stride,
            },
            WgslBindingSource::LaneIndexedSamplerHeapWithCbvOffset {
                heap,
                cbv_index_offset,
                cbv_index_stride,
            } => Self::LaneIndexedSamplerHeapWithCbvOffset {
                heap,
                cbv_index_offset,
                cbv_index_stride,
            },
            WgslBindingSource::RoPack => Self::RoPack, WgslBindingSource::StSpill => Self::StSpill,
            WgslBindingSource::CubeArrayLut => Self::CubeArrayLut, WgslBindingSource::SbufStrideTable => Self::SbufStrideTable,
            WgslBindingSource::TexBankLut(k) => Self::TexBankLut(k),
            WgslBindingSource::TexBankSlot { kind, slot } => Self::TexBankSlot { kind, slot },
            // The pack's reflection carries the chain (tools/stage_reflection_sidecar.py); here unresolved.
            WgslBindingSource::IndexChain(_) => Self::Unresolved { reason: Some("dynamic_offset_unbounded".into()) },
            WgslBindingSource::DynHeap(_) => Self::Unresolved { reason: Some("dyn_heap".into()) }, // pack reflection carries it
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
            Self::Cbv2IndexedResourceHeap {
                heap: h,
                cbv_index_offset,
                cbv_index_stride,
            }
            | Self::Cbv2IndexedSamplerHeap {
                heap: h,
                cbv_index_offset,
                cbv_index_stride,
            } => {
                let key = if matches!(self, Self::Cbv2IndexedSamplerHeap { .. }) {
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
                out.push_str(", \"cbv_index_offset\": ");
                cbv_index_offset.write_cbv_index_offset_json(out, *cbv_index_stride);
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
            Self::LaneIndexedResourceHeapWithCbvOffset {
                heap: h,
                cbv_index_offset,
                cbv_index_stride,
            }
            | Self::LaneIndexedSamplerHeapWithCbvOffset {
                heap: h,
                cbv_index_offset,
                cbv_index_stride,
            } => {
                let key = if matches!(self, Self::LaneIndexedSamplerHeapWithCbvOffset { .. }) {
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
                    out.push_str(", \"cbv_index_offset\": ");
                    cbv_index_offset.write_cbv_index_offset_json(out, *cbv_index_stride);
                    out.push('}');
                }
                out.push_str("}}");
            }
            Self::RtArena => out.push_str("{\"rt_arena\": true}"), Self::RoPack => out.push_str("{\"ro_pack\": true}"),
            Self::StSpill => out.push_str("{\"st_spill\": true}"), Self::CubeArrayLut => out.push_str("{\"cube_array_lut\": true}"), Self::SbufStrideTable => out.push_str("{\"sbuf_stride_table\": true}"),
            Self::TexBankLut(k) => k.write_lut_json(out),
            Self::TexBankSlot { kind, slot } => kind.write_slot_json(*slot, out),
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
    fn write_json(&self, out: &mut String, hash: u64, dyn_sources: &SidecarDynamicSources) {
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
        if !dyn_sources.write_override_source(hash, self.group, self.binding, out) {
            self.source.write_json(out);
        }
        out.push('}');
    }
}

/// One read-only buffer packed into a stage's `@group(3) @binding(5)` `pg6_ro_pack` storage
/// buffer (`#2419`, `#663`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoPackEntry {
    /// Contiguous 0-based directory slot index (`0..N`).
    pub slot: u32,
    /// Original binding kind (`SidecarBindingKind::Uniform` or `SidecarBindingKind::ReadOnlyStorage`).
    pub kind: SidecarBindingKind,
    /// Original binding's `min_binding_size_bytes` (`0` if unknown / runtime-sized).
    pub min_binding_size_bytes: u32,
    /// Original descriptor origin (`SidecarBindingSource::Unresolved { .. }` if unresolved).
    pub source: SidecarBindingSource,
}

impl RoPackEntry {
    fn write_json(&self, out: &mut String) {
        let _ = write!(
            out,
            "{{\"slot\": {}, \"kind\": \"{}\", \"min_binding_size_bytes\": {}, \"source\": ",
            self.slot,
            self.kind.as_str(),
            self.min_binding_size_bytes
        );
        self.source.write_json(out);
        out.push('}');
    }
}

/// Optional stage-level read-only buffer pack table (`"ro_pack"` in `playgta6-stage-reflection`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageRoPack {
    pub group: u32,
    pub binding: u32,
    pub entries: Vec<RoPackEntry>,
    /// `@group(3)` bindings of the direct alternates (`RO_PACK_DIRECT_BINDING_BASE + j`, contiguous;
    /// empty when the stage has none). A slot whose header length word has bit 31 set reads
    /// `pg6_ro_direct_j` (`j = base >> 8`) at word `(base & 0xff) + word_idx` instead of the pack.
    pub direct: Vec<u32>,
}

impl StageRoPack {
    /// Render `"ro_pack"` JSON object body with the given leading indentation.
    pub(crate) fn write_json(&self, out: &mut String, indent: &str) {
        out.push_str("{\n");
        let _ = writeln!(out, "{indent}  \"group\": {},", self.group);
        let _ = writeln!(out, "{indent}  \"binding\": {},", self.binding);
        if self.entries.is_empty() {
            let _ = writeln!(out, "{indent}  \"entries\": []");
        } else {
            let _ = writeln!(out, "{indent}  \"entries\": [");
            for (i, entry) in self.entries.iter().enumerate() {
                let _ = write!(out, "{indent}    ");
                entry.write_json(out);
                out.push_str(if i + 1 < self.entries.len() {
                    ",\n"
                } else {
                    "\n"
                });
            }
            let _ = writeln!(out, "{indent}  ]");
        }
        if !self.direct.is_empty() {
            // Only stages with alternates get the key, so every other stage stays byte-identical.
            out.truncate(out.len() - 1);
            let list: Vec<String> = self.direct.iter().map(u32::to_string).collect();
            let _ = writeln!(out, ",\n{indent}  \"direct\": [{}]", list.join(", "));
        }
        let _ = write!(out, "{indent}}}");
    }
}

/// One write-only storage texture spilled into a stage's `@group(3) @binding(6)` `pg6_st_spill`
/// atomic storage buffer (`#2419`, `#663`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StSpillEntry {
    /// Contiguous 0-based slot index (`0..M`).
    pub slot: u32,
    /// Original storage texture view dimension (`"2d"` or `"3d"`).
    pub view_dimension: &'static str,
    /// Numeric WebGPU storage format code from the original `SidecarBinding` (e.g. `22` for `rgba8unorm`).
    pub storage_format: u8,
    /// Original descriptor origin (`None` serializes as `null`).
    pub source: Option<SidecarBindingSource>,
}

impl StSpillEntry {
    fn write_json(&self, out: &mut String) {
        let _ = write!(out, "{{\"slot\": {}, \"view_dimension\": ", self.slot);
        write_json_string(out, self.view_dimension);
        let _ = write!(
            out,
            ", \"storage_format\": {}, \"source\": ",
            self.storage_format
        );
        match &self.source {
            Some(src) => src.write_json(out),
            None => out.push_str("null"),
        }
        out.push('}');
    }
}

/// Optional stage-level storage-texture spill table (`"st_spill"` in `playgta6-stage-reflection`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageStSpill {
    pub group: u32,
    pub binding: u32,
    pub entries: Vec<StSpillEntry>,
}

impl StageStSpill {
    /// Render `"st_spill"` JSON object body with the given leading indentation.
    pub(crate) fn write_json(&self, out: &mut String, indent: &str) {
        out.push_str("{\n");
        let _ = writeln!(out, "{indent}  \"group\": {},", self.group);
        let _ = writeln!(out, "{indent}  \"binding\": {},", self.binding);
        if self.entries.is_empty() {
            let _ = writeln!(out, "{indent}  \"entries\": []");
        } else {
            let _ = writeln!(out, "{indent}  \"entries\": [");
            for (i, entry) in self.entries.iter().enumerate() {
                let _ = write!(out, "{indent}    ");
                entry.write_json(out);
                out.push_str(if i + 1 < self.entries.len() {
                    ",\n"
                } else {
                    "\n"
                });
            }
            let _ = writeln!(out, "{indent}  ]");
        }
        let _ = write!(out, "{indent}}}");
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
    pub ro_pack: Option<StageRoPack>, pub st_spill: Option<StageStSpill>, pub sbuf_strides: Option<StageSbufStrides>,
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
    pub ro_pack: Option<&'a StageRoPack>,
    pub st_spill: Option<&'a StageStSpill>,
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
    /// Per-stage RT arena address sources (omitted from JSON when empty so non-RT stages remain
    /// byte-identical).
    pub address_sources: BTreeMap<u64, Vec<RtAddressSource>>,
    pub(super) dynamic_sources: SidecarDynamicSources,
}

impl StageReflectionSidecar {
    /// Build a `playgta6-stage-reflection` sidecar (automatically choosing the minimal schema
    /// version `1`, `2`, or `3` for full v1/v2 backward compatibility) while preserving vertex,
    /// fragment, and compute stages and validating bindless descriptor strides.
    pub fn build(inputs: &[SidecarStageInput<'_>], options: &SidecarBuildOptions) -> Self {
        let mut sidecar = Self { version: STAGE_REFLECTION_VERSION_V1, ..Self::default() };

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
                    Some(src) => { sidecar.dynamic_sources.record_wgsl_source(input.hash, b.group, b.binding, src); SidecarBindingSource::from(src) }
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
                    b.sample_type.and_then(intern_sample_type)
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

            let mut ro_pack_out: Option<StageRoPack> = None;
            if !stage_skipped
                && let Some(rp) = input.ro_pack
                && !rp.entries.is_empty()
            {
                let mut entries = Vec::with_capacity(rp.entries.len());
                for re in &rp.entries {
                    let source = match &re.source {
                        SidecarBindingSource::Unresolved { reason } => {
                            if !options.allow_unresolved_readonly {
                                stage_skipped = true;
                                break;
                            }
                            SidecarBindingSource::Unresolved {
                                reason: reason
                                    .as_deref()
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
                        other => other.clone(),
                    };
                    entries.push(RoPackEntry {
                        slot: re.slot,
                        kind: re.kind,
                        min_binding_size_bytes: re.min_binding_size_bytes,
                        source,
                    });
                }
                if !stage_skipped {
                    ro_pack_out = Some(StageRoPack {
                        group: rp.group,
                        binding: rp.binding,
                        entries,
                        direct: rp.direct.clone(),
                    });
                }
            }

            let mut st_spill_out: Option<StageStSpill> = None;
            if !stage_skipped
                && let Some(sp) = input.st_spill
                && !sp.entries.is_empty()
            {
                let mut entries = Vec::with_capacity(sp.entries.len());
                for se in &sp.entries {
                    match &se.source {
                        None | Some(SidecarBindingSource::Unresolved { .. }) => {
                            // Soundness invariant: spilled writable storage textures MUST have a
                            // resolved descriptor source, matching direct `storage_texture` bindings.
                            sidecar.census.skipped_writable_without_source += 1;
                            stage_skipped = true;
                            break;
                        }
                        Some(src) => {
                            entries.push(StSpillEntry {
                                slot: se.slot,
                                view_dimension: se.view_dimension,
                                storage_format: se.storage_format,
                                source: Some(src.clone()),
                            });
                        }
                    }
                }
                if !stage_skipped {
                    st_spill_out = Some(StageStSpill {
                        group: sp.group,
                        binding: sp.binding,
                        entries,
                    });
                }
            }

            if stage_skipped {
                sidecar.dynamic_sources.remove_stage(input.hash);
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
                ro_pack: ro_pack_out, st_spill: st_spill_out, sbuf_strides: None,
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

    /// Build a sidecar and attach deduplicated RT `address_sources` for any emitted stage hash.
    pub fn build_with_address_sources(
        inputs: &[SidecarStageInput<'_>],
        address_sources: &BTreeMap<u64, Vec<RtAddressSource>>,
        options: &SidecarBuildOptions,
    ) -> Self {
        let mut sidecar = Self::build(inputs, options);
        for (&hash, sources) in address_sources {
            if sidecar.stages.contains_key(&hash) {
                sidecar.set_stage_address_sources(hash, sources.clone());
            }
        }
        sidecar
    }

    /// Set deduplicated RT `address_sources` for a stage (empty removes the entry).
    pub fn set_stage_address_sources(&mut self, hash: u64, mut sources: Vec<RtAddressSource>) {
        dedup_and_sort_address_sources(&mut sources);
        if sources.is_empty() { self.address_sources.remove(&hash); } else { self.address_sources.insert(hash, sources); }
    }
    pub fn set_stage_sbuf_strides(&mut self, hash: u64, st: Option<StageSbufStrides>) {
        if let Some(entry) = self.stages.get_mut(&hash) { entry.sbuf_strides = st.filter(|s| !s.entries.is_empty()); }
    }

    /// Borrow a stage's reflected RT `address_sources` slice (empty when none).
    pub fn stage_address_sources(&self, hash: u64) -> &[RtAddressSource] {
        self.address_sources.get(&hash).map(Vec::as_slice).unwrap_or(&[])
    }
    pub fn index_chain(&self, hash: u64, group: u32, binding: u32) -> Option<&str> { self.dynamic_sources.index_chain(hash, group, binding) }
    pub fn dyn_heap_part(&self, hash: u64, group: u32, binding: u32) -> Option<&'static str> { self.dynamic_sources.dyn_heap_part(hash, group, binding) }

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
                .filter(|b| b.source.is_unresolved() && !self.dynamic_sources.has_any(entry.hash, b.group, b.binding))
                .count()
                + entry.ro_pack.as_ref().map_or(0, |rp| {
                    rp.entries
                        .iter()
                        .filter(|e| e.source.is_unresolved())
                        .count()
                });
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
            if let Some(ref rp) = entry.ro_pack {
                for re in &rp.entries {
                    ver = ver.max(re.source.min_sidecar_version());
                }
            }
            if let Some(ref sp) = entry.st_spill {
                for se in &sp.entries {
                    if let Some(ref src) = se.source {
                        ver = ver.max(src.min_sidecar_version());
                    }
                }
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
                    && !crate::rdna2_to_wgsl::CbvRootIndexOffset::is_valid_stride(idx_off.stride)
                {
                    errors.push(format!(
                        "stage {hash_hex}: {label} @group({group}) @binding({binding}) index_offset stride {} must be 1 or a positive multiple of 4",
                        idx_off.stride
                    ));
                }
            };
            let validate_cbv_index_offset =
                |errors: &mut Vec<String>,
                 label: &str,
                 group: u32,
                 binding: u32,
                 inner_index_offset: Option<crate::rdna2_to_wgsl::CbvRootIndexOffset>,
                 outer: CbvDwordSource,
                 outer_stride: u32| {
                    if inner_index_offset.is_some() {
                        errors.push(format!(
                            "stage {hash_hex}: {label} @group({group}) @binding({binding}) cannot specify both index_offset and cbv_index_offset"
                        ));
                    }
                    if let CbvRefSource::Table {
                        table_byte_offset, ..
                    } = outer.cbv
                        && table_byte_offset % 32 != 0
                    {
                        errors.push(format!(
                            "stage {hash_hex}: {label}.cbv_index_offset @group({group}) @binding({binding}) table_byte_offset {table_byte_offset} is not 32-byte aligned"
                        ));
                    }
                    if !CbvRootIndexOffset::is_valid_stride(outer_stride) {
                        errors.push(format!(
                            "stage {hash_hex}: {label}.cbv_index_offset @group({group}) @binding({binding}) stride {outer_stride} must be 1 or a positive multiple of 4"
                        ));
                    }
                    validate_cbv_dword(
                        errors,
                        &format!("{label}.cbv_index_offset"),
                        group,
                        binding,
                        outer.byte_offset,
                        outer.bit_offset,
                        outer.mask,
                        outer.index_offset,
                    );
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
                    SidecarBindingSource::RoPack => {
                        if b.group != RO_PACK_BIND_GROUP || b.binding != RO_PACK_BINDING {
                            errors.push(format!(
                                "stage {hash_hex}: ro_pack binding @group({}) @binding({}) must be @group({RO_PACK_BIND_GROUP}) @binding({RO_PACK_BINDING})",
                                b.group, b.binding
                            ));
                        }
                        if b.kind != SidecarBindingKind::ReadOnlyStorage {
                            errors.push(format!(
                                "stage {hash_hex}: ro_pack binding @group({}) @binding({}) must have kind read_only_storage, got {}",
                                b.group,
                                b.binding,
                                b.kind.as_str()
                            ));
                        }
                    }
                    SidecarBindingSource::StSpill => {
                        if b.group != ST_SPILL_BIND_GROUP || b.binding != ST_SPILL_BINDING {
                            errors.push(format!(
                                "stage {hash_hex}: st_spill binding @group({}) @binding({}) must be @group({ST_SPILL_BIND_GROUP}) @binding({ST_SPILL_BINDING})",
                                b.group, b.binding
                            ));
                        }
                        if b.kind != SidecarBindingKind::Storage {
                            errors.push(format!(
                                "stage {hash_hex}: st_spill binding @group({}) @binding({}) must have kind storage, got {}",
                                b.group,
                                b.binding,
                                b.kind.as_str()
                            ));
                        }
                    }
                    SidecarBindingSource::CubeArrayLut => { if b.kind != SidecarBindingKind::ReadOnlyStorage { errors.push(format!("stage {hash_hex}: cube_array_lut must be read_only_storage")); } }
                    SidecarBindingSource::SbufStrideTable => { if b.kind != SidecarBindingKind::Uniform { errors.push(format!("stage {hash_hex}: sbuf_stride_table must be uniform")); } }
                    SidecarBindingSource::TexBankLut(kind) => validate_tex_bank_lut_binding(&hash_hex, b, *kind, &mut errors),
                    SidecarBindingSource::TexBankSlot { kind, slot } => validate_tex_bank_slot_binding(&hash_hex, b, *kind, *slot, &mut errors),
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
                    SidecarBindingSource::Cbv2IndexedSamplerHeap {
                        heap: h,
                        cbv_index_offset,
                        cbv_index_stride,
                    } => {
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
                            None,
                        );
                        validate_cbv_index_offset(
                            &mut errors,
                            "cbv_indexed_sampler_heap",
                            b.group,
                            b.binding,
                            h.index_offset,
                            *cbv_index_offset,
                            *cbv_index_stride,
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
                    SidecarBindingSource::Cbv2IndexedResourceHeap {
                        heap: h,
                        cbv_index_offset,
                        cbv_index_stride,
                    } => {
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
                            None,
                        );
                        validate_cbv_index_offset(
                            &mut errors,
                            "cbv_indexed_resource_heap",
                            b.group,
                            b.binding,
                            h.index_offset,
                            *cbv_index_offset,
                            *cbv_index_stride,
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
                    SidecarBindingSource::LaneIndexedSamplerHeapWithCbvOffset {
                        heap: h,
                        cbv_index_offset,
                        cbv_index_stride,
                    } => {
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
                                None,
                            );
                            validate_cbv_index_offset(
                                &mut errors,
                                "lane_indexed_sampler_heap.window_base",
                                b.group,
                                b.binding,
                                wb.index_offset,
                                *cbv_index_offset,
                                *cbv_index_stride,
                            );
                        } else {
                            errors.push(format!(
                                "stage {hash_hex}: lane_indexed_sampler_heap @group({}) @binding({}) cbv_index_offset requires window_base",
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
                    SidecarBindingSource::LaneIndexedResourceHeapWithCbvOffset {
                        heap: h,
                        cbv_index_offset,
                        cbv_index_stride,
                    } => {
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
                                None,
                            );
                            validate_cbv_index_offset(
                                &mut errors,
                                "lane_indexed_resource_heap.window_base",
                                b.group,
                                b.binding,
                                wb.index_offset,
                                *cbv_index_offset,
                                *cbv_index_stride,
                            );
                        } else {
                            errors.push(format!(
                                "stage {hash_hex}: lane_indexed_resource_heap @group({}) @binding({}) cbv_index_offset requires window_base",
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
            let has_ro_pack_binding = entry
                .bindings
                .iter()
                .any(|b| b.source == SidecarBindingSource::RoPack);
            if let Some(ref rp) = entry.ro_pack {
                if rp.group != RO_PACK_BIND_GROUP || rp.binding != RO_PACK_BINDING {
                    errors.push(format!(
                        "stage {hash_hex}: ro_pack table @group({}) @binding({}) must be @group({RO_PACK_BIND_GROUP}) @binding({RO_PACK_BINDING})",
                        rp.group, rp.binding
                    ));
                }
                if rp.entries.is_empty() {
                    errors.push(format!(
                        "stage {hash_hex}: ro_pack table must contain at least one entry"
                    ));
                }
                if !has_ro_pack_binding {
                    errors.push(format!(
                        "stage {hash_hex}: ro_pack table present without matching @group({RO_PACK_BIND_GROUP}) @binding({RO_PACK_BINDING}) ro_pack binding"
                    ));
                }
                let direct_ok = rp.direct.len() <= RO_PACK_MAX_DIRECT as usize
                    && rp.direct.len() <= rp.entries.len()
                    && (0u32..).zip(&rp.direct).all(|(j, &b)| b == RO_PACK_DIRECT_BINDING_BASE + j);
                if !direct_ok {
                    errors.push(format!(
                        "stage {hash_hex}: ro_pack direct bindings {:?} must be {RO_PACK_DIRECT_BINDING_BASE}.. contiguous, at most {RO_PACK_MAX_DIRECT} and at most one per entry",
                        rp.direct
                    ));
                }
                for (idx, re) in rp.entries.iter().enumerate() {
                    if re.slot != idx as u32 {
                        errors.push(format!(
                            "stage {hash_hex}: ro_pack entry {idx} has non-contiguous slot {} (expected {idx})",
                            re.slot
                        ));
                    }
                    if !matches!(
                        re.kind,
                        SidecarBindingKind::Uniform | SidecarBindingKind::ReadOnlyStorage
                    ) {
                        errors.push(format!(
                            "stage {hash_hex}: ro_pack slot {} has invalid kind {} (must be uniform or read_only_storage)",
                            re.slot,
                            re.kind.as_str()
                        ));
                    }
                    match &re.source {
                        SidecarBindingSource::RoPack
                        | SidecarBindingSource::StSpill
                        | SidecarBindingSource::CubeArrayLut | SidecarBindingSource::SbufStrideTable | SidecarBindingSource::TexBankLut(_) | SidecarBindingSource::TexBankSlot { .. }
                        | SidecarBindingSource::RtArena
                        | SidecarBindingSource::StaticSampler { .. }
                        | SidecarBindingSource::InlineSampler { .. }
                        | SidecarBindingSource::SamplerHeap { .. }
                        | SidecarBindingSource::CbvIndexedSamplerHeap(_)
                        | SidecarBindingSource::Cbv2IndexedSamplerHeap { .. }
                        | SidecarBindingSource::LaneIndexedSamplerHeap(_)
                        | SidecarBindingSource::LaneIndexedSamplerHeapWithCbvOffset { .. } => {
                            errors.push(format!(
                                "stage {hash_hex}: ro_pack slot {} has disallowed source {:?}",
                                re.slot, re.source
                            ));
                        }
                        SidecarBindingSource::RootDescriptor {
                            table_byte_offset: Some(tbo),
                            ..
                        } if tbo % 32 != 0 => {
                            errors.push(format!(
                                "stage {hash_hex}: ro_pack slot {} root_descriptor table_byte_offset {tbo} is not 32-byte aligned",
                                re.slot
                            ));
                        }
                        SidecarBindingSource::ResourceHeap { index_shift, .. }
                            if *index_shift >= 32 =>
                        {
                            errors.push(format!(
                                "stage {hash_hex}: ro_pack slot {} resource_heap shift {index_shift} must be < 32",
                                re.slot
                            ));
                        }
                        SidecarBindingSource::CbvIndexedResourceHeap(h) => {
                            if h.shift >= 32 {
                                errors.push(format!(
                                    "stage {hash_hex}: ro_pack slot {} cbv_indexed_resource_heap shift {} must be < 32",
                                    re.slot, h.shift
                                ));
                            }
                            validate_cbv_dword(
                                &mut errors,
                                "ro_pack.cbv_indexed_resource_heap",
                                rp.group,
                                rp.binding,
                                h.byte_offset,
                                h.bit_offset,
                                h.mask,
                                h.index_offset,
                            );
                        }
                        SidecarBindingSource::Cbv2IndexedResourceHeap {
                            heap: h,
                            cbv_index_offset,
                            cbv_index_stride,
                        } => {
                            if h.shift >= 32 {
                                errors.push(format!(
                                    "stage {hash_hex}: ro_pack slot {} cbv_indexed_resource_heap shift {} must be < 32",
                                    re.slot, h.shift
                                ));
                            }
                            validate_cbv_dword(
                                &mut errors,
                                "ro_pack.cbv_indexed_resource_heap",
                                rp.group,
                                rp.binding,
                                h.byte_offset,
                                h.bit_offset,
                                h.mask,
                                None,
                            );
                            validate_cbv_index_offset(
                                &mut errors,
                                "ro_pack.cbv_indexed_resource_heap",
                                rp.group,
                                rp.binding,
                                h.index_offset,
                                *cbv_index_offset,
                                *cbv_index_stride,
                            );
                        }
                        SidecarBindingSource::LaneIndexedResourceHeap(h) => {
                            if h.shift >= 32 {
                                errors.push(format!(
                                    "stage {hash_hex}: ro_pack slot {} lane_indexed_resource_heap shift {} must be < 32",
                                    re.slot, h.shift
                                ));
                            }
                            if let Some(wb) = h.window_base {
                                validate_cbv_dword(
                                    &mut errors,
                                    "ro_pack.lane_indexed_resource_heap.window_base",
                                    rp.group,
                                    rp.binding,
                                    wb.byte_offset,
                                    wb.bit_offset,
                                    wb.mask,
                                    wb.index_offset,
                                );
                            }
                        }
                        SidecarBindingSource::LaneIndexedResourceHeapWithCbvOffset {
                            heap: h,
                            cbv_index_offset,
                            cbv_index_stride,
                        } => {
                            if h.shift >= 32 {
                                errors.push(format!(
                                    "stage {hash_hex}: ro_pack slot {} lane_indexed_resource_heap shift {} must be < 32",
                                    re.slot, h.shift
                                ));
                            }
                            if let Some(wb) = h.window_base {
                                validate_cbv_dword(
                                    &mut errors,
                                    "ro_pack.lane_indexed_resource_heap.window_base",
                                    rp.group,
                                    rp.binding,
                                    wb.byte_offset,
                                    wb.bit_offset,
                                    wb.mask,
                                    None,
                                );
                                validate_cbv_index_offset(
                                    &mut errors,
                                    "ro_pack.lane_indexed_resource_heap.window_base",
                                    rp.group,
                                    rp.binding,
                                    wb.index_offset,
                                    *cbv_index_offset,
                                    *cbv_index_stride,
                                );
                            } else {
                                errors.push(format!(
                                    "stage {hash_hex}: ro_pack slot {} lane_indexed_resource_heap cbv_index_offset requires window_base",
                                    re.slot
                                ));
                            }
                        }
                        SidecarBindingSource::Unresolved {
                            reason: Some(reason),
                        } if !is_safe_sidecar_label(reason) => {
                            errors.push(format!(
                                "stage {hash_hex}: ro_pack slot {} unresolved source has invalid diagnostic label",
                                re.slot
                            ));
                        }
                        _ => {}
                    }
                }
            } else if has_ro_pack_binding {
                errors.push(format!(
                    "stage {hash_hex}: ro_pack binding declared without stage ro_pack entries"
                ));
            }

            let has_st_spill_binding = entry
                .bindings
                .iter()
                .any(|b| b.source == SidecarBindingSource::StSpill);
            if let Some(ref sp) = entry.st_spill {
                if sp.group != ST_SPILL_BIND_GROUP || sp.binding != ST_SPILL_BINDING {
                    errors.push(format!(
                        "stage {hash_hex}: st_spill table @group({}) @binding({}) must be @group({ST_SPILL_BIND_GROUP}) @binding({ST_SPILL_BINDING})",
                        sp.group, sp.binding
                    ));
                }
                if sp.entries.is_empty() {
                    errors.push(format!(
                        "stage {hash_hex}: st_spill table must contain at least one entry"
                    ));
                }
                if !has_st_spill_binding {
                    errors.push(format!(
                        "stage {hash_hex}: st_spill table present without matching @group({ST_SPILL_BIND_GROUP}) @binding({ST_SPILL_BINDING}) st_spill binding"
                    ));
                }
                for (idx, se) in sp.entries.iter().enumerate() {
                    if se.slot != idx as u32 {
                        errors.push(format!(
                            "stage {hash_hex}: st_spill entry {idx} has non-contiguous slot {} (expected {idx})",
                            se.slot
                        ));
                    }
                    if !matches!(se.view_dimension, "2d" | "3d") {
                        errors.push(format!(
                            "stage {hash_hex}: st_spill slot {} has invalid view_dimension '{}' (must be \"2d\" or \"3d\")",
                            se.slot, se.view_dimension
                        ));
                    }
                    if let Some(ref src) = se.source {
                        match src {
                            SidecarBindingSource::StSpill
                            | SidecarBindingSource::RoPack | SidecarBindingSource::CubeArrayLut | SidecarBindingSource::SbufStrideTable | SidecarBindingSource::TexBankLut(_) | SidecarBindingSource::TexBankSlot { .. }
                            | SidecarBindingSource::RtArena
                            | SidecarBindingSource::Unresolved { .. }
                            | SidecarBindingSource::StaticSampler { .. }
                            | SidecarBindingSource::InlineSampler { .. }
                            | SidecarBindingSource::SamplerHeap { .. }
                            | SidecarBindingSource::CbvIndexedSamplerHeap(_)
                            | SidecarBindingSource::Cbv2IndexedSamplerHeap { .. }
                            | SidecarBindingSource::LaneIndexedSamplerHeap(_)
                            | SidecarBindingSource::LaneIndexedSamplerHeapWithCbvOffset { .. } => {
                                errors.push(format!(
                                    "stage {hash_hex}: st_spill slot {} has disallowed source {:?}",
                                    se.slot, src
                                ));
                            }
                            SidecarBindingSource::RootDescriptor {
                                table_byte_offset: Some(tbo),
                                ..
                            } if tbo % 32 != 0 => {
                                errors.push(format!(
                                    "stage {hash_hex}: st_spill slot {} root_descriptor table_byte_offset {tbo} is not 32-byte aligned",
                                    se.slot
                                ));
                            }
                            SidecarBindingSource::ResourceHeap { index_shift, .. }
                                if *index_shift >= 32 =>
                            {
                                errors.push(format!(
                                    "stage {hash_hex}: st_spill slot {} resource_heap shift {index_shift} must be < 32",
                                    se.slot
                                ));
                            }
                            SidecarBindingSource::CbvIndexedResourceHeap(h) => {
                                if h.shift >= 32 {
                                    errors.push(format!(
                                        "stage {hash_hex}: st_spill slot {} cbv_indexed_resource_heap shift {} must be < 32",
                                        se.slot, h.shift
                                    ));
                                }
                                validate_cbv_dword(
                                    &mut errors,
                                    "st_spill.cbv_indexed_resource_heap",
                                    sp.group,
                                    sp.binding,
                                    h.byte_offset,
                                    h.bit_offset,
                                    h.mask,
                                    h.index_offset,
                                );
                            }
                            SidecarBindingSource::Cbv2IndexedResourceHeap {
                                heap: h,
                                cbv_index_offset,
                                cbv_index_stride,
                            } => {
                                if h.shift >= 32 {
                                    errors.push(format!(
                                        "stage {hash_hex}: st_spill slot {} cbv_indexed_resource_heap shift {} must be < 32",
                                        se.slot, h.shift
                                    ));
                                }
                                validate_cbv_dword(
                                    &mut errors,
                                    "st_spill.cbv_indexed_resource_heap",
                                    sp.group,
                                    sp.binding,
                                    h.byte_offset,
                                    h.bit_offset,
                                    h.mask,
                                    None,
                                );
                                validate_cbv_index_offset(
                                    &mut errors,
                                    "st_spill.cbv_indexed_resource_heap",
                                    sp.group,
                                    sp.binding,
                                    h.index_offset,
                                    *cbv_index_offset,
                                    *cbv_index_stride,
                                );
                            }
                            SidecarBindingSource::LaneIndexedResourceHeap(h) => {
                                if h.shift >= 32 {
                                    errors.push(format!(
                                        "stage {hash_hex}: st_spill slot {} lane_indexed_resource_heap shift {} must be < 32",
                                        se.slot, h.shift
                                    ));
                                }
                                if let Some(wb) = h.window_base {
                                    validate_cbv_dword(
                                        &mut errors,
                                        "st_spill.lane_indexed_resource_heap.window_base",
                                        sp.group,
                                        sp.binding,
                                        wb.byte_offset,
                                        wb.bit_offset,
                                        wb.mask,
                                        wb.index_offset,
                                    );
                                }
                            }
                            SidecarBindingSource::LaneIndexedResourceHeapWithCbvOffset {
                                heap: h,
                                cbv_index_offset,
                                cbv_index_stride,
                            } => {
                                if h.shift >= 32 {
                                    errors.push(format!(
                                        "stage {hash_hex}: st_spill slot {} lane_indexed_resource_heap shift {} must be < 32",
                                        se.slot, h.shift
                                    ));
                                }
                                if let Some(wb) = h.window_base {
                                    validate_cbv_dword(
                                        &mut errors,
                                        "st_spill.lane_indexed_resource_heap.window_base",
                                        sp.group,
                                        sp.binding,
                                        wb.byte_offset,
                                        wb.bit_offset,
                                        wb.mask,
                                        None,
                                    );
                                    validate_cbv_index_offset(
                                        &mut errors,
                                        "st_spill.lane_indexed_resource_heap.window_base",
                                        sp.group,
                                        sp.binding,
                                        wb.index_offset,
                                        *cbv_index_offset,
                                        *cbv_index_stride,
                                    );
                                } else {
                                    errors.push(format!(
                                        "stage {hash_hex}: st_spill slot {} lane_indexed_resource_heap cbv_index_offset requires window_base",
                                        se.slot
                                    ));
                                }
                            }
                            _ => {}
                        }
                    }
                }
            } else if has_st_spill_binding {
                errors.push(format!(
                    "stage {hash_hex}: st_spill binding declared without stage st_spill entries"
                ));
            }
            validate_stage_sbuf_strides(&hash_hex, entry.sbuf_strides.as_ref(), &entry.bindings, entry.ro_pack.as_ref(), &mut errors);
            self.dynamic_sources.validate_stage(hash, &hash_hex, &entry.bindings, &mut errors);
            if let Some(sources) = self.address_sources.get(&hash) {
                validate_stage_address_sources(&hash_hex, sources, &mut errors);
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
                    b.write_json(out, entry.hash, &self.dynamic_sources);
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
            if let Some(sources) = self.address_sources.get(&entry.hash)
                && !sources.is_empty()
            {
                out.push_str(",\n      \"address_sources\": ");
                write_address_sources_json(out, sources, "      ");
            }
            if entry.rect_list_expanded {
                out.push_str(",\n      \"rect_list_expanded\": true");
            }
            if let Some(ref rp) = entry.ro_pack
                && !rp.entries.is_empty()
            {
                out.push_str(",\n      \"ro_pack\": ");
                rp.write_json(out, "      ");
            }
            if let Some(ref sp) = entry.st_spill && !sp.entries.is_empty() { out.push_str(",\n      \"st_spill\": "); sp.write_json(out, "      "); }
            if let Some(ref ss) = entry.sbuf_strides && !ss.entries.is_empty() { out.push_str(",\n      \"sbuf_strides\": "); ss.write_json(out, "      "); }
            out.push_str("\n    }");
        });
        out.push_str("\n}\n");
        out
    }

    /// Parse a `playgta6-stage-reflection` JSON document (produced by [`Self::render_json`] or
    /// compatible tools) back into a [`StageReflectionSidecar`], including `"ro_pack"` stage tables
    /// and `{"ro_pack": true}` bindings.
    pub fn parse_json(json_text: &str) -> Result<Self, String> {
        let root = SidecarJsonParser::new(json_text).parse_root()?;
        let schema = root
            .get("schema")
            .and_then(SidecarJson::as_str)
            .ok_or_else(|| "missing string field \"schema\"".to_string())?;
        if schema != STAGE_REFLECTION_SCHEMA {
            return Err(format!(
                "unsupported sidecar schema '{schema}' (expected '{STAGE_REFLECTION_SCHEMA}')"
            ));
        }
        let version = root
            .get("version")
            .and_then(SidecarJson::as_u32)
            .ok_or_else(|| "missing integer field \"version\"".to_string())?;
        if version == 0 {
            return Err("sidecar version must be >= 1".to_string());
        }
        let stages_obj = root
            .get("stages")
            .and_then(SidecarJson::as_object)
            .ok_or_else(|| "missing object field \"stages\"".to_string())?;

        let mut stages = BTreeMap::new();
        let mut address_sources = BTreeMap::new();
        let mut dynamic_sources = SidecarDynamicSources::default();
        for (hash_key, stage_val) in stages_obj {
            let hash = parse_sidecar_hex_u64(hash_key)?;
            let stage_str = stage_val
                .get("stage")
                .and_then(SidecarJson::as_str)
                .ok_or_else(|| format!("stage {hash_key}: missing string \"stage\""))?;
            let stage = match stage_str {
                "vertex" => ShaderStage::Vertex,
                "fragment" => ShaderStage::Fragment,
                "compute" => ShaderStage::Compute,
                other => {
                    return Err(format!("stage {hash_key}: unknown stage '{other}'"));
                }
            };

            let bindings_arr = stage_val
                .get("bindings")
                .and_then(SidecarJson::as_array)
                .ok_or_else(|| format!("stage {hash_key}: missing array \"bindings\""))?;
            let mut bindings = Vec::with_capacity(bindings_arr.len());
            for (idx, bval) in bindings_arr.iter().enumerate() {
                bindings.push(parse_sidecar_binding(bval, hash, &mut dynamic_sources).map_err(|e| {
                    format!("stage {hash_key}: bindings[{idx}]: {e}")
                })?);
            }

            let vertex_inputs = match stage_val.get("vertex_inputs") {
                Some(v) => parse_sidecar_vertex_inputs(v)
                    .map_err(|e| format!("stage {hash_key}: vertex_inputs: {e}"))?,
                None => Vec::new(),
            };
            let vs_outputs = match stage_val.get("vs_outputs") {
                Some(v) => parse_sidecar_stage_params(v)
                    .map_err(|e| format!("stage {hash_key}: vs_outputs: {e}"))?,
                None => Vec::new(),
            };
            let ps_inputs = match stage_val.get("ps_inputs") {
                Some(v) => parse_sidecar_stage_params(v)
                    .map_err(|e| format!("stage {hash_key}: ps_inputs: {e}"))?,
                None => Vec::new(),
            };
            let mesh_output = match stage_val.get("mesh_output") {
                Some(v) => Some(
                    parse_sidecar_mesh_output(v)
                        .map_err(|e| format!("stage {hash_key}: mesh_output: {e}"))?,
                ),
                None => None,
            };
            let rt_arena = stage_val
                .get("rt_arena")
                .and_then(SidecarJson::as_bool)
                .unwrap_or(false);
            let rect_list_expanded = stage_val
                .get("rect_list_expanded")
                .and_then(SidecarJson::as_bool)
                .unwrap_or(false);
            let ro_pack = match stage_val.get("ro_pack") {
                Some(SidecarJson::Null) | None => None,
                Some(v) => {
                    let rp = parse_sidecar_ro_pack(v)
                        .map_err(|e| format!("stage {hash_key}: ro_pack: {e}"))?;
                    if rp.entries.is_empty() {
                        None
                    } else {
                        Some(rp)
                    }
                }
            };
            let st_spill = match stage_val.get("st_spill") {
                Some(SidecarJson::Null) | None => None,
                Some(v) => { let sp = parse_sidecar_st_spill(v).map_err(|e| format!("stage {hash_key}: st_spill: {e}"))?; (!sp.entries.is_empty()).then_some(sp) }
            };
            let sbuf_strides = match stage_val.get("sbuf_strides") {
                Some(SidecarJson::Null) | None => None,
                Some(v) => { let ss = parse_stage_sbuf_strides(v).map_err(|e| format!("stage {hash_key}: sbuf_strides: {e}"))?; (!ss.entries.is_empty()).then_some(ss) }
            };

            if let Some(v) = stage_val.get("address_sources") {
                let parsed = parse_sidecar_address_sources(v)
                    .map_err(|e| format!("stage {hash_key}: {e}"))?;
                if !parsed.is_empty() {
                    address_sources.insert(hash, parsed);
                }
            }

            stages.insert(
                hash,
                SidecarStageEntry {
                    hash,
                    stage,
                    bindings,
                    vertex_inputs,
                    vs_outputs,
                    ps_inputs,
                    mesh_output,
                    rt_arena,
                    rect_list_expanded,
                    ro_pack, st_spill, sbuf_strides,
                },
            );
        }

        let mut sidecar = Self { version, stages, address_sources, dynamic_sources, ..Self::default() };
        sidecar.census.total_input_stages = sidecar.stages.len();
        sidecar.recompute_counts_from_stages();
        Ok(sidecar)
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

// ---------------------------------------------------------------------------
// Zero-dependency JSON parser for `StageReflectionSidecar::parse_json`
// ---------------------------------------------------------------------------

const MAX_SIDECAR_JSON_DEPTH: usize = 64;

#[derive(Debug, Clone)]
pub(super) enum SidecarJson {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<SidecarJson>),
    Object(Vec<(String, SidecarJson)>),
}

impl SidecarJson {
    pub(super) fn as_object(&self) -> Option<&[(String, SidecarJson)]> {
        match self {
            Self::Object(entries) => Some(entries),
            _ => None,
        }
    }

    pub(super) fn as_array(&self) -> Option<&[SidecarJson]> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    pub(super) fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub(super) fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub(super) fn as_u32(&self) -> Option<u32> {
        match self {
            Self::Number(raw) => raw.parse::<u32>().ok(),
            _ => None,
        }
    }

    pub(super) fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Number(raw) => raw.parse::<u64>().ok(),
            _ => None,
        }
    }

    pub(super) fn as_u8(&self) -> Option<u8> {
        match self {
            Self::Number(raw) => raw.parse::<u8>().ok(),
            _ => None,
        }
    }

    pub(super) fn get(&self, key: &str) -> Option<&SidecarJson> {
        self.as_object()?
            .iter()
            .rev()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }
}

struct SidecarJsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> SidecarJsonParser<'a> {
    fn new(input: &'a str) -> Self {
        let trimmed = input.strip_prefix('\u{feff}').unwrap_or(input);
        Self {
            bytes: trimmed.as_bytes(),
            pos: 0,
        }
    }

    fn parse_root(mut self) -> Result<SidecarJson, String> {
        self.skip_ws();
        let val = self.parse_value(0)?;
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(format!("unexpected trailing character at byte {}", self.pos));
        }
        Ok(val)
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn expect_bytes(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!("unexpected token at byte {}", self.pos))
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<SidecarJson, String> {
        if depth > MAX_SIDECAR_JSON_DEPTH {
            return Err("JSON nesting depth exceeded".to_string());
        }
        self.skip_ws();
        match self.peek() {
            Some(b'n') => {
                self.expect_bytes(b"null")?;
                Ok(SidecarJson::Null)
            }
            Some(b't') => {
                self.expect_bytes(b"true")?;
                Ok(SidecarJson::Bool(true))
            }
            Some(b'f') => {
                self.expect_bytes(b"false")?;
                Ok(SidecarJson::Bool(false))
            }
            Some(b'"') => self.parse_string().map(SidecarJson::String),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'-' | b'0'..=b'9') => self.parse_number().map(SidecarJson::Number),
            _ => Err(format!("unexpected character at byte {}", self.pos)),
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected '\"' at byte {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while let Some(b) = self.peek() {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self
                        .peek()
                        .ok_or_else(|| "unterminated string escape".to_string())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = self
                                .bytes
                                .get(self.pos..self.pos + 4)
                                .ok_or_else(|| "truncated \\u escape".to_string())?;
                            let hex_str = std::str::from_utf8(hex)
                                .map_err(|_| "invalid \\u escape".to_string())?;
                            let code = u32::from_str_radix(hex_str, 16)
                                .map_err(|_| "invalid hex in \\u escape".to_string())?;
                            self.pos += 4;
                            let ch = char::from_u32(code)
                                .ok_or_else(|| "invalid unicode scalar in \\u escape".to_string())?;
                            out.push(ch);
                        }
                        _ => return Err(format!("invalid escape at byte {}", self.pos)),
                    }
                }
                c if c < 0x20 => {
                    return Err(format!("unescaped control char at byte {}", self.pos));
                }
                _ => {
                    let start = self.pos - 1;
                    while let Some(next) = self.peek() {
                        if next == b'"' || next == b'\\' || next < 0x20 {
                            break;
                        }
                        self.pos += 1;
                    }
                    let slice = std::str::from_utf8(&self.bytes[start..self.pos])
                        .map_err(|_| "invalid UTF-8 in JSON string".to_string())?;
                    out.push_str(slice);
                }
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_number(&mut self) -> Result<String, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let digit_start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == digit_start {
            return Err(format!("invalid number at byte {start}"));
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid UTF-8 in number".to_string())?;
        Ok(raw.to_string())
    }

    fn parse_array(&mut self, depth: usize) -> Result<SidecarJson, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(SidecarJson::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(SidecarJson::Array(items));
                }
                _ => return Err(format!("expected ',' or ']' at byte {}", self.pos)),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<SidecarJson, String> {
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(SidecarJson::Object(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at byte {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(SidecarJson::Object(entries));
                }
                _ => return Err(format!("expected ',' or '}}' at byte {}", self.pos)),
            }
        }
    }
}

fn parse_sidecar_hex_u64(raw: &str) -> Result<u64, String> {
    let hex = raw
        .strip_prefix("0x")
        .or_else(|| raw.strip_prefix("0X"))
        .unwrap_or(raw);
    u64::from_str_radix(hex, 16).map_err(|_| format!("invalid stage hash key '{raw}'"))
}

fn intern_view_dimension(dim: &str) -> Option<&'static str> {
    match dim {
        "1d" => Some("1d"),
        "2d" => Some("2d"),
        "2d-array" => Some("2d-array"),
        "3d" => Some("3d"),
        "cube" => Some("cube"),
        "cube-array" => Some("cube-array"),
        _ => None,
    }
}

fn intern_sample_type(st: &str) -> Option<&'static str> {
    match st {
        "float" => Some("float"),
        "unfilterable-float" => Some("unfilterable-float"),
        "depth" => Some("depth"),
        "sint" => Some("sint"),
        "uint" => Some("uint"),
        _ => None,
    }
}

fn intern_component_type(ct: &str) -> Option<&'static str> {
    match ct {
        "f32" => Some("f32"),
        "u32" => Some("u32"),
        "i32" => Some("i32"),
        _ => None,
    }
}

fn intern_fetch_format(fmt: &str) -> Option<&'static str> {
    match fmt {
        "float32" => Some("float32"),
        "float32x2" => Some("float32x2"),
        "float32x3" => Some("float32x3"),
        "float32x4" => Some("float32x4"),
        "float16x2" => Some("float16x2"),
        "float16x4" => Some("float16x4"),
        "uint32" => Some("uint32"),
        "uint32x2" => Some("uint32x2"),
        "uint32x3" => Some("uint32x3"),
        "uint32x4" => Some("uint32x4"),
        "sint32" => Some("sint32"),
        "sint32x2" => Some("sint32x2"),
        "sint32x3" => Some("sint32x3"),
        "sint32x4" => Some("sint32x4"),
        "unorm8x2" => Some("unorm8x2"),
        "unorm8x4" => Some("unorm8x4"),
        "snorm8x2" => Some("snorm8x2"),
        "snorm8x4" => Some("snorm8x4"),
        "uint8x2" => Some("uint8x2"),
        "uint8x4" => Some("uint8x4"),
        "sint8x2" => Some("sint8x2"),
        "sint8x4" => Some("sint8x4"),
        "unorm16x2" => Some("unorm16x2"),
        "unorm16x4" => Some("unorm16x4"),
        "snorm16x2" => Some("snorm16x2"),
        "snorm16x4" => Some("snorm16x4"),
        "uint16x2" => Some("uint16x2"),
        "uint16x4" => Some("uint16x4"),
        "sint16x2" => Some("sint16x2"),
        "sint16x4" => Some("sint16x4"),
        "unorm10-10-10-2" => Some("unorm10-10-10-2"),
        _ => None,
    }
}

fn parse_sidecar_cbv_ref(val: &SidecarJson) -> Result<CbvRefSource, String> {
    let user_sgpr = val
        .get("user_sgpr")
        .and_then(SidecarJson::as_u32)
        .ok_or_else(|| "cbv ref missing \"user_sgpr\"".to_string())?;
    if val.get("root_descriptor").and_then(SidecarJson::as_bool) == Some(true) {
        Ok(CbvRefSource::RootDescriptor { user_sgpr })
    } else if val.get("root_constants").and_then(SidecarJson::as_bool) == Some(true) {
        Ok(CbvRefSource::RootConstants { user_sgpr })
    } else if let Some(table_byte_offset) = val.get("table_byte_offset").and_then(SidecarJson::as_u32)
    {
        Ok(CbvRefSource::Table {
            user_sgpr,
            table_byte_offset,
        })
    } else {
        Err("unrecognized cbv ref object".to_string())
    }
}

fn parse_sidecar_index_offset(val: &SidecarJson) -> Result<Option<CbvRootIndexOffset>, String> {
    let Some(obj) = val.get("index_offset") else {
        return Ok(None);
    };
    let user_sgpr = obj
        .get("user_sgpr")
        .and_then(SidecarJson::as_u32)
        .ok_or_else(|| "index_offset missing \"user_sgpr\"".to_string())?;
    let stride = obj
        .get("stride")
        .and_then(SidecarJson::as_u32)
        .ok_or_else(|| "index_offset missing \"stride\"".to_string())?;
    Ok(Some(CbvRootIndexOffset { user_sgpr, stride }))
}

fn parse_sidecar_cbv_index_offset(
    val: &SidecarJson,
) -> Result<Option<(CbvDwordSource, u32)>, String> {
    let Some(obj) = val.get("cbv_index_offset") else {
        return Ok(None);
    };
    if obj.as_object().is_none() {
        return Err("cbv_index_offset must be a JSON object".to_string());
    }
    if obj.get("cbv_index_offset").is_some() {
        return Err("cbv_index_offset cannot nest another \"cbv_index_offset\"".to_string());
    }
    let cbv_val = obj
        .get("cbv")
        .ok_or_else(|| "cbv_index_offset missing \"cbv\"".to_string())?;
    let cbv = parse_sidecar_cbv_ref(cbv_val)?;
    let byte_offset = obj
        .get("byte_offset")
        .and_then(SidecarJson::as_u32)
        .ok_or_else(|| "cbv_index_offset missing \"byte_offset\"".to_string())?;
    let bit_offset = match obj.get("bit_offset") {
        Some(v) => v
            .as_u32()
            .ok_or_else(|| "cbv_index_offset \"bit_offset\" must be u32".to_string())?,
        None => 0,
    };
    let mask = match obj.get("mask") {
        Some(v) => v
            .as_u32()
            .ok_or_else(|| "cbv_index_offset \"mask\" must be u32".to_string())?,
        None => u32::MAX,
    };
    let stride = obj
        .get("stride")
        .and_then(SidecarJson::as_u32)
        .ok_or_else(|| "cbv_index_offset missing \"stride\"".to_string())?;
    let index_offset = parse_sidecar_index_offset(obj)?;
    Ok(Some((
        CbvDwordSource {
            cbv,
            byte_offset,
            bit_offset,
            mask,
            index_offset,
        },
        stride,
    )))
}

fn parse_sidecar_cbv_indexed_heap(
    val: &SidecarJson,
    is_sampler: bool,
) -> Result<SidecarBindingSource, String> {
    let cbv_val = val
        .get("cbv")
        .ok_or_else(|| "cbv_indexed heap missing \"cbv\"".to_string())?;
    let cbv = parse_sidecar_cbv_ref(cbv_val)?;
    let byte_offset = val
        .get("byte_offset")
        .and_then(SidecarJson::as_u32)
        .ok_or_else(|| "cbv_indexed heap missing \"byte_offset\"".to_string())?;
    let shift = val
        .get("shift")
        .and_then(SidecarJson::as_u32)
        .ok_or_else(|| "cbv_indexed heap missing \"shift\"".to_string())?;
    let bit_offset = val
        .get("bit_offset")
        .and_then(SidecarJson::as_u32)
        .unwrap_or(0);
    let mask = val
        .get("mask")
        .and_then(SidecarJson::as_u32)
        .unwrap_or(u32::MAX);
    let stride = val.get("stride").and_then(SidecarJson::as_u32).unwrap_or(0);
    let index_offset = parse_sidecar_index_offset(val)?;
    let cbv_index_offset = parse_sidecar_cbv_index_offset(val)?;
    if index_offset.is_some() && cbv_index_offset.is_some() {
        return Err(
            "cbv_indexed heap cannot specify both \"index_offset\" and \"cbv_index_offset\""
                .to_string(),
        );
    }
    let heap = CbvIndexedHeapSource {
        cbv,
        byte_offset,
        shift,
        bit_offset,
        mask,
        stride,
        index_offset,
    };
    Ok(match cbv_index_offset {
        Some((outer, outer_stride)) if is_sampler => {
            SidecarBindingSource::Cbv2IndexedSamplerHeap {
                heap,
                cbv_index_offset: outer,
                cbv_index_stride: outer_stride,
            }
        }
        Some((outer, outer_stride)) => SidecarBindingSource::Cbv2IndexedResourceHeap {
            heap,
            cbv_index_offset: outer,
            cbv_index_stride: outer_stride,
        },
        None if is_sampler => SidecarBindingSource::CbvIndexedSamplerHeap(heap),
        None => SidecarBindingSource::CbvIndexedResourceHeap(heap),
    })
}

fn parse_sidecar_lane_indexed_heap(
    val: &SidecarJson,
    is_sampler: bool,
) -> Result<SidecarBindingSource, String> {
    let max_count = val
        .get("max_count")
        .and_then(SidecarJson::as_u32)
        .ok_or_else(|| "lane_indexed heap missing \"max_count\"".to_string())?;
    let shift = val
        .get("shift")
        .and_then(SidecarJson::as_u32)
        .ok_or_else(|| "lane_indexed heap missing \"shift\"".to_string())?;
    let stride = val.get("stride").and_then(SidecarJson::as_u32).unwrap_or(0);
    let mut wb_cbv_index_offset: Option<(CbvDwordSource, u32)> = None;
    let window_base = match val.get("window_base") {
        Some(wb) => {
            let cbv_val = wb
                .get("cbv")
                .ok_or_else(|| "window_base missing \"cbv\"".to_string())?;
            let cbv = parse_sidecar_cbv_ref(cbv_val)?;
            let byte_offset = wb
                .get("byte_offset")
                .and_then(SidecarJson::as_u32)
                .ok_or_else(|| "window_base missing \"byte_offset\"".to_string())?;
            let bit_offset = wb
                .get("bit_offset")
                .and_then(SidecarJson::as_u32)
                .unwrap_or(0);
            let mask = wb
                .get("mask")
                .and_then(SidecarJson::as_u32)
                .unwrap_or(u32::MAX);
            let index_offset = parse_sidecar_index_offset(wb)?;
            let cbv_index_offset = parse_sidecar_cbv_index_offset(wb)?;
            if index_offset.is_some() && cbv_index_offset.is_some() {
                return Err(
                    "window_base cannot specify both \"index_offset\" and \"cbv_index_offset\""
                        .to_string(),
                );
            }
            wb_cbv_index_offset = cbv_index_offset;
            Some(CbvDwordSource {
                cbv,
                byte_offset,
                bit_offset,
                mask,
                index_offset,
            })
        }
        None => None,
    };
    let heap = LaneIndexedHeapSource {
        max_count,
        shift,
        stride,
        window_base,
    };
    Ok(match wb_cbv_index_offset {
        Some((outer, outer_stride)) if is_sampler => {
            SidecarBindingSource::LaneIndexedSamplerHeapWithCbvOffset {
                heap,
                cbv_index_offset: outer,
                cbv_index_stride: outer_stride,
            }
        }
        Some((outer, outer_stride)) => SidecarBindingSource::LaneIndexedResourceHeapWithCbvOffset {
            heap,
            cbv_index_offset: outer,
            cbv_index_stride: outer_stride,
        },
        None if is_sampler => SidecarBindingSource::LaneIndexedSamplerHeap(heap),
        None => SidecarBindingSource::LaneIndexedResourceHeap(heap),
    })
}

fn parse_sidecar_source(val: &SidecarJson, allow_null: bool) -> Result<SidecarBindingSource, String> {
    if matches!(val, SidecarJson::Null) {
        if allow_null {
            return Ok(SidecarBindingSource::Unresolved { reason: None });
        }
        return Err("source cannot be null".to_string());
    }
    if val.as_object().is_none() {
        return Err("source must be a JSON object".to_string());
    }
    if val.get("ro_pack").and_then(SidecarJson::as_bool) == Some(true) {
        return Ok(SidecarBindingSource::RoPack);
    }
    if val.get("st_spill").and_then(SidecarJson::as_bool) == Some(true) { return Ok(SidecarBindingSource::StSpill); }
    if val.get("cube_array_lut").and_then(SidecarJson::as_bool) == Some(true) { return Ok(SidecarBindingSource::CubeArrayLut); }
    if val.get("sbuf_stride_table").and_then(SidecarJson::as_bool) == Some(true) { return Ok(SidecarBindingSource::SbufStrideTable); }
    if let Some(res) = parse_tex_bank_source_json(val) { return res; }
    if val.get("rt_arena").and_then(SidecarJson::as_bool) == Some(true) {
        return Ok(SidecarBindingSource::RtArena);
    }
    if let Some(unres) = val.get("unresolved") {
        return match unres {
            SidecarJson::Bool(true) => Ok(SidecarBindingSource::Unresolved { reason: None }),
            SidecarJson::String(s) => Ok(SidecarBindingSource::Unresolved {
                reason: Some(s.clone()),
            }),
            _ => Err("invalid \"unresolved\" value".to_string()),
        };
    }
    if let Some(index) = val.get("static_sampler").and_then(SidecarJson::as_u32) {
        return Ok(SidecarBindingSource::StaticSampler { index });
    }
    if let Some(inline) = val.get("inline_sampler") {
        let arr = inline
            .get("sdwords")
            .and_then(SidecarJson::as_array)
            .ok_or_else(|| "inline_sampler missing \"sdwords\"".to_string())?;
        if arr.len() != 4 {
            return Err("inline_sampler.sdwords must have 4 elements".to_string());
        }
        let mut sdwords = [0u32; 4];
        for (i, item) in arr.iter().enumerate() {
            sdwords[i] = item
                .as_u32()
                .ok_or_else(|| format!("inline_sampler.sdwords[{i}] must be u32"))?;
        }
        return Ok(SidecarBindingSource::InlineSampler { sdwords });
    }
    if let Some(heap) = val.get("sampler_heap").or_else(|| val.get("resource_heap")) {
        let is_sampler = val.get("sampler_heap").is_some();
        let base_user_sgpr = heap
            .get("base_user_sgpr")
            .and_then(SidecarJson::as_u32)
            .ok_or_else(|| "heap source missing \"base_user_sgpr\"".to_string())?;
        let stride = heap
            .get("stride")
            .and_then(SidecarJson::as_u32)
            .ok_or_else(|| "heap source missing \"stride\"".to_string())?;
        let idx = heap
            .get("index")
            .ok_or_else(|| "heap source missing \"index\"".to_string())?;
        let index_user_sgpr = idx
            .get("user_sgpr")
            .and_then(SidecarJson::as_u32)
            .ok_or_else(|| "heap source index missing \"user_sgpr\"".to_string())?;
        let index_shift = idx
            .get("shift")
            .and_then(SidecarJson::as_u32)
            .ok_or_else(|| "heap source index missing \"shift\"".to_string())?;
        return Ok(if is_sampler {
            SidecarBindingSource::SamplerHeap {
                base_user_sgpr,
                stride,
                index_user_sgpr,
                index_shift,
            }
        } else {
            SidecarBindingSource::ResourceHeap {
                base_user_sgpr,
                stride,
                index_user_sgpr,
                index_shift,
            }
        });
    }
    if let Some(h) = val.get("cbv_indexed_resource_heap") {
        return parse_sidecar_cbv_indexed_heap(h, false);
    }
    if let Some(h) = val.get("cbv_indexed_sampler_heap") {
        return parse_sidecar_cbv_indexed_heap(h, true);
    }
    if let Some(h) = val.get("lane_indexed_resource_heap") {
        return parse_sidecar_lane_indexed_heap(h, false);
    }
    if let Some(h) = val.get("lane_indexed_sampler_heap") {
        return parse_sidecar_lane_indexed_heap(h, true);
    }
    if let Some(user_sgpr) = val.get("user_sgpr").and_then(SidecarJson::as_u32) {
        if val.get("root_constants").and_then(SidecarJson::as_bool) == Some(true) {
            return Ok(SidecarBindingSource::RootConstants { user_sgpr });
        }
        if val.get("root_descriptor").and_then(SidecarJson::as_bool) == Some(true) {
            let table_byte_offset = val.get("table_byte_offset").and_then(SidecarJson::as_u32);
            return Ok(SidecarBindingSource::RootDescriptor {
                user_sgpr,
                table_byte_offset,
            });
        }
        if let Some(table_byte_offset) = val.get("table_byte_offset").and_then(SidecarJson::as_u32)
        {
            return Ok(SidecarBindingSource::Table {
                user_sgpr,
                table_byte_offset,
            });
        }
    }
    Err("unrecognized binding source object".to_string())
}

fn parse_sidecar_binding(val: &SidecarJson, hash: u64, dyn_sources: &mut SidecarDynamicSources) -> Result<SidecarBinding, String> {
    let group = val
        .get("group")
        .and_then(SidecarJson::as_u32)
        .ok_or_else(|| "missing \"group\"".to_string())?;
    let binding = val
        .get("binding")
        .and_then(SidecarJson::as_u32)
        .ok_or_else(|| "missing \"binding\"".to_string())?;
    let kind_str = val
        .get("kind")
        .and_then(SidecarJson::as_str)
        .ok_or_else(|| "missing \"kind\"".to_string())?;
    let kind = SidecarBindingKind::from_wgsl_kind(kind_str)
        .ok_or_else(|| format!("unknown binding kind '{kind_str}'"))?;
    let view_dimension = match val.get("view_dimension") {
        Some(v) => {
            let s = v
                .as_str()
                .ok_or_else(|| "\"view_dimension\" must be string".to_string())?;
            Some(
                intern_view_dimension(s)
                    .ok_or_else(|| format!("unknown view_dimension '{s}'"))?,
            )
        }
        None => None,
    };
    let sample_type = match val.get("sample_type") {
        Some(v) => {
            let s = v
                .as_str()
                .ok_or_else(|| "\"sample_type\" must be string".to_string())?;
            Some(intern_sample_type(s).ok_or_else(|| format!("unknown sample_type '{s}'"))?)
        }
        None => None,
    };
    let multisampled = val
        .get("multisampled")
        .and_then(SidecarJson::as_bool)
        .unwrap_or(false);
    let storage_format = val.get("storage_format").and_then(SidecarJson::as_u8);
    let min_binding_size_bytes = val
        .get("min_binding_size_bytes")
        .and_then(SidecarJson::as_u32);
    let source_val = val
        .get("source")
        .ok_or_else(|| "missing \"source\"".to_string())?;
    let source = match try_parse_dynamic_source(source_val, hash, group, binding, dyn_sources) {
        Some(res) => res?,
        None => parse_sidecar_source(source_val, false)?,
    };
    Ok(SidecarBinding {
        group,
        binding,
        kind,
        view_dimension,
        sample_type,
        multisampled,
        storage_format,
        min_binding_size_bytes,
        source,
    })
}

fn parse_sidecar_ro_pack(val: &SidecarJson) -> Result<StageRoPack, String> {
    let group = val
        .get("group")
        .and_then(SidecarJson::as_u32)
        .ok_or_else(|| "missing \"group\"".to_string())?;
    let binding = val
        .get("binding")
        .and_then(SidecarJson::as_u32)
        .ok_or_else(|| "missing \"binding\"".to_string())?;
    let arr = val
        .get("entries")
        .and_then(SidecarJson::as_array)
        .ok_or_else(|| "missing array \"entries\"".to_string())?;
    let mut entries = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let slot = item
            .get("slot")
            .and_then(SidecarJson::as_u32)
            .ok_or_else(|| format!("entries[{idx}]: missing \"slot\""))?;
        let kind_str = item
            .get("kind")
            .and_then(SidecarJson::as_str)
            .ok_or_else(|| format!("entries[{idx}]: missing \"kind\""))?;
        let kind = SidecarBindingKind::from_wgsl_kind(kind_str)
            .ok_or_else(|| format!("entries[{idx}]: unknown kind '{kind_str}'"))?;
        let min_binding_size_bytes = item
            .get("min_binding_size_bytes")
            .and_then(SidecarJson::as_u32)
            .unwrap_or(0);
        let source = match item.get("source") {
            Some(s) => parse_sidecar_source(s, true)
                .map_err(|e| format!("entries[{idx}]: source: {e}"))?,
            None => SidecarBindingSource::Unresolved { reason: None },
        };
        entries.push(RoPackEntry {
            slot,
            kind,
            min_binding_size_bytes,
            source,
        });
    }
    let direct = match val.get("direct").and_then(SidecarJson::as_array) {
        Some(items) => items.iter().map(|v| v.as_u32().ok_or_else(|| "direct: expected u32 bindings".to_string())).collect::<Result<Vec<_>, _>>()?,
        None => Vec::new(),
    };
    Ok(StageRoPack {
        group,
        binding,
        entries,
        direct,
    })
}

fn parse_sidecar_st_spill(val: &SidecarJson) -> Result<StageStSpill, String> {
    let group = val
        .get("group")
        .and_then(SidecarJson::as_u32)
        .ok_or_else(|| "missing \"group\"".to_string())?;
    let binding = val
        .get("binding")
        .and_then(SidecarJson::as_u32)
        .ok_or_else(|| "missing \"binding\"".to_string())?;
    let arr = val
        .get("entries")
        .and_then(SidecarJson::as_array)
        .ok_or_else(|| "missing array \"entries\"".to_string())?;
    let mut entries = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let slot = item
            .get("slot")
            .and_then(SidecarJson::as_u32)
            .ok_or_else(|| format!("entries[{idx}]: missing \"slot\""))?;
        let dim_str = item
            .get("view_dimension")
            .and_then(SidecarJson::as_str)
            .ok_or_else(|| format!("entries[{idx}]: missing \"view_dimension\""))?;
        let view_dimension = intern_view_dimension(dim_str)
            .ok_or_else(|| format!("entries[{idx}]: unknown view_dimension '{dim_str}'"))?;
        let storage_format = item
            .get("storage_format")
            .and_then(SidecarJson::as_u8)
            .ok_or_else(|| format!("entries[{idx}]: missing \"storage_format\""))?;
        let source = match item.get("source") {
            Some(SidecarJson::Null) | None => None,
            Some(s) => Some(
                parse_sidecar_source(s, false)
                    .map_err(|e| format!("entries[{idx}]: source: {e}"))?,
            ),
        };
        entries.push(StSpillEntry {
            slot,
            view_dimension,
            storage_format,
            source,
        });
    }
    Ok(StageStSpill {
        group,
        binding,
        entries,
    })
}

fn parse_sidecar_vertex_inputs(val: &SidecarJson) -> Result<Vec<WgslVertexInputInfo>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| "expected JSON array".to_string())?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let location = item
            .get("location")
            .and_then(SidecarJson::as_u32)
            .ok_or_else(|| format!("[{idx}]: missing \"location\""))?;
        let vb_slot = item
            .get("vb_slot")
            .and_then(SidecarJson::as_u32)
            .ok_or_else(|| format!("[{idx}]: missing \"vb_slot\""))?;
        let byte_offset = item
            .get("byte_offset")
            .and_then(SidecarJson::as_u32)
            .ok_or_else(|| format!("[{idx}]: missing \"byte_offset\""))?;
        let components = item
            .get("components")
            .and_then(SidecarJson::as_u8)
            .ok_or_else(|| format!("[{idx}]: missing \"components\""))?;
        let ct_str = item
            .get("component_type")
            .and_then(SidecarJson::as_str)
            .ok_or_else(|| format!("[{idx}]: missing \"component_type\""))?;
        let component_type = intern_component_type(ct_str)
            .ok_or_else(|| format!("[{idx}]: unknown component_type '{ct_str}'"))?;
        let fetch_format = match item.get("fetch_format") {
            Some(v) => {
                let s = v
                    .as_str()
                    .ok_or_else(|| format!("[{idx}]: fetch_format must be string"))?;
                Some(
                    intern_fetch_format(s)
                        .ok_or_else(|| format!("[{idx}]: unknown fetch_format '{s}'"))?,
                )
            }
            None => None,
        };
        let positional = item
            .get("positional")
            .and_then(SidecarJson::as_bool)
            .unwrap_or(false);
        out.push(WgslVertexInputInfo {
            location,
            vb_slot,
            byte_offset,
            components,
            component_type,
            fetch_format,
            positional,
        });
    }
    Ok(out)
}

fn parse_sidecar_stage_params(val: &SidecarJson) -> Result<Vec<WgslStageParamInfo>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| "expected JSON array".to_string())?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let semantic_reg = item
            .get("semantic_reg")
            .and_then(SidecarJson::as_u8)
            .ok_or_else(|| format!("[{idx}]: missing \"semantic_reg\""))?;
        let location = item
            .get("location")
            .and_then(SidecarJson::as_u32)
            .ok_or_else(|| format!("[{idx}]: missing \"location\""))?;
        let mask = item.get("mask").and_then(SidecarJson::as_u8);
        out.push(WgslStageParamInfo {
            semantic_reg,
            location,
            mask,
        });
    }
    Ok(out)
}

fn parse_sidecar_mesh_output(val: &SidecarJson) -> Result<MeshOutputLayout, String> {
    let max_vertices = val
        .get("max_vertices")
        .and_then(SidecarJson::as_u32)
        .ok_or_else(|| "missing \"max_vertices\"".to_string())?;
    let max_primitives = val
        .get("max_primitives")
        .and_then(SidecarJson::as_u32)
        .ok_or_else(|| "missing \"max_primitives\"".to_string())?;
    let vertex_words = val
        .get("vertex_words")
        .and_then(SidecarJson::as_u32)
        .ok_or_else(|| "missing \"vertex_words\"".to_string())?;
    Ok(MeshOutputLayout {
        max_vertices,
        max_primitives,
        vertex_words,
        root_len_phase: matches!(val.get("root_len_phase"), Some(SidecarJson::Bool(true))),
    })
}
