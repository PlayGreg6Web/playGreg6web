
use std::collections::{BTreeMap, BTreeSet};

use naga::{Interpolation, Sampling, StorageFormat, SwizzleComponent};

use crate::convert::ShaderStage;
use crate::rdna2::{
    Rdna2Detail, Rdna2InferredStage, Rdna2Instruction, mimg_addr_vgpr, vop2_is_madk,
    vop2_reads_vdst,
};
use crate::wave_emul::WaveEmulMode;

use super::frag_inputs::FragInputPlan;
use super::origin_lattice::MAX_TRACKED_SGPR;
use super::rodata_pool::RodataPoolPlan;
use super::scalar_root_constants::ScalarRootConstBlock;
use super::sdwa::{sdwa_src0_operand, sdwa_src1_operand};
use super::types::{
    CbvDwordSource, CbvIndexedHeapSource, LaneIndexedHeapSource, MeshOutputLayout, MrtOutputType,
    Rdna2StageOverride, WgslBindingSource,
};
use super::unresolved_reason::UnresolvedReason;

// ---------------------------------------------------------------------------
// Pre-pass program planning
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum VertexInputMode {
    None,
    VertexIndex,
    Attributes,
}

impl VertexInputMode {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::VertexIndex => "vertex_index",
            Self::Attributes => "attributes",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct VertexInputAttr {
    /// Vertex-buffer slot index (`vb_slot`, 0 for single-VB shaders).
    pub(super) vb_slot: u32,
    /// Byte offset inside the vertex buffer for MUBUF/MTBUF fetches (`None` for legacy synthetic attributes).
    pub(super) byte_offset: Option<u16>,
    pub(super) location: u32,
    pub(super) name: String,
    /// Vector component width (`1` -> scalar, `2` -> `vec2`, `3` -> `vec3`, `4` -> `vec4`).
    pub(super) components: u8,
    /// WGSL / WebGPU attribute scalar type (`"f32"`, `"u32"`, or `"i32"`).
    pub(super) component_type: &'static str,
    /// Explicit WebGPU vertex format name when decoded from GFX10.3 `MTBUF` `format`.
    pub(super) fetch_format: Option<&'static str>,
    /// `true` for unlinked Xbox Series `FSSM` `s_swappc_b64` attributes whose actual
    /// vertex-buffer slot/offset/format come positionally from the PSO's `D3D12_INPUT_ELEMENT_DESC[location]`.
    pub(super) positional: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct VertexFetchPlan {
    pub(super) components: u8,
    pub(super) component_type: &'static str,
    pub(super) fetch_format: Option<&'static str>,
}

/// Synthesized vertex fetch attribute populated at an unlinked Xbox `FSSM` `s_swappc_b64`
/// fetch-shader call site in a vertex shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SwappcFetchAttr {
    pub(super) location: u32,
    pub(super) base_vgpr: u8,
    pub(super) mask: u8,
    pub(super) components: u8,
    pub(super) component_type: &'static str,
}

/// Packed byte stride fallback for conventional RAGE / Scaleform `FSSM` vertex attributes
/// (used only by legacy runtimes that do not yet honor `"positional": true`):
/// 1-comp (`u32`/`f32`/`R8G8B8A8_UINT` batch idx) = 4B, 2-comp (`float2`) = 8B,
/// 3-comp (`float3`) = 12B, 4-comp at `@location(0)` (`float4` `POSITION`) = 16B,
/// later 4-comp (`R8G8B8A8_UNORM` color) = 4B.
#[inline]
pub(super) const fn fssm_attr_packed_byte_stride(location: u32, components: u8) -> u16 {
    match components {
        1 => 4,
        2 => 8,
        3 => 12,
        4 if location == 0 => 16,
        _ => 4,
    }
}

/// Scan vertex-shader instructions starting after `swappc_idx` to classify VGPRs read before
/// being written (`reg >= 4`) by float vs unsigned-int vs signed-int usage.
pub(super) fn classify_swappc_vgpr_reads(
    active: &[Rdna2Instruction],
    swappc_idx: usize,
) -> (BTreeSet<u8>, BTreeSet<u8>, BTreeSet<u8>, BTreeSet<u8>) {
    #[derive(Clone, Copy)]
    enum ReadKind {
        Float,
        Uint,
        Sint,
        Neutral,
    }

    let mut written: BTreeSet<u8> = BTreeSet::new();
    let mut rbw: BTreeSet<u8> = BTreeSet::new();
    let mut as_float: BTreeSet<u8> = BTreeSet::new();
    let mut as_uint: BTreeSet<u8> = BTreeSet::new();
    let mut as_sint: BTreeSet<u8> = BTreeSet::new();

    let mut note_read = |written: &BTreeSet<u8>, src: u16, kind: ReadKind| {
        if (256..=511).contains(&src) {
            let reg = (src - 256) as u8;
            if reg >= 4 && !written.contains(&reg) {
                rbw.insert(reg);
                match kind {
                    ReadKind::Float => {
                        as_float.insert(reg);
                    }
                    ReadKind::Uint => {
                        as_uint.insert(reg);
                    }
                    ReadKind::Sint => {
                        as_sint.insert(reg);
                    }
                    ReadKind::Neutral => {}
                }
            }
        }
    };

    for inst in active.iter().skip(swappc_idx.saturating_add(1)) {
        if inst.truncated {
            continue;
        }
        match &inst.detail {
            Rdna2Detail::Vop1 {
                op,
                vdst,
                src0,
                literal,
            } => {
                if matches!(op, 0x00 | 0x1B | 0x41) {
                    continue;
                }
                let eff_src0 = if *src0 == 0xF9
                    && let Some(w1) = *literal
                {
                    sdwa_src0_operand(w1)
                } else {
                    *src0
                };
                let kind = match *op {
                    0x01 => ReadKind::Neutral, // v_mov_b32
                    0x02 | 0x06 => ReadKind::Uint, // v_readfirstlane_b32 / v_cvt_f32_u32
                    0x05 => ReadKind::Sint, // v_cvt_f32_i32
                    0x07..=0x11 | 0x1E..=0x35 => ReadKind::Float,
                    0x65 => ReadKind::Neutral, // v_swap_b32
                    _ => ReadKind::Neutral,
                };
                note_read(&written, eff_src0, kind);
                if *op == 0x65 {
                    note_read(&written, 256 + u16::from(*vdst), ReadKind::Neutral);
                    written.insert(*vdst);
                    if (256..=511).contains(&eff_src0) {
                        written.insert((eff_src0 - 256) as u8);
                    }
                } else if *op != 0x02 {
                    written.insert(*vdst);
                }
            }
            Rdna2Detail::Vopc {
                op,
                vsrc1,
                src0,
                literal,
            } => {
                let (eff_s0, eff_s1) = if *src0 == 0xF9
                    && let Some(w1) = *literal
                {
                    (sdwa_src0_operand(w1), sdwa_src1_operand(w1, *vsrc1))
                } else {
                    (*src0, 256 + u16::from(*vsrc1))
                };
                let kind = match *op {
                    0x40..=0x5F | 0xC0..=0xDF => ReadKind::Float,
                    0x80..=0x8F => ReadKind::Sint,
                    0x90..=0x9F => ReadKind::Uint,
                    _ => ReadKind::Neutral,
                };
                note_read(&written, eff_s0, kind);
                note_read(&written, eff_s1, kind);
            }
            Rdna2Detail::Vop2 {
                op,
                vdst,
                vsrc1,
                src0,
                literal,
            } => {
                let (eff_s0, eff_s1) = if *src0 == 0xF9
                    && !vop2_is_madk(*op)
                    && let Some(w1) = *literal
                {
                    (sdwa_src0_operand(w1), sdwa_src1_operand(w1, *vsrc1))
                } else {
                    (*src0, 256 + u16::from(*vsrc1))
                };
                let kind = match *op {
                    0x00 | 0x01 => ReadKind::Neutral, // v_cndmask_b32
                    0x03..=0x08 | 0x0F..=0x10 | 0x1F | 0x2B..=0x38 | 0x3B..=0x3D => ReadKind::Float,
                    0x11..=0x12 | 0x18 => ReadKind::Sint,
                    0x13..=0x17 | 0x1A..=0x1E | 0x25..=0x26 | 0x28..=0x2A => ReadKind::Uint,
                    _ => ReadKind::Neutral,
                };
                note_read(&written, eff_s0, kind);
                note_read(&written, eff_s1, kind);
                if vop2_reads_vdst(*op) {
                    note_read(&written, 256 + u16::from(*vdst), kind);
                }
                written.insert(*vdst);
            }
            Rdna2Detail::Vop3 {
                op,
                vdst,
                src0,
                src1,
                src2,
                ..
            } => {
                if matches!(*op, 0x180 | 0x19B | 0x1C1) {
                    continue;
                }
                let kind = match *op {
                    0x100 | 0x101 | 0x181 | 0x1E5 => ReadKind::Neutral,
                    0x103..=0x108
                    | 0x10F..=0x110
                    | 0x11F
                    | 0x12B..=0x138
                    | 0x13B..=0x13D
                    | 0x140..=0x141
                    | 0x144..=0x147
                    | 0x14B..=0x14C
                    | 0x150..=0x151
                    | 0x154
                    | 0x157
                    | 0x15E..=0x164
                    | 0x187..=0x191
                    | 0x19E..=0x1B5
                    | 0x280
                    | 0x34B
                    | 0x357
                    | 0x367..=0x369 => ReadKind::Float,
                    0x111..=0x112
                    | 0x118
                    | 0x142
                    | 0x149
                    | 0x152
                    | 0x155
                    | 0x158
                    | 0x16C
                    | 0x171
                    | 0x185
                    | 0x301
                    | 0x35E => ReadKind::Sint,
                    0x113..=0x117
                    | 0x11A..=0x11E
                    | 0x125..=0x126
                    | 0x128..=0x12A
                    | 0x143
                    | 0x148
                    | 0x14A
                    | 0x14D..=0x14F
                    | 0x153
                    | 0x156
                    | 0x159..=0x15D
                    | 0x165
                    | 0x169..=0x16A
                    | 0x170
                    | 0x178
                    | 0x182
                    | 0x186
                    | 0x2FF..=0x300
                    | 0x30F..=0x319
                    | 0x340
                    | 0x344..=0x347
                    | 0x360
                    | 0x363
                    | 0x36A
                    | 0x36D..=0x373 => ReadKind::Uint,
                    _ => ReadKind::Neutral,
                };
                note_read(&written, *src0, kind);
                if !(0x180..=0x1FF).contains(op) {
                    note_read(&written, *src1, kind);
                }
                if matches!(
                    *op,
                    0x100
                        | 0x101
                        | 0x128..=0x12A
                        | 0x140..=0x165
                        | 0x16D..=0x171
                        | 0x178
                        | 0x340..=0x35F
                        | 0x36D..=0x373
                        | 0x377
                        | 0x378
                ) {
                    note_read(&written, *src2, kind);
                }
                if ((0x100..=0x13F).contains(op) && vop2_reads_vdst((*op - 0x100) as u8))
                    || *op == 0x1E5
                {
                    note_read(&written, 256 + u16::from(*vdst), kind);
                }
                if *op > 0xFF && *op != 0x360 && *op != 0x182 {
                    written.insert(*vdst);
                    if *op == 0x1E5 && (256..=511).contains(src0) {
                        written.insert((*src0 - 256) as u8);
                    }
                    if matches!(*op, 0x280 | 0x2FF..=0x301) && *vdst < 255 {
                        written.insert(*vdst + 1);
                    }
                }
            }
            Rdna2Detail::Vop3P {
                op,
                vdst,
                src0,
                src1,
                src2,
                ..
            } => {
                note_read(&written, *src0, ReadKind::Neutral);
                note_read(&written, *src1, ReadKind::Neutral);
                if vop3p_is_ternary(*op) {
                    note_read(&written, *src2, ReadKind::Neutral);
                }
                written.insert(*vdst);
            }
            Rdna2Detail::Mubuf {
                op,
                offen,
                idxen,
                vaddr,
                vdata,
                ..
            } => {
                if *offen || *idxen {
                    note_read(&written, 256 + u16::from(*vaddr), ReadKind::Uint);
                }
                if *offen
                    && *idxen
                    && let Some(v1) = checked_vgpr_reg(*vaddr, 1)
                {
                    note_read(&written, 256 + u16::from(v1), ReadKind::Uint);
                }
                if let Some(buf_op) = mubuf_storage_op(*op) {
                    let cnt = buf_op.vdata_count();
                    if buf_op.is_store() {
                        for d in 0..cnt {
                            if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                                note_read(&written, 256 + u16::from(reg), ReadKind::Neutral);
                            }
                        }
                    } else {
                        for d in 0..cnt {
                            if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                                written.insert(reg);
                            }
                        }
                    }
                }
            }
            Rdna2Detail::Mtbuf {
                op,
                offen,
                idxen,
                vaddr,
                vdata,
                ..
            } => {
                if *offen || *idxen {
                    note_read(&written, 256 + u16::from(*vaddr), ReadKind::Uint);
                }
                if *offen
                    && *idxen
                    && let Some(v1) = checked_vgpr_reg(*vaddr, 1)
                {
                    note_read(&written, 256 + u16::from(v1), ReadKind::Uint);
                }
                if let Some(buf_op) = mtbuf_storage_op(*op) {
                    let cnt = buf_op.vdata_count();
                    if buf_op.is_store() {
                        for d in 0..cnt {
                            if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                                note_read(&written, 256 + u16::from(reg), ReadKind::Neutral);
                            }
                        }
                    } else {
                        for d in 0..cnt {
                            if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                                written.insert(reg);
                            }
                        }
                    }
                }
            }
            Rdna2Detail::Mimg {
                op,
                dmask,
                dim,
                a16,
                d16,
                nsize,
                vaddr,
                nsa_vaddrs,
                vdata,
                ..
            } => {
                if let Some(layout) = mimg_addr_layout_including_resinfo(*op) {
                    let eff_mask = if *dmask == 0 { 0xF } else { *dmask };
                    let comp_cnt = if layout.is_gather4 {
                        4
                    } else {
                        eff_mask.count_ones()
                    };
                    let data_vgprs = if *d16 { comp_cnt.div_ceil(2) } else { comp_cnt } as u8;
                    let tex_dim = if layout.is_store || layout.is_load {
                        TexDim::from_storage_mimg_dim(*dim)
                    } else {
                        TexDim::from_mimg_dim(*dim)
                    };
                    let addr_vgprs =
                        mimg_effective_addr_vgpr_count(layout, *dim, tex_dim, *a16);
                    let addr_kind = if layout.is_load || layout.is_store || layout.is_resinfo {
                        ReadKind::Uint
                    } else {
                        ReadKind::Float
                    };
                    for a in 0..addr_vgprs {
                        if let Some(reg) = mimg_addr_vgpr(*vaddr, *nsize, nsa_vaddrs, a) {
                            note_read(&written, 256 + u16::from(reg), addr_kind);
                        }
                    }
                    if !layout.is_store {
                        for d in 0..data_vgprs {
                            if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                                written.insert(reg);
                            }
                        }
                    }
                }
            }
            Rdna2Detail::Exp {
                en, compr, vsrc, ..
            } => {
                if *compr {
                    if (*en & 0b0001) != 0 {
                        note_read(&written, 256 + u16::from(vsrc[0]), ReadKind::Float);
                    }
                    if (*en & 0b0100) != 0 {
                        note_read(&written, 256 + u16::from(vsrc[1]), ReadKind::Float);
                    }
                } else {
                    for (idx, &reg) in vsrc.iter().enumerate() {
                        if (*en & (1 << idx)) != 0 {
                            note_read(&written, 256 + u16::from(reg), ReadKind::Float);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    (rbw, as_float, as_uint, as_sint)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct DynamicHeapOrigin {
    pub(super) base_user_sgpr: u32,
    pub(super) stride: u32,
    pub(super) index_user_sgpr: u32,
    pub(super) index_shift: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct CbvKey {
    /// Base SGPR pair index (raw `sbase` for unreflected direct/indirect SMEM loads;
    /// normalized to `0` when `user_sgpr`, `dynamic_heap`, `cbv_indexed_heap`, or
    /// `lane_indexed_heap` uniquely identifies the CBV).
    pub(super) base_sbase: u8,
    /// Known console user-data SGPR when sourced from a descriptor table or root descriptor.
    pub(super) user_sgpr: Option<u32>,
    /// `Some(table_offset)` for a coalesced descriptor-table V# / CBV-ptr entry,
    /// `None` for direct SMEM or dynamic heap CBVs.
    pub(super) table_offset: Option<i32>,
    /// `Some(origin)` for a coalesced SM 6.6 `ResourceDescriptorHeap` V# CBV entry.
    pub(super) dynamic_heap: Option<DynamicHeapOrigin>,
    /// `Some(origin)` for a coalesced SM 6.6 CB-indexed `ResourceDescriptorHeap` V# CBV entry (#1383).
    pub(super) cbv_indexed_heap: Option<CbvIndexedHeapSource>,
    /// `Some(origin)` for a coalesced SM 6.6 lane-indexed `ResourceDescriptorHeap` V# CBV entry (#1394).
    pub(super) lane_indexed_heap: Option<LaneIndexedHeapSource>,
    /// Optional 2-level outer CBV offset `(cbv_index_offset, cbv_index_stride)` paired with
    /// `cbv_indexed_heap` or `lane_indexed_heap` (#663, #2419).
    pub(super) cbv2_outer: Option<(CbvDwordSource, u32)>,
}

impl CbvKey {
    #[inline]
    pub(super) const fn raw(base_sbase: u8) -> Self {
        Self {
            base_sbase,
            user_sgpr: None,
            table_offset: None,
            dynamic_heap: None,
            cbv_indexed_heap: None,
            lane_indexed_heap: None,
            cbv2_outer: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CbvUsage {
    pub(super) max_vec4_index: u32,
    pub(super) has_dynamic_offset: bool,
    pub(super) has_static_offset: bool,
    pub(super) has_buffer_load: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CbvSlotPlan {
    pub(super) key: CbvKey,
    pub(super) vec4_count: u32,
    pub(super) highest_vec4_offset: u32,
    pub(super) has_dynamic_offset: bool,
    pub(super) has_static_offset: bool,
    pub(super) has_buffer_load: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum ResourceKey {
    Table {
        user_sgpr: u32,
        table_byte_offset: u32,
    },
    RootDescriptor {
        user_sgpr: u32,
        table_byte_offset: Option<u32>,
    },
    StaticSampler(u32),
    InlineSampler([u32; 4]),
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
    CbvIndexedSamplerHeap(CbvIndexedHeapSource),
    CbvIndexedResourceHeap(CbvIndexedHeapSource),
    Cbv2IndexedSamplerHeap {
        heap: CbvIndexedHeapSource,
        cbv_index_offset: CbvDwordSource,
        cbv_index_stride: u32,
    },
    Cbv2IndexedResourceHeap {
        heap: CbvIndexedHeapSource,
        cbv_index_offset: CbvDwordSource,
        cbv_index_stride: u32,
    },
    LaneIndexedSamplerHeap(LaneIndexedHeapSource),
    LaneIndexedResourceHeap(LaneIndexedHeapSource),
    LaneIndexedSamplerHeapWithCbvOffset {
        heap: LaneIndexedHeapSource,
        cbv_index_offset: CbvDwordSource,
        cbv_index_stride: u32,
    },
    LaneIndexedResourceHeapWithCbvOffset {
        heap: LaneIndexedHeapSource,
        cbv_index_offset: CbvDwordSource,
        cbv_index_stride: u32,
    },
    RawSlot(u8),
    /// `dynamic_offset_unbounded` T# / S# with a draw-uniform heap offset chain (`index_chain.rs`).
    IndexChain(&'static str),
}

impl ResourceKey {
    pub(super) fn to_source(self) -> Option<WgslBindingSource> {
        match self {
            Self::Table {
                user_sgpr,
                table_byte_offset,
            } => Some(WgslBindingSource::Table {
                user_sgpr,
                table_byte_offset,
            }),
            Self::RootDescriptor {
                user_sgpr,
                table_byte_offset,
            } => Some(WgslBindingSource::RootDescriptor {
                user_sgpr,
                table_byte_offset,
            }),
            Self::StaticSampler(index) => Some(WgslBindingSource::StaticSampler { index }),
            Self::InlineSampler(sdwords) => Some(WgslBindingSource::InlineSampler { sdwords }),
            Self::SamplerHeap {
                base_user_sgpr,
                stride,
                index_user_sgpr,
                index_shift,
            } => Some(WgslBindingSource::SamplerHeap {
                base_user_sgpr,
                stride,
                index_user_sgpr,
                index_shift,
            }),
            Self::ResourceHeap {
                base_user_sgpr,
                stride,
                index_user_sgpr,
                index_shift,
            } => Some(WgslBindingSource::ResourceHeap {
                base_user_sgpr,
                stride,
                index_user_sgpr,
                index_shift,
            }),
            Self::CbvIndexedSamplerHeap(h) => Some(WgslBindingSource::CbvIndexedSamplerHeap(h)),
            Self::CbvIndexedResourceHeap(h) => Some(WgslBindingSource::CbvIndexedResourceHeap(h)),
            Self::Cbv2IndexedSamplerHeap {
                heap,
                cbv_index_offset,
                cbv_index_stride,
            } => Some(WgslBindingSource::Cbv2IndexedSamplerHeap {
                heap,
                cbv_index_offset,
                cbv_index_stride,
            }),
            Self::Cbv2IndexedResourceHeap {
                heap,
                cbv_index_offset,
                cbv_index_stride,
            } => Some(WgslBindingSource::Cbv2IndexedResourceHeap {
                heap,
                cbv_index_offset,
                cbv_index_stride,
            }),
            Self::LaneIndexedSamplerHeap(h) => Some(WgslBindingSource::LaneIndexedSamplerHeap(h)),
            Self::LaneIndexedResourceHeap(h) => Some(WgslBindingSource::LaneIndexedResourceHeap(h)),
            Self::LaneIndexedSamplerHeapWithCbvOffset {
                heap,
                cbv_index_offset,
                cbv_index_stride,
            } => Some(WgslBindingSource::LaneIndexedSamplerHeapWithCbvOffset {
                heap,
                cbv_index_offset,
                cbv_index_stride,
            }),
            Self::LaneIndexedResourceHeapWithCbvOffset {
                heap,
                cbv_index_offset,
                cbv_index_stride,
            } => Some(WgslBindingSource::LaneIndexedResourceHeapWithCbvOffset {
                heap,
                cbv_index_offset,
                cbv_index_stride,
            }),
            Self::RawSlot(_) => None,
            Self::IndexChain(json) => Some(WgslBindingSource::IndexChain(json)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TexDim {
    D2,
    D2Array,
    D3,
    Cube,
    CubeArray,
}

impl TexDim {
    pub(super) fn from_mimg_dim(dim: u8) -> Self {
        match dim {
            2 => Self::D3,
            3 => Self::Cube,
            5 => Self::D2Array,
            7 => Self::CubeArray,
            _ => Self::D2,
        }
    }

    pub(super) fn from_storage_mimg_dim(dim: u8) -> Self {
        match dim {
            2 => Self::D3,
            3 | 5 | 7 => Self::D2Array,
            _ => Self::D2,
        }
    }

    pub(super) fn view_dimension_name(self) -> &'static str {
        match self {
            Self::D2 => "2d",
            Self::D2Array => "2d-array",
            Self::D3 => "3d",
            Self::Cube => "cube",
            Self::CubeArray => "cube-array",
        }
    }

    pub(super) fn extra_coord_vgprs(self) -> u8 {
        match self {
            Self::D2 => 0,
            Self::D2Array | Self::D3 | Self::Cube => 1,
            Self::CubeArray => 2,
        }
    }

    pub(super) const fn has_3d_grad(self) -> bool {
        matches!(self, Self::D3 | Self::Cube | Self::CubeArray)
    }

    pub(super) const fn supports_depth(self) -> bool {
        matches!(self, Self::D2 | Self::D2Array | Self::Cube | Self::CubeArray)
    }

    pub(super) const fn wgsl_binding_kind(self, is_depth: bool) -> &'static str {
        if is_depth {
            match self {
                Self::D2Array => "texture_depth_2d_array",
                Self::Cube => "texture_depth_cube",
                Self::CubeArray => "texture_depth_cube_array",
                Self::D2 | Self::D3 => "texture_depth_2d",
            }
        } else {
            match self {
                Self::D2 => "texture_2d",
                Self::D2Array => "texture_2d_array",
                Self::D3 => "texture_3d",
                Self::Cube => "texture_cube",
                Self::CubeArray => "texture_cube_array",
            }
        }
    }

    pub(super) const fn supports_gather(self) -> bool {
        matches!(self, Self::D2 | Self::D2Array | Self::Cube | Self::CubeArray)
    }

    pub(super) const fn supports_texel_offset(self) -> bool {
        matches!(self, Self::D2 | Self::D2Array | Self::D3)
    }

    pub(super) fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::D2, o) => o,
            (s, Self::D2) => s,
            (Self::Cube, Self::CubeArray) | (Self::CubeArray, Self::Cube) => Self::CubeArray,
            (s, _) => s,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FragAttrInterp {
    pub(super) interpolation: Interpolation,
    pub(super) sampling: Option<Sampling>,
}

impl Default for FragAttrInterp {
    fn default() -> Self {
        Self {
            interpolation: Interpolation::Perspective,
            sampling: Some(Sampling::Center),
        }
    }
}

pub(super) fn classify_vintrp_barycentric(vsrc: u8) -> FragAttrInterp {
    // AMD GFX10.3 SPI_PS_INPUT_ADDR canonical barycentric VGPR pair mapping:
    //   v0/v1 -> PERSP_CENTER
    //   v2/v3 -> PERSP_CENTROID
    //   v4/v5 -> LINEAR_CENTER (noperspective)
    //   v6/v7 -> LINEAR_CENTROID (noperspective centroid)
    match vsrc {
        2 | 3 => FragAttrInterp {
            interpolation: Interpolation::Perspective,
            sampling: Some(Sampling::Centroid),
        },
        4 | 5 => FragAttrInterp {
            interpolation: Interpolation::Linear,
            sampling: Some(Sampling::Center),
        },
        6 | 7 => FragAttrInterp {
            interpolation: Interpolation::Linear,
            sampling: Some(Sampling::Centroid),
        },
        _ => FragAttrInterp::default(),
    }
}

pub(super) fn merge_frag_attr_interp(
    map: &mut BTreeMap<u8, FragAttrInterp>,
    attr: u8,
    incoming: FragAttrInterp,
) {
    map.entry(attr)
        .and_modify(|cur| {
            // Smooth interpolation (Perspective/Linear) overrides Flat if mixed on one vec4 attr;
            // more specific modes (Linear or Centroid) override the Perspective/Center default.
            if cur.interpolation == Interpolation::Flat {
                if incoming.interpolation != Interpolation::Flat {
                    *cur = incoming;
                }
            } else if incoming.interpolation != Interpolation::Flat
                && *cur == FragAttrInterp::default()
                && incoming != FragAttrInterp::default()
            {
                *cur = incoming;
            }
        })
        .or_insert(incoming);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct StorageBufSlotPlan {
    pub(super) key: ResourceKey,
    pub(super) writable: bool,
}

#[derive(Debug, Clone)]
pub(super) enum StorageDispatch {
    /// 2-way CFG diamond selecting between two static descriptor-table slots (`sel_id` is written
    /// with `0u` / `1u` at the defining `s_load_dwordx4/x8` instructions).
    TwoWayChoice {
        choice_id: usize,
        keys: [ResourceKey; 2],
    },
    /// Bounded `0..keys.len()` dynamic CBV index array feeding an SM 6.6 resource-heap `image_store`
    /// (`sel_id` captures the bounded index SGPR at the dynamic `s_buffer_load_dword` instruction).
    BoundedIndexed {
        choice_id: usize,
        keys: Vec<ResourceKey>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ChoiceWrite {
    Const(u32),
    CopySgpr(u8),
    /// Record `select(1u, 0u, scc)` at an `s_cselect_b32 sDst, sTrue, sFalse` instruction (C5).
    SelectFromScc,
    /// Record bounded layer index `((vaddr - base_sgpr - addr_const_off) >> stride_shift)`
    /// right before an indexed `buffer_load_dword*` that fetches a texture heap index.
    LaneLayerFromVgpr {
        vaddr: u8,
        base_sgpr: Option<u8>,
        addr_const_off: u32,
        stride_shift: u8,
    },
    /// Initialize a `v_cndmask_b32` ladder selector: `select(false_arm, true_arm, cond_src)`.
    LaneCndmaskInit {
        cond_src: u16,
        false_arm: u32,
        true_arm: u32,
    },
    /// Update a `v_cndmask_b32` ladder selector with `arm` when `cond_src` is `on_true`.
    LaneCndmaskUpdate {
        cond_src: u16,
        arm: u32,
        on_true: bool,
    },
}

/// GFX10.3 `VOP_SDWAB` (64-bit VOPC with `src0 == 0xF9`): when `w1[15]` (`sd`) is set and the
/// instruction is not `v_cmpx_*`, the comparison mask is written to `sdst = w1[14:8]` instead of
/// `vcc` (`106`).
#[inline]
pub(super) fn vopc_sdwab_sdst(op: u8, src0: u16, literal: Option<u32>) -> Option<u8> {
    if (op & 0x10) == 0
        && src0 == 0xF9
        && let Some(w1) = literal
        && ((w1 >> 15) & 1) != 0
    {
        return Some(((w1 >> 8) & 0x7F) as u8);
    }
    None
}

pub(super) struct ProgramPlan {
    pub(super) stage: ShaderStage,
    pub(super) entry_point: String,
    pub(super) workgroup_size: [u32; 3],
    pub(super) compute_seed_wg_sgprs: Vec<(u8, u32)>,
    /// Optional hardware-seeded compute `TG_SIZE` SGPR (`COMPUTE_PGM_RSRC2.TG_SIZE_EN`).
    pub(super) compute_seed_tg_size_sgpr: Option<u8>,
    pub(super) tsharp_dims: super::tsharp_dims::TSharpDimsContext,
    /// Scalar-read console user-data SGPR blocks backed by `RootConstants` uniform bindings (`#663`).
    pub(super) scalar_root_const_blocks: Vec<ScalarRootConstBlock>,
    pub(super) active_inst_count: usize,
    pub(super) vertex_input_mode: VertexInputMode,
    /// `true` when a vertex shader reads `v3` (`SV_InstanceID`) before writing it (`#663`).
    pub(super) vs_uses_instance_index: bool,
    pub(super) vertex_attrs: Vec<VertexInputAttr>,
    pub(super) swappc_fetch_attrs: Vec<SwappcFetchAttr>,
    pub(super) has_buffer_fetch: bool,
    pub(super) legacy_uv_attr_index: Option<usize>,
    pub(super) vsharp_fetch_insts: BTreeSet<usize>,
    pub(super) rodata_pools: Vec<RodataPoolPlan>,
    pub(super) rodata_smem_const_loads: BTreeMap<usize, Vec<u32>>,
    pub(super) rodata_smem_pool_loads: BTreeMap<usize, usize>,
    pub(super) rodata_buf_loads: BTreeMap<usize, usize>,
    pub(super) indirect_smem_cbv_keys: BTreeMap<usize, CbvKey>,
    pub(super) cbv_sources: BTreeMap<CbvKey, WgslBindingSource>,
    pub(super) cbv_unresolved_reasons: BTreeMap<CbvKey, UnresolvedReason>,
    pub(super) tex_unresolved_reasons: BTreeMap<ResourceKey, UnresolvedReason>,
    pub(super) samp_unresolved_reasons: BTreeMap<ResourceKey, UnresolvedReason>,
    pub(super) storage_buf_unresolved_reasons: BTreeMap<ResourceKey, UnresolvedReason>,
    pub(super) storage_tex_unresolved_reasons: BTreeMap<ResourceKey, UnresolvedReason>,
    pub(super) inst_tex_keys: BTreeMap<usize, ResourceKey>,
    pub(super) inst_samp_keys: BTreeMap<usize, ResourceKey>,
    pub(super) inst_storage_buf_keys: BTreeMap<usize, ResourceKey>,
    pub(super) inst_storage_tex_keys: BTreeMap<usize, ResourceKey>,
    pub(super) inst_storage_buf_dispatches: BTreeMap<usize, StorageDispatch>,
    pub(super) inst_storage_tex_dispatches: BTreeMap<usize, StorageDispatch>,
    pub(super) inst_tex_dispatches: BTreeMap<usize, StorageDispatch>,
    pub(super) inst_samp_dispatches: BTreeMap<usize, StorageDispatch>,
    pub(super) bounded_choice_shifted_by_2: BTreeSet<usize>,
    pub(super) choice_def_writes: BTreeMap<usize, Vec<(usize, ChoiceWrite)>>,
    pub(super) choice_count: usize,
    pub(super) tex_dims: BTreeMap<ResourceKey, TexDim>,
    pub(super) tex_is_depth: BTreeSet<ResourceKey>,
    pub(super) tex_compare_split: BTreeSet<ResourceKey>,
    /// Textures declared `texture_*<u32|i32>` (from `tex_component_types`).
    pub(super) tex_int_types: BTreeMap<ResourceKey, MrtOutputType>,
    pub(super) tex_swizzles: BTreeMap<ResourceKey, super::srv_swizzle::SrvComponentMapping>,
    pub(super) samp_is_comparison: BTreeSet<ResourceKey>,
    pub(super) samp_compare_split: BTreeSet<ResourceKey>,
    pub(super) storage_tex_dims: BTreeMap<ResourceKey, TexDim>,
    /// Storage-texture keys promoted to `array<atomic<u32>>` for `MIMG image_atomic_*`.
    pub(super) atomic_storage_tex_keys: BTreeSet<ResourceKey>,
    /// Explicit storage-texture formats (from `storage_tex_formats`); absent keys default to `Rgba8Unorm`.
    pub(super) storage_tex_formats: BTreeMap<ResourceKey, StorageFormat>,
    pub(super) vertex_storage_buf_insts: BTreeSet<usize>,
    pub(super) vertex_fetch_vb_slots: BTreeMap<usize, u32>,
    pub(super) cbv_slots: Vec<CbvSlotPlan>,
    pub(super) tex_slots: Vec<ResourceKey>,
    pub(super) samp_slots: Vec<ResourceKey>,
    pub(super) storage_buf_slots: Vec<StorageBufSlotPlan>,
    pub(super) storage_tex_slots: Vec<ResourceKey>,
    pub(super) uses_lds: bool,
    pub(super) uses_lds_atomics: bool,
    pub(super) lds_dwords: u32,
    pub(super) uses_wave_lds: bool,
    pub(super) wave_emul_mode: WaveEmulMode,
    pub(super) is_wave32: bool,
    pub(super) frag_attrs: Vec<u8>,
    pub(super) frag_attr_interp: BTreeMap<u8, FragAttrInterp>,
    /// Fragment pre-rasterization `f16` attribute unpack plan (`// pg6_f16_interp: ...`).
    pub(super) frag_f16_interp: super::frag_f16_interp::FragF16InterpPlan,
    /// Fragment-stage built-in input VGPR seeding plan (`@builtin(position)`, `@builtin(front_facing)`,
    /// `@builtin(sample_index)`).
    pub(super) frag_inputs: FragInputPlan,
    pub(super) vs_params: Vec<u8>,
    pub(super) ps_mrts: Vec<u8>,
    pub(super) ps_mrt_types: BTreeMap<u8, MrtOutputType>,
    pub(super) ps_exports_depth: bool,
    pub(super) ps_exports_sample_mask: bool,
    pub(super) vgprs: BTreeSet<u8>,
    pub(super) sgprs: BTreeSet<u8>,
    /// Dedicated `(vgpr, lane)` local spill slots written by constant-lane `v_writelane_b32`.
    pub(super) lane_spill_slots: BTreeSet<(u8, u8)>,
    pub(super) needs_vcc: bool,
    /// Dedicated `vcc_hi: u32` local is required (`vcc_hi` register `107` read/written as a
    /// scalar SGPR outside Wave64 subgroup-ballot mode).
    pub(super) needs_vcc_hi: bool,
    /// `true` when any instruction performs a 32-bit scalar write to `vcc_lo` (`106`), so
    /// `vcc_local` must hold a full 32-bit `u32` value rather than a single-bit `bool`.
    pub(super) vcc_lo_scalar_written: bool,
    pub(super) needs_scc: bool,
    /// Single-lane `exec_mask` model is required (exec-mask SOP1 ops, `exec` SOP1/SOP2
    /// destinations, or `s_cbranch_execz/execnz`).
    pub(super) needs_exec: bool,
    /// Dedicated `m0: u32` local is required (`m0` register 124 read/written, or mesh stage).
    pub(super) needs_m0: bool,
    /// Mesh-to-compute output layout (`Some(...)` when `Rdna2StageOverride::Mesh`).
    pub(super) mesh_output: Option<MeshOutputLayout>,
    /// `true` when the emitted WGSL calls runtime-owned RT prelude helpers (`pg6_load32` /
    /// `pg6_bvh_intersect`) and requires the runtime to prepend `prelude_wgsl()` and bind group 3.
    pub(super) rt_arena: bool,
    /// Number of GFX10.3 BVH MIMG instructions (`0xE6` / `0xE7`) in the active program.
    pub(super) bvh_ops: u32,
    /// `true` when the active program contains FLAT/GLOBAL raw-address memory instructions.
    pub(super) raw_address: bool,
    /// `true` when the active program contains 64-bit FLAT/GLOBAL atomic instructions (`0x50..=0x5F`).
    pub(super) atomic64: bool,
    /// Storage-buffer keys that execute at least one lowered 32-bit `buffer_atomic_*` op
    /// and must therefore be declared as `var<storage, read_write> ...: array<atomic<u32>>`.
    pub(super) atomic_storage_buf_keys: BTreeSet<ResourceKey>,
    /// Storage-buffer keys whose only references in `plan_program` came from unlowered
    /// `buffer_atomic_*` instructions (kept when within D3D12 limits; pruned if over-limit).
    pub(super) atomic_only_storage_keys: BTreeSet<ResourceKey>,
    /// Storage-texture keys introduced exclusively by speculative `StorageDispatch::BoundedIndexed`
    /// fan-out (never referenced by direct or 2-way `image_store` instructions).
    pub(super) bounded_only_storage_tex_keys: BTreeSet<ResourceKey>,
    /// Number of duplicate/aliased bindings folded during `plan_program` canonicalization.
    pub(super) duplicate_bindings_folded: usize,
}

pub(super) fn resolve_stage(inferred: Rdna2InferredStage, override_stage: Rdna2StageOverride) -> ShaderStage {
    match override_stage {
        Rdna2StageOverride::Vertex => ShaderStage::Vertex,
        Rdna2StageOverride::Pixel => ShaderStage::Fragment,
        Rdna2StageOverride::Compute | Rdna2StageOverride::Mesh => ShaderStage::Compute,
        Rdna2StageOverride::Auto => match inferred {
            Rdna2InferredStage::Vertex => ShaderStage::Vertex,
            Rdna2InferredStage::Pixel => ShaderStage::Fragment,
            Rdna2InferredStage::Compute
            | Rdna2InferredStage::Mesh
            | Rdna2InferredStage::Unknown => ShaderStage::Compute,
        },
    }
}

pub(super) fn default_entry_point(stage: ShaderStage) -> &'static str {
    match stage {
        ShaderStage::Vertex => "vs_main",
        ShaderStage::Fragment => "fs_main",
        ShaderStage::Compute => "cs_main",
    }
}

/// Highest architectural SGPR index in GFX10.3 (`s0..=s105`).
pub(super) const MAX_SGPR_INDEX: u8 = 105;

/// Checked VGPR index calculation (`base + offset <= 255`), returning `None` on overflow.
#[inline]
pub(super) fn checked_vgpr_reg(base: u8, offset: u8) -> Option<u8> {
    base.checked_add(offset)
}

/// Checked architectural SGPR index calculation (`base + offset <= 105`), returning `None`
/// when out of range or overflowing `u8`.
#[inline]
pub(super) fn checked_sgpr_reg(base: u8, offset: u8) -> Option<u8> {
    base.checked_add(offset)
        .filter(|&reg| reg <= MAX_SGPR_INDEX)
}

/// Checked tracked-SGPR index calculation (`base + offset <= MAX_TRACKED_SGPR`), covering
/// `s0..=s105` plus `vcc_lo (106)` and `vcc_hi (107)`.
#[inline]
pub(super) fn checked_tracked_sgpr_reg(base: u8, offset: u8) -> Option<u8> {
    base.checked_add(offset)
        .filter(|&reg| reg <= MAX_TRACKED_SGPR)
}

/// Checked descriptor base SGPR calculation (`slot * stride <= MAX_TRACKED_SGPR`), preventing
/// `u8` multiplication overflow or out-of-range descriptor indices.
#[inline]
pub(super) fn checked_descriptor_sgpr(slot: u8, stride: u8) -> Option<u8> {
    slot.checked_mul(stride)
        .filter(|&reg| reg <= MAX_TRACKED_SGPR)
}

/// Returns `true` if `ident` is a WGSL keyword, predeclared scalar/vector/resource type,
/// or collides with a translator-generated module-scope symbol.
pub(super) fn is_wgsl_reserved_or_builtin_ident(ident: &str) -> bool {
    matches!(
        ident,
        "alias"
            | "array"
            | "atomic"
            | "bitcast"
            | "bool"
            | "break"
            | "case"
            | "const"
            | "const_assert"
            | "continue"
            | "continuing"
            | "default"
            | "diagnostic"
            | "discard"
            | "else"
            | "enable"
            | "f16"
            | "f32"
            | "false"
            | "fn"
            | "for"
            | "i32"
            | "if"
            | "let"
            | "loop"
            | "mat2x2"
            | "mat2x3"
            | "mat2x4"
            | "mat3x2"
            | "mat3x3"
            | "mat3x4"
            | "mat4x2"
            | "mat4x3"
            | "mat4x4"
            | "override"
            | "ptr"
            | "requires"
            | "return"
            | "sampler"
            | "sampler_comparison"
            | "struct"
            | "switch"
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
            | "texture_depth_multisampled_2d"
            | "texture_multisampled_2d"
            | "texture_storage_1d"
            | "texture_storage_2d"
            | "texture_storage_2d_array"
            | "texture_storage_3d"
            | "true"
            | "u32"
            | "var"
            | "vec2"
            | "vec3"
            | "vec4"
            | "while"
            | "Rdna2Cbv"
            | "VsIn"
            | "VsOut"
            | "FragIn"
            | "PsOut"
            | "lds"
            | "cb0"
            | "tex0"
            | "samp0"
            | "pg6_u32_bits_to_float"
            | "pg6_unpack2x16float"
            | "pg6_pack2x16float"
            | "pg6_rt_f32"
            | "pg6_rt_u32"
            | "pg6_rt_i32"
            | "pg6_rt_vec2_f32"
    )
}

pub(super) fn sanitize_wgsl_ident(raw: &str, fallback: &str) -> String {
    if raw.starts_with("__") {
        return fallback.to_string();
    }
    let mut out = String::new();
    for ch in raw.chars() {
        let valid = if out.is_empty() {
            ch.is_ascii_alphabetic()
        } else {
            ch.is_ascii_alphanumeric() || ch == '_'
        };
        if valid {
            if ch == '_' && out.ends_with('_') {
                continue;
            }
            out.push(ch);
        } else if !out.is_empty() && !out.ends_with('_') {
            out.push('_');
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    if out.is_empty()
        || out.starts_with("__")
        || is_wgsl_reserved_or_builtin_ident(&out)
    {
        fallback.to_string()
    } else {
        out
    }
}

pub(super) fn smem_load_dword_count(op: u8) -> Option<u8> {
    match op {
        0x00 | 0x08 => Some(1),
        0x01 | 0x09 => Some(2),
        0x02 | 0x0A => Some(4),
        0x03 | 0x0B => Some(8),
        0x04 | 0x0C => Some(16),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct MimgAddrLayout {
    pub(super) total_vgprs: u8,
    pub(super) offset_off: Option<u8>,
    pub(super) bias_off: Option<u8>,
    pub(super) compare_off: Option<u8>,
    pub(super) grad_off: Option<u8>,
    pub(super) uv_off: u8,
    pub(super) lod_off: Option<u8>,
    #[allow(dead_code)]
    pub(super) clamp_off: Option<u8>,
    pub(super) is_zero_lod: bool,
    pub(super) is_gather4: bool,
    pub(super) is_load: bool,
    pub(super) is_store: bool,
    pub(super) is_atomic: bool,
    pub(super) is_get_lod: bool,
    pub(super) is_resinfo: bool,
}

pub(super) fn build_mimg_sample_layout(
    has_offset: bool,
    has_bias: bool,
    has_compare: bool,
    has_grad: bool,
    has_lod: bool,
    has_clamp: bool,
    is_zero_lod: bool,
    is_gather4: bool,
) -> MimgAddrLayout {
    // GFX10.3 MIMG address VGPR ordering (base 2D; extra_grad and extra_coord are added per dim):
    //   [offset], [bias], [z_compare], [grad (4 for 2D / 6 for 3D/Cube)], u, v, [w/slice], [lod], [clamp]
    let mut cursor = 0u8;
    let offset_off = if has_offset {
        let o = cursor;
        cursor += 1;
        Some(o)
    } else {
        None
    };
    let bias_off = if has_bias {
        let o = cursor;
        cursor += 1;
        Some(o)
    } else {
        None
    };
    let compare_off = if has_compare {
        let o = cursor;
        cursor += 1;
        Some(o)
    } else {
        None
    };
    let grad_off = if has_grad {
        let o = cursor;
        cursor += 4;
        Some(o)
    } else {
        None
    };
    let uv_off = cursor;
    cursor += 2;
    let lod_off = if has_lod {
        let o = cursor;
        cursor += 1;
        Some(o)
    } else {
        None
    };
    let clamp_off = if has_clamp {
        let o = cursor;
        cursor += 1;
        Some(o)
    } else {
        None
    };
    MimgAddrLayout {
        total_vgprs: cursor,
        offset_off,
        bias_off,
        compare_off,
        grad_off,
        uv_off,
        lod_off,
        clamp_off,
        is_zero_lod,
        is_gather4,
        is_load: false,
        is_store: false,
        is_atomic: false,
        is_get_lod: false,
        is_resinfo: false,
    }
}

/// Decode GFX10.3 2D MIMG address VGPR layout (`[offset], [bias], [z_compare], [grad], u, v, [lod/clamp]`).
pub(super) fn mimg_addr_layout(op: u8) -> Option<MimgAddrLayout> {
    let base = MimgAddrLayout {
        total_vgprs: 2,
        offset_off: None,
        bias_off: None,
        compare_off: None,
        grad_off: None,
        uv_off: 0,
        lod_off: None,
        clamp_off: None,
        is_zero_lod: false,
        is_gather4: false,
        is_load: false,
        is_store: false,
        is_atomic: false,
        is_get_lod: false,
        is_resinfo: false,
    };
    match op {
        // image_load / image_load_pck / image_load_pck_sgn: (x, y)
        0x00 | 0x02 | 0x03 => Some(MimgAddrLayout {
            is_load: true,
            ..base
        }),
        // image_load_mip / image_load_mip_pck / image_load_mip_pck_sgn: (x, y, mip)
        0x01 | 0x04 | 0x05 => Some(MimgAddrLayout {
            total_vgprs: 3,
            lod_off: Some(2),
            is_load: true,
            ..base
        }),
        // image_store / image_store_pck: (x, y)
        0x08 | 0x0A => Some(MimgAddrLayout {
            is_store: true,
            ..base
        }),
        // image_store_mip / image_store_mip_pck: (x, y, mip)
        0x09 | 0x0B => Some(MimgAddrLayout {
            total_vgprs: 3,
            lod_off: Some(2),
            is_store: true,
            ..base
        }),
        // image_atomic_{swap,cmpswap,add,sub,smin,umin,smax,umax,and,or,xor,inc,dec}: (x, y [, z/layer])
        0x0F..=0x12 | 0x14..=0x1C => Some(MimgAddrLayout {
            is_store: true,
            is_atomic: true,
            ..base
        }),
        // image_sample* (0x20..=0x3F): regular GFX10.3 bitfield
        //   bit 4 (0x10) = _o (offset)
        //   bit 3 (0x08) = _c (compare)
        //   bits [2:0]: 0=base, 1=_cl, 2=_d, 3=_d_cl, 4=_l, 5=_b, 6=_b_cl, 7=_lz
        0x20..=0x3F => {
            let has_offset = (op & 0x10) != 0;
            let has_compare = (op & 0x08) != 0;
            let mode = op & 0x07;
            let has_clamp = matches!(mode, 1 | 3 | 6);
            let has_grad = matches!(mode, 2 | 3);
            let has_lod = mode == 4;
            let has_bias = matches!(mode, 5 | 6);
            let is_zero_lod = mode == 7;
            Some(build_mimg_sample_layout(
                has_offset,
                has_bias,
                has_compare,
                has_grad,
                has_lod,
                has_clamp,
                is_zero_lod,
                false,
            ))
        }
        // image_gather4* (0x40..=0x5F): same bitfield without _d (modes 2 & 3 are unused)
        0x40..=0x5F => {
            let mode = op & 0x07;
            if matches!(mode, 2 | 3) {
                return None;
            }
            let has_offset = (op & 0x10) != 0;
            let has_compare = (op & 0x08) != 0;
            let has_clamp = matches!(mode, 1 | 6);
            let has_lod = mode == 4;
            let has_bias = matches!(mode, 5 | 6);
            let is_zero_lod = mode == 7;
            Some(build_mimg_sample_layout(
                has_offset,
                has_bias,
                has_compare,
                false,
                has_lod,
                has_clamp,
                is_zero_lod,
                true,
            ))
        }
        // image_get_lod: (u, v) -> mip levels (safe WGSL mip 0.0 fallback)
        0x60 => Some(MimgAddrLayout {
            is_get_lod: true,
            ..base
        }),
        // image_sample_cd* (0x68..=0x6F): coarse-derivative variants
        0x68..=0x6F => {
            let has_offset = (op & 0x04) != 0;
            let has_compare = (op & 0x02) != 0;
            let has_clamp = (op & 0x01) != 0;
            Some(build_mimg_sample_layout(
                has_offset,
                false,
                has_compare,
                true,
                false,
                has_clamp,
                false,
                false,
            ))
        }
        _ => None,
    }
}

/// Like [`mimg_addr_layout`], also returning the 1-VGPR mip-level layout for `image_get_resinfo` (`0x0E`).
pub(super) fn mimg_addr_layout_including_resinfo(op: u8) -> Option<MimgAddrLayout> {
    if op == 0x0E {
        return Some(MimgAddrLayout {
            total_vgprs: 1, offset_off: None, bias_off: None, compare_off: None, grad_off: None,
            uv_off: 0, lod_off: Some(0), clamp_off: None, is_zero_lod: false, is_gather4: false,
            is_load: false, is_store: false, is_atomic: false, is_get_lod: false, is_resinfo: true,
        });
    }
    mimg_addr_layout(op)
}

/// Compute the effective number of MIMG address VGPRs read by `layout` for `(dim, tex_dim, a16)`.
///
/// For `image_load*` / `image_store*` with `a16 == true`, GFX10.3 packs 16-bit integer
/// coordinates (and optional 16-bit mip level) two per 32-bit VGPR:
///   - `1D` (`dim == 0`): `(x [, mip])` -> `1` VGPR
///   - `2D` (`dim == 1 | 6`) / `1DArray` (`dim == 4`): `(x, y)` -> `1` VGPR; `(x, y, mip)` -> `2` VGPRs
///   - `2DArray` / `3D` (`dim == 2 | 3 | 5 | 7`): `(x, y, z/layer [, mip])` -> `2` VGPRs
#[inline]
pub(super) fn mimg_effective_addr_vgpr_count(
    layout: MimgAddrLayout,
    dim: u8,
    tex_dim: TexDim,
    a16: bool,
) -> u8 {
    if layout.is_resinfo {
        return 1;
    }
    if a16 && (layout.is_load || layout.is_store) {
        let base_16_comps: u8 = match dim & 0x7 {
            0 => 1,             // 1D: x
            1 | 4 | 6 => 2,     // 2D / 1DArray / 2DMsaa: (x, y) or (x, slice)
            _ => 3,             // 3D / Cube / 2DArray / CubeArray: (x, y, z/slice)
        };
        let total_16_comps = base_16_comps.saturating_add(u8::from(layout.lod_off.is_some()));
        return total_16_comps.div_ceil(2);
    }
    let extra_grad_vgprs = if layout.grad_off.is_some() && tex_dim.has_3d_grad() {
        2u8
    } else {
        0u8
    };
    layout
        .total_vgprs
        .saturating_add(extra_grad_vgprs)
        .saturating_add(tex_dim.extra_coord_vgprs())
}

pub(super) fn gather_component_from_dmask(dmask: u8) -> SwizzleComponent {
    if (dmask & 0x1) != 0 {
        SwizzleComponent::X
    } else if (dmask & 0x2) != 0 {
        SwizzleComponent::Y
    } else if (dmask & 0x4) != 0 {
        SwizzleComponent::Z
    } else if (dmask & 0x8) != 0 {
        SwizzleComponent::W
    } else {
        SwizzleComponent::X
    }
}

pub(super) fn vop3p_is_ternary(op: u8) -> bool {
    !matches!(op, 0x01..=0x08 | 0x0A..=0x0D | 0x0F..=0x12)
}

pub(super) fn mubuf_load_components(op: u8) -> Option<u8> {
    match op {
        0x00 | 0x0C => Some(1),
        0x01 | 0x0D => Some(2),
        0x02 | 0x0F => Some(3),
        0x03 | 0x0E => Some(4),
        _ => None,
    }
}

pub(super) fn mtbuf_load_components(op: u8) -> Option<u8> {
    match op {
        0x00 => Some(1),
        0x01 => Some(2),
        0x02 => Some(3),
        0x03 => Some(4),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StorageBufOpKind {
    LoadUbyte,
    LoadSbyte,
    LoadUshort,
    LoadSshort,
    LoadDwords(u8),
    StoreByte,
    StoreShort,
    StoreDwords(u8),
}

impl StorageBufOpKind {
    pub(super) const fn is_store(self) -> bool {
        matches!(self, Self::StoreByte | Self::StoreShort | Self::StoreDwords(_))
    }

    pub(super) const fn vdata_count(self) -> u8 {
        match self {
            Self::LoadUbyte
            | Self::LoadSbyte
            | Self::LoadUshort
            | Self::LoadSshort
            | Self::StoreByte
            | Self::StoreShort => 1,
            Self::LoadDwords(n) | Self::StoreDwords(n) => n,
        }
    }

    pub(super) const fn elem_stride_bytes(self) -> u32 {
        match self {
            Self::LoadUbyte | Self::LoadSbyte | Self::StoreByte => 1,
            Self::LoadUshort | Self::LoadSshort | Self::StoreShort => 2,
            Self::LoadDwords(n) | Self::StoreDwords(n) => (n as u32) * 4,
        }
    }
}

pub(super) fn mubuf_storage_op(op: u8) -> Option<StorageBufOpKind> {
    match op {
        0x00 | 0x0C => Some(StorageBufOpKind::LoadDwords(1)),
        0x01 | 0x0D => Some(StorageBufOpKind::LoadDwords(2)),
        0x02 | 0x0F => Some(StorageBufOpKind::LoadDwords(3)),
        0x03 | 0x0E => Some(StorageBufOpKind::LoadDwords(4)),
        0x08 => Some(StorageBufOpKind::LoadUbyte),
        0x09 => Some(StorageBufOpKind::LoadSbyte),
        0x0A => Some(StorageBufOpKind::LoadUshort),
        0x0B => Some(StorageBufOpKind::LoadSshort),
        0x18 => Some(StorageBufOpKind::StoreByte),
        0x1A => Some(StorageBufOpKind::StoreShort),
        0x04 | 0x1C => Some(StorageBufOpKind::StoreDwords(1)),
        0x05 | 0x1D => Some(StorageBufOpKind::StoreDwords(2)),
        0x06 | 0x1F => Some(StorageBufOpKind::StoreDwords(3)),
        0x07 | 0x1E => Some(StorageBufOpKind::StoreDwords(4)),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BufferAtomicOp {
    Swap,
    CmpSwap,
    Add,
    Sub,
    UMin,
    UMax,
    And,
    Or,
    Xor,
}

impl BufferAtomicOp {
    #[inline]
    pub(super) const fn data_vgpr_count(self) -> u8 {
        match self {
            Self::CmpSwap => 2,
            _ => 1,
        }
    }
}

/// Lowerable 32-bit integer MUBUF `buffer_atomic_*` operations that map 1-to-1 to standard
/// WebGPU `atomic<u32>` intrinsics (`atomicExchange`, `atomicCompareExchangeWeak`, `atomicAdd`,
/// `atomicSub`, `atomicMin`, `atomicMax`, `atomicAnd`, `atomicOr`, `atomicXor`).
pub(super) const fn mubuf_atomic_op(op: u8) -> Option<BufferAtomicOp> {
    match op {
        0x30 => Some(BufferAtomicOp::Swap),
        0x31 => Some(BufferAtomicOp::CmpSwap),
        0x32 => Some(BufferAtomicOp::Add),
        0x33 => Some(BufferAtomicOp::Sub),
        0x36 => Some(BufferAtomicOp::UMin),
        0x38 => Some(BufferAtomicOp::UMax),
        0x39 => Some(BufferAtomicOp::And),
        0x3A => Some(BufferAtomicOp::Or),
        0x3B => Some(BufferAtomicOp::Xor),
        _ => None,
    }
}

pub(super) const fn mubuf_is_atomic(op: u8) -> bool {
    matches!(op, 0x30..=0x3D)
}

/// Returns `true` when an `MUBUF` opcode is a buffer store (`buffer_store_format_*` `0x04..=0x07`,
/// `buffer_store_byte` `0x18`, `buffer_store_short` `0x1A`, `buffer_store_dword*` `0x1C..=0x1F`
/// including `0x1F` `buffer_store_dwordx3`). Stores can never be input-assembler vertex-attribute
/// fetches and must always be classified as storage-buffer ops in vertex stages.
#[inline]
pub(super) const fn mubuf_is_store(op: u8) -> bool {
    matches!(op, 0x04..=0x07 | 0x18 | 0x1A | 0x1C..=0x1F)
}

/// Returns `true` when an `MTBUF` opcode is a buffer store (`tbuffer_store_format_*` `0x04..=0x07`,
/// `tbuffer_store_format_d16_*` `0x0C..=0x0F`).
#[inline]
pub(super) const fn mtbuf_is_store(op: u8) -> bool {
    matches!(op, 0x04..=0x07 | 0x0C..=0x0F)
}

pub(super) fn mtbuf_storage_op(op: u8) -> Option<StorageBufOpKind> {
    match op {
        0x00 => Some(StorageBufOpKind::LoadDwords(1)),
        0x01 => Some(StorageBufOpKind::LoadDwords(2)),
        0x02 => Some(StorageBufOpKind::LoadDwords(3)),
        0x03 => Some(StorageBufOpKind::LoadDwords(4)),
        0x04 => Some(StorageBufOpKind::StoreDwords(1)),
        0x05 => Some(StorageBufOpKind::StoreDwords(2)),
        0x06 => Some(StorageBufOpKind::StoreDwords(3)),
        0x07 => Some(StorageBufOpKind::StoreDwords(4)),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DsAtomicOp {
    Add,
    Sub,
    UMin,
    UMax,
    And,
    Or,
    Xor,
    Swap,
    Inc,
    Dec,
}

/// Signed 32-bit integer LDS min/max atomics (`ds_min_i32`, `ds_max_i32`,
/// `ds_min_rtn_i32`, `ds_max_rtn_i32`). Kept strictly separate from unsigned
/// [`DsAtomicOp::UMin`]/[`DsAtomicOp::UMax`] so `mem_buffer_lds.rs` never
/// silently lowers signed min/max to unsigned `atomicMin`/`atomicMax` on
/// `array<atomic<u32>>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DsSignedAtomicOp {
    SMin,
    SMax,
}

#[inline]
pub(super) const fn ds_signed_atomic_op(op: u8) -> Option<(DsSignedAtomicOp, bool)> {
    match op {
        0x05 => Some((DsSignedAtomicOp::SMin, false)),
        0x06 => Some((DsSignedAtomicOp::SMax, false)),
        0x25 => Some((DsSignedAtomicOp::SMin, true)),
        0x26 => Some((DsSignedAtomicOp::SMax, true)),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DsLdsOp {
    ReadContiguous(u8),
    WriteContiguous(u8),
    Read2 { stride_bytes: u32 },
    Write2 { stride_bytes: u32 },
    Atomic { op: DsAtomicOp, returns_value: bool },
    Swizzle,
    Permute,
    BPermute,
}

pub(super) fn ds_lds_op(op: u8) -> Option<DsLdsOp> {
    match op {
        // Non-returning 32-bit unsigned/bitwise LDS atomics
        0x00 => Some(DsLdsOp::Atomic { op: DsAtomicOp::Add, returns_value: false }),
        0x01 => Some(DsLdsOp::Atomic { op: DsAtomicOp::Sub, returns_value: false }),
        0x03 => Some(DsLdsOp::Atomic { op: DsAtomicOp::Inc, returns_value: false }),
        0x04 => Some(DsLdsOp::Atomic { op: DsAtomicOp::Dec, returns_value: false }),
        // Note: 0x05 (`ds_min_i32`) and 0x06 (`ds_max_i32`) are signed i32 atomics; see
        // `ds_signed_atomic_op` / `ds_plan_op` so they are never misclassified as UMin/UMax.
        0x07 => Some(DsLdsOp::Atomic { op: DsAtomicOp::UMin, returns_value: false }),
        0x08 => Some(DsLdsOp::Atomic { op: DsAtomicOp::UMax, returns_value: false }),
        0x09 => Some(DsLdsOp::Atomic { op: DsAtomicOp::And, returns_value: false }),
        0x0A => Some(DsLdsOp::Atomic { op: DsAtomicOp::Or, returns_value: false }),
        0x0B => Some(DsLdsOp::Atomic { op: DsAtomicOp::Xor, returns_value: false }),
        // Standard LDS reads & writes
        0x0D => Some(DsLdsOp::WriteContiguous(1)),
        0x0E => Some(DsLdsOp::Write2 { stride_bytes: 4 }),
        0x0F => Some(DsLdsOp::Write2 { stride_bytes: 256 }),
        0x1E | 0x1F => Some(DsLdsOp::WriteContiguous(1)),
        // Returning 32-bit unsigned/bitwise LDS atomics
        0x20 => Some(DsLdsOp::Atomic { op: DsAtomicOp::Add, returns_value: true }),
        0x21 => Some(DsLdsOp::Atomic { op: DsAtomicOp::Sub, returns_value: true }),
        0x23 => Some(DsLdsOp::Atomic { op: DsAtomicOp::Inc, returns_value: true }),
        0x24 => Some(DsLdsOp::Atomic { op: DsAtomicOp::Dec, returns_value: true }),
        // Note: 0x25 (`ds_min_rtn_i32`) and 0x26 (`ds_max_rtn_i32`) are signed i32 atomics;
        // see `ds_signed_atomic_op` / `ds_plan_op`.
        0x27 => Some(DsLdsOp::Atomic { op: DsAtomicOp::UMin, returns_value: true }),
        0x28 => Some(DsLdsOp::Atomic { op: DsAtomicOp::UMax, returns_value: true }),
        0x29 => Some(DsLdsOp::Atomic { op: DsAtomicOp::And, returns_value: true }),
        0x2A => Some(DsLdsOp::Atomic { op: DsAtomicOp::Or, returns_value: true }),
        0x2B => Some(DsLdsOp::Atomic { op: DsAtomicOp::Xor, returns_value: true }),
        0x2D => Some(DsLdsOp::Atomic { op: DsAtomicOp::Swap, returns_value: true }),
        // Cross-lane wave DS ops
        0x35 => Some(DsLdsOp::Swizzle),
        0xB2 => Some(DsLdsOp::Permute),
        0xB3 => Some(DsLdsOp::BPermute),
        // Standard LDS reads & wide transfers
        0x36 => Some(DsLdsOp::ReadContiguous(1)),
        0x37 => Some(DsLdsOp::Read2 { stride_bytes: 4 }),
        0x38 => Some(DsLdsOp::Read2 { stride_bytes: 256 }),
        0x39..=0x3C => Some(DsLdsOp::ReadContiguous(1)),
        0x4D => Some(DsLdsOp::WriteContiguous(2)),
        0x76 => Some(DsLdsOp::ReadContiguous(2)),
        0xDE => Some(DsLdsOp::WriteContiguous(3)),
        0xDF => Some(DsLdsOp::WriteContiguous(4)),
        0xFE => Some(DsLdsOp::ReadContiguous(3)),
        0xFF => Some(DsLdsOp::ReadContiguous(4)),
        _ => None,
    }
}

/// Complete GFX10.3 DS instruction classification used by `plan.rs` for accurate LDS usage,
/// LDS-atomic tracking, and VGPR read/write planning.
///
/// Superset of lowerable [`DsLdsOp`] that also covers signed LDS min/max atomics
/// (`0x05`/`0x06`/`0x25`/`0x26`), 64-bit dual transfers (`0x4E`/`0x4F`/`0x77`/`0x78`),
/// packed D16 transfers (`0xA0..=0xA7`), and M0-based LDS ops (`0x3E`/`0x3F`/`0xB0`/`0xB1`)
/// without breaking exhaustive [`DsLdsOp`]/[`DsAtomicOp`] matches in `mem_buffer_lds.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DsPlanOp {
    Lowerable(DsLdsOp),
    SignedAtomic {
        #[allow(dead_code)]
        op: DsSignedAtomicOp,
        returns_value: bool,
    },
    Cmpst {
        returns_value: bool,
    },
    Write2B64 {
        #[allow(dead_code)]
        stride_bytes: u32,
    },
    Read2B64 {
        #[allow(dead_code)]
        stride_bytes: u32,
    },
    WriteD16Hi,
    ReadD16 {
        #[allow(dead_code)]
        high: bool,
    },
    Append,
    OrderedCount,
    WriteAddTid,
    ReadAddTid,
}

pub(super) fn ds_plan_op(op: u8) -> Option<DsPlanOp> {
    if let Some(lds_op) = ds_lds_op(op) {
        return Some(DsPlanOp::Lowerable(lds_op));
    }
    if let Some((signed_op, returns_value)) = ds_signed_atomic_op(op) {
        return Some(DsPlanOp::SignedAtomic {
            op: signed_op,
            returns_value,
        });
    }
    match op {
        0x10 => Some(DsPlanOp::Cmpst {
            returns_value: false,
        }),
        0x30 => Some(DsPlanOp::Cmpst {
            returns_value: true,
        }),
        0x3E => Some(DsPlanOp::Append),
        0x3F => Some(DsPlanOp::OrderedCount),
        0x4E => Some(DsPlanOp::Write2B64 { stride_bytes: 8 }),
        0x4F => Some(DsPlanOp::Write2B64 { stride_bytes: 512 }),
        0x77 => Some(DsPlanOp::Read2B64 { stride_bytes: 8 }),
        0x78 => Some(DsPlanOp::Read2B64 { stride_bytes: 512 }),
        0xA0 | 0xA1 => Some(DsPlanOp::WriteD16Hi),
        0xA2 | 0xA4 | 0xA6 => Some(DsPlanOp::ReadD16 { high: false }),
        0xA3 | 0xA5 | 0xA7 => Some(DsPlanOp::ReadD16 { high: true }),
        0xB0 => Some(DsPlanOp::WriteAddTid),
        0xB1 => Some(DsPlanOp::ReadAddTid),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
/// 64-bit shift flavour emitted on `(lo, hi)` u32 register pairs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Shift64Kind {
    Left,
    LogicalRight,
    ArithmeticRight,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn record_src_usage(
    src: u16,
    vgprs: &mut BTreeSet<u8>,
    sgprs: &mut BTreeSet<u8>,
    written_vgprs: &BTreeSet<u8>,
    read_before_write_vgprs: &mut BTreeSet<u8>,
    written_sgprs: &BTreeSet<u8>,
    read_before_write_sgprs: &mut BTreeSet<u8>,
    needs_vcc: &mut bool,
    needs_vcc_hi: &mut bool,
    wave64_ballot: bool,
    needs_scc: &mut bool,
) {
    match src {
        0..=105 => {
            let s = src as u8;
            sgprs.insert(s);
            if !written_sgprs.contains(&s) {
                read_before_write_sgprs.insert(s);
            }
        }
        106 => {
            *needs_vcc = true;
        }
        107 => {
            if wave64_ballot {
                *needs_vcc = true;
            } else {
                *needs_vcc_hi = true;
            }
        }
        251 => {
            *needs_vcc = true;
        }
        253 => {
            *needs_scc = true;
        }
        256..=511 => {
            let v = (src - 256) as u8;
            vgprs.insert(v);
            if !written_vgprs.contains(&v) {
                read_before_write_vgprs.insert(v);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rdna2::decode_program;

    fn words_to_bytes(words: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(words.len() * 4);
        for &w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
        (0b1011_1110_1u32 << 23)
            | (u32::from(sdst & 0x7F) << 16)
            | (u32::from(op) << 8)
            | u32::from(ssrc0)
    }

    fn enc_vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
        let w0 = (0b1101_01u32 << 26) | (u32::from(op & 0x3FF) << 16) | u32::from(vdst);
        let w1 = u32::from(src0 & 0x1FF)
            | (u32::from(src1 & 0x1FF) << 9)
            | (u32::from(src2 & 0x1FF) << 18);
        [w0, w1]
    }

    #[test]
    fn swappc_vgpr_reads_tracks_vop3_0x373_src2_as_uint() {
        // s_swappc_b64 s[4:5], s[4:5] followed by v_mad_u32_u16 v10, 1, 2, v8
        // where v8 is ONLY read via src2 of VOP3 0x373.
        let mut words = vec![enc_sop1(0x21, 4, 4)];
        words.extend_from_slice(&enc_vop3(0x373, 10, 129, 130, 256 + 8));
        let bytes = words_to_bytes(&words);
        let insts = decode_program(&bytes);
        let (rbw, as_float, as_uint, as_sint) = classify_swappc_vgpr_reads(&insts, 0);
        assert!(rbw.contains(&8), "v8 from src2 must be in rbw: {rbw:?}");
        assert!(as_uint.contains(&8), "v8 from 0x373 src2 must be classified as Uint: {as_uint:?}");
        assert!(!as_float.contains(&8));
        assert!(!as_sint.contains(&8));
    }

    #[test]
    fn ds_atomic_classification_splits_signed_and_unsigned_min_max() {
        // Signed i32 min/max must NOT be misclassified as unsigned UMin/UMax in ds_lds_op.
        for op in [0x05u8, 0x06, 0x25, 0x26] {
            assert_eq!(ds_lds_op(op), None, "signed op {op:#04x} must not lower via UMin/UMax");
        }
        assert_eq!(ds_signed_atomic_op(0x05), Some((DsSignedAtomicOp::SMin, false)));
        assert_eq!(ds_signed_atomic_op(0x06), Some((DsSignedAtomicOp::SMax, false)));
        assert_eq!(ds_signed_atomic_op(0x25), Some((DsSignedAtomicOp::SMin, true)));
        assert_eq!(ds_signed_atomic_op(0x26), Some((DsSignedAtomicOp::SMax, true)));

        // Unsigned u32 min/max remain lowerable via ds_lds_op and are NOT signed.
        for op in [0x07u8, 0x08, 0x27, 0x28] {
            assert_eq!(ds_signed_atomic_op(op), None, "unsigned op {op:#04x} must not be signed");
        }
        assert_eq!(
            ds_lds_op(0x07),
            Some(DsLdsOp::Atomic {
                op: DsAtomicOp::UMin,
                returns_value: false,
            })
        );
        assert_eq!(
            ds_lds_op(0x08),
            Some(DsLdsOp::Atomic {
                op: DsAtomicOp::UMax,
                returns_value: false,
            })
        );
        assert_eq!(
            ds_lds_op(0x27),
            Some(DsLdsOp::Atomic {
                op: DsAtomicOp::UMin,
                returns_value: true,
            })
        );
        assert_eq!(
            ds_lds_op(0x28),
            Some(DsLdsOp::Atomic {
                op: DsAtomicOp::UMax,
                returns_value: true,
            })
        );
    }

    #[test]
    fn ds_plan_op_covers_wave2_ds_opcodes_without_altering_lowerable_set() {
        assert_eq!(ds_plan_op(0x4E), Some(DsPlanOp::Write2B64 { stride_bytes: 8 }));
        assert_eq!(ds_plan_op(0x4F), Some(DsPlanOp::Write2B64 { stride_bytes: 512 }));
        assert_eq!(ds_plan_op(0x77), Some(DsPlanOp::Read2B64 { stride_bytes: 8 }));
        assert_eq!(ds_plan_op(0x78), Some(DsPlanOp::Read2B64 { stride_bytes: 512 }));
        assert_eq!(ds_plan_op(0x3E), Some(DsPlanOp::Append));
        assert_eq!(ds_plan_op(0x3F), Some(DsPlanOp::OrderedCount));
        assert_eq!(ds_plan_op(0xA0), Some(DsPlanOp::WriteD16Hi));
        assert_eq!(ds_plan_op(0xA1), Some(DsPlanOp::WriteD16Hi));
        assert_eq!(ds_plan_op(0xA2), Some(DsPlanOp::ReadD16 { high: false }));
        assert_eq!(ds_plan_op(0xA3), Some(DsPlanOp::ReadD16 { high: true }));
        assert_eq!(ds_plan_op(0xA4), Some(DsPlanOp::ReadD16 { high: false }));
        assert_eq!(ds_plan_op(0xA5), Some(DsPlanOp::ReadD16 { high: true }));
        assert_eq!(ds_plan_op(0xA6), Some(DsPlanOp::ReadD16 { high: false }));
        assert_eq!(ds_plan_op(0xA7), Some(DsPlanOp::ReadD16 { high: true }));
        assert_eq!(ds_plan_op(0xB0), Some(DsPlanOp::WriteAddTid));
        assert_eq!(ds_plan_op(0xB1), Some(DsPlanOp::ReadAddTid));

        // None of the unlowered Wave-2 DS opcodes should leak into `ds_lds_op`.
        for op in [0x3Eu8, 0x3F, 0x4E, 0x4F, 0x77, 0x78, 0xA0, 0xA1, 0xA6, 0xA7, 0xB0, 0xB1] {
            assert_eq!(ds_lds_op(op), None, "op {op:#04x} should not be in ds_lds_op");
        }
    }

    #[test]
    fn mubuf_and_mtbuf_store_predicates_match_isa() {
        for op in [0x04u8, 0x05, 0x06, 0x07, 0x18, 0x1A, 0x1C, 0x1D, 0x1E, 0x1F] {
            assert!(mubuf_is_store(op), "mubuf op {op:#04x} must be store");
            assert_eq!(mubuf_load_components(op), None);
        }
        for op in [0x00u8, 0x01, 0x02, 0x03, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F] {
            assert!(!mubuf_is_store(op), "mubuf op {op:#04x} must not be store");
        }
        for op in [0x04u8, 0x05, 0x06, 0x07, 0x0C, 0x0D, 0x0E, 0x0F] {
            assert!(mtbuf_is_store(op), "mtbuf op {op:#04x} must be store");
            assert_eq!(mtbuf_load_components(op), None);
        }
        for op in 0x00u8..=0x03 {
            assert!(!mtbuf_is_store(op));
        }
    }
}

