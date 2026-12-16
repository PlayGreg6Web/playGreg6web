
use std::collections::{BTreeMap, BTreeSet};

use crate::convert::ShaderStage;
use crate::rdna2::{Rdna2Detail, Rdna2Instruction};

use super::isa_helpers::{
    CbvKey, ChoiceWrite, DynamicHeapOrigin, ResourceKey, StorageDispatch, checked_tracked_sgpr_reg,
};
use super::origin_analysis::{
    MAX_USER_DATA_SGPR_LIMIT, initial_user_sgpr_base, initial_user_sgpr_limit,
};
use super::origin_analysis_cbv2::{Cbv2Pool, try_join_unshifted_or_shifted};
use super::rodata_pool::RodataPoolSpec;
use super::types::{
    CbvDwordSource, CbvIndexedHeapSource, CbvRefSource, CbvRootIndexOffset,
    DEFAULT_LANE_INDEXED_WINDOW, LaneIndexedHeapSource, MAX_LANE_INDEXED_WINDOW, WgslBindingSource,
};
use super::unresolved_reason::{UnresolvedReason, join_unresolved_reason};

/// Number of tracked scalar registers in origin analysis: `s0..=s105` plus `106 = vcc_lo` and
/// `107 = vcc_hi`, since GFX10.3 descriptor quads/octets (`s[104:107]`, `s[100:107]`) and inline
/// S# samplers (`s_bfm_b64 s[104:105]`, `s_mov_b64 vcc, ...`) span `s104..=vcc_hi`.
pub(super) const TRACKED_SGPR_COUNT: usize = 108;
pub(super) const MAX_TRACKED_SGPR: u8 = 107;
pub(super) const MAX_TRACKED_SGPR_PAIR: u8 = 106;

/// Wrapper pairing a heap-index / heap-pointer descriptor source with an optional in-slot byte
/// offset (`0..32`, 4-byte aligned, strictly `< min(eff_stride, 32)`). Tracks split 8-dword T# /
/// 4-dword V# loads (`(idx << 5) + 16` or `(idx << 5) | 16`) without crossing descriptor slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct HeapOffset<T> {
    pub(super) origin: T,
    pub(super) slot_byte_offset: u8,
}

impl<T> HeapOffset<T> {
    #[inline]
    pub(super) const fn new(origin: T) -> Self {
        Self {
            origin,
            slot_byte_offset: 0,
        }
    }

    #[inline]
    pub(super) const fn with_offset(origin: T, slot_byte_offset: u8) -> Self {
        Self {
            origin,
            slot_byte_offset,
        }
    }
}

#[inline]
pub(super) const fn effective_heap_stride(stride: u32, shift: u32) -> u32 {
    if stride != 0 {
        stride
    } else if shift < 32 {
        1u32 << shift
    } else {
        0
    }
}

#[inline]
pub(super) fn add_in_slot_offset(
    slot_byte_offset: u8,
    delta: i32,
    eff_stride: u32,
) -> Option<u8> {
    if delta == 0 {
        return Some(slot_byte_offset);
    }
    if eff_stride < 16 {
        return None;
    }
    let slot_cap = eff_stride.min(32) as i32;
    let next = i32::from(slot_byte_offset).checked_add(delta)?;
    (next >= 0 && next < slot_cap && next % 4 == 0).then_some(next as u8)
}

#[inline]
pub(super) fn or_in_slot_offset(
    slot_byte_offset: u8,
    imm: u32,
    eff_stride: u32,
) -> Option<u8> {
    if imm == 0 {
        return Some(slot_byte_offset);
    }
    if eff_stride < 16 {
        return None;
    }
    let tz = eff_stride.trailing_zeros();
    if tz == 0 {
        return None;
    }
    let align = 1u32 << tz.min(31);
    let slot_cap = eff_stride.min(32);
    if imm < align && imm < slot_cap && imm % 4 == 0 && (u32::from(slot_byte_offset) & imm) == 0 {
        let next = u32::from(slot_byte_offset).checked_add(imm)?;
        (next < slot_cap).then_some(next as u8)
    } else {
        None
    }
}

#[inline]
pub(super) fn add_scaled_user_offset(
    byte_offset: u32,
    delta: i32,
    eff_stride: u32,
) -> Option<u32> {
    if delta == 0 {
        return Some(byte_offset);
    }
    if eff_stride < 4 || delta % 4 != 0 {
        return None;
    }
    let next = i64::from(byte_offset) + i64::from(delta);
    (0..=0x0100_0000).contains(&next).then_some(next as u32)
}

#[inline]
pub(super) fn or_scaled_user_offset(
    byte_offset: u32,
    imm: u32,
    eff_stride: u32,
) -> Option<u32> {
    if imm == 0 {
        return Some(byte_offset);
    }
    if eff_stride < 4 || imm % 4 != 0 || (byte_offset & imm) != 0 {
        return None;
    }
    let tz = eff_stride.trailing_zeros();
    if tz == 0 {
        return None;
    }
    let align = 1u32 << tz.min(31);
    if imm < align {
        byte_offset.checked_add(imm).filter(|&n| n <= 0x0100_0000)
    } else {
        None
    }
}

#[inline]
pub(super) fn load_fits_in_heap_slot_u32(
    byte_offset: u32,
    raw_off: i32,
    count: u8,
    eff_stride: u32,
) -> bool {
    u8::try_from(byte_offset).is_ok_and(|b| load_fits_in_heap_slot(b, raw_off, count, eff_stride))
}

#[inline]
pub(super) fn load_fits_in_heap_slot(
    slot_byte_offset: u8,
    raw_off: i32,
    count: u8,
    eff_stride: u32,
) -> bool {
    if slot_byte_offset == 0 {
        raw_off == 0 || (raw_off >= 0 && raw_off.saturating_add(i32::from(count) * 4) <= 32)
    } else if eff_stride >= 16 {
        let slot_cap = eff_stride.min(32) as i32;
        let eff_off = i32::from(slot_byte_offset).saturating_add(raw_off);
        eff_off >= 0 && eff_off.saturating_add(i32::from(count) * 4) <= slot_cap
    } else {
        false
    }
}

/// Map a 1-level (`RootDescriptor`) or 2-level (`Table`) CBV dword reference to its enclosing
/// descriptor-table `(user_sgpr, table_byte_offset)` slot for GFX10.3 synthesized V# word-1
/// recovery (`s_load_dwordx2` -> `s_and_b32 w1, 0xFFFF` -> `s_or_b32` / `s_pack_*`).
#[inline]
pub(super) fn cbv_table_slot_offset(cbv: CbvRefSource, byte_offset: u32) -> Option<(u32, u32)> {
    match cbv {
        CbvRefSource::RootDescriptor { user_sgpr } => Some((user_sgpr, byte_offset)),
        CbvRefSource::Table {
            user_sgpr,
            table_byte_offset,
        } => table_byte_offset
            .checked_add(byte_offset)
            .map(|total| (user_sgpr, total)),
        CbvRefSource::RootConstants { .. } => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PatchedDescBase {
    Table {
        user_sgpr: u32,
        table_byte_offset: u32,
    },
    RootDescriptor {
        user_sgpr: u32,
    },
    DynamicHeap(DynamicHeapOrigin),
    CbvIndexedHeap(CbvIndexedHeapSource),
    Cbv2IndexedHeap(u16),
    LaneIndexedHeap(LaneIndexedHeapSource),
    LaneIndexedHeapWithCbv2(u16),
    Vb {
        vb_slot: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SgprOrigin {
    /// Lattice bottom: scratch SGPR/VGPR not yet written on this path.
    Unwritten,
    /// Lattice top: overwritten with a non-tracked/dynamic value or conflicting origins.
    Unknown,
    /// Stale non-descriptor scratch value carried exclusively along an `s_cbranch_execz` bypass
    /// edge into a merge block (`exec == 0` path): joins cleanly with a `TableDesc` loaded on the
    /// active path, and drops to `Unknown` against any other origin.
    ExeczScratch,
    /// 48-bit aligned GPU VA packed into a 32-bit SGPR via `s_lshr_b64 s[dst], s[ptr], shift`
    /// (`shift` in `1..=16`). Never consumed directly; unwrapped ONLY by a matching `s_lshl_b64`
    /// (with `is_hi: false` in `lo` and `0` or matching `is_hi: true` in `hi`) or 32-bit SALU
    /// `s_lshl_b32`/`s_lshr_b32` unpack of `is_hi: false`.
    RightShiftedPtr {
        def_inst_idx: usize,
        user_sgpr: u32,
        table_byte_offset: Option<u32>,
        shift: u8,
        is_hi: bool,
    },
    /// 2-way CFG diamond joining two distinct static 32-byte-aligned `TableDesc` slots from the
    /// same `user_sgpr` (`offsets[0] < offsets[1]`). Lowered to a predicated 2-way store with both
    /// static `Table` bindings preserved (never collapsed or arbitrarily picked).
    TableDescChoice {
        user_sgpr: u32,
        offsets: [u32; 2],
        def_insts: [usize; 2],
    },
    /// Bounded dynamic CBV byte offset `idx * 4 + base_byte_offset` where `idx_sgpr < max_elems`
    /// (`max_elems` in `1..=8`, statically proven by a dominating `s_cmp_*` + `s_cbranch_scc*`).
    /// When `idx_shifted_by_2` is `true`, `idx_sgpr` was shifted in-place (`s_lshl_b32 sR, sR, 2` /
    /// `s_mul_i32 sR, sR, 4` / `s_mulk_i32 sR, 4`) so `s[idx_sgpr]` holds `idx << 2` at
    /// `load_inst_idx` and the bounded `switch` shifts `selector >> 2u`.
    BoundedByteOffset {
        idx_sgpr: u8,
        base_byte_offset: u32,
        max_elems: u8,
        idx_shifted_by_2: bool,
    },
    /// Heap index dword loaded via `s_buffer_load_dword` from a known CBV at a `BoundedByteOffset`.
    BoundedCbvDword {
        load_inst_idx: usize,
        idx_sgpr: u8,
        cbv: CbvRefSource,
        base_byte_offset: u32,
        max_elems: u8,
        idx_shifted_by_2: bool,
    },
    /// Shifted `BoundedCbvDword` (`<< shift`, e.g. `<< 5` for 32-byte T# stride).
    BoundedScaledCbvDword {
        load_inst_idx: usize,
        idx_sgpr: u8,
        cbv: CbvRefSource,
        base_byte_offset: u32,
        max_elems: u8,
        shift: u8,
        slot_byte_offset: u8,
        idx_shifted_by_2: bool,
    },
    /// 32-bit GPUVA pointer formed by adding a descriptor-heap base and a `BoundedScaledCbvDword`.
    BoundedCbvIndexedHeapPtr {
        load_inst_idx: usize,
        idx_sgpr: u8,
        cbv: CbvRefSource,
        base_byte_offset: u32,
        max_elems: u8,
        shift: u8,
        slot_byte_offset: u8,
        idx_shifted_by_2: bool,
    },
    /// Descriptor loaded from an SM 6.6 heap via `BoundedScaledCbvDword` or
    /// `BoundedCbvIndexedHeapPtr`, lowered to a bounded `switch` over `max_elems`
    /// `CbvIndexedResourceHeap` bindings.
    BoundedCbvIndexedHeapDesc {
        def_inst_idx: usize,
        load_inst_idx: usize,
        idx_sgpr: u8,
        cbv: CbvRefSource,
        base_byte_offset: u32,
        max_elems: u8,
        shift: u8,
        idx_shifted_by_2: bool,
    },
    /// Hardware vertex-buffer table pointer (`s[0:1]` in vertex stages), optionally offset by bytes.
    VbTablePtr { byte_offset: i32 },
    /// Console user-data SGPR (`s8+` for graphics, `s4+` for compute), optionally offset by bytes.
    UserTable { user_sgpr: u32, byte_offset: i32 },
    /// Console user-data SGPR with high flag bit(s) masked off (e.g. `s_and_b32 s13, s14, 0x7fffffff`),
    /// promoted to `ScaledUserSgpr` once shifted left enough that every cleared bit is shifted out,
    /// or to `ScaledCbvDword` (`RootConstants`) if non-shifted mask bits remain.
    MaskedUserSgpr { user_sgpr: u32, mask: u32 },
    /// PC-relative pointer obtained from `s_getpc_b64` (`pc + 4` per RDNA2 ISA) plus optional
    /// constant byte offset(s) (`s_add_u32` / `s_addc_u32` / aligned `s_or_b32`), addressing an
    /// embedded `.rodata` constant pool within the shader's own binary slice (`#663`).
    PcRelative {
        byte_offset: i32,
        is_hi: bool,
    },
    /// CBV pointer offset by a root-constant-indexed struct-array stride (`base + root_const *
    /// stride + base_byte_offset`, e.g. `336`-byte per-pass structs, `#663`).
    IndexedCbvPtr {
        def_inst_idx: usize,
        cbv: CbvRefSource,
        base_byte_offset: u32,
        index_offset: CbvRootIndexOffset,
    },
    /// Shifted/scaled console user-data SGPR (`s_lshl_b32`, `s_mul_i32`, `s_mulk_i32`,
    /// `s_lshl{1..4}_add_u32`), plus optional constant 4-byte-aligned byte offset, used either
    /// as a dynamic descriptor-heap byte offset (when `byte_offset < min(eff_stride, 32)`) or
    /// as a root-constant-indexed CBV struct-array offset (`idx * stride + field_off`).
    ScaledUserSgpr {
        user_sgpr: u32,
        stride: u32,
        shift: u32,
        byte_offset: u32,
    },
    /// 32-bit GPUVA pointer formed by adding a heap base user SGPR and a scaled index user SGPR
    /// (`s_add_u32` / `s_add_i32` / `s_lshl{1..4}_add_u32`).
    DynamicHeapPtr(HeapOffset<DynamicHeapOrigin>),
    /// 32-bit scalar dword loaded from a known CBV or extracted/masked from root constants
    /// (`((dword_at(cbv, byte_offset + idx*stride) >> bit_offset) & mask)`), used to index
    /// SM 6.6 bindless descriptor heaps (`cbv_indexed_resource_heap` / `cbv_indexed_sampler_heap`,
    /// #1383 / #663).
    CbvDword {
        cbv: CbvRefSource,
        byte_offset: u32,
        bit_offset: u32,
        mask: u32,
        index_offset: Option<CbvRootIndexOffset>,
    },
    /// Shifted/scaled `CbvDword` (`((dword >> bit_offset) & mask) << shift`), ready to serve as a
    /// dynamic descriptor-heap byte offset.
    ScaledCbvDword(HeapOffset<CbvIndexedHeapSource>),
    /// 32-bit GPUVA pointer formed by adding a descriptor-heap base and a `ScaledCbvDword`.
    CbvIndexedHeapPtr(HeapOffset<CbvIndexedHeapSource>),
    /// Per-lane VGPR-sourced index (`v_readfirstlane_b32` waterfall loop or bounded/offset VGPR),
    /// optionally bounded by a static bitmask/clamp (`max_count` in `1..=MAX_LANE_INDEXED_WINDOW`)
    /// and/or offset by a CBV-loaded `window_base` (S63 / #482 / #1394).
    LaneIndex {
        max_count: Option<u32>,
        window_base: Option<CbvDwordSource>,
    },
    /// Shifted/scaled per-lane heap index (`(window_base + lane_idx) << shift` or `* stride`),
    /// ready to serve as a dynamic descriptor-heap byte offset (S63 / #482 / #1394).
    ScaledLaneIndex(HeapOffset<LaneIndexedHeapSource>),
    /// 32-bit GPUVA pointer formed by adding a descriptor-heap base and a `ScaledLaneIndex`.
    LaneIndexedHeapPtr(HeapOffset<LaneIndexedHeapSource>),
    /// Descriptor dword (or nested table / CBV pointer) loaded from a user-data descriptor table
    /// via `s_load_dword*`.
    TableDesc {
        def_inst_idx: usize,
        user_sgpr: u32,
        table_byte_offset: u32,
        /// Additional constant byte offset applied to this loaded pointer via SALU.
        addr_offset: i32,
        /// Optional CBV dword identity `(cbv, byte_offset)` when this `s_load_dword*` read from a
        /// root CBV (`UserTable`) or 2-level table CBV pointer (`TableDesc` at a 32-byte slot).
        cbv_dword: Option<(CbvRefSource, u32)>,
    },
    /// Descriptor dword loaded from an SM 6.6 dynamic sampler/resource heap via `s_load_dword*`.
    DynamicHeapDesc {
        def_inst_idx: usize,
        origin: DynamicHeapOrigin,
    },
    /// Descriptor dword loaded from an SM 6.6 CB-indexed sampler/resource heap via `s_load_dword*`.
    /// When loaded via `s_buffer_load_*` from a synthesized root CBV V# with a valid 2-level outer
    /// offset, `cbv2_dword_id` preserves the `Cbv2Dword` identity if downstream SALU shifts/masks
    /// the dword as a 2-level heap index (P2).
    CbvIndexedHeapDesc {
        def_inst_idx: usize,
        origin: CbvIndexedHeapSource,
        cbv2_dword_id: Option<u16>,
    },
    /// 2-level outer CBV byte offset `(outer * stride + byte_offset)` interned in [`Cbv2Pool`].
    Cbv2ByteOffset {
        id: u16,
    },
    /// Inner CBV pointer offset by a 1-level outer CBV index/byte offset, interned in [`Cbv2Pool`].
    Cbv2Ptr {
        def_inst_idx: usize,
        id: u16,
    },
    /// 32-bit dword loaded from an inner CBV indexed by a 1-level outer CBV (`cbv_index_offset`).
    Cbv2Dword {
        id: u16,
    },
    /// Shifted/scaled [`SgprOrigin::Cbv2Dword`] (`<< shift` or `* stride`) with optional in-slot offset.
    ScaledCbv2Dword {
        id: u16,
        slot_byte_offset: u8,
    },
    /// 32-bit GPUVA pointer formed by adding a descriptor-heap base and a [`SgprOrigin::ScaledCbv2Dword`].
    Cbv2IndexedHeapPtr {
        id: u16,
        slot_byte_offset: u8,
    },
    /// Descriptor dword loaded from an SM 6.6 heap via 2-level `cbv_index_offset`.
    Cbv2IndexedHeapDesc {
        def_inst_idx: usize,
        id: u16,
    },
    /// Per-lane VGPR-sourced index whose `window_base` is a 2-level [`SgprOrigin::Cbv2Dword`].
    LaneIndexWithCbv2 {
        max_count: Option<u32>,
        window_base_id: u16,
    },
    /// Shifted/scaled [`SgprOrigin::LaneIndexWithCbv2`] with optional in-slot byte offset.
    ScaledLaneIndexWithCbv2 {
        id: u16,
        slot_byte_offset: u8,
    },
    /// 32-bit GPUVA pointer formed by adding a descriptor-heap base and a [`SgprOrigin::ScaledLaneIndexWithCbv2`].
    LaneIndexedHeapPtrWithCbv2 {
        id: u16,
        slot_byte_offset: u8,
    },
    /// Descriptor dword loaded from an SM 6.6 per-lane heap with a 2-level `window_base`.
    LaneIndexedHeapDescWithCbv2 {
        def_inst_idx: usize,
        id: u16,
    },
    /// C5: 2-way `s_cselect_b32` selecting between two distinct CBV dwords (`Cbv1` or `Cbv2`).
    CbvDwordChoice {
        select_inst_idx: usize,
        id: u16,
    },
    /// C5: Shifted/scaled [`SgprOrigin::CbvDwordChoice`].
    ScaledCbvDwordChoice {
        select_inst_idx: usize,
        id: u16,
        slot_byte_offset: u8,
    },
    /// C5: 32-bit GPUVA pointer formed by adding a descriptor-heap base and a [`SgprOrigin::ScaledCbvDwordChoice`].
    CbvIndexedHeapPtrChoice {
        select_inst_idx: usize,
        id: u16,
        slot_byte_offset: u8,
    },
    /// C5: Descriptor loaded from an SM 6.6 heap via 2-way `s_cselect_b32` CBV choice.
    CbvIndexedHeapDescChoice {
        def_inst_idx: usize,
        select_inst_idx: usize,
        id: u16,
    },
    /// C7: 1-level `CbvDword` carried across an `s_cbranch_execz` bypass edge — yields to loaded
    /// descriptors on the active path just like `ExeczScratch`, while preserving its `CbvDword`
    /// provenance for guarded fallthroughs and mutually-exclusive in-place `s_lshl_b32` joins.
    ExeczCbvDword {
        id: u16,
    },
    /// C7: 2-level `Cbv2Dword` carried across an `s_cbranch_execz` bypass edge.
    ExeczCbv2Dword {
        id: u16,
    },
    /// C7: Strictly monotonic join of an unshifted index `X` and its in-place descriptor-shifted
    /// form `X << shift` (`shift` in `{4, 5}`) across mutually-exclusive guarded branches.
    /// Never consumed directly as a descriptor; unwraps only on a matching `s_lshl_b32 ..., shift`.
    UnshiftedOrShifted {
        id: u16,
        shift: u8,
    },
    /// Descriptor dword loaded from an SM 6.6 per-lane bindless sampler/resource heap via `s_load_dword*`.
    LaneIndexedHeapDesc {
        def_inst_idx: usize,
        origin: LaneIndexedHeapSource,
    },
    /// Descriptor dword loaded from an unknown/legacy table `sbase` (e.g. `s[0:1]` in pixel/compute),
    /// kept so unreflected indirect V# coalescing and spurious-CBV suppression survive copies/branches.
    RawTableDesc {
        def_inst_idx: usize,
        table_sbase: u8,
        table_offset: i32,
        is_dynamic: bool,
    },
    /// Vertex-buffer V# descriptor loaded from the hardware VB table (`s[0:1]`).
    VbDesc {
        def_inst_idx: usize,
        vb_slot: u32,
    },
    /// Descriptor word (e.g. GFX10.3 structured-buffer V# word 1/3) whose hardware attribute
    /// bits were masked/OR'd in-place (`s_and_b32 w1, 0xc000ffff`, `s_and_b32 w3, 0xcfffffff`,
    /// `s_or_b32 w3, 0x30000000`). Never treated as a dereferenceable `sbase` pointer; used only
    /// to recover the enclosing V# descriptor when word 0 was dynamically offset or reassembled.
    PatchedDescWord {
        def_inst_idx: usize,
        base: PatchedDescBase,
    },
    /// Materialized from immediate/literal constants (tracks exact `u32` value when statically known,
    /// and `def_inst_idx` to detect inline static sampler S#).
    ConstImmediate {
        def_inst_idx: usize,
        value: Option<u32>,
    },
    /// Merged/divergent descriptor-load origin whose exact static binding could not be uniquely
    /// resolved across divergent CFG branches or scalar selects (e.g. `if/else` loading two
    /// different sampler/resource offsets, 3+ branch choices, or mixing a table descriptor with
    /// an inline/dynamic/unknown origin).
    ///
    /// Preserves a representative `def_inst_idx` (with all merged reaching `s_load_dword*` defs
    /// linked via `divergent_def_aliases`) so downstream hardware descriptor consumers (`MIMG`
    /// T#/S#, `MUBUF`/`MTBUF` V#, `s_buffer_load_*` V#) still suppress the reaching descriptor
    /// loads instead of leaking bogus `RootDescriptor` CBVs, while `tainted_defs` continues to
    /// protect genuine non-descriptor CBV loads consumed by VALU/SALU arithmetic.
    DivergentDesc {
        def_inst_idx: usize,
    },
}

#[derive(Debug, Default)]
pub(super) struct DescriptorAnalysis {
    pub(super) vsharp_fetch_insts: BTreeSet<usize>,
    pub(super) indirect_smem_cbv_keys: BTreeMap<usize, CbvKey>,
    pub(super) cbv_sources: BTreeMap<CbvKey, WgslBindingSource>,
    pub(super) inst_tex_keys: BTreeMap<usize, ResourceKey>,
    pub(super) inst_samp_keys: BTreeMap<usize, ResourceKey>,
    pub(super) inst_storage_buf_keys: BTreeMap<usize, ResourceKey>,
    pub(super) inst_storage_tex_keys: BTreeMap<usize, ResourceKey>,
    pub(super) smem_tsharp_defs: BTreeMap<usize, Vec<(u8, ResourceKey, bool)>>,
    pub(super) inst_storage_buf_dispatches: BTreeMap<usize, StorageDispatch>,
    pub(super) inst_storage_tex_dispatches: BTreeMap<usize, StorageDispatch>,
    pub(super) inst_tex_dispatches: BTreeMap<usize, StorageDispatch>,
    pub(super) inst_samp_dispatches: BTreeMap<usize, StorageDispatch>,
    pub(super) bounded_choice_shifted_by_2: BTreeSet<usize>,
    pub(super) choice_def_writes: BTreeMap<usize, Vec<(usize, ChoiceWrite)>>,
    pub(super) choice_count: usize,
    pub(super) vertex_storage_buf_insts: BTreeSet<usize>,
    pub(super) vertex_fetch_vb_slots: BTreeMap<usize, u32>,
    pub(super) inst_cbv_unresolved_reasons: BTreeMap<usize, UnresolvedReason>,
    pub(super) inst_tex_unresolved_reasons: BTreeMap<usize, UnresolvedReason>,
    pub(super) inst_samp_unresolved_reasons: BTreeMap<usize, UnresolvedReason>,
    pub(super) inst_storage_buf_unresolved_reasons: BTreeMap<usize, UnresolvedReason>,
    pub(super) inst_storage_tex_unresolved_reasons: BTreeMap<usize, UnresolvedReason>,
    /// Embedded `.rodata` constant SMEM loads (`s_getpc_b64` + constant offset) folded to exact
    /// little-endian `u32` dwords from the shader binary (`#663`).
    pub(super) rodata_smem_const_loads: BTreeMap<usize, Vec<u32>>,
    /// Embedded `.rodata` dynamic-offset SMEM loads lowered to module-scope `var<private>` pools.
    pub(super) rodata_smem_pool_loads: BTreeMap<usize, RodataPoolSpec>,
    /// Embedded `.rodata` MUBUF/MTBUF loads (`s_getpc_b64` V# descriptor) lowered to module-scope
    /// `var<private>` constant pools (`#663`).
    pub(super) rodata_buf_loads: BTreeMap<usize, RodataPoolSpec>,
}

/// Maximum element count expanded for a statically-bounded dynamic CBV index array -> heap UAV.
pub(super) const MAX_BOUNDED_CBV_HEAP_ELEMS: u8 = 8;

#[derive(Clone, PartialEq, Eq)]
pub(super) struct OriginState {
    pub(super) origins: [SgprOrigin; TRACKED_SGPR_COUNT],
    pub(super) lane_origins: BTreeMap<(u8, u8), SgprOrigin>,
    pub(super) vgpr_uniform_origins: [SgprOrigin; 256],
    /// Bitmask of VGPR indices (`0..256`) whose `vgpr_uniform_origins` entry is not `Unwritten`.
    /// Lets `join_from` skip untouched VGPRs without scanning all 256 48-byte enum slots.
    pub(super) vgpr_present_mask: [u64; 4],
    /// Per-SGPR statically proven exclusive upper bound (`1..=MAX_BOUNDED_CBV_HEAP_ELEMS`, or `0`
    /// when unbounded) established by a dominating `s_cmp_*` + `s_cbranch_scc*` guard.
    pub(super) bounded_sgprs: [u8; TRACKED_SGPR_COUNT],
    /// Upper-bound comparison `(sgpr, max_elems, in_bounds_when_scc1)` produced by the most recent
    /// `SOPC` / `SOPK` compare before an `s_cbranch_scc0/scc1`; cleared by any other SCC write.
    pub(super) last_scc_bound: Option<(u8, u8, bool)>,
    /// Wave-mask SGPR `(mask_reg, idx_sgpr, max_elems)` materialized from `last_scc_bound` via
    /// `s_cselect_b32/b64 mask, -1, 0` (or `0, -1`), ready to transfer onto `EXEC` via
    /// `s_and_b32/b64 exec, mask, ...` or `s_and_saveexec_b32/b64`.
    pub(super) last_scc_mask_bound: Option<(u8, u8, u8)>,
    /// Upper-bound `(idx_sgpr, max_elems)` proven active whenever `EXEC != 0` after masking `EXEC`
    /// with a `last_scc_mask_bound` mask; propagated onto the fallthrough edge of `s_cbranch_execz`.
    pub(super) last_exec_bound: Option<(u8, u8)>,
    /// Tracks an in-progress 32-bit 3-XOR in-place register swap (`s_xor_b32 a, a, b;
    /// s_xor_b32 b, a, b; s_xor_b32 a, a, b`) by remembering `(reg, orig_a, orig_b)` while
    /// `reg` holds `a ^ b`.
    pub(super) pending_xor: Option<(u8, SgprOrigin, SgprOrigin)>,
    /// Tracks an in-progress 64-bit 3-XOR in-place register pair swap (`s_xor_b64 a, a, b;
    /// s_xor_b64 b, a, b; s_xor_b64 a, a, b`) by remembering `(pair_lo, orig_a, orig_b)` while
    /// `s[pair_lo:pair_lo+1]` holds `a ^ b`.
    pub(super) pending_xor_pair: Option<(u8, (SgprOrigin, SgprOrigin), (SgprOrigin, SgprOrigin))>,
    /// Low SGPR written by the most recent 32-bit scalar add/sub (`s_add_u32`/`s_sub_u32`/etc.)
    /// that produced `SCC` carry/borrow; cleared by any other SCC-writing op so subsequent
    /// `s_addc_u32` / `s_subb_u32` / `s_add_u32 ..., src_scc` on `lo + 1` is provably high-word
    /// carry propagation.
    pub(super) last_carry_lo_reg: Option<u8>,
    /// Statically known constant value of `m0` (register `124`), used to track `m0`-indexed
    /// `v_writelane_b32` / `v_readlane_b32` SGPR spills, `s_load_dword*` `soffset == m0`, and
    /// `s_movrels_b32/b64` relative copies.
    pub(super) m0_const: Option<u32>,
    /// Per-SGPR sanitized diagnostic reason explaining why an SGPR holds `Unknown`, `Unwritten`,
    /// `RawTableDesc`, `DivergentDesc`, or `CbvDword` when consumed as a descriptor (`#663`).
    pub(super) unknown_reasons: [UnresolvedReason; TRACKED_SGPR_COUNT],
    /// `true` once a non-vertex shader executes `s_swappc_b64` or `s_call_b64` along a reaching
    /// path, allowing unwritten/unknown descriptor SGPRs to report `shader_call_clobber`.
    pub(super) has_seen_shader_call: bool,
    /// `true` when `EXEC` has been narrowed or inverted along a reaching path (`v_cmpx_*`,
    /// `s_*_saveexec_*`, `s_and*_b{32,64} exec*`, `s_andn2_b{32,64} exec*`, etc.) and has not
    /// been provably restored to the full wave mask (`-1` or an unmodified saved full mask).
    /// While `true`, `v_mov_b32` writes only active lanes and must join with the prior VGPR
    /// origin instead of overwriting per-lane `Unknown` with `ConstImmediate`.
    pub(super) exec_narrowed: bool,
    /// Bitmask of tracked SGPRs (`0..=MAX_TRACKED_SGPR`) provably holding an unmodified copy of
    /// the full (unnarrowed) wave `EXEC` mask (captured via `s_mov_b{32,64} s, exec` or
    /// `s_*_saveexec_b{32,64}` while `!exec_narrowed`).
    pub(super) full_exec_save_sgprs: u128,
}

impl OriginState {
    #[inline]
    pub(super) fn sgpr_origin(&self, reg: u8) -> SgprOrigin {
        self.origins
            .get(usize::from(reg))
            .copied()
            .unwrap_or(SgprOrigin::Unknown)
    }

    #[inline]
    pub(super) fn sgpr_reason(&self, reg: u8) -> UnresolvedReason {
        self.unknown_reasons
            .get(usize::from(reg))
            .copied()
            .unwrap_or(UnresolvedReason::SystemOrUnmappedSgpr)
    }

    #[inline]
    pub(super) fn set_sgpr_reason(&mut self, reg: u8, reason: UnresolvedReason) {
        if let Some(slot) = self.unknown_reasons.get_mut(usize::from(reg)) {
            *slot = reason;
        }
    }

    #[inline]
    pub(super) fn set_sgpr_origin(&mut self, reg: u8, origin: SgprOrigin) {
        if let Some(slot) = self.origins.get_mut(usize::from(reg)) {
            *slot = origin;
        }
        if reg <= MAX_TRACKED_SGPR {
            self.full_exec_save_sgprs &= !(1u128 << reg);
        }
        if let Some(b) = self.bounded_sgprs.get_mut(usize::from(reg)) {
            *b = 0;
        }
        if let Some((mr, ir, _)) = self.last_scc_mask_bound
            && (reg == mr || reg == mr.saturating_add(1) || reg == ir)
        {
            self.last_scc_mask_bound = None;
        }
        if let Some((ir, _)) = self.last_exec_bound
            && reg == ir
        {
            self.last_exec_bound = None;
        }
        if !matches!(
            origin,
            SgprOrigin::Unknown
                | SgprOrigin::Unwritten
                | SgprOrigin::ExeczScratch
                | SgprOrigin::RawTableDesc { .. }
                | SgprOrigin::DivergentDesc { .. }
                | SgprOrigin::CbvDword { .. }
                | SgprOrigin::Cbv2Dword { .. }
                | SgprOrigin::ExeczCbvDword { .. }
                | SgprOrigin::ExeczCbv2Dword { .. }
                | SgprOrigin::BoundedCbvDword { .. }
        ) {
            self.set_sgpr_reason(reg, UnresolvedReason::UnwrittenSgpr);
        }
    }

    #[inline]
    pub(super) fn set_sgpr_origin_with_reason(
        &mut self,
        reg: u8,
        origin: SgprOrigin,
        reason: UnresolvedReason,
    ) {
        self.set_sgpr_origin(reg, origin);
        if matches!(
            origin,
            SgprOrigin::Unknown
                | SgprOrigin::Unwritten
                | SgprOrigin::ExeczScratch
                | SgprOrigin::RawTableDesc { .. }
                | SgprOrigin::DivergentDesc { .. }
                | SgprOrigin::CbvDword { .. }
                | SgprOrigin::Cbv2Dword { .. }
                | SgprOrigin::ExeczCbvDword { .. }
                | SgprOrigin::ExeczCbv2Dword { .. }
                | SgprOrigin::BoundedCbvDword { .. }
        ) {
            self.set_sgpr_reason(reg, reason);
        }
    }

    #[inline]
    pub(super) fn sgpr_bound(&self, reg: u8) -> u8 {
        self.bounded_sgprs.get(usize::from(reg)).copied().unwrap_or(0)
    }

    #[inline]
    pub(super) fn is_full_exec_save(&self, reg: u8) -> bool {
        reg <= MAX_TRACKED_SGPR && ((self.full_exec_save_sgprs >> reg) & 1) != 0
    }

    #[inline]
    pub(super) fn set_full_exec_save(&mut self, reg: u8, is_full: bool) {
        if reg <= MAX_TRACKED_SGPR {
            if is_full {
                self.full_exec_save_sgprs |= 1u128 << reg;
            } else {
                self.full_exec_save_sgprs &= !(1u128 << reg);
            }
        }
    }

    #[inline]
    pub(super) fn set_sgpr_bound(&mut self, reg: u8, max_elems: u8) {
        if let Some(b) = self.bounded_sgprs.get_mut(usize::from(reg)) {
            *b = max_elems;
        }
    }

    #[inline]
    pub(super) fn vgpr_origin(&self, reg: u8) -> SgprOrigin {
        self.vgpr_uniform_origins
            .get(usize::from(reg))
            .copied()
            .unwrap_or(SgprOrigin::Unknown)
    }

    #[inline]
    pub(super) fn set_vgpr_origin(&mut self, reg: u8, origin: SgprOrigin) {
        let idx = usize::from(reg);
        if let Some(slot) = self.vgpr_uniform_origins.get_mut(idx) {
            *slot = origin;
            let bit = 1u64 << (idx & 63);
            if origin == SgprOrigin::Unwritten {
                self.vgpr_present_mask[idx >> 6] &= !bit;
            } else {
                self.vgpr_present_mask[idx >> 6] |= bit;
            }
        }
    }

    pub(super) fn initial(
        stage: ShaderStage,
        is_mesh: bool,
        unreferenced_user_sgprs: &[bool; MAX_USER_DATA_SGPR_LIMIT],
    ) -> Self {
        let mut origins = [SgprOrigin::Unwritten; TRACKED_SGPR_COUNT];
        // Seed console ABI initial SGPR origins:
        //   Mesh (lowered to compute):
        //             NGG/mesh system SGPRs in s0..s15, user data starts at s16..s47 (up to 32
        //             GFX10.3 SPI_SHADER_USER_DATA_GS_0..31 dwords, matching
        //             `runtime/gpu/stage_reflection.h` `kMeshUserDataBase = 16`).
        //   Graphics (vertex / fragment):
        //             system SGPRs in s0..s7 (vertex hardware VB table ptr in s[0:1]),
        //             user data starts at s8..s31; scratch SGPRs s32..s105 & vcc start Unwritten.
        //   Compute:  system SGPRs in s0..s3, user data starts at s4..s31; s32..s105 & vcc Unwritten.
        // Any register in user_base..user_limit that is not live-on-entry (never read, or
        // unconditionally written before any read along every path from entry) stays Unwritten so
        // CFG merges across guarded descriptor loads do not lose provenance.
        let user_base = initial_user_sgpr_base(stage, is_mesh);
        let user_limit = initial_user_sgpr_limit(is_mesh);
        let mut unknown_reasons = [UnresolvedReason::UnwrittenSgpr; TRACKED_SGPR_COUNT];
        for (idx, slot) in origins.iter_mut().enumerate().take(user_base) {
            *slot = SgprOrigin::Unknown;
            unknown_reasons[idx] = UnresolvedReason::SystemOrUnmappedSgpr;
        }
        if stage == ShaderStage::Vertex {
            origins[0] = SgprOrigin::VbTablePtr { byte_offset: 0 };
            unknown_reasons[0] = UnresolvedReason::UnwrittenSgpr;
        }
        for (sgpr, slot) in origins.iter_mut().enumerate().take(user_limit).skip(user_base) {
            if !unreferenced_user_sgprs[sgpr] {
                *slot = SgprOrigin::UserTable {
                    user_sgpr: sgpr as u32,
                    byte_offset: 0,
                };
            }
        }
        Self {
            origins,
            lane_origins: BTreeMap::new(),
            vgpr_uniform_origins: [SgprOrigin::Unwritten; 256],
            vgpr_present_mask: [0; 4],
            bounded_sgprs: [0; TRACKED_SGPR_COUNT],
            last_scc_bound: None,
            last_scc_mask_bound: None,
            last_exec_bound: None,
            pending_xor: None,
            pending_xor_pair: None,
            last_carry_lo_reg: None,
            m0_const: None,
            unknown_reasons,
            has_seen_shader_call: false,
            exec_narrowed: false,
            full_exec_save_sgprs: 0,
        }
    }

    /// Monotonic CFG dataflow join. Returns `true` if `self` changed.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn join_from(
        &mut self,
        other: &Self,
        def_aliases: &mut BTreeMap<usize, BTreeSet<usize>>,
        divergent_def_aliases: &mut BTreeMap<usize, BTreeSet<usize>>,
    ) -> bool {
        self.join_from_with_pool(other, def_aliases, divergent_def_aliases, None)
    }

    /// Monotonic CFG dataflow join with optional [`Cbv2Pool`] for C7 shift-reuse joins.
    pub(super) fn join_from_with_pool(
        &mut self,
        other: &Self,
        def_aliases: &mut BTreeMap<usize, BTreeSet<usize>>,
        divergent_def_aliases: &mut BTreeMap<usize, BTreeSet<usize>>,
        mut cbv2_pool: Option<&mut Cbv2Pool>,
    ) -> bool {
        let mut changed = false;
        for idx in 0..TRACKED_SGPR_COUNT {
            let prev = self.origins[idx];
            let src = other.origins[idx];
            let prev_r = self.unknown_reasons[idx];
            let src_r = other.unknown_reasons[idx];
            if prev != src {
                let joined = join_cfg_origin_with_pool(
                    prev,
                    src,
                    Some(def_aliases),
                    Some(divergent_def_aliases),
                    cbv2_pool.as_deref_mut(),
                );
                let next_reason = if prev == SgprOrigin::Unwritten {
                    src_r
                } else if src == SgprOrigin::Unwritten {
                    prev_r
                } else if matches!(joined, SgprOrigin::DivergentDesc { .. })
                    || (joined == SgprOrigin::Unknown
                        && !matches!(prev, SgprOrigin::Unknown | SgprOrigin::ExeczScratch)
                        && !matches!(src, SgprOrigin::Unknown | SgprOrigin::ExeczScratch))
                {
                    join_unresolved_reason(
                        join_unresolved_reason(prev_r, src_r),
                        UnresolvedReason::CfgJoinConflict,
                    )
                } else {
                    join_unresolved_reason(prev_r, src_r)
                };
                if joined != prev {
                    self.origins[idx] = joined;
                    changed = true;
                }
                if next_reason != prev_r {
                    self.unknown_reasons[idx] = next_reason;
                    changed = true;
                }
            } else if prev_r != src_r {
                let next_reason = join_unresolved_reason(prev_r, src_r);
                if next_reason != prev_r {
                    self.unknown_reasons[idx] = next_reason;
                    changed = true;
                }
            }
        }
        // Process `lane_origins` BEFORE updating `self.vgpr_uniform_origins` so we can read
        // `self`'s pre-join uniform VGPR origins directly without copying the 256-entry array.
        if !self.lane_origins.is_empty() || !other.lane_origins.is_empty() {
            if !self.lane_origins.is_empty() {
                self.lane_origins.retain(|&k, dst| {
                    let src = other
                        .lane_origins
                        .get(&k)
                        .copied()
                        .unwrap_or_else(|| other.vgpr_origin(k.0));
                    let joined = if *dst == src {
                        *dst
                    } else {
                        join_cfg_origin_with_pool(
                            *dst,
                            src,
                            Some(def_aliases),
                            Some(divergent_def_aliases),
                            cbv2_pool.as_deref_mut(),
                        )
                    };
                    if matches!(joined, SgprOrigin::Unknown | SgprOrigin::Unwritten) {
                        changed = true;
                        false
                    } else {
                        if joined != *dst {
                            *dst = joined;
                            changed = true;
                        }
                        true
                    }
                });
            }
            for (&k, &src) in &other.lane_origins {
                if !self.lane_origins.contains_key(&k) {
                    let self_default = self
                        .vgpr_uniform_origins
                        .get(usize::from(k.0))
                        .copied()
                        .unwrap_or(SgprOrigin::Unknown);
                    let joined = if self_default == src {
                        self_default
                    } else {
                        join_cfg_origin_with_pool(
                            self_default,
                            src,
                            Some(def_aliases),
                            Some(divergent_def_aliases),
                            cbv2_pool.as_deref_mut(),
                        )
                    };
                    if !matches!(joined, SgprOrigin::Unknown | SgprOrigin::Unwritten) {
                        self.lane_origins.insert(k, joined);
                        changed = true;
                    }
                }
            }
        }
        for w in 0..4 {
            let mut active_bits = self.vgpr_present_mask[w] | other.vgpr_present_mask[w];
            while active_bits != 0 {
                let bit_idx = active_bits.trailing_zeros() as usize;
                active_bits &= active_bits - 1;
                let idx = (w << 6) | bit_idx;
                let dst = &mut self.vgpr_uniform_origins[idx];
                let src = other.vgpr_uniform_origins[idx];
                if *dst != src {
                    let joined = match (*dst, src) {
                        // Never preserve a per-lane shift across an `s_cbranch_execz` VGPR merge
                        // (e.g. `v_lshlrev_b32 v8, 2, v8` inside a guarded block leaking `shift=2`
                        // into a downstream `s_lshl_b32 << 5` -> `stride=128 > 64`).
                        (
                            SgprOrigin::ExeczScratch,
                            SgprOrigin::ScaledLaneIndex(_)
                            | SgprOrigin::ScaledLaneIndexWithCbv2 { .. },
                        )
                        | (
                            SgprOrigin::ScaledLaneIndex(_)
                            | SgprOrigin::ScaledLaneIndexWithCbv2 { .. },
                            SgprOrigin::ExeczScratch,
                        ) => SgprOrigin::Unknown,
                        _ => join_cfg_origin_with_pool(
                            *dst,
                            src,
                            Some(def_aliases),
                            Some(divergent_def_aliases),
                            cbv2_pool.as_deref_mut(),
                        ),
                    };
                    if joined != *dst {
                        *dst = joined;
                        if joined != SgprOrigin::Unwritten {
                            self.vgpr_present_mask[w] |= 1u64 << bit_idx;
                        } else {
                            self.vgpr_present_mask[w] &= !(1u64 << bit_idx);
                        }
                        changed = true;
                    }
                }
            }
        }
        for (dst_b, &src_b) in self
            .bounded_sgprs
            .iter_mut()
            .zip(other.bounded_sgprs.iter())
        {
            let joined = if *dst_b == 0 || src_b == 0 {
                0
            } else {
                (*dst_b).max(src_b)
            };
            if joined != *dst_b {
                *dst_b = joined;
                changed = true;
            }
        }
        if self.last_scc_bound != other.last_scc_bound && self.last_scc_bound.is_some() {
            self.last_scc_bound = None;
            changed = true;
        }
        if self.last_scc_mask_bound != other.last_scc_mask_bound
            && self.last_scc_mask_bound.is_some()
        {
            self.last_scc_mask_bound = None;
            changed = true;
        }
        if self.last_exec_bound != other.last_exec_bound && self.last_exec_bound.is_some() {
            self.last_exec_bound = None;
            changed = true;
        }
        if self.pending_xor != other.pending_xor && self.pending_xor.is_some() {
            self.pending_xor = None;
            changed = true;
        }
        if self.pending_xor_pair != other.pending_xor_pair && self.pending_xor_pair.is_some() {
            self.pending_xor_pair = None;
            changed = true;
        }
        if self.last_carry_lo_reg != other.last_carry_lo_reg && self.last_carry_lo_reg.is_some() {
            self.last_carry_lo_reg = None;
            changed = true;
        }
        if self.m0_const != other.m0_const && self.m0_const.is_some() {
            self.m0_const = None;
            changed = true;
        }
        if !self.has_seen_shader_call && other.has_seen_shader_call {
            self.has_seen_shader_call = true;
            changed = true;
        }
        if !self.exec_narrowed && other.exec_narrowed {
            self.exec_narrowed = true;
            changed = true;
        }
        let next_full_exec = self.full_exec_save_sgprs & other.full_exec_save_sgprs;
        if next_full_exec != self.full_exec_save_sgprs {
            self.full_exec_save_sgprs = next_full_exec;
            changed = true;
        }
        changed
    }
}

pub(super) struct BufferLoadUse {
    pub(super) inst_idx: usize,
    pub(super) def_inst_idx: usize,
    pub(super) cbv_key: Option<CbvKey>,
    pub(super) source: Option<WgslBindingSource>,
}

pub(super) struct CbvPtrLoad {
    pub(super) inst_idx: usize,
    pub(super) ptr_def: usize,
    pub(super) cbv_key: CbvKey,
    pub(super) source: WgslBindingSource,
}

pub(super) struct DirectRootCbvLoad {
    pub(super) inst_idx: usize,
    pub(super) user_sgpr: u32,
    /// `true` when `sbase` high word is a `ConstImmediate` (32-bit descriptor-table pointer
    /// idiom `s_mov_b32 s_hi, 0`) rather than `UserTable(user_sgpr + 1)` (64-bit Root VA).
    pub(super) is_32bit_table_ptr: bool,
    /// Constant total byte offset (`ptr_byte_offset + offset + const_soffset`) for `s_load_dword*`.
    pub(super) const_byte_offset: Option<i32>,
    /// Explicit SALU pointer offset (`UserTable.byte_offset`).
    pub(super) ptr_byte_offset: i32,
    /// Loaded dword count for `s_load_dword*` (`0` for `s_buffer_load_*`).
    pub(super) load_dwords: u8,
}

#[derive(Default)]
pub(super) struct AnalysisCollector {
    pub(super) out: DescriptorAnalysis,
    pub(super) tainted_defs: BTreeSet<usize>,
    pub(super) def_parents: BTreeMap<usize, usize>,
    pub(super) def_aliases: BTreeMap<usize, BTreeSet<usize>>,
    pub(super) divergent_def_aliases: BTreeMap<usize, BTreeSet<usize>>,
    pub(super) direct_descriptor_defs: BTreeSet<usize>,
    pub(super) raw_descriptor_defs: BTreeSet<usize>,
    pub(super) divergent_descriptor_defs: BTreeSet<usize>,
    pub(super) buffer_load_uses: Vec<BufferLoadUse>,
    pub(super) cbv_ptr_loads: Vec<CbvPtrLoad>,
    pub(super) direct_root_cbvs: Vec<DirectRootCbvLoad>,
    pub(super) next_static_sampler_index: u32,
    pub(super) static_sampler_by_def: BTreeMap<usize, u32>,
    pub(super) two_way_choice_ids: BTreeMap<(u32, [u32; 2], [usize; 2]), usize>,
    pub(super) bounded_choice_ids: BTreeMap<(usize, u8, bool), usize>,
    pub(super) c5_choice_ids: BTreeMap<usize, usize>,
}

impl AnalysisCollector {
    pub(super) fn alloc_two_way_choice(
        &mut self,
        user_sgpr: u32,
        offsets: [u32; 2],
        def_insts: [usize; 2],
    ) -> usize {
        let key = (user_sgpr, offsets, def_insts);
        if let Some(&id) = self.two_way_choice_ids.get(&key) {
            return id;
        }
        let id = self.out.choice_count;
        self.out.choice_count += 1;
        self.two_way_choice_ids.insert(key, id);
        self.direct_descriptor_defs.insert(def_insts[0]);
        self.direct_descriptor_defs.insert(def_insts[1]);
        for (arm, root_def) in [(0u32, def_insts[0]), (1u32, def_insts[1])] {
            let write = (id, ChoiceWrite::Const(arm));
            if !self.def_aliases.contains_key(&root_def) {
                let entry = self.out.choice_def_writes.entry(root_def).or_default();
                if !entry.contains(&write) {
                    entry.push(write);
                }
                continue;
            }
            let mut visited = BTreeSet::new();
            let mut stack = vec![root_def];
            while let Some(d) = stack.pop() {
                if !visited.insert(d) {
                    continue;
                }
                let entry = self.out.choice_def_writes.entry(d).or_default();
                if !entry.contains(&write) {
                    entry.push(write);
                }
                if let Some(aliases) = self.def_aliases.get(&d) {
                    for &a in aliases {
                        if !visited.contains(&a) {
                            stack.push(a);
                        }
                    }
                }
            }
        }
        id
    }

    pub(super) fn alloc_bounded_choice(
        &mut self,
        load_inst_idx: usize,
        idx_sgpr: u8,
        idx_shifted_by_2: bool,
    ) -> usize {
        let key = (load_inst_idx, idx_sgpr, idx_shifted_by_2);
        if let Some(&id) = self.bounded_choice_ids.get(&key) {
            return id;
        }
        let id = self.out.choice_count;
        self.out.choice_count += 1;
        self.bounded_choice_ids.insert(key, id);
        if idx_shifted_by_2 {
            self.out.bounded_choice_shifted_by_2.insert(id);
        }
        let entry = self.out.choice_def_writes.entry(load_inst_idx).or_default();
        let write = (id, ChoiceWrite::CopySgpr(idx_sgpr));
        if !entry.contains(&write) {
            entry.push(write);
        }
        id
    }

    /// Allocate (or reuse) a 2-way selector local driven by `s_cselect_b32`'s `scc` at
    /// `select_inst_idx` (C5), suppressing `def_inst_idx`'s descriptor load.
    pub(super) fn alloc_c5_choice(&mut self, select_inst_idx: usize, def_inst_idx: usize) -> usize {
        self.direct_descriptor_defs.insert(def_inst_idx);
        if let Some(&id) = self.c5_choice_ids.get(&select_inst_idx) {
            return id;
        }
        let id = self.out.choice_count;
        self.out.choice_count += 1;
        self.c5_choice_ids.insert(select_inst_idx, id);
        let entry = self
            .out
            .choice_def_writes
            .entry(select_inst_idx)
            .or_default();
        let write = (id, ChoiceWrite::SelectFromScc);
        if !entry.contains(&write) {
            entry.push(write);
        }
        id
    }
}

pub(super) fn decode_inline_u32_src(src: u16, literal: Option<u32>) -> Option<i32> {
    if src == 255 {
        literal.map(|v| v as i32)
    } else if (128..=192).contains(&src) {
        Some((src - 128) as i32)
    } else if (193..=208).contains(&src) {
        Some(-(src as i32 - 192))
    } else {
        None
    }
}

/// Exact IEEE-754 `f32` bit pattern for GFX10.3 inline float constants (`240..=248`).
pub(super) fn decode_inline_float_u32(src: u16) -> Option<u32> {
    match src {
        240 => Some(0.5f32.to_bits()),
        241 => Some((-0.5f32).to_bits()),
        242 => Some(1.0f32.to_bits()),
        243 => Some((-1.0f32).to_bits()),
        244 => Some(2.0f32.to_bits()),
        245 => Some((-2.0f32).to_bits()),
        246 => Some(4.0f32.to_bits()),
        247 => Some((-4.0f32).to_bits()),
        248 => Some(0x3E22_F983), // 1 / (2 * pi)
        _ => None,
    }
}

/// Exact IEEE-754 `f64` bit pattern for GFX10.3 64-bit inline float constants (`240..=248`).
pub(super) fn decode_inline_float_u64(src: u16) -> Option<u64> {
    match src {
        240 => Some(0.5f64.to_bits()),
        241 => Some((-0.5f64).to_bits()),
        242 => Some(1.0f64.to_bits()),
        243 => Some((-1.0f64).to_bits()),
        244 => Some(2.0f64.to_bits()),
        245 => Some((-2.0f64).to_bits()),
        246 => Some(4.0f64.to_bits()),
        247 => Some((-4.0f64).to_bits()),
        248 => Some(0x3FC4_5F30_6DC9_C883), // 1 / (2 * pi) in IEEE-754 binary64
        _ => None,
    }
}

/// Decode a static wave lane index (`0..=63`) from `v_readlane_b32` / `v_writelane_b32` `src1`.
/// Returns `None` when `src1` is a dynamic register (SGPR, `m0`, etc.).
pub(super) fn decode_const_lane_index(src1: u16, literal: Option<u32>) -> Option<u8> {
    decode_inline_u32_src(src1, literal).map(|v| (v as u32 & 63) as u8)
}

#[inline]
pub(super) fn origin_at(origins: &[SgprOrigin; TRACKED_SGPR_COUNT], idx: usize) -> SgprOrigin {
    origins.get(idx).copied().unwrap_or(SgprOrigin::Unknown)
}

pub(super) fn resolve_const_u32(
    src: u8,
    literal: Option<u32>,
    origins: &[SgprOrigin; TRACKED_SGPR_COUNT],
) -> Option<u32> {
    if let Some(v) = decode_inline_u32_src(u16::from(src), literal) {
        Some(v as u32)
    } else if let Some(bits) = decode_inline_float_u32(u16::from(src)) {
        Some(bits)
    } else if src <= MAX_TRACKED_SGPR
        && let SgprOrigin::ConstImmediate { value: Some(v), .. } =
            origin_at(origins, usize::from(src))
    {
        Some(v)
    } else {
        None
    }
}

pub(super) fn resolve_const_lane_index(
    src1: u16,
    literal: Option<u32>,
    origins: &[SgprOrigin; TRACKED_SGPR_COUNT],
    m0_const: Option<u32>,
) -> Option<u8> {
    if let Some(lane) = decode_const_lane_index(src1, literal) {
        Some(lane)
    } else if src1 == 124 {
        m0_const.map(|v| (v & 63) as u8)
    } else if src1 <= u16::from(MAX_TRACKED_SGPR)
        && let SgprOrigin::ConstImmediate { value: Some(v), .. } =
            origin_at(origins, usize::from(src1))
    {
        Some((v & 63) as u8)
    } else {
        None
    }
}

pub(super) fn is_const_src(src: u8, origins: &[SgprOrigin; TRACKED_SGPR_COUNT]) -> bool {
    src >= 128
        || (src <= MAX_TRACKED_SGPR
            && matches!(
                origin_at(origins, usize::from(src)),
                SgprOrigin::ConstImmediate { .. }
            ))
}

pub(super) fn normalize_read_origin(o: SgprOrigin) -> SgprOrigin {
    if o == SgprOrigin::Unwritten {
        SgprOrigin::Unknown
    } else {
        o
    }
}

pub(super) fn record_def_alias(
    def_aliases: Option<&mut BTreeMap<usize, BTreeSet<usize>>>,
    d1: usize,
    d2: usize,
) {
    if d1 != d2
        && let Some(aliases) = def_aliases
    {
        aliases.entry(d1.min(d2)).or_default().insert(d1.max(d2));
    }
}

pub(super) fn resolve_src_origin_u8(
    src: u8,
    literal: Option<u32>,
    inst_idx: usize,
    origins: &[SgprOrigin; TRACKED_SGPR_COUNT],
) -> SgprOrigin {
    if src <= MAX_TRACKED_SGPR {
        normalize_read_origin(origin_at(origins, usize::from(src)))
    } else if let Some(v) = decode_inline_u32_src(u16::from(src), literal) {
        SgprOrigin::ConstImmediate {
            def_inst_idx: inst_idx,
            value: Some(v as u32),
        }
    } else if let Some(bits) = decode_inline_float_u32(u16::from(src)) {
        SgprOrigin::ConstImmediate {
            def_inst_idx: inst_idx,
            value: Some(bits),
        }
    } else if src >= 128 {
        SgprOrigin::ConstImmediate {
            def_inst_idx: inst_idx,
            value: None,
        }
    } else {
        SgprOrigin::Unknown
    }
}

pub(super) fn resolve_src_pair_origins(
    src: u8,
    literal: Option<u32>,
    inst_idx: usize,
    origins: &[SgprOrigin; TRACKED_SGPR_COUNT],
) -> (SgprOrigin, SgprOrigin) {
    if src <= MAX_TRACKED_SGPR {
        let lo = normalize_read_origin(origin_at(origins, usize::from(src)));
        let hi = if let Some(hi_reg) = checked_tracked_sgpr_reg(src, 1) {
            normalize_read_origin(origin_at(origins, usize::from(hi_reg)))
        } else {
            SgprOrigin::Unknown
        };
        (lo, hi)
    } else if let Some(v) = decode_inline_u32_src(u16::from(src), literal) {
        let hi_val = if src == 0xFF {
            0
        } else if v < 0 {
            u32::MAX
        } else {
            0
        };
        (
            SgprOrigin::ConstImmediate {
                def_inst_idx: inst_idx,
                value: Some(v as u32),
            },
            SgprOrigin::ConstImmediate {
                def_inst_idx: inst_idx,
                value: Some(hi_val),
            },
        )
    } else if let Some(bits) = decode_inline_float_u64(u16::from(src)) {
        (
            SgprOrigin::ConstImmediate {
                def_inst_idx: inst_idx,
                value: Some(bits as u32),
            },
            SgprOrigin::ConstImmediate {
                def_inst_idx: inst_idx,
                value: Some((bits >> 32) as u32),
            },
        )
    } else if src >= 128 {
        let c = SgprOrigin::ConstImmediate {
            def_inst_idx: inst_idx,
            value: None,
        };
        (c, c)
    } else {
        (SgprOrigin::Unknown, SgprOrigin::Unknown)
    }
}

/// Extract all 4 statically known GFX10 S# descriptor dwords from `s[samp_sgpr .. samp_sgpr+3]`
/// when every register in the quad holds `ConstImmediate { value: Some(d), .. }`.
pub(super) fn resolve_inline_sampler_sdwords(
    origins: &[SgprOrigin; TRACKED_SGPR_COUNT],
    samp_sgpr: u8,
) -> Option<[u32; 4]> {
    let base = usize::from(samp_sgpr);
    let mut sdwords = [0u32; 4];
    for (i, slot) in sdwords.iter_mut().enumerate() {
        let idx = base.checked_add(i)?;
        match origins.get(idx).copied()? {
            SgprOrigin::ConstImmediate { value: Some(v), .. } => *slot = v,
            _ => return None,
        }
    }
    Some(sdwords)
}

pub(super) fn is_known_descriptor_or_table(o: SgprOrigin) -> bool {
    matches!(
        o,
        SgprOrigin::VbTablePtr { .. }
            | SgprOrigin::UserTable { .. }
            | SgprOrigin::MaskedUserSgpr { .. }
            | SgprOrigin::PcRelative { .. }
            | SgprOrigin::IndexedCbvPtr { .. }
            | SgprOrigin::Cbv2ByteOffset { .. }
            | SgprOrigin::Cbv2Ptr { .. }
            | SgprOrigin::ScaledUserSgpr { .. }
            | SgprOrigin::DynamicHeapPtr(_)
            | SgprOrigin::CbvDword { .. }
            | SgprOrigin::Cbv2Dword { .. }
            | SgprOrigin::ScaledCbvDword(_)
            | SgprOrigin::ScaledCbv2Dword { .. }
            | SgprOrigin::CbvIndexedHeapPtr(_)
            | SgprOrigin::Cbv2IndexedHeapPtr { .. }
            | SgprOrigin::LaneIndex { .. }
            | SgprOrigin::LaneIndexWithCbv2 { .. }
            | SgprOrigin::ScaledLaneIndex(_)
            | SgprOrigin::ScaledLaneIndexWithCbv2 { .. }
            | SgprOrigin::LaneIndexedHeapPtr(_)
            | SgprOrigin::LaneIndexedHeapPtrWithCbv2 { .. }
            | SgprOrigin::TableDesc { .. }
            | SgprOrigin::TableDescChoice { .. }
            | SgprOrigin::CbvDwordChoice { .. }
            | SgprOrigin::ScaledCbvDwordChoice { .. }
            | SgprOrigin::CbvIndexedHeapPtrChoice { .. }
            | SgprOrigin::CbvIndexedHeapDescChoice { .. }
            | SgprOrigin::RightShiftedPtr { .. }
            | SgprOrigin::BoundedCbvIndexedHeapPtr { .. }
            | SgprOrigin::BoundedCbvIndexedHeapDesc { .. }
            | SgprOrigin::DynamicHeapDesc { .. }
            | SgprOrigin::CbvIndexedHeapDesc { .. }
            | SgprOrigin::Cbv2IndexedHeapDesc { .. }
            | SgprOrigin::LaneIndexedHeapDesc { .. }
            | SgprOrigin::LaneIndexedHeapDescWithCbv2 { .. }
            | SgprOrigin::VbDesc { .. }
            | SgprOrigin::RawTableDesc { .. }
            | SgprOrigin::PatchedDescWord { .. }
            | SgprOrigin::DivergentDesc { .. }
    )
}

/// Extract reaching `s_load_dword*` descriptor-definition instruction index(es) carried by an
/// `SgprOrigin`. Excludes non-SMEM origins (such as `ConstImmediate` and synthesized
/// `PatchedDescBase::RootDescriptor` SALU words).
pub(super) fn loaded_desc_defs(origin: SgprOrigin) -> Option<(usize, Option<usize>)> {
    match origin {
        SgprOrigin::TableDesc { def_inst_idx, .. }
        | SgprOrigin::DynamicHeapDesc { def_inst_idx, .. }
        | SgprOrigin::CbvIndexedHeapDesc { def_inst_idx, .. }
        | SgprOrigin::Cbv2IndexedHeapDesc { def_inst_idx, .. }
        | SgprOrigin::LaneIndexedHeapDesc { def_inst_idx, .. }
        | SgprOrigin::LaneIndexedHeapDescWithCbv2 { def_inst_idx, .. }
        | SgprOrigin::BoundedCbvIndexedHeapDesc { def_inst_idx, .. }
        | SgprOrigin::CbvIndexedHeapDescChoice { def_inst_idx, .. }
        | SgprOrigin::RawTableDesc { def_inst_idx, .. }
        | SgprOrigin::VbDesc { def_inst_idx, .. }
        | SgprOrigin::DivergentDesc { def_inst_idx } => Some((def_inst_idx, None)),
        SgprOrigin::TableDescChoice { def_insts, .. } => Some((def_insts[0], Some(def_insts[1]))),
        SgprOrigin::PatchedDescWord {
            def_inst_idx,
            base,
        } if !matches!(base, PatchedDescBase::RootDescriptor { .. }) => Some((def_inst_idx, None)),
        _ => None,
    }
}

/// Collapse two non-unifiable origins while preserving any reaching descriptor-load `def_inst_idx`
/// values in `SgprOrigin::DivergentDesc` and linking them in `divergent_def_aliases`.
/// Returns `SgprOrigin::Unknown` when neither side carries a loaded descriptor def.
pub(super) fn merge_divergent_desc(
    a: SgprOrigin,
    b: SgprOrigin,
    mut divergent_def_aliases: Option<&mut BTreeMap<usize, BTreeSet<usize>>>,
) -> SgprOrigin {
    let mut min_def: Option<usize> = None;
    let mut add_def = |d: usize| {
        if let Some(cur) = min_def {
            record_def_alias(divergent_def_aliases.as_deref_mut(), cur, d);
            min_def = Some(cur.min(d));
        } else {
            min_def = Some(d);
        }
    };
    if let Some((d0, d1)) = loaded_desc_defs(a) {
        add_def(d0);
        if let Some(d) = d1 {
            add_def(d);
        }
    }
    if let Some((d0, d1)) = loaded_desc_defs(b) {
        add_def(d0);
        if let Some(d) = d1 {
            add_def(d);
        }
    }
    match min_def {
        Some(def_inst_idx) => SgprOrigin::DivergentDesc { def_inst_idx },
        None => SgprOrigin::Unknown,
    }
}

pub(super) fn patched_desc_word_of(origin: SgprOrigin) -> Option<(usize, PatchedDescBase)> {
    match origin {
        SgprOrigin::TableDesc {
            def_inst_idx,
            user_sgpr,
            table_byte_offset,
            ..
        } => Some((
            def_inst_idx,
            PatchedDescBase::Table {
                user_sgpr,
                table_byte_offset,
            },
        )),
        SgprOrigin::DynamicHeapDesc {
            def_inst_idx,
            origin,
        } => Some((def_inst_idx, PatchedDescBase::DynamicHeap(origin))),
        SgprOrigin::CbvIndexedHeapDesc {
            def_inst_idx,
            origin,
            ..
        } => Some((def_inst_idx, PatchedDescBase::CbvIndexedHeap(origin))),
        SgprOrigin::Cbv2IndexedHeapDesc { def_inst_idx, id } => {
            Some((def_inst_idx, PatchedDescBase::Cbv2IndexedHeap(id)))
        }
        SgprOrigin::LaneIndexedHeapDesc {
            def_inst_idx,
            origin,
        } => Some((def_inst_idx, PatchedDescBase::LaneIndexedHeap(origin))),
        SgprOrigin::LaneIndexedHeapDescWithCbv2 { def_inst_idx, id } => {
            Some((def_inst_idx, PatchedDescBase::LaneIndexedHeapWithCbv2(id)))
        }
        SgprOrigin::VbDesc {
            def_inst_idx,
            vb_slot,
        } => Some((def_inst_idx, PatchedDescBase::Vb { vb_slot })),
        SgprOrigin::PatchedDescWord { def_inst_idx, base } => Some((def_inst_idx, base)),
        _ => None,
    }
}

#[inline]
pub(super) fn lane_bound_from_upper_inclusive(upper_inclusive: u32) -> u32 {
    if upper_inclusive < MAX_LANE_INDEXED_WINDOW {
        upper_inclusive + 1
    } else {
        MAX_LANE_INDEXED_WINDOW
    }
}

#[inline]
pub(super) fn tighten_lane_max_count(prev: Option<u32>, bound: u32) -> u32 {
    let clamped = bound.clamp(1, MAX_LANE_INDEXED_WINDOW);
    prev.map_or(clamped, |p| p.min(clamped).clamp(1, MAX_LANE_INDEXED_WINDOW))
}

#[inline]
pub(super) fn finalize_lane_max_count(max_count: Option<u32>) -> u32 {
    max_count
        .unwrap_or(DEFAULT_LANE_INDEXED_WINDOW)
        .clamp(1, MAX_LANE_INDEXED_WINDOW)
}

pub(super) fn cbv_dword_from_origin(origin: SgprOrigin) -> Option<CbvDwordSource> {
    match origin {
        SgprOrigin::CbvDword {
            cbv,
            byte_offset,
            bit_offset,
            mask,
            index_offset,
        } if byte_offset.is_multiple_of(4) && bit_offset < 32 && mask != 0 => {
            Some(CbvDwordSource {
                cbv,
                byte_offset,
                bit_offset,
                mask,
                index_offset,
            })
        }
        SgprOrigin::TableDesc {
            cbv_dword: Some((cbv, byte_offset)),
            addr_offset: 0,
            ..
        } if byte_offset.is_multiple_of(4) => Some(CbvDwordSource {
            cbv,
            byte_offset,
            bit_offset: 0,
            mask: u32::MAX,
            index_offset: None,
        }),
        SgprOrigin::MaskedUserSgpr { user_sgpr, mask } if mask != 0 => Some(CbvDwordSource {
            cbv: CbvRefSource::RootConstants { user_sgpr },
            byte_offset: 0,
            bit_offset: 0,
            mask,
            index_offset: None,
        }),
        _ => None,
    }
}

/// Statically proven upper bitmask for an origin whose 32-bit value is bounded by `(x & mask) == x`,
/// or `None` when no tight non-full mask is known.
#[inline]
pub(super) fn origin_proven_bitmask(origin: SgprOrigin) -> Option<u32> {
    match origin {
        SgprOrigin::CbvDword { mask, .. } => Some(mask),
        SgprOrigin::MaskedUserSgpr { mask, .. } => Some(mask),
        SgprOrigin::LaneIndex {
            max_count: Some(m),
            window_base: None,
        } if m >= 1 => {
            let hi = m - 1;
            Some(if hi == 0 {
                0
            } else {
                u32::MAX >> hi.leading_zeros()
            })
        }
        SgprOrigin::ConstImmediate { value: Some(v), .. } => Some(v),
        _ => None,
    }
}

/// Returns `true` when `origin` is statically proven to have sign bit 0 (`(x as i32) >= 0`).
#[inline]
pub(super) fn is_proven_non_negative(origin: SgprOrigin) -> bool {
    match origin {
        SgprOrigin::CbvDword { mask, .. } | SgprOrigin::MaskedUserSgpr { mask, .. } => {
            (mask & 0x8000_0000) == 0
        }
        SgprOrigin::LaneIndex {
            max_count: Some(_),
            window_base: None,
        } => true,
        SgprOrigin::ConstImmediate { value: Some(v), .. } => (v as i32) >= 0,
        _ => false,
    }
}

pub(super) fn apply_min_const(origin: SgprOrigin, limit: u32, signed: bool) -> SgprOrigin {
    if signed && (limit as i32) < 0 {
        return SgprOrigin::Unknown;
    }
    if (!signed && limit == u32::MAX) || (signed && limit == i32::MAX as u32) {
        return origin;
    }
    match origin {
        SgprOrigin::LaneIndex {
            max_count,
            window_base: None,
        } => SgprOrigin::LaneIndex {
            max_count: Some(tighten_lane_max_count(
                max_count,
                lane_bound_from_upper_inclusive(limit),
            )),
            window_base: None,
        },
        SgprOrigin::LaneIndex {
            max_count,
            window_base: Some(wb),
        } => {
            if limit < MAX_LANE_INDEXED_WINDOW {
                SgprOrigin::LaneIndex {
                    max_count: Some(limit + 1),
                    window_base: None,
                }
            } else {
                SgprOrigin::LaneIndex {
                    max_count,
                    window_base: Some(wb),
                }
            }
        }
        SgprOrigin::CbvDword { mask, .. } | SgprOrigin::MaskedUserSgpr { mask, .. }
            if mask <= limit && (!signed || (mask & 0x8000_0000) == 0) =>
        {
            origin
        }
        _ => SgprOrigin::Unknown,
    }
}

pub(super) fn apply_max_const(origin: SgprOrigin, floor: u32, signed: bool) -> SgprOrigin {
    if !signed && floor == 0 {
        return normalize_read_origin(origin);
    }
    if signed && floor == i32::MIN as u32 {
        return normalize_read_origin(origin);
    }
    if signed && floor == 0 && is_proven_non_negative(origin) {
        return origin;
    }
    if floor == 0 && matches!(origin, SgprOrigin::LaneIndex { .. }) {
        return origin;
    }
    SgprOrigin::Unknown
}

pub(super) fn combine_add_lane_origins(a: SgprOrigin, b: SgprOrigin) -> Option<SgprOrigin> {
    match (a, b) {
        (
            SgprOrigin::LaneIndex {
                max_count: m0,
                window_base: w0,
            },
            SgprOrigin::LaneIndex {
                max_count: m1,
                window_base: w1,
            },
        ) if m0 == m1 && w0 == w1 => Some(SgprOrigin::ScaledLaneIndex(HeapOffset::new(
            LaneIndexedHeapSource {
                max_count: finalize_lane_max_count(m0),
                shift: 1,
                stride: 2,
                window_base: w0,
            },
        ))),
        (SgprOrigin::ScaledLaneIndex(h0), SgprOrigin::ScaledLaneIndex(h1))
            if h0.slot_byte_offset == 0
                && h1.slot_byte_offset == 0
                && h0.origin.max_count == h1.origin.max_count
                && h0.origin.window_base == h1.origin.window_base =>
        {
            let s0 = effective_heap_stride(h0.origin.stride, h0.origin.shift);
            let s1 = effective_heap_stride(h1.origin.stride, h1.origin.shift);
            s0.checked_add(s1).filter(|&st| st > 0).map(|new_stride| {
                let new_shift = if new_stride.is_power_of_two() {
                    new_stride.trailing_zeros()
                } else {
                    0
                };
                SgprOrigin::ScaledLaneIndex(HeapOffset::new(LaneIndexedHeapSource {
                    shift: new_shift,
                    stride: new_stride,
                    ..h0.origin
                }))
            })
        }
        (
            SgprOrigin::ScaledLaneIndex(h),
            SgprOrigin::LaneIndex {
                max_count,
                window_base,
            },
        )
        | (
            SgprOrigin::LaneIndex {
                max_count,
                window_base,
            },
            SgprOrigin::ScaledLaneIndex(h),
        ) if h.slot_byte_offset == 0
            && h.origin.window_base == window_base
            && h.origin.max_count == finalize_lane_max_count(max_count) =>
        {
            let s0 = effective_heap_stride(h.origin.stride, h.origin.shift);
            s0.checked_add(1).map(|new_stride| {
                let new_shift = if new_stride.is_power_of_two() {
                    new_stride.trailing_zeros()
                } else {
                    0
                };
                SgprOrigin::ScaledLaneIndex(HeapOffset::new(LaneIndexedHeapSource {
                    shift: new_shift,
                    stride: new_stride,
                    ..h.origin
                }))
            })
        }
        (
            SgprOrigin::LaneIndex {
                max_count,
                window_base: None,
            },
            other,
        )
        | (
            other,
            SgprOrigin::LaneIndex {
                max_count,
                window_base: None,
            },
        ) => {
            if let Some(wb) = cbv_dword_from_origin(other) {
                Some(SgprOrigin::LaneIndex {
                    max_count,
                    window_base: Some(wb),
                })
            } else if let SgprOrigin::UserTable {
                user_sgpr,
                byte_offset: 0,
            } = other
            {
                Some(SgprOrigin::LaneIndex {
                    max_count,
                    window_base: Some(CbvDwordSource {
                        cbv: CbvRefSource::RootConstants { user_sgpr },
                        byte_offset: 0,
                        bit_offset: 0,
                        mask: u32::MAX,
                        index_offset: None,
                    }),
                })
            } else {
                None
            }
        }
        (
            SgprOrigin::LaneIndex {
                max_count,
                window_base,
            },
            SgprOrigin::UserTable { byte_offset: 0, .. },
        )
        | (
            SgprOrigin::UserTable { byte_offset: 0, .. },
            SgprOrigin::LaneIndex {
                max_count,
                window_base,
            },
        ) => Some(SgprOrigin::LaneIndexedHeapPtr(HeapOffset::new(
            LaneIndexedHeapSource {
                max_count: finalize_lane_max_count(max_count),
                shift: 0,
                stride: 0,
                window_base,
            },
        ))),
        (SgprOrigin::ScaledLaneIndex(h), SgprOrigin::UserTable { byte_offset: 0, .. })
        | (SgprOrigin::UserTable { byte_offset: 0, .. }, SgprOrigin::ScaledLaneIndex(h)) => {
            Some(SgprOrigin::LaneIndexedHeapPtr(h))
        }
        (
            SgprOrigin::ScaledLaneIndex(h),
            SgprOrigin::Unknown | SgprOrigin::Unwritten | SgprOrigin::TableDesc { .. },
        )
        | (
            SgprOrigin::Unknown | SgprOrigin::Unwritten | SgprOrigin::TableDesc { .. },
            SgprOrigin::ScaledLaneIndex(h),
        ) if h.origin.shift > 0 || h.origin.stride > 1 => Some(SgprOrigin::LaneIndexedHeapPtr(h)),
        (SgprOrigin::ScaledLaneIndex(mut h), SgprOrigin::ScaledCbvDword(c))
        | (SgprOrigin::ScaledCbvDword(c), SgprOrigin::ScaledLaneIndex(mut h))
            if h.slot_byte_offset == 0
                && c.slot_byte_offset == 0
                && h.origin.window_base.is_none()
                && h.origin.shift == c.origin.shift
                && h.origin.stride == c.origin.stride
                && c.origin.byte_offset.is_multiple_of(4)
                && c.origin.bit_offset < 32
                && c.origin.mask != 0 =>
        {
            h.origin.window_base = Some(CbvDwordSource {
                cbv: c.origin.cbv,
                byte_offset: c.origin.byte_offset,
                bit_offset: c.origin.bit_offset,
                mask: c.origin.mask,
                index_offset: c.origin.index_offset,
            });
            Some(SgprOrigin::ScaledLaneIndex(h))
        }
        (
            SgprOrigin::ScaledLaneIndex(mut h),
            SgprOrigin::ScaledUserSgpr {
                user_sgpr,
                stride,
                shift,
                byte_offset: 0,
            },
        )
        | (
            SgprOrigin::ScaledUserSgpr {
                user_sgpr,
                stride,
                shift,
                byte_offset: 0,
            },
            SgprOrigin::ScaledLaneIndex(mut h),
        ) if h.slot_byte_offset == 0
            && h.origin.window_base.is_none()
            && h.origin.shift == shift
            && h.origin.stride == stride =>
        {
            h.origin.window_base = Some(CbvDwordSource {
                cbv: CbvRefSource::RootConstants { user_sgpr },
                byte_offset: 0,
                bit_offset: 0,
                mask: u32::MAX,
                index_offset: None,
            });
            Some(SgprOrigin::ScaledLaneIndex(h))
        }
        _ => None,
    }
}

pub(super) fn combine_sub_origins(a: SgprOrigin, b: SgprOrigin) -> Option<SgprOrigin> {
    match (a, b) {
        (
            SgprOrigin::ScaledUserSgpr {
                user_sgpr: u0,
                stride: s0,
                byte_offset: off0,
                ..
            },
            SgprOrigin::ScaledUserSgpr {
                user_sgpr: u1,
                stride: s1,
                byte_offset: off1,
                ..
            },
        ) if u0 == u1 && s0 > s1 && off0 >= off1 => Some(make_scaled_user_sgpr_with_offset(
            u0,
            s0 - s1,
            off0 - off1,
        )),
        (
            SgprOrigin::ScaledUserSgpr {
                user_sgpr: u0,
                stride: s0,
                byte_offset: off0,
                ..
            },
            SgprOrigin::UserTable {
                user_sgpr: u1,
                byte_offset: off1,
            },
        ) if u0 == u1 && s0 > 1 && off1 >= 0 && off0 >= off1 as u32 => Some(
            make_scaled_user_sgpr_with_offset(u0, s0 - 1, off0 - off1 as u32),
        ),
        _ => None,
    }
}

pub(super) fn combine_add_origins(a: SgprOrigin, b: SgprOrigin) -> Option<SgprOrigin> {
    match (a, b) {
        (
            SgprOrigin::UserTable {
                user_sgpr: base_user_sgpr,
                byte_offset: base_off,
            },
            SgprOrigin::ScaledUserSgpr {
                user_sgpr: index_user_sgpr,
                stride,
                shift: index_shift,
                byte_offset: scaled_off,
            },
        )
        | (
            SgprOrigin::ScaledUserSgpr {
                user_sgpr: index_user_sgpr,
                stride,
                shift: index_shift,
                byte_offset: scaled_off,
            },
            SgprOrigin::UserTable {
                user_sgpr: base_user_sgpr,
                byte_offset: base_off,
            },
        ) => {
            if base_user_sgpr == index_user_sgpr {
                let next_off = i64::from(scaled_off) + i64::from(base_off);
                if (0..=0x0100_0000).contains(&next_off) {
                    stride.checked_add(1).map(|new_stride| {
                        make_scaled_user_sgpr_with_offset(
                            index_user_sgpr,
                            new_stride,
                            next_off as u32,
                        )
                    })
                } else {
                    None
                }
            } else {
                let eff_stride = effective_heap_stride(stride, index_shift);
                let total_off = i64::from(base_off) + i64::from(scaled_off);
                if base_off == 0
                    && eff_stride >= 16
                    && eff_stride <= 64
                    && let Ok(slot_u8) = u8::try_from(scaled_off)
                    && u32::from(slot_u8) < eff_stride.min(32)
                {
                    Some(SgprOrigin::DynamicHeapPtr(HeapOffset::with_offset(
                        DynamicHeapOrigin {
                            base_user_sgpr,
                            stride,
                            index_user_sgpr,
                            index_shift,
                        },
                        slot_u8,
                    )))
                } else if eff_stride >= 4
                    && eff_stride % 4 == 0
                    && (0..=0x0100_0000).contains(&total_off)
                    && (total_off as u32) % 4 == 0
                {
                    Some(SgprOrigin::IndexedCbvPtr {
                        def_inst_idx: 0,
                        cbv: CbvRefSource::RootDescriptor {
                            user_sgpr: base_user_sgpr,
                        },
                        base_byte_offset: total_off as u32,
                        index_offset: CbvRootIndexOffset {
                            user_sgpr: index_user_sgpr,
                            stride: eff_stride,
                        },
                    })
                } else if base_off == 0 && scaled_off == 0 {
                    Some(SgprOrigin::DynamicHeapPtr(HeapOffset::new(
                        DynamicHeapOrigin {
                            base_user_sgpr,
                            stride,
                            index_user_sgpr,
                            index_shift,
                        },
                    )))
                } else {
                    None
                }
            }
        }
        (
            SgprOrigin::ScaledUserSgpr {
                user_sgpr,
                stride,
                shift,
                byte_offset: scaled_off,
            },
            SgprOrigin::TableDesc {
                def_inst_idx,
                user_sgpr: tbl_sgpr,
                table_byte_offset,
                addr_offset,
                ..
            },
        )
        | (
            SgprOrigin::TableDesc {
                def_inst_idx,
                user_sgpr: tbl_sgpr,
                table_byte_offset,
                addr_offset,
                ..
            },
            SgprOrigin::ScaledUserSgpr {
                user_sgpr,
                stride,
                shift,
                byte_offset: scaled_off,
            },
        ) if effective_heap_stride(stride, shift) > 1 => {
            let eff_stride = effective_heap_stride(stride, shift);
            let total_off = i64::from(addr_offset) + i64::from(scaled_off);
            let is_cbv_struct_stride = eff_stride > 64
                || scaled_off >= 32
                || addr_offset != 0
                || (eff_stride >= 4 && eff_stride < 16 && eff_stride % 4 == 0);
            if is_cbv_struct_stride
                && table_byte_offset % 32 == 0
                && eff_stride >= 4
                && eff_stride % 4 == 0
                && (0..=0x0100_0000).contains(&total_off)
                && (total_off as u32) % 4 == 0
            {
                Some(SgprOrigin::IndexedCbvPtr {
                    def_inst_idx,
                    cbv: CbvRefSource::Table {
                        user_sgpr: tbl_sgpr,
                        table_byte_offset,
                    },
                    base_byte_offset: total_off as u32,
                    index_offset: CbvRootIndexOffset {
                        user_sgpr,
                        stride: eff_stride,
                    },
                })
            } else if let Ok(slot_u8) = u8::try_from(scaled_off)
                && (slot_u8 == 0 || u32::from(slot_u8) < eff_stride.min(32))
            {
                let eff_shift = if eff_stride.is_power_of_two() {
                    eff_stride.trailing_zeros()
                } else {
                    0
                };
                Some(SgprOrigin::CbvIndexedHeapPtr(HeapOffset::with_offset(
                    CbvIndexedHeapSource {
                        cbv: CbvRefSource::RootConstants { user_sgpr },
                        byte_offset: 0,
                        shift: eff_shift,
                        bit_offset: 0,
                        mask: u32::MAX,
                        stride: eff_stride,
                        index_offset: None,
                    },
                    slot_u8,
                )))
            } else {
                None
            }
        }
        (
            SgprOrigin::ScaledUserSgpr {
                user_sgpr,
                stride,
                shift,
                byte_offset: scaled_off,
            },
            SgprOrigin::Unknown | SgprOrigin::Unwritten,
        )
        | (
            SgprOrigin::Unknown | SgprOrigin::Unwritten,
            SgprOrigin::ScaledUserSgpr {
                user_sgpr,
                stride,
                shift,
                byte_offset: scaled_off,
            },
        ) if effective_heap_stride(stride, shift) >= 16
            && u8::try_from(scaled_off)
                .is_ok_and(|b| b == 0 || u32::from(b) < effective_heap_stride(stride, shift).min(32)) =>
        {
            let eff_stride = effective_heap_stride(stride, shift);
            let eff_shift = if eff_stride.is_power_of_two() {
                eff_stride.trailing_zeros()
            } else {
                0
            };
            Some(SgprOrigin::CbvIndexedHeapPtr(HeapOffset::with_offset(
                CbvIndexedHeapSource {
                    cbv: CbvRefSource::RootConstants { user_sgpr },
                    byte_offset: 0,
                    shift: eff_shift,
                    bit_offset: 0,
                    mask: u32::MAX,
                    stride: eff_stride,
                    index_offset: None,
                },
                scaled_off as u8,
            )))
        }
        (SgprOrigin::UserTable { byte_offset: 0, .. }, SgprOrigin::ScaledCbvDword(h))
        | (SgprOrigin::ScaledCbvDword(h), SgprOrigin::UserTable { byte_offset: 0, .. }) => {
            Some(SgprOrigin::CbvIndexedHeapPtr(h))
        }
        (
            SgprOrigin::Unknown | SgprOrigin::Unwritten | SgprOrigin::TableDesc { .. },
            SgprOrigin::ScaledCbvDword(h),
        )
        | (
            SgprOrigin::ScaledCbvDword(h),
            SgprOrigin::Unknown | SgprOrigin::Unwritten | SgprOrigin::TableDesc { .. },
        ) if h.origin.shift > 0 || h.origin.stride > 1 => Some(SgprOrigin::CbvIndexedHeapPtr(h)),
        (
            SgprOrigin::UserTable { byte_offset: 0, .. }
            | SgprOrigin::TableDesc { .. }
            | SgprOrigin::Unknown
            | SgprOrigin::Unwritten,
            SgprOrigin::BoundedScaledCbvDword {
                load_inst_idx,
                idx_sgpr,
                cbv,
                base_byte_offset,
                max_elems,
                shift,
                slot_byte_offset,
                idx_shifted_by_2,
            },
        )
        | (
            SgprOrigin::BoundedScaledCbvDword {
                load_inst_idx,
                idx_sgpr,
                cbv,
                base_byte_offset,
                max_elems,
                shift,
                slot_byte_offset,
                idx_shifted_by_2,
            },
            SgprOrigin::UserTable { byte_offset: 0, .. }
            | SgprOrigin::TableDesc { .. }
            | SgprOrigin::Unknown
            | SgprOrigin::Unwritten,
        ) if shift > 0 => Some(SgprOrigin::BoundedCbvIndexedHeapPtr {
            load_inst_idx,
            idx_sgpr,
            cbv,
            base_byte_offset,
            max_elems,
            shift,
            slot_byte_offset,
            idx_shifted_by_2,
        }),
        (
            SgprOrigin::UserTable { byte_offset: 0, .. },
            SgprOrigin::CbvDword {
                cbv,
                byte_offset,
                bit_offset,
                mask,
                index_offset,
            },
        )
        | (
            SgprOrigin::CbvDword {
                cbv,
                byte_offset,
                bit_offset,
                mask,
                index_offset,
            },
            SgprOrigin::UserTable { byte_offset: 0, .. },
        ) => Some(SgprOrigin::CbvIndexedHeapPtr(HeapOffset::new(
            CbvIndexedHeapSource {
                cbv,
                byte_offset,
                shift: 0,
                bit_offset,
                mask,
                stride: 0,
                index_offset,
            },
        ))),
        (
            SgprOrigin::UserTable { byte_offset: 0, .. },
            SgprOrigin::MaskedUserSgpr { user_sgpr, mask },
        )
        | (
            SgprOrigin::MaskedUserSgpr { user_sgpr, mask },
            SgprOrigin::UserTable { byte_offset: 0, .. },
        ) if mask != 0 => Some(SgprOrigin::CbvIndexedHeapPtr(HeapOffset::new(
            CbvIndexedHeapSource {
                cbv: CbvRefSource::RootConstants { user_sgpr },
                byte_offset: 0,
                shift: 0,
                bit_offset: 0,
                mask,
                stride: 0,
                index_offset: None,
            },
        ))),
        // Index doubling via self-add (`idx + idx == idx << 1`) on CBV/root-constant heap indices.
        (
            SgprOrigin::CbvDword {
                cbv: c0,
                byte_offset: o0,
                bit_offset: b0,
                mask: m0,
                index_offset: io0,
            },
            SgprOrigin::CbvDword {
                cbv: c1,
                byte_offset: o1,
                bit_offset: b1,
                mask: m1,
                index_offset: io1,
            },
        ) if c0 == c1 && o0 == o1 && b0 == b1 && m0 == m1 && io0 == io1 => {
            Some(SgprOrigin::ScaledCbvDword(HeapOffset::new(
                CbvIndexedHeapSource {
                    cbv: c0,
                    byte_offset: o0,
                    shift: 1,
                    bit_offset: b0,
                    mask: m0,
                    stride: 2,
                    index_offset: io0,
                },
            )))
        }
        (
            SgprOrigin::TableDesc {
                cbv_dword: Some((c0, o0)),
                addr_offset: 0,
                ..
            },
            SgprOrigin::TableDesc {
                cbv_dword: Some((c1, o1)),
                addr_offset: 0,
                ..
            },
        ) if c0 == c1 && o0 == o1 => Some(SgprOrigin::ScaledCbvDword(HeapOffset::new(
            CbvIndexedHeapSource {
                cbv: c0,
                byte_offset: o0,
                shift: 1,
                bit_offset: 0,
                mask: u32::MAX,
                stride: 2,
                index_offset: None,
            },
        ))),
        (
            SgprOrigin::MaskedUserSgpr {
                user_sgpr: u0,
                mask: m0,
            },
            SgprOrigin::MaskedUserSgpr {
                user_sgpr: u1,
                mask: m1,
            },
        ) if u0 == u1 && m0 == m1 => {
            let doubled = scale_user_sgpr_by_shift(a, 1);
            (!matches!(doubled, SgprOrigin::Unknown)).then_some(doubled)
        }
        (
            SgprOrigin::BoundedCbvDword {
                load_inst_idx: l0,
                idx_sgpr: i0,
                cbv: c0,
                base_byte_offset: b0,
                max_elems: m0,
                idx_shifted_by_2: sh2_0,
            },
            SgprOrigin::BoundedCbvDword {
                load_inst_idx: l1,
                idx_sgpr: i1,
                cbv: c1,
                base_byte_offset: b1,
                max_elems: m1,
                idx_shifted_by_2: sh2_1,
            },
        ) if l0 == l1 && i0 == i1 && c0 == c1 && b0 == b1 && m0 == m1 && sh2_0 == sh2_1 => {
            Some(SgprOrigin::BoundedScaledCbvDword {
                load_inst_idx: l0,
                idx_sgpr: i0,
                cbv: c0,
                base_byte_offset: b0,
                max_elems: m0,
                shift: 1,
                slot_byte_offset: 0,
                idx_shifted_by_2: sh2_0,
            })
        }
        (
            SgprOrigin::BoundedScaledCbvDword {
                load_inst_idx: l0,
                idx_sgpr: i0,
                cbv: c0,
                base_byte_offset: b0,
                max_elems: m0,
                shift: sh0,
                slot_byte_offset: 0,
                idx_shifted_by_2: sh2_0,
            },
            SgprOrigin::BoundedScaledCbvDword {
                load_inst_idx: l1,
                idx_sgpr: i1,
                cbv: c1,
                base_byte_offset: b1,
                max_elems: m1,
                shift: sh1,
                slot_byte_offset: 0,
                idx_shifted_by_2: sh2_1,
            },
        ) if l0 == l1
            && i0 == i1
            && c0 == c1
            && b0 == b1
            && m0 == m1
            && sh0 == sh1
            && sh0 < 31
            && sh2_0 == sh2_1 =>
        {
            Some(SgprOrigin::BoundedScaledCbvDword {
                load_inst_idx: l0,
                idx_sgpr: i0,
                cbv: c0,
                base_byte_offset: b0,
                max_elems: m0,
                shift: sh0 + 1,
                slot_byte_offset: 0,
                idx_shifted_by_2: sh2_0,
            })
        }
        (SgprOrigin::ScaledCbvDword(h0), SgprOrigin::ScaledCbvDword(h1))
            if h0.slot_byte_offset == 0
                && h1.slot_byte_offset == 0
                && h0.origin.cbv == h1.origin.cbv
                && h0.origin.byte_offset == h1.origin.byte_offset
                && h0.origin.bit_offset == h1.origin.bit_offset
                && h0.origin.mask == h1.origin.mask
                && h0.origin.index_offset == h1.origin.index_offset =>
        {
            let s0 = effective_heap_stride(h0.origin.stride, h0.origin.shift);
            let s1 = effective_heap_stride(h1.origin.stride, h1.origin.shift);
            s0.checked_add(s1).filter(|&st| st > 0).map(|new_stride| {
                let new_shift = if new_stride.is_power_of_two() {
                    new_stride.trailing_zeros()
                } else {
                    0
                };
                SgprOrigin::ScaledCbvDword(HeapOffset::new(CbvIndexedHeapSource {
                    shift: new_shift,
                    stride: new_stride,
                    ..h0.origin
                }))
            })
        }
        (SgprOrigin::ScaledCbvDword(h), other) | (other, SgprOrigin::ScaledCbvDword(h))
            if h.slot_byte_offset == 0
                && cbv_dword_from_origin(other).is_some_and(|d| {
                    d.cbv == h.origin.cbv
                        && d.byte_offset == h.origin.byte_offset
                        && d.bit_offset == h.origin.bit_offset
                        && d.mask == h.origin.mask
                        && d.index_offset == h.origin.index_offset
                }) =>
        {
            let s0 = effective_heap_stride(h.origin.stride, h.origin.shift);
            s0.checked_add(1).map(|new_stride| {
                let new_shift = if new_stride.is_power_of_two() {
                    new_stride.trailing_zeros()
                } else {
                    0
                };
                SgprOrigin::ScaledCbvDword(HeapOffset::new(CbvIndexedHeapSource {
                    shift: new_shift,
                    stride: new_stride,
                    ..h.origin
                }))
            })
        }
        _ => {
            if let Some(lane_combined) = combine_add_lane_origins(a, b) {
                Some(lane_combined)
            } else if let (Some((u0, s0, off0)), Some((u1, s1, off1))) =
                (scaled_user_sgpr_affine(a), scaled_user_sgpr_affine(b))
                && u0 == u1
                && let Some(new_stride) = s0.checked_add(s1)
                && let Some(new_off) = off0.checked_add(off1).filter(|&o| o <= 0x0100_0000)
            {
                Some(make_scaled_user_sgpr_with_offset(u0, new_stride, new_off))
            } else {
                None
            }
        }
    }
}

/// LLVM `or disjoint` combining an aligned scaled heap index (`shift >= 4`, power-of-2 stride)
/// with a `UserTable { byte_offset: 0 }` descriptor-heap base pointer.
pub(super) fn try_combine_disjoint_or_heap(a: SgprOrigin, b: SgprOrigin) -> Option<SgprOrigin> {
    let is_aligned_scaled_idx = |o: SgprOrigin| match o {
        SgprOrigin::ScaledUserSgpr { stride, shift, .. } => {
            shift >= 4 && stride == (1u32 << shift)
        }
        SgprOrigin::ScaledCbvDword(h) => {
            h.origin.shift >= 4
                && (h.origin.stride == 0 || h.origin.stride == (1u32 << h.origin.shift))
        }
        SgprOrigin::ScaledLaneIndex(h) => {
            h.origin.shift >= 4
                && (h.origin.stride == 0 || h.origin.stride == (1u32 << h.origin.shift))
        }
        SgprOrigin::BoundedScaledCbvDword { shift, .. } => shift >= 4,
        _ => false,
    };
    let is_heap_base = |o: SgprOrigin| matches!(o, SgprOrigin::UserTable { byte_offset: 0, .. });
    if (is_aligned_scaled_idx(a) && is_heap_base(b))
        || (is_heap_base(a) && is_aligned_scaled_idx(b))
    {
        combine_add_origins(a, b)
    } else {
        None
    }
}

pub(super) fn is_const_zero(o: SgprOrigin) -> bool {
    matches!(o, SgprOrigin::ConstImmediate { value: Some(0), .. })
}

/// Monotonic lattice join for CFG block merges:
/// `Unwritten (Bottom) < ConstZero < { NonZeroConst | KnownTable/Desc } < TableDescChoice < Unknown < DivergentDesc (Top)`.
pub(super) fn join_cfg_origin(
    a: SgprOrigin,
    b: SgprOrigin,
    def_aliases: Option<&mut BTreeMap<usize, BTreeSet<usize>>>,
    divergent_def_aliases: Option<&mut BTreeMap<usize, BTreeSet<usize>>>,
) -> SgprOrigin {
    join_cfg_origin_with_pool(a, b, def_aliases, divergent_def_aliases, None)
}

pub(super) fn join_cfg_origin_with_pool(
    a: SgprOrigin,
    b: SgprOrigin,
    mut def_aliases: Option<&mut BTreeMap<usize, BTreeSet<usize>>>,
    divergent_def_aliases: Option<&mut BTreeMap<usize, BTreeSet<usize>>>,
    mut cbv2_pool: Option<&mut Cbv2Pool>,
) -> SgprOrigin {
    if a == b {
        return a;
    }
    match (a, b) {
        (SgprOrigin::Unwritten, other) | (other, SgprOrigin::Unwritten) => other,
        (SgprOrigin::Unknown, other) | (other, SgprOrigin::Unknown) => {
            merge_divergent_desc(SgprOrigin::Unknown, other, divergent_def_aliases)
        }
        (SgprOrigin::ExeczScratch, known) | (known, SgprOrigin::ExeczScratch)
            if is_known_descriptor_or_table(known)
                || matches!(
                    known,
                    SgprOrigin::BoundedByteOffset { .. }
                        | SgprOrigin::BoundedCbvDword { .. }
                        | SgprOrigin::BoundedScaledCbvDword { .. }
                        | SgprOrigin::ConstImmediate { .. }
                ) =>
        {
            known
        }
        (SgprOrigin::ExeczScratch, other) | (other, SgprOrigin::ExeczScratch) => {
            merge_divergent_desc(SgprOrigin::ExeczScratch, other, divergent_def_aliases)
        }
        // C7: `ExeczCbvDword` / `ExeczCbv2Dword` yields to loaded descriptors just like
        // `ExeczScratch`, joins cleanly with its own unmasked `CbvDword` / `Cbv2Dword`, and
        // falls through to `try_join_unshifted_or_shifted` against its own `ScaledCbv*Dword`.
        (SgprOrigin::ExeczCbvDword { id }, SgprOrigin::CbvDword {
            cbv,
            byte_offset,
            bit_offset,
            mask,
            index_offset,
        })
        | (
            SgprOrigin::CbvDword {
                cbv,
                byte_offset,
                bit_offset,
                mask,
                index_offset,
            },
            SgprOrigin::ExeczCbvDword { id },
        ) if cbv2_pool.as_deref().and_then(|p| p.cbv1_dword(id))
            == Some(CbvDwordSource {
                cbv,
                byte_offset,
                bit_offset,
                mask,
                index_offset,
            }) =>
        {
            SgprOrigin::CbvDword {
                cbv,
                byte_offset,
                bit_offset,
                mask,
                index_offset,
            }
        }
        (SgprOrigin::ExeczCbv2Dword { id: i1 }, SgprOrigin::Cbv2Dword { id: i2 })
        | (SgprOrigin::Cbv2Dword { id: i2 }, SgprOrigin::ExeczCbv2Dword { id: i1 })
            if i1 == i2 =>
        {
            SgprOrigin::Cbv2Dword { id: i1 }
        }
        (SgprOrigin::ExeczCbvDword { .. } | SgprOrigin::ExeczCbv2Dword { .. }, desc)
        | (desc, SgprOrigin::ExeczCbvDword { .. } | SgprOrigin::ExeczCbv2Dword { .. })
            if matches!(
                desc,
                SgprOrigin::TableDesc { .. }
                    | SgprOrigin::TableDescChoice { .. }
                    | SgprOrigin::DynamicHeapDesc { .. }
                    | SgprOrigin::CbvIndexedHeapDesc { .. }
                    | SgprOrigin::Cbv2IndexedHeapDesc { .. }
                    | SgprOrigin::LaneIndexedHeapDesc { .. }
                    | SgprOrigin::LaneIndexedHeapDescWithCbv2 { .. }
                    | SgprOrigin::BoundedCbvIndexedHeapDesc { .. }
                    | SgprOrigin::CbvIndexedHeapDescChoice { .. }
                    | SgprOrigin::VbDesc { .. }
                    | SgprOrigin::RawTableDesc { .. }
                    | SgprOrigin::PatchedDescWord { .. }
                    | SgprOrigin::DivergentDesc { .. }
                    | SgprOrigin::RightShiftedPtr { .. }
            ) =>
        {
            desc
        }
        (
            SgprOrigin::RightShiftedPtr {
                def_inst_idx: d1,
                user_sgpr: u1,
                table_byte_offset: o1,
                shift: sh1,
                is_hi: ih1,
            },
            SgprOrigin::RightShiftedPtr {
                def_inst_idx: d2,
                user_sgpr: u2,
                table_byte_offset: o2,
                shift: sh2,
                is_hi: ih2,
            },
        ) if u1 == u2 && o1 == o2 && sh1 == sh2 && ih1 == ih2 => {
            record_def_alias(def_aliases, d1, d2);
            SgprOrigin::RightShiftedPtr {
                def_inst_idx: d1.min(d2),
                user_sgpr: u1,
                table_byte_offset: o1,
                shift: sh1,
                is_hi: ih1,
            }
        }
        (
            SgprOrigin::TableDesc {
                def_inst_idx: d1,
                user_sgpr: u1,
                table_byte_offset: o1,
                addr_offset: ao1,
                cbv_dword: c1,
            },
            SgprOrigin::TableDesc {
                def_inst_idx: d2,
                user_sgpr: u2,
                table_byte_offset: o2,
                addr_offset: ao2,
                cbv_dword: c2,
            },
        ) if u1 == u2 && o1 == o2 => {
            record_def_alias(def_aliases, d1, d2);
            if ao1 == ao2 {
                SgprOrigin::TableDesc {
                    def_inst_idx: d1.min(d2),
                    user_sgpr: u1,
                    table_byte_offset: o1,
                    addr_offset: ao1,
                    cbv_dword: if c1 == c2 { c1 } else { None },
                }
            } else {
                // Same loaded 64-bit buffer VA at different byte offsets (e.g. loop stride):
                // promote to `PatchedDescWord` (never treated as a static descriptor-table ptr,
                // yet still preserves the enclosing CBV/buffer slot when high word matches).
                SgprOrigin::PatchedDescWord {
                    def_inst_idx: d1.min(d2),
                    base: PatchedDescBase::Table {
                        user_sgpr: u1,
                        table_byte_offset: o1,
                    },
                }
            }
        }
        (
            SgprOrigin::PcRelative {
                byte_offset: o1,
                is_hi: true,
            },
            SgprOrigin::PcRelative {
                byte_offset: o2,
                is_hi: true,
            },
        ) => SgprOrigin::PcRelative {
            byte_offset: o1.min(o2),
            is_hi: true,
        },
        (
            SgprOrigin::IndexedCbvPtr {
                def_inst_idx: d1,
                cbv: c1,
                base_byte_offset: o1,
                index_offset: io1,
            },
            SgprOrigin::IndexedCbvPtr {
                def_inst_idx: d2,
                cbv: c2,
                base_byte_offset: o2,
                index_offset: io2,
            },
        ) if c1 == c2 && o1 == o2 && io1 == io2 => {
            record_def_alias(def_aliases, d1, d2);
            SgprOrigin::IndexedCbvPtr {
                def_inst_idx: d1.min(d2),
                cbv: c1,
                base_byte_offset: o1,
                index_offset: io1,
            }
        }
        (
            SgprOrigin::TableDesc {
                cbv_dword: Some((c1, o1)),
                addr_offset: 0,
                ..
            },
            SgprOrigin::CbvDword {
                cbv: c2,
                byte_offset: o2,
                bit_offset: 0,
                mask: u32::MAX,
                index_offset: None,
            },
        )
        | (
            SgprOrigin::CbvDword {
                cbv: c2,
                byte_offset: o2,
                bit_offset: 0,
                mask: u32::MAX,
                index_offset: None,
            },
            SgprOrigin::TableDesc {
                cbv_dword: Some((c1, o1)),
                addr_offset: 0,
                ..
            },
        ) if c1 == c2 && o1 == o2 => SgprOrigin::CbvDword {
            cbv: c1,
            byte_offset: o1,
            bit_offset: 0,
            mask: u32::MAX,
            index_offset: None,
        },
        (
            SgprOrigin::TableDesc {
                def_inst_idx: d1,
                user_sgpr: u1,
                table_byte_offset: o1,
                addr_offset: 0,
                ..
            },
            SgprOrigin::TableDesc {
                def_inst_idx: d2,
                user_sgpr: u2,
                table_byte_offset: o2,
                addr_offset: 0,
                ..
            },
        ) if u1 == u2 && o1 != o2 && o1 % 4 == 0 && (o1 % 16) == (o2 % 16) => {
            if o1 < o2 {
                SgprOrigin::TableDescChoice {
                    user_sgpr: u1,
                    offsets: [o1, o2],
                    def_insts: [d1, d2],
                }
            } else {
                SgprOrigin::TableDescChoice {
                    user_sgpr: u1,
                    offsets: [o2, o1],
                    def_insts: [d2, d1],
                }
            }
        }
        (
            SgprOrigin::TableDescChoice {
                user_sgpr: u1,
                offsets,
                def_insts,
            },
            SgprOrigin::TableDesc {
                def_inst_idx: d2,
                user_sgpr: u2,
                table_byte_offset: o2,
                addr_offset: 0,
                ..
            },
        )
        | (
            SgprOrigin::TableDesc {
                def_inst_idx: d2,
                user_sgpr: u2,
                table_byte_offset: o2,
                addr_offset: 0,
                ..
            },
            SgprOrigin::TableDescChoice {
                user_sgpr: u1,
                offsets,
                def_insts,
            },
        ) if u1 == u2 && (o2 == offsets[0] || o2 == offsets[1]) => {
            let mut next_defs = def_insts;
            let slot = usize::from(o2 == offsets[1]);
            record_def_alias(def_aliases, next_defs[slot], d2);
            next_defs[slot] = next_defs[slot].min(d2);
            SgprOrigin::TableDescChoice {
                user_sgpr: u1,
                offsets,
                def_insts: next_defs,
            }
        }
        (
            SgprOrigin::TableDescChoice {
                user_sgpr: u1,
                offsets: off1,
                def_insts: d1,
            },
            SgprOrigin::TableDescChoice {
                user_sgpr: u2,
                offsets: off2,
                def_insts: d2,
            },
        ) if u1 == u2 && off1 == off2 => {
            record_def_alias(def_aliases.as_deref_mut(), d1[0], d2[0]);
            record_def_alias(def_aliases, d1[1], d2[1]);
            SgprOrigin::TableDescChoice {
                user_sgpr: u1,
                offsets: off1,
                def_insts: [d1[0].min(d2[0]), d1[1].min(d2[1])],
            }
        }
        (
            SgprOrigin::DynamicHeapDesc {
                def_inst_idx: d1,
                origin: h1,
            },
            SgprOrigin::DynamicHeapDesc {
                def_inst_idx: d2,
                origin: h2,
            },
        ) if h1 == h2 => {
            record_def_alias(def_aliases, d1, d2);
            SgprOrigin::DynamicHeapDesc {
                def_inst_idx: d1.min(d2),
                origin: h1,
            }
        }
        (
            SgprOrigin::CbvIndexedHeapDesc {
                def_inst_idx: d1,
                origin: h1,
                cbv2_dword_id: c1,
            },
            SgprOrigin::CbvIndexedHeapDesc {
                def_inst_idx: d2,
                origin: h2,
                cbv2_dword_id: c2,
            },
        ) if h1 == h2 => {
            record_def_alias(def_aliases, d1, d2);
            SgprOrigin::CbvIndexedHeapDesc {
                def_inst_idx: d1.min(d2),
                origin: h1,
                cbv2_dword_id: if c1 == c2 { c1 } else { None },
            }
        }
        (
            SgprOrigin::Cbv2Ptr {
                def_inst_idx: d1,
                id: i1,
            },
            SgprOrigin::Cbv2Ptr {
                def_inst_idx: d2,
                id: i2,
            },
        ) if i1 == i2 => {
            record_def_alias(def_aliases, d1, d2);
            SgprOrigin::Cbv2Ptr {
                def_inst_idx: d1.min(d2),
                id: i1,
            }
        }
        (
            SgprOrigin::Cbv2IndexedHeapDesc {
                def_inst_idx: d1,
                id: i1,
            },
            SgprOrigin::Cbv2IndexedHeapDesc {
                def_inst_idx: d2,
                id: i2,
            },
        ) if i1 == i2 => {
            record_def_alias(def_aliases, d1, d2);
            SgprOrigin::Cbv2IndexedHeapDesc {
                def_inst_idx: d1.min(d2),
                id: i1,
            }
        }
        (
            SgprOrigin::LaneIndexWithCbv2 {
                max_count: m1,
                window_base_id: w1,
            },
            SgprOrigin::LaneIndexWithCbv2 {
                max_count: m2,
                window_base_id: w2,
            },
        ) if w1 == w2 => SgprOrigin::LaneIndexWithCbv2 {
            max_count: m1.zip(m2).map(|(x, y)| x.max(y)),
            window_base_id: w1,
        },
        (
            SgprOrigin::LaneIndexedHeapDescWithCbv2 {
                def_inst_idx: d1,
                id: i1,
            },
            SgprOrigin::LaneIndexedHeapDescWithCbv2 {
                def_inst_idx: d2,
                id: i2,
            },
        ) if i1 == i2 => {
            record_def_alias(def_aliases, d1, d2);
            SgprOrigin::LaneIndexedHeapDescWithCbv2 {
                def_inst_idx: d1.min(d2),
                id: i1,
            }
        }
        (
            SgprOrigin::CbvIndexedHeapDescChoice {
                def_inst_idx: d1,
                select_inst_idx: s1,
                id: i1,
            },
            SgprOrigin::CbvIndexedHeapDescChoice {
                def_inst_idx: d2,
                select_inst_idx: s2,
                id: i2,
            },
        ) if s1 == s2 && i1 == i2 => {
            record_def_alias(def_aliases, d1, d2);
            SgprOrigin::CbvIndexedHeapDescChoice {
                def_inst_idx: d1.min(d2),
                select_inst_idx: s1,
                id: i1,
            }
        }
        (
            SgprOrigin::BoundedCbvIndexedHeapDesc {
                def_inst_idx: d1,
                load_inst_idx: l1,
                idx_sgpr: i1,
                cbv: c1,
                base_byte_offset: b1,
                max_elems: m1,
                shift: sh1,
                idx_shifted_by_2: sh2_1,
            },
            SgprOrigin::BoundedCbvIndexedHeapDesc {
                def_inst_idx: d2,
                load_inst_idx: l2,
                idx_sgpr: i2,
                cbv: c2,
                base_byte_offset: b2,
                max_elems: m2,
                shift: sh2,
                idx_shifted_by_2: sh2_2,
            },
        ) if l1 == l2
            && i1 == i2
            && c1 == c2
            && b1 == b2
            && m1 == m2
            && sh1 == sh2
            && sh2_1 == sh2_2 =>
        {
            record_def_alias(def_aliases, d1, d2);
            SgprOrigin::BoundedCbvIndexedHeapDesc {
                def_inst_idx: d1.min(d2),
                load_inst_idx: l1,
                idx_sgpr: i1,
                cbv: c1,
                base_byte_offset: b1,
                max_elems: m1,
                shift: sh1,
                idx_shifted_by_2: sh2_1,
            }
        }
        (
            SgprOrigin::LaneIndex {
                max_count: m1,
                window_base: w1,
            },
            SgprOrigin::LaneIndex {
                max_count: m2,
                window_base: w2,
            },
        ) if w1 == w2 => SgprOrigin::LaneIndex {
            max_count: m1.zip(m2).map(|(a, b)| a.max(b)),
            window_base: w1,
        },
        (SgprOrigin::ScaledLaneIndex(h1), SgprOrigin::ScaledLaneIndex(h2))
            if h1.slot_byte_offset == h2.slot_byte_offset
                && h1.origin.shift == h2.origin.shift
                && h1.origin.stride == h2.origin.stride
                && h1.origin.window_base == h2.origin.window_base =>
        {
            SgprOrigin::ScaledLaneIndex(HeapOffset::with_offset(
                LaneIndexedHeapSource {
                    max_count: h1.origin.max_count.max(h2.origin.max_count),
                    ..h1.origin
                },
                h1.slot_byte_offset,
            ))
        }
        (SgprOrigin::LaneIndexedHeapPtr(h1), SgprOrigin::LaneIndexedHeapPtr(h2))
            if h1.slot_byte_offset == h2.slot_byte_offset
                && h1.origin.shift == h2.origin.shift
                && h1.origin.stride == h2.origin.stride
                && h1.origin.window_base == h2.origin.window_base =>
        {
            SgprOrigin::LaneIndexedHeapPtr(HeapOffset::with_offset(
                LaneIndexedHeapSource {
                    max_count: h1.origin.max_count.max(h2.origin.max_count),
                    ..h1.origin
                },
                h1.slot_byte_offset,
            ))
        }
        (
            SgprOrigin::LaneIndexedHeapDesc {
                def_inst_idx: d1,
                origin: h1,
            },
            SgprOrigin::LaneIndexedHeapDesc {
                def_inst_idx: d2,
                origin: h2,
            },
        ) if h1.shift == h2.shift && h1.stride == h2.stride && h1.window_base == h2.window_base => {
            record_def_alias(def_aliases, d1, d2);
            SgprOrigin::LaneIndexedHeapDesc {
                def_inst_idx: d1.min(d2),
                origin: LaneIndexedHeapSource {
                    max_count: h1.max_count.max(h2.max_count),
                    ..h1
                },
            }
        }
        (
            SgprOrigin::VbDesc {
                def_inst_idx: d1,
                vb_slot: v1,
            },
            SgprOrigin::VbDesc {
                def_inst_idx: d2,
                vb_slot: v2,
            },
        ) if v1 == v2 => {
            record_def_alias(def_aliases, d1, d2);
            SgprOrigin::VbDesc {
                def_inst_idx: d1.min(d2),
                vb_slot: v1,
            }
        }
        (
            SgprOrigin::RawTableDesc {
                def_inst_idx: d1,
                table_sbase: b1,
                table_offset: o1,
                is_dynamic: dyn1,
            },
            SgprOrigin::RawTableDesc {
                def_inst_idx: d2,
                table_sbase: b2,
                table_offset: o2,
                is_dynamic: dyn2,
            },
        ) if b1 == b2 && o1 == o2 && dyn1 == dyn2 => {
            record_def_alias(def_aliases, d1, d2);
            SgprOrigin::RawTableDesc {
                def_inst_idx: d1.min(d2),
                table_sbase: b1,
                table_offset: o1,
                is_dynamic: dyn1,
            }
        }
        (
            SgprOrigin::PatchedDescWord {
                def_inst_idx: d1,
                base: b1,
            },
            other,
        )
        | (
            other,
            SgprOrigin::PatchedDescWord {
                def_inst_idx: d1,
                base: b1,
            },
        ) if patched_desc_word_of(other).is_some_and(|(_, b2)| b1 == b2) => {
            if let Some((d2, _)) = patched_desc_word_of(other) {
                record_def_alias(def_aliases, d1, d2);
                SgprOrigin::PatchedDescWord {
                    def_inst_idx: d1.min(d2),
                    base: b1,
                }
            } else {
                SgprOrigin::Unknown
            }
        }
        (
            SgprOrigin::ConstImmediate {
                def_inst_idx: d1,
                value: v1,
            },
            SgprOrigin::ConstImmediate {
                def_inst_idx: d2,
                value: v2,
            },
        ) => SgprOrigin::ConstImmediate {
            def_inst_idx: d1.min(d2),
            value: if v1 == v2 { v1 } else { None },
        },
        (
            SgprOrigin::LaneIndex {
                max_count,
                window_base: None,
            },
            SgprOrigin::ConstImmediate { value: Some(c), .. },
        )
        | (
            SgprOrigin::ConstImmediate { value: Some(c), .. },
            SgprOrigin::LaneIndex {
                max_count,
                window_base: None,
            },
        ) if c < MAX_LANE_INDEXED_WINDOW => SgprOrigin::LaneIndex {
            max_count: max_count.map(|m| m.max(c + 1).min(MAX_LANE_INDEXED_WINDOW)),
            window_base: None,
        },
        // Zero-init / null-pointer fallback (`0`) promotes to the non-null table/descriptor origin.
        (z, known) | (known, z) if is_const_zero(z) && is_known_descriptor_or_table(known) => known,
        _ => {
            if let Some(pool) = cbv2_pool.as_deref_mut()
                && let Some(c7_joined) = try_join_unshifted_or_shifted(a, b, pool)
            {
                return c7_joined;
            }
            merge_divergent_desc(a, b, divergent_def_aliases)
        }
    }
}

/// Merge two branch origins for `s_cmov_b32/b64`, `s_cmovk_i32`, `s_cselect_b32/b64`.
/// Preserves the origin when both branches agree or when one branch is a known table/descriptor
/// origin and the other is `Unknown`, `Unwritten`, or a constant fallback (e.g. null-pointer guard).
pub(super) fn merge_select_origin(
    a: SgprOrigin,
    b: SgprOrigin,
    inst_idx: usize,
    def_aliases: Option<&mut BTreeMap<usize, BTreeSet<usize>>>,
    divergent_def_aliases: Option<&mut BTreeMap<usize, BTreeSet<usize>>>,
) -> SgprOrigin {
    if a == b {
        return a;
    }
    match (a, b) {
        (SgprOrigin::Unwritten, other) | (other, SgprOrigin::Unwritten) => other,
        (SgprOrigin::ExeczScratch, known) | (known, SgprOrigin::ExeczScratch)
            if is_known_descriptor_or_table(known) =>
        {
            known
        }
        (
            SgprOrigin::RightShiftedPtr {
                def_inst_idx: d1,
                user_sgpr: u1,
                table_byte_offset: o1,
                shift: sh1,
                is_hi: ih1,
            },
            SgprOrigin::RightShiftedPtr {
                def_inst_idx: d2,
                user_sgpr: u2,
                table_byte_offset: o2,
                shift: sh2,
                is_hi: ih2,
            },
        ) if u1 == u2 && o1 == o2 && sh1 == sh2 && ih1 == ih2 => {
            record_def_alias(def_aliases, d1, d2);
            SgprOrigin::RightShiftedPtr {
                def_inst_idx: d1.min(d2),
                user_sgpr: u1,
                table_byte_offset: o1,
                shift: sh1,
                is_hi: ih1,
            }
        }
        (
            SgprOrigin::TableDesc {
                def_inst_idx: d1,
                user_sgpr: u1,
                table_byte_offset: o1,
                addr_offset: ao1,
                cbv_dword: c1,
            },
            SgprOrigin::TableDesc {
                def_inst_idx: d2,
                user_sgpr: u2,
                table_byte_offset: o2,
                addr_offset: ao2,
                cbv_dword: c2,
            },
        ) if u1 == u2 && o1 == o2 => {
            record_def_alias(def_aliases, d1, d2);
            if ao1 == ao2 {
                SgprOrigin::TableDesc {
                    def_inst_idx: d1.min(d2),
                    user_sgpr: u1,
                    table_byte_offset: o1,
                    addr_offset: ao1,
                    cbv_dword: if c1 == c2 { c1 } else { None },
                }
            } else {
                // Same loaded 64-bit buffer VA at different byte offsets (e.g. loop stride):
                // promote to `PatchedDescWord` (never treated as a static descriptor-table ptr,
                // yet still preserves the enclosing CBV/buffer slot when high word matches).
                SgprOrigin::PatchedDescWord {
                    def_inst_idx: d1.min(d2),
                    base: PatchedDescBase::Table {
                        user_sgpr: u1,
                        table_byte_offset: o1,
                    },
                }
            }
        }
        (
            SgprOrigin::PcRelative {
                byte_offset: o1,
                is_hi: true,
            },
            SgprOrigin::PcRelative {
                byte_offset: o2,
                is_hi: true,
            },
        ) => SgprOrigin::PcRelative {
            byte_offset: o1.min(o2),
            is_hi: true,
        },
        (
            SgprOrigin::IndexedCbvPtr {
                def_inst_idx: d1,
                cbv: c1,
                base_byte_offset: o1,
                index_offset: io1,
            },
            SgprOrigin::IndexedCbvPtr {
                def_inst_idx: d2,
                cbv: c2,
                base_byte_offset: o2,
                index_offset: io2,
            },
        ) if c1 == c2 && o1 == o2 && io1 == io2 => {
            record_def_alias(def_aliases, d1, d2);
            SgprOrigin::IndexedCbvPtr {
                def_inst_idx: d1.min(d2),
                cbv: c1,
                base_byte_offset: o1,
                index_offset: io1,
            }
        }
        (
            SgprOrigin::TableDesc {
                cbv_dword: Some((c1, o1)),
                addr_offset: 0,
                ..
            },
            SgprOrigin::CbvDword {
                cbv: c2,
                byte_offset: o2,
                bit_offset: 0,
                mask: u32::MAX,
                index_offset: None,
            },
        )
        | (
            SgprOrigin::CbvDword {
                cbv: c2,
                byte_offset: o2,
                bit_offset: 0,
                mask: u32::MAX,
                index_offset: None,
            },
            SgprOrigin::TableDesc {
                cbv_dword: Some((c1, o1)),
                addr_offset: 0,
                ..
            },
        ) if c1 == c2 && o1 == o2 => SgprOrigin::CbvDword {
            cbv: c1,
            byte_offset: o1,
            bit_offset: 0,
            mask: u32::MAX,
            index_offset: None,
        },
        (
            SgprOrigin::DynamicHeapDesc {
                def_inst_idx: d1,
                origin: h1,
            },
            SgprOrigin::DynamicHeapDesc {
                def_inst_idx: d2,
                origin: h2,
            },
        ) if h1 == h2 => {
            record_def_alias(def_aliases, d1, d2);
            SgprOrigin::DynamicHeapDesc {
                def_inst_idx: d1.min(d2),
                origin: h1,
            }
        }
        (
            SgprOrigin::CbvIndexedHeapDesc {
                def_inst_idx: d1,
                origin: h1,
                cbv2_dword_id: c1,
            },
            SgprOrigin::CbvIndexedHeapDesc {
                def_inst_idx: d2,
                origin: h2,
                cbv2_dword_id: c2,
            },
        ) if h1 == h2 => {
            record_def_alias(def_aliases, d1, d2);
            SgprOrigin::CbvIndexedHeapDesc {
                def_inst_idx: d1.min(d2),
                origin: h1,
                cbv2_dword_id: if c1 == c2 { c1 } else { None },
            }
        }
        (
            SgprOrigin::Cbv2Ptr {
                def_inst_idx: d1,
                id: i1,
            },
            SgprOrigin::Cbv2Ptr {
                def_inst_idx: d2,
                id: i2,
            },
        ) if i1 == i2 => {
            record_def_alias(def_aliases, d1, d2);
            SgprOrigin::Cbv2Ptr {
                def_inst_idx: d1.min(d2),
                id: i1,
            }
        }
        (
            SgprOrigin::Cbv2IndexedHeapDesc {
                def_inst_idx: d1,
                id: i1,
            },
            SgprOrigin::Cbv2IndexedHeapDesc {
                def_inst_idx: d2,
                id: i2,
            },
        ) if i1 == i2 => {
            record_def_alias(def_aliases, d1, d2);
            SgprOrigin::Cbv2IndexedHeapDesc {
                def_inst_idx: d1.min(d2),
                id: i1,
            }
        }
        (
            SgprOrigin::LaneIndexWithCbv2 {
                max_count: m1,
                window_base_id: w1,
            },
            SgprOrigin::LaneIndexWithCbv2 {
                max_count: m2,
                window_base_id: w2,
            },
        ) if w1 == w2 => SgprOrigin::LaneIndexWithCbv2 {
            max_count: m1.zip(m2).map(|(x, y)| x.max(y)),
            window_base_id: w1,
        },
        (
            SgprOrigin::LaneIndexedHeapDescWithCbv2 {
                def_inst_idx: d1,
                id: i1,
            },
            SgprOrigin::LaneIndexedHeapDescWithCbv2 {
                def_inst_idx: d2,
                id: i2,
            },
        ) if i1 == i2 => {
            record_def_alias(def_aliases, d1, d2);
            SgprOrigin::LaneIndexedHeapDescWithCbv2 {
                def_inst_idx: d1.min(d2),
                id: i1,
            }
        }
        (
            SgprOrigin::CbvIndexedHeapDescChoice {
                def_inst_idx: d1,
                select_inst_idx: s1,
                id: i1,
            },
            SgprOrigin::CbvIndexedHeapDescChoice {
                def_inst_idx: d2,
                select_inst_idx: s2,
                id: i2,
            },
        ) if s1 == s2 && i1 == i2 => {
            record_def_alias(def_aliases, d1, d2);
            SgprOrigin::CbvIndexedHeapDescChoice {
                def_inst_idx: d1.min(d2),
                select_inst_idx: s1,
                id: i1,
            }
        }
        (
            SgprOrigin::BoundedCbvIndexedHeapDesc {
                def_inst_idx: d1,
                load_inst_idx: l1,
                idx_sgpr: i1,
                cbv: c1,
                base_byte_offset: b1,
                max_elems: m1,
                shift: sh1,
                idx_shifted_by_2: sh2_1,
            },
            SgprOrigin::BoundedCbvIndexedHeapDesc {
                def_inst_idx: d2,
                load_inst_idx: l2,
                idx_sgpr: i2,
                cbv: c2,
                base_byte_offset: b2,
                max_elems: m2,
                shift: sh2,
                idx_shifted_by_2: sh2_2,
            },
        ) if l1 == l2
            && i1 == i2
            && c1 == c2
            && b1 == b2
            && m1 == m2
            && sh1 == sh2
            && sh2_1 == sh2_2 =>
        {
            record_def_alias(def_aliases, d1, d2);
            SgprOrigin::BoundedCbvIndexedHeapDesc {
                def_inst_idx: d1.min(d2),
                load_inst_idx: l1,
                idx_sgpr: i1,
                cbv: c1,
                base_byte_offset: b1,
                max_elems: m1,
                shift: sh1,
                idx_shifted_by_2: sh2_1,
            }
        }
        (
            SgprOrigin::LaneIndex {
                max_count: m1,
                window_base: w1,
            },
            SgprOrigin::LaneIndex {
                max_count: m2,
                window_base: w2,
            },
        ) if w1 == w2 => SgprOrigin::LaneIndex {
            max_count: m1.zip(m2).map(|(a, b)| a.max(b)),
            window_base: w1,
        },
        (SgprOrigin::ScaledLaneIndex(h1), SgprOrigin::ScaledLaneIndex(h2))
            if h1.slot_byte_offset == h2.slot_byte_offset
                && h1.origin.shift == h2.origin.shift
                && h1.origin.stride == h2.origin.stride
                && h1.origin.window_base == h2.origin.window_base =>
        {
            SgprOrigin::ScaledLaneIndex(HeapOffset::with_offset(
                LaneIndexedHeapSource {
                    max_count: h1.origin.max_count.max(h2.origin.max_count),
                    ..h1.origin
                },
                h1.slot_byte_offset,
            ))
        }
        (SgprOrigin::LaneIndexedHeapPtr(h1), SgprOrigin::LaneIndexedHeapPtr(h2))
            if h1.slot_byte_offset == h2.slot_byte_offset
                && h1.origin.shift == h2.origin.shift
                && h1.origin.stride == h2.origin.stride
                && h1.origin.window_base == h2.origin.window_base =>
        {
            SgprOrigin::LaneIndexedHeapPtr(HeapOffset::with_offset(
                LaneIndexedHeapSource {
                    max_count: h1.origin.max_count.max(h2.origin.max_count),
                    ..h1.origin
                },
                h1.slot_byte_offset,
            ))
        }
        (
            SgprOrigin::LaneIndexedHeapDesc {
                def_inst_idx: d1,
                origin: h1,
            },
            SgprOrigin::LaneIndexedHeapDesc {
                def_inst_idx: d2,
                origin: h2,
            },
        ) if h1.shift == h2.shift && h1.stride == h2.stride && h1.window_base == h2.window_base => {
            record_def_alias(def_aliases, d1, d2);
            SgprOrigin::LaneIndexedHeapDesc {
                def_inst_idx: d1.min(d2),
                origin: LaneIndexedHeapSource {
                    max_count: h1.max_count.max(h2.max_count),
                    ..h1
                },
            }
        }
        (
            SgprOrigin::VbDesc {
                def_inst_idx: d1,
                vb_slot: v1,
            },
            SgprOrigin::VbDesc {
                def_inst_idx: d2,
                vb_slot: v2,
            },
        ) if v1 == v2 => {
            record_def_alias(def_aliases, d1, d2);
            SgprOrigin::VbDesc {
                def_inst_idx: d1.min(d2),
                vb_slot: v1,
            }
        }
        (
            SgprOrigin::RawTableDesc {
                def_inst_idx: d1,
                table_sbase: b1,
                table_offset: o1,
                is_dynamic: dyn1,
            },
            SgprOrigin::RawTableDesc {
                def_inst_idx: d2,
                table_sbase: b2,
                table_offset: o2,
                is_dynamic: dyn2,
            },
        ) if b1 == b2 && o1 == o2 && dyn1 == dyn2 => {
            record_def_alias(def_aliases, d1, d2);
            SgprOrigin::RawTableDesc {
                def_inst_idx: d1.min(d2),
                table_sbase: b1,
                table_offset: o1,
                is_dynamic: dyn1,
            }
        }
        (
            SgprOrigin::PatchedDescWord {
                def_inst_idx: d1,
                base: b1,
            },
            other,
        )
        | (
            other,
            SgprOrigin::PatchedDescWord {
                def_inst_idx: d1,
                base: b1,
            },
        ) if patched_desc_word_of(other).is_some_and(|(_, b2)| b1 == b2) => {
            if let Some((d2, _)) = patched_desc_word_of(other) {
                record_def_alias(def_aliases, d1, d2);
                SgprOrigin::PatchedDescWord {
                    def_inst_idx: d1.min(d2),
                    base: b1,
                }
            } else {
                SgprOrigin::Unknown
            }
        }
        (
            SgprOrigin::ConstImmediate { value: v1, .. },
            SgprOrigin::ConstImmediate { value: v2, .. },
        ) => SgprOrigin::ConstImmediate {
            def_inst_idx: inst_idx,
            value: if v1 == v2 { v1 } else { None },
        },
        (
            SgprOrigin::LaneIndex {
                max_count,
                window_base: None,
            },
            SgprOrigin::ConstImmediate { value: Some(c), .. },
        )
        | (
            SgprOrigin::ConstImmediate { value: Some(c), .. },
            SgprOrigin::LaneIndex {
                max_count,
                window_base: None,
            },
        ) if c < MAX_LANE_INDEXED_WINDOW => SgprOrigin::LaneIndex {
            max_count: max_count.map(|m| m.max(c + 1).min(MAX_LANE_INDEXED_WINDOW)),
            window_base: None,
        },
        (known, SgprOrigin::Unknown | SgprOrigin::ConstImmediate { .. })
        | (SgprOrigin::Unknown | SgprOrigin::ConstImmediate { .. }, known)
            if is_known_descriptor_or_table(known) =>
        {
            known
        }
        _ => merge_divergent_desc(a, b, divergent_def_aliases),
    }
}

/// Returns `true` for low-bit pointer alignment masks `& ~((1 << k) - 1)` for `k in 0..=12`
/// (e.g., `0xFFFFFFFF`, `0xFFFFFFFC`, `0xFFFFFFE0`, `0xFFFFFF00`, `0xFFFFF000` — covering up to
/// 4 KiB page / CBV / descriptor-table alignment).
pub(super) fn is_pointer_align_mask(mask: u32) -> bool {
    let cleared = !mask;
    cleared <= 4095 && cleared.wrapping_add(1).is_power_of_two()
}

pub(super) fn apply_const_offset(origin: SgprOrigin, delta: i32) -> SgprOrigin {
    if delta.unsigned_abs() > 0x0100_0000 {
        return SgprOrigin::Unknown;
    }
    match origin {
        SgprOrigin::UserTable {
            user_sgpr,
            byte_offset,
        } => SgprOrigin::UserTable {
            user_sgpr,
            byte_offset: byte_offset.saturating_add(delta),
        },
        SgprOrigin::VbTablePtr { byte_offset } => SgprOrigin::VbTablePtr {
            byte_offset: byte_offset.saturating_add(delta),
        },
        SgprOrigin::TableDesc {
            def_inst_idx,
            user_sgpr,
            table_byte_offset,
            addr_offset,
            cbv_dword,
        } => SgprOrigin::TableDesc {
            def_inst_idx,
            user_sgpr,
            table_byte_offset,
            addr_offset: addr_offset.saturating_add(delta),
            cbv_dword: if delta == 0 { cbv_dword } else { None },
        },
        SgprOrigin::BoundedByteOffset {
            idx_sgpr,
            base_byte_offset,
            max_elems,
            idx_shifted_by_2,
        } if delta >= 0 && delta % 4 == 0 => {
            if let Some(next_off) = base_byte_offset.checked_add(delta as u32) {
                SgprOrigin::BoundedByteOffset {
                    idx_sgpr,
                    base_byte_offset: next_off,
                    max_elems,
                    idx_shifted_by_2,
                }
            } else {
                SgprOrigin::Unknown
            }
        }
        SgprOrigin::MaskedUserSgpr { .. } if delta == 0 => origin,
        SgprOrigin::PcRelative {
            byte_offset,
            is_hi: false,
        } => SgprOrigin::PcRelative {
            byte_offset: byte_offset.saturating_add(delta),
            is_hi: false,
        },
        SgprOrigin::PcRelative {
            byte_offset,
            is_hi: true,
        } if delta == 0 => SgprOrigin::PcRelative {
            byte_offset,
            is_hi: true,
        },
        SgprOrigin::IndexedCbvPtr {
            def_inst_idx,
            cbv,
            base_byte_offset,
            index_offset,
        } if delta % 4 == 0 => {
            let next = i64::from(base_byte_offset) + i64::from(delta);
            if (0..=0x0100_0000).contains(&next) {
                SgprOrigin::IndexedCbvPtr {
                    def_inst_idx,
                    cbv,
                    base_byte_offset: next as u32,
                    index_offset,
                }
            } else {
                SgprOrigin::Unknown
            }
        }
        SgprOrigin::ScaledUserSgpr {
            user_sgpr,
            stride,
            shift,
            byte_offset,
        } => {
            let eff_stride = effective_heap_stride(stride, shift);
            if let Some(next_off) = add_scaled_user_offset(byte_offset, delta, eff_stride) {
                SgprOrigin::ScaledUserSgpr {
                    user_sgpr,
                    stride,
                    shift,
                    byte_offset: next_off,
                }
            } else {
                SgprOrigin::Unknown
            }
        }
        SgprOrigin::DynamicHeapPtr(h) => {
            let eff_stride = effective_heap_stride(h.origin.stride, h.origin.index_shift);
            if let Some(next_slot) = add_in_slot_offset(h.slot_byte_offset, delta, eff_stride) {
                SgprOrigin::DynamicHeapPtr(HeapOffset::with_offset(h.origin, next_slot))
            } else {
                SgprOrigin::Unknown
            }
        }
        SgprOrigin::CbvDword { .. } if delta == 0 => origin,
        SgprOrigin::ScaledCbvDword(h) => {
            let eff_stride = effective_heap_stride(h.origin.stride, h.origin.shift);
            if let Some(next_slot) = add_in_slot_offset(h.slot_byte_offset, delta, eff_stride) {
                SgprOrigin::ScaledCbvDword(HeapOffset::with_offset(h.origin, next_slot))
            } else {
                SgprOrigin::Unknown
            }
        }
        SgprOrigin::CbvIndexedHeapPtr(h) => {
            let eff_stride = effective_heap_stride(h.origin.stride, h.origin.shift);
            if let Some(next_slot) = add_in_slot_offset(h.slot_byte_offset, delta, eff_stride) {
                SgprOrigin::CbvIndexedHeapPtr(HeapOffset::with_offset(h.origin, next_slot))
            } else {
                SgprOrigin::Unknown
            }
        }
        SgprOrigin::BoundedScaledCbvDword {
            load_inst_idx,
            idx_sgpr,
            cbv,
            base_byte_offset,
            max_elems,
            shift,
            slot_byte_offset,
            idx_shifted_by_2,
        } => {
            let eff_stride = effective_heap_stride(0, u32::from(shift));
            if let Some(next_slot) = add_in_slot_offset(slot_byte_offset, delta, eff_stride) {
                SgprOrigin::BoundedScaledCbvDword {
                    load_inst_idx,
                    idx_sgpr,
                    cbv,
                    base_byte_offset,
                    max_elems,
                    shift,
                    slot_byte_offset: next_slot,
                    idx_shifted_by_2,
                }
            } else {
                SgprOrigin::Unknown
            }
        }
        SgprOrigin::BoundedCbvIndexedHeapPtr {
            load_inst_idx,
            idx_sgpr,
            cbv,
            base_byte_offset,
            max_elems,
            shift,
            slot_byte_offset,
            idx_shifted_by_2,
        } => {
            let eff_stride = effective_heap_stride(0, u32::from(shift));
            if let Some(next_slot) = add_in_slot_offset(slot_byte_offset, delta, eff_stride) {
                SgprOrigin::BoundedCbvIndexedHeapPtr {
                    load_inst_idx,
                    idx_sgpr,
                    cbv,
                    base_byte_offset,
                    max_elems,
                    shift,
                    slot_byte_offset: next_slot,
                    idx_shifted_by_2,
                }
            } else {
                SgprOrigin::Unknown
            }
        }
        SgprOrigin::LaneIndex {
            max_count,
            window_base,
        } => {
            if delta == 0 {
                origin
            } else if delta > 0 && (delta as u32) < MAX_LANE_INDEXED_WINDOW {
                SgprOrigin::LaneIndex {
                    max_count: max_count
                        .map(|m| m.saturating_add(delta as u32).min(MAX_LANE_INDEXED_WINDOW)),
                    window_base,
                }
            } else {
                SgprOrigin::Unknown
            }
        }
        SgprOrigin::ScaledLaneIndex(h) => {
            let eff_stride = effective_heap_stride(h.origin.stride, h.origin.shift);
            if let Some(next_slot) = add_in_slot_offset(h.slot_byte_offset, delta, eff_stride) {
                SgprOrigin::ScaledLaneIndex(HeapOffset::with_offset(h.origin, next_slot))
            } else {
                SgprOrigin::Unknown
            }
        }
        SgprOrigin::LaneIndexedHeapPtr(h) => {
            let eff_stride = effective_heap_stride(h.origin.stride, h.origin.shift);
            if let Some(next_slot) = add_in_slot_offset(h.slot_byte_offset, delta, eff_stride) {
                SgprOrigin::LaneIndexedHeapPtr(HeapOffset::with_offset(h.origin, next_slot))
            } else {
                SgprOrigin::Unknown
            }
        }
        // Adding a constant byte offset to a loaded DynamicHeapDesc / CbvIndexedHeapDesc /
        // LaneIndexedHeapDesc V# base address (or 2-level CBV VA) still references the exact same
        // heap binding.
        SgprOrigin::DynamicHeapDesc { .. }
        | SgprOrigin::CbvIndexedHeapDesc { .. }
        | SgprOrigin::LaneIndexedHeapDesc { .. }
        | SgprOrigin::DivergentDesc { .. } => origin,
        SgprOrigin::VbDesc { .. } if delta == 0 => origin,
        SgprOrigin::RawTableDesc { .. } if delta == 0 => origin,
        SgprOrigin::PatchedDescWord {
            base: PatchedDescBase::RootDescriptor { .. },
            ..
        } => origin,
        SgprOrigin::PatchedDescWord { .. } if delta == 0 => origin,
        _ => SgprOrigin::Unknown,
    }
}

pub(super) fn apply_or_const(origin: SgprOrigin, imm: u32, inst_idx: usize) -> SgprOrigin {
    if imm == 0 {
        return origin;
    }
    if imm == u32::MAX {
        return SgprOrigin::ConstImmediate {
            def_inst_idx: inst_idx,
            value: Some(u32::MAX),
        };
    }
    match origin {
        SgprOrigin::ConstImmediate { value, .. } => SgprOrigin::ConstImmediate {
            def_inst_idx: inst_idx,
            value: value.map(|v| v | imm),
        },
        // LLVM `or disjoint` optimization on aligned descriptor-table pointers:
        // `(table_base + off) | imm == table_base + (off + imm)` when `off & imm == 0`.
        SgprOrigin::UserTable {
            user_sgpr,
            byte_offset,
        } if imm < 0x0010_0000 && byte_offset >= 0 && ((byte_offset as u32) & imm) == 0 => {
            SgprOrigin::UserTable {
                user_sgpr,
                byte_offset: byte_offset.saturating_add(imm as i32),
            }
        }
        SgprOrigin::PcRelative {
            byte_offset,
            is_hi: false,
        } if imm < 0x0010_0000 && byte_offset >= 0 && ((byte_offset as u32) & imm) == 0 => {
            SgprOrigin::PcRelative {
                byte_offset: byte_offset.saturating_add(imm as i32),
                is_hi: false,
            }
        }
        SgprOrigin::PcRelative {
            byte_offset,
            is_hi: true,
        } => SgprOrigin::PcRelative {
            byte_offset,
            is_hi: true,
        },
        SgprOrigin::IndexedCbvPtr {
            def_inst_idx,
            cbv,
            base_byte_offset,
            index_offset,
        } => {
            if let Some(next_off) =
                or_scaled_user_offset(base_byte_offset, imm, index_offset.stride)
            {
                SgprOrigin::IndexedCbvPtr {
                    def_inst_idx,
                    cbv,
                    base_byte_offset: next_off,
                    index_offset,
                }
            } else {
                SgprOrigin::Unknown
            }
        }
        // LLVM `or disjoint` byte offset on aligned scaled user SGPRs (e.g. `(idx << 5) | 16`
        // for T# words 4..7 or `(idx * 336) | 4/8/12` since 336 is 16-byte aligned).
        SgprOrigin::ScaledUserSgpr {
            user_sgpr,
            stride,
            shift,
            byte_offset,
        } => {
            let eff_stride = effective_heap_stride(stride, shift);
            if let Some(next_off) = or_scaled_user_offset(byte_offset, imm, eff_stride) {
                SgprOrigin::ScaledUserSgpr {
                    user_sgpr,
                    stride,
                    shift,
                    byte_offset: next_off,
                }
            } else {
                SgprOrigin::Unknown
            }
        }
        SgprOrigin::DynamicHeapPtr(h) => {
            let eff_stride = effective_heap_stride(h.origin.stride, h.origin.index_shift);
            if let Some(next_slot) = or_in_slot_offset(h.slot_byte_offset, imm, eff_stride) {
                SgprOrigin::DynamicHeapPtr(HeapOffset::with_offset(h.origin, next_slot))
            } else {
                SgprOrigin::Unknown
            }
        }
        SgprOrigin::ScaledCbvDword(h) => {
            let eff_stride = effective_heap_stride(h.origin.stride, h.origin.shift);
            if let Some(next_slot) = or_in_slot_offset(h.slot_byte_offset, imm, eff_stride) {
                SgprOrigin::ScaledCbvDword(HeapOffset::with_offset(h.origin, next_slot))
            } else {
                SgprOrigin::Unknown
            }
        }
        SgprOrigin::CbvIndexedHeapPtr(h) => {
            let eff_stride = effective_heap_stride(h.origin.stride, h.origin.shift);
            if let Some(next_slot) = or_in_slot_offset(h.slot_byte_offset, imm, eff_stride) {
                SgprOrigin::CbvIndexedHeapPtr(HeapOffset::with_offset(h.origin, next_slot))
            } else {
                SgprOrigin::Unknown
            }
        }
        SgprOrigin::ScaledLaneIndex(h) => {
            let eff_stride = effective_heap_stride(h.origin.stride, h.origin.shift);
            if let Some(next_slot) = or_in_slot_offset(h.slot_byte_offset, imm, eff_stride) {
                SgprOrigin::ScaledLaneIndex(HeapOffset::with_offset(h.origin, next_slot))
            } else {
                SgprOrigin::Unknown
            }
        }
        SgprOrigin::LaneIndexedHeapPtr(h) => {
            let eff_stride = effective_heap_stride(h.origin.stride, h.origin.shift);
            if let Some(next_slot) = or_in_slot_offset(h.slot_byte_offset, imm, eff_stride) {
                SgprOrigin::LaneIndexedHeapPtr(HeapOffset::with_offset(h.origin, next_slot))
            } else {
                SgprOrigin::Unknown
            }
        }
        SgprOrigin::BoundedScaledCbvDword {
            load_inst_idx,
            idx_sgpr,
            cbv,
            base_byte_offset,
            max_elems,
            shift,
            slot_byte_offset,
            idx_shifted_by_2,
        } => {
            let eff_stride = effective_heap_stride(0, u32::from(shift));
            if let Some(next_slot) = or_in_slot_offset(slot_byte_offset, imm, eff_stride) {
                SgprOrigin::BoundedScaledCbvDword {
                    load_inst_idx,
                    idx_sgpr,
                    cbv,
                    base_byte_offset,
                    max_elems,
                    shift,
                    slot_byte_offset: next_slot,
                    idx_shifted_by_2,
                }
            } else {
                SgprOrigin::Unknown
            }
        }
        SgprOrigin::BoundedCbvIndexedHeapPtr {
            load_inst_idx,
            idx_sgpr,
            cbv,
            base_byte_offset,
            max_elems,
            shift,
            slot_byte_offset,
            idx_shifted_by_2,
        } => {
            let eff_stride = effective_heap_stride(0, u32::from(shift));
            if let Some(next_slot) = or_in_slot_offset(slot_byte_offset, imm, eff_stride) {
                SgprOrigin::BoundedCbvIndexedHeapPtr {
                    load_inst_idx,
                    idx_sgpr,
                    cbv,
                    base_byte_offset,
                    max_elems,
                    shift,
                    slot_byte_offset: next_slot,
                    idx_shifted_by_2,
                }
            } else {
                SgprOrigin::Unknown
            }
        }
        // GFX10.3 synthesized root V# word-1 attribute/stride patching (e.g. `s_or_b32 w1, w1, stride<<16`).
        SgprOrigin::UserTable { user_sgpr, .. }
        | SgprOrigin::MaskedUserSgpr { user_sgpr, .. }
        | SgprOrigin::CbvDword {
            cbv: CbvRefSource::RootConstants { user_sgpr },
            byte_offset: 0,
            bit_offset: 0,
            ..
        } => SgprOrigin::PatchedDescWord {
            def_inst_idx: inst_idx,
            base: PatchedDescBase::RootDescriptor { user_sgpr },
        },
        // GFX10.3 synthesized 1-level or 2-level table-loaded V# word-1 patching after 48-bit VA
        // masking (`s_load_dwordx2` -> `s_and_b32 w1, w1, 0xFFFF` -> `s_or_b32 w1, w1, stride<<16`).
        SgprOrigin::CbvDword {
            cbv,
            byte_offset,
            bit_offset: 0,
            ..
        } if cbv_table_slot_offset(cbv, byte_offset).is_some() => {
            let (user_sgpr, table_byte_offset) = cbv_table_slot_offset(cbv, byte_offset).unwrap();
            SgprOrigin::PatchedDescWord {
                def_inst_idx: inst_idx,
                base: PatchedDescBase::Table {
                    user_sgpr,
                    table_byte_offset,
                },
            }
        }
        SgprOrigin::VbTablePtr { byte_offset }
            if imm < 0x0010_0000 && byte_offset >= 0 && ((byte_offset as u32) & imm) == 0 =>
        {
            SgprOrigin::VbTablePtr {
                byte_offset: byte_offset.saturating_add(imm as i32),
            }
        }
        SgprOrigin::TableDesc {
            def_inst_idx,
            user_sgpr,
            table_byte_offset,
            addr_offset,
            ..
        } if imm < 0x0010_0000 && addr_offset >= 0 && ((addr_offset as u32) & imm) == 0 => {
            SgprOrigin::TableDesc {
                def_inst_idx,
                user_sgpr,
                table_byte_offset,
                addr_offset: addr_offset.saturating_add(imm as i32),
                cbv_dword: None,
            }
        }
        SgprOrigin::DynamicHeapDesc { .. }
        | SgprOrigin::CbvIndexedHeapDesc { .. }
        | SgprOrigin::LaneIndexedHeapDesc { .. }
            if imm < 0x0010_0000 =>
        {
            origin
        }
        SgprOrigin::DivergentDesc { .. } => origin,
        // GFX10.3 V#/T# in-place descriptor word patching (e.g. OOB_SELECT, format/type/mip/DCC/stride).
        other => {
            if let Some((def_inst_idx, base)) = patched_desc_word_of(other) {
                SgprOrigin::PatchedDescWord { def_inst_idx, base }
            } else {
                SgprOrigin::Unknown
            }
        }
    }
}

pub(super) fn apply_and_const(origin: SgprOrigin, mask: u32, inst_idx: usize) -> SgprOrigin {
    if mask == u32::MAX {
        return origin;
    }
    if mask == 0 {
        return SgprOrigin::ConstImmediate {
            def_inst_idx: inst_idx,
            value: Some(0),
        };
    }
    match origin {
        SgprOrigin::ConstImmediate { value, .. } => SgprOrigin::ConstImmediate {
            def_inst_idx: inst_idx,
            value: value.map(|v| v & mask),
        },
        SgprOrigin::UserTable {
            user_sgpr,
            byte_offset,
        } if is_pointer_align_mask(mask) => SgprOrigin::UserTable {
            user_sgpr,
            byte_offset: if byte_offset >= 0 {
                ((byte_offset as u32) & mask) as i32
            } else {
                byte_offset
            },
        },
        SgprOrigin::UserTable {
            user_sgpr,
            byte_offset: 0,
        } if mask != 0 && mask.wrapping_add(1).is_power_of_two() && mask >= 0x00FF_FFFF => {
            SgprOrigin::MaskedUserSgpr { user_sgpr, mask }
        }
        SgprOrigin::PcRelative {
            byte_offset,
            is_hi: false,
        } if is_pointer_align_mask(mask) => SgprOrigin::PcRelative {
            byte_offset: if byte_offset >= 0 {
                ((byte_offset as u32) & mask) as i32
            } else {
                byte_offset
            },
            is_hi: false,
        },
        SgprOrigin::PcRelative {
            byte_offset,
            is_hi: true,
        } => SgprOrigin::PcRelative {
            byte_offset,
            is_hi: true,
        },
        SgprOrigin::UserTable {
            user_sgpr,
            byte_offset: 0,
        } => SgprOrigin::CbvDword {
            cbv: CbvRefSource::RootConstants { user_sgpr },
            byte_offset: 0,
            bit_offset: 0,
            mask,
            index_offset: None,
        },
        SgprOrigin::MaskedUserSgpr {
            user_sgpr,
            mask: prev_mask,
        } => {
            let combined = prev_mask & mask;
            if combined == 0 {
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(0),
                }
            } else if combined.wrapping_add(1).is_power_of_two() && combined >= 0x00FF_FFFF {
                SgprOrigin::MaskedUserSgpr {
                    user_sgpr,
                    mask: combined,
                }
            } else {
                SgprOrigin::CbvDword {
                    cbv: CbvRefSource::RootConstants { user_sgpr },
                    byte_offset: 0,
                    bit_offset: 0,
                    mask: combined,
                    index_offset: None,
                }
            }
        }
        SgprOrigin::CbvDword {
            cbv,
            byte_offset,
            bit_offset,
            mask: prev_mask,
            index_offset,
        } => {
            let combined = prev_mask & mask;
            if combined == 0 {
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(0),
                }
            } else {
                SgprOrigin::CbvDword {
                    cbv,
                    byte_offset,
                    bit_offset,
                    mask: combined,
                    index_offset,
                }
            }
        }
        SgprOrigin::ScaledCbvDword(mut h) => {
            if is_pointer_align_mask(mask) && (h.origin.stride & !mask) == 0 {
                h.slot_byte_offset = (u32::from(h.slot_byte_offset) & mask) as u8;
                SgprOrigin::ScaledCbvDword(h)
            } else if h.slot_byte_offset == 0
                && h.origin.shift < 32
                && (mask & ((1u32 << h.origin.shift).wrapping_sub(1))) == 0
            {
                let combined = h.origin.mask & (mask >> h.origin.shift);
                if combined == 0 {
                    SgprOrigin::ConstImmediate {
                        def_inst_idx: inst_idx,
                        value: Some(0),
                    }
                } else {
                    h.origin.mask = combined;
                    SgprOrigin::ScaledCbvDword(h)
                }
            } else {
                SgprOrigin::Unknown
            }
        }
        SgprOrigin::VbTablePtr { byte_offset } if is_pointer_align_mask(mask) => {
            SgprOrigin::VbTablePtr {
                byte_offset: if byte_offset >= 0 {
                    ((byte_offset as u32) & mask) as i32
                } else {
                    byte_offset
                },
            }
        }
        SgprOrigin::DynamicHeapPtr(mut h) if is_pointer_align_mask(mask) => {
            h.slot_byte_offset = (u32::from(h.slot_byte_offset) & mask) as u8;
            SgprOrigin::DynamicHeapPtr(h)
        }
        SgprOrigin::CbvIndexedHeapPtr(mut h) if is_pointer_align_mask(mask) => {
            h.slot_byte_offset = (u32::from(h.slot_byte_offset) & mask) as u8;
            SgprOrigin::CbvIndexedHeapPtr(h)
        }
        SgprOrigin::LaneIndex {
            max_count,
            window_base,
        } => {
            let bound = lane_bound_from_upper_inclusive(mask);
            match window_base {
                None => SgprOrigin::LaneIndex {
                    max_count: Some(tighten_lane_max_count(max_count, bound)),
                    window_base: None,
                },
                Some(wb) if mask >= 0x00FF_FFFF => SgprOrigin::LaneIndex {
                    max_count,
                    window_base: Some(wb),
                },
                Some(_) => SgprOrigin::LaneIndex {
                    max_count: Some(bound),
                    window_base: None,
                },
            }
        }
        SgprOrigin::ScaledLaneIndex(mut h) => {
            if is_pointer_align_mask(mask) && (h.origin.stride & !mask) == 0 {
                h.slot_byte_offset = (u32::from(h.slot_byte_offset) & mask) as u8;
                SgprOrigin::ScaledLaneIndex(h)
            } else if h.slot_byte_offset == 0
                && h.origin.shift < 32
                && (mask & ((1u32 << h.origin.shift).wrapping_sub(1))) == 0
            {
                let unshifted = mask >> h.origin.shift;
                if unshifted == 0 {
                    SgprOrigin::ConstImmediate {
                        def_inst_idx: inst_idx,
                        value: Some(0),
                    }
                } else {
                    let bound = lane_bound_from_upper_inclusive(unshifted);
                    if h.origin.window_base.is_none() {
                        h.origin.max_count =
                            h.origin.max_count.min(bound).clamp(1, MAX_LANE_INDEXED_WINDOW);
                        SgprOrigin::ScaledLaneIndex(h)
                    } else if unshifted >= 0x00FF_FFFF {
                        SgprOrigin::ScaledLaneIndex(h)
                    } else {
                        h.origin.window_base = None;
                        h.origin.max_count = bound;
                        SgprOrigin::ScaledLaneIndex(h)
                    }
                }
            } else {
                SgprOrigin::Unknown
            }
        }
        SgprOrigin::LaneIndexedHeapPtr(mut h) if is_pointer_align_mask(mask) => {
            h.slot_byte_offset = (u32::from(h.slot_byte_offset) & mask) as u8;
            SgprOrigin::LaneIndexedHeapPtr(h)
        }
        SgprOrigin::DynamicHeapDesc { .. }
        | SgprOrigin::CbvIndexedHeapDesc { .. }
        | SgprOrigin::LaneIndexedHeapDesc { .. }
            if is_pointer_align_mask(mask) =>
        {
            origin
        }
        SgprOrigin::DivergentDesc { .. } => origin,
        SgprOrigin::ScaledUserSgpr {
            user_sgpr,
            stride,
            shift,
            byte_offset,
        } if is_pointer_align_mask(mask) && (stride & !mask) == 0 => SgprOrigin::ScaledUserSgpr {
            user_sgpr,
            stride,
            shift,
            byte_offset: byte_offset & mask,
        },
        SgprOrigin::TableDesc {
            def_inst_idx,
            user_sgpr,
            table_byte_offset,
            addr_offset,
            cbv_dword,
        } if is_pointer_align_mask(mask) => SgprOrigin::TableDesc {
            def_inst_idx,
            user_sgpr,
            table_byte_offset,
            addr_offset: if addr_offset >= 0 {
                ((addr_offset as u32) & mask) as i32
            } else {
                addr_offset
            },
            cbv_dword,
        },
        // GFX10.3 structured-buffer V# word-1 stride clear (`0xc000ffff`) and word-3 OOB_SELECT
        // clear (`0xcfffffff`), preserving descriptor provenance strictly for V#/T# recovery.
        other if matches!(mask, 0xC000_FFFF | 0xCFFF_FFFF) => {
            if let Some((def_inst_idx, base)) = patched_desc_word_of(other) {
                SgprOrigin::PatchedDescWord { def_inst_idx, base }
            } else {
                SgprOrigin::Unknown
            }
        }
        SgprOrigin::TableDesc {
            cbv_dword: Some((cbv, byte_offset)),
            addr_offset: 0,
            ..
        } => SgprOrigin::CbvDword {
            cbv,
            byte_offset,
            bit_offset: 0,
            mask,
            index_offset: None,
        },
        // Non-CBV-dword descriptor words (loaded heap V#/T#/S#, VbDesc, already-patched words,
        // or non-CBV-dword TableDesc) masked in place retain `PatchedDescWord` for V#/T# recovery.
        other => {
            if let Some((def_inst_idx, base)) = patched_desc_word_of(other) {
                SgprOrigin::PatchedDescWord { def_inst_idx, base }
            } else {
                SgprOrigin::Unknown
            }
        }
    }
}

pub(super) fn apply_lshr_const(origin: SgprOrigin, shr: u32, inst_idx: usize) -> SgprOrigin {
    if shr >= 32 {
        return SgprOrigin::Unknown;
    }
    if shr == 0 {
        return origin;
    }
    match origin {
        SgprOrigin::CbvDword {
            cbv,
            byte_offset,
            bit_offset,
            mask,
            index_offset,
        } => {
            let new_mask = mask >> shr;
            if new_mask == 0 {
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(0),
                }
            } else if let Some(new_bit) = bit_offset.checked_add(shr)
                && new_bit < 32
            {
                SgprOrigin::CbvDword {
                    cbv,
                    byte_offset,
                    bit_offset: new_bit,
                    mask: new_mask,
                    index_offset,
                }
            } else {
                SgprOrigin::Unknown
            }
        }
        SgprOrigin::TableDesc {
            cbv_dword: Some((cbv, byte_offset)),
            addr_offset: 0,
            ..
        } => SgprOrigin::CbvDword {
            cbv,
            byte_offset,
            bit_offset: shr,
            mask: u32::MAX >> shr,
            index_offset: None,
        },
        SgprOrigin::UserTable {
            user_sgpr,
            byte_offset: 0,
        } => SgprOrigin::CbvDword {
            cbv: CbvRefSource::RootConstants { user_sgpr },
            byte_offset: 0,
            bit_offset: shr,
            mask: u32::MAX >> shr,
            index_offset: None,
        },
        SgprOrigin::MaskedUserSgpr { user_sgpr, mask } => {
            let new_mask = mask >> shr;
            if new_mask == 0 {
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(0),
                }
            } else {
                SgprOrigin::CbvDword {
                    cbv: CbvRefSource::RootConstants { user_sgpr },
                    byte_offset: 0,
                    bit_offset: shr,
                    mask: new_mask,
                    index_offset: None,
                }
            }
        }
        // 32-bit SALU high-word unpack of a `RightShiftedPtr`:
        // `s_lshl_b32 lo, packed, sh; s_lshr_b32 hi, packed, 32 - sh`.
        SgprOrigin::RightShiftedPtr {
            def_inst_idx,
            user_sgpr,
            table_byte_offset,
            shift,
            is_hi: false,
        } if (1..=16).contains(&shift) && shr == 32 - u32::from(shift) => match table_byte_offset {
            Some(off) => SgprOrigin::TableDesc {
                def_inst_idx,
                user_sgpr,
                table_byte_offset: off.saturating_add(4),
                addr_offset: 0,
                cbv_dword: None,
            },
            None => SgprOrigin::UserTable {
                user_sgpr: user_sgpr.saturating_add(1),
                byte_offset: 0,
            },
        },
        SgprOrigin::ScaledCbvDword(h) if h.slot_byte_offset == 0 && h.origin.shift < 32 => {
            let eff_mask = h.origin.mask & (u32::MAX >> h.origin.shift);
            if eff_mask == 0 {
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(0),
                }
            } else if shr <= h.origin.shift {
                let new_shift = h.origin.shift - shr;
                SgprOrigin::ScaledCbvDword(HeapOffset::new(CbvIndexedHeapSource {
                    shift: new_shift,
                    mask: eff_mask,
                    stride: 1u32 << new_shift,
                    ..h.origin
                }))
            } else {
                let extra = shr - h.origin.shift;
                let new_mask = eff_mask >> extra;
                if new_mask == 0 {
                    SgprOrigin::ConstImmediate {
                        def_inst_idx: inst_idx,
                        value: Some(0),
                    }
                } else if let Some(new_bit) = h.origin.bit_offset.checked_add(extra)
                    && new_bit < 32
                {
                    SgprOrigin::CbvDword {
                        cbv: h.origin.cbv,
                        byte_offset: h.origin.byte_offset,
                        bit_offset: new_bit,
                        mask: new_mask,
                        index_offset: h.origin.index_offset,
                    }
                } else {
                    SgprOrigin::Unknown
                }
            }
        }
        SgprOrigin::LaneIndex {
            max_count,
            window_base: None,
        } => {
            let shifted_prev = max_count.map(|m| (((m - 1) >> shr) + 1).clamp(1, MAX_LANE_INDEXED_WINDOW));
            let shifted_type = if shr >= 24 {
                Some((1u32 << (32 - shr)).min(MAX_LANE_INDEXED_WINDOW))
            } else {
                None
            };
            let next_max = match (shifted_prev, shifted_type) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(a), None) | (None, Some(a)) => Some(a),
                (None, None) => None,
            };
            SgprOrigin::LaneIndex {
                max_count: next_max,
                window_base: None,
            }
        }
        SgprOrigin::ScaledLaneIndex(h)
            if h.slot_byte_offset == 0 && h.origin.shift < 32 && shr <= h.origin.shift =>
        {
            let new_shift = h.origin.shift - shr;
            if new_shift == 0
                && (h.origin.stride == 0 || h.origin.stride == (1u32 << h.origin.shift))
            {
                SgprOrigin::LaneIndex {
                    max_count: Some(h.origin.max_count),
                    window_base: h.origin.window_base,
                }
            } else {
                let new_stride = if h.origin.stride != 0 {
                    h.origin.stride >> shr
                } else {
                    1u32 << new_shift
                };
                SgprOrigin::ScaledLaneIndex(HeapOffset::new(LaneIndexedHeapSource {
                    shift: new_shift,
                    stride: new_stride,
                    ..h.origin
                }))
            }
        }
        _ => SgprOrigin::Unknown,
    }
}

/// Arithmetic right shift `origin >> shr` (`s_ashr_i32` / `v_ashrrev_i32`): bit-exact with
/// logical right shift whenever `origin` is statically proven non-negative (sign bit 0).
pub(super) fn apply_ashr_const(origin: SgprOrigin, shr: u32, inst_idx: usize) -> SgprOrigin {
    if shr >= 32 {
        return SgprOrigin::Unknown;
    }
    if shr == 0 {
        return origin;
    }
    if is_proven_non_negative(origin) {
        apply_lshr_const(origin, shr, inst_idx)
    } else {
        SgprOrigin::Unknown
    }
}

/// Signed bitfield extract (`s_bfe_i32`): bit-exact with `apply_bfe_u32_const` whenever the
/// extracted field's sign bit is statically proven 0 (or width == 0).
pub(super) fn apply_bfe_i32_const(origin: SgprOrigin, param: u32, inst_idx: usize) -> SgprOrigin {
    let off = param & 31;
    let width = (param >> 16) & 0x7F;
    if width == 0 {
        return SgprOrigin::ConstImmediate {
            def_inst_idx: inst_idx,
            value: Some(0),
        };
    }
    if let Some(m) = origin_proven_bitmask(origin) {
        let shifted_m = m.wrapping_shr(off);
        let sign_bit = if width >= 32 {
            0x8000_0000u32
        } else {
            1u32 << (width - 1)
        };
        if (shifted_m & sign_bit) == 0 {
            return apply_bfe_u32_const(origin, param, inst_idx);
        }
    }
    SgprOrigin::Unknown
}

pub(super) fn apply_bfe_u32_const(origin: SgprOrigin, param: u32, inst_idx: usize) -> SgprOrigin {
    let off = param & 31;
    let width = (param >> 16) & 0x7F;
    if width == 0 {
        return SgprOrigin::ConstImmediate {
            def_inst_idx: inst_idx,
            value: Some(0),
        };
    }
    if let SgprOrigin::LaneIndex {
        max_count,
        window_base,
    } = origin
    {
        let bfe_bound = if width < 8 {
            1u32 << width
        } else {
            MAX_LANE_INDEXED_WINDOW
        };
        let next_max = if off == 0 && window_base.is_none() {
            tighten_lane_max_count(max_count, bfe_bound)
        } else {
            bfe_bound
        };
        return SgprOrigin::LaneIndex {
            max_count: Some(next_max),
            window_base: None,
        };
    }
    let bfe_mask = if width >= 32 {
        u32::MAX
    } else {
        (1u32 << width) - 1
    };
    if matches!(
        origin,
        SgprOrigin::ScaledCbvDword(_) | SgprOrigin::ScaledLaneIndex(_)
    ) {
        let shifted = apply_lshr_const(origin, off, inst_idx);
        return apply_and_const(shifted, bfe_mask, inst_idx);
    }
    let (cbv, byte_offset, prev_bit, prev_mask, index_offset) = match origin {
        SgprOrigin::CbvDword {
            cbv,
            byte_offset,
            bit_offset,
            mask,
            index_offset,
        } => (cbv, byte_offset, bit_offset, mask, index_offset),
        SgprOrigin::TableDesc {
            cbv_dword: Some((cbv, byte_offset)),
            addr_offset: 0,
            ..
        } => (cbv, byte_offset, 0, u32::MAX, None),
        SgprOrigin::UserTable {
            user_sgpr,
            byte_offset: 0,
        } => (CbvRefSource::RootConstants { user_sgpr }, 0, 0, u32::MAX, None),
        SgprOrigin::MaskedUserSgpr { user_sgpr, mask } => {
            (CbvRefSource::RootConstants { user_sgpr }, 0, 0, mask, None)
        }
        _ => return SgprOrigin::Unknown,
    };
    let Some(new_bit) = prev_bit.checked_add(off) else {
        return SgprOrigin::Unknown;
    };
    if new_bit >= 32 {
        return SgprOrigin::Unknown;
    }
    let new_mask = (prev_mask >> off) & bfe_mask;
    if new_mask == 0 {
        SgprOrigin::ConstImmediate {
            def_inst_idx: inst_idx,
            value: Some(0),
        }
    } else {
        SgprOrigin::CbvDword {
            cbv,
            byte_offset,
            bit_offset: new_bit,
            mask: new_mask,
            index_offset,
        }
    }
}

pub(super) fn scaled_user_sgpr_affine(origin: SgprOrigin) -> Option<(u32, u32, u32)> {
    match origin {
        SgprOrigin::UserTable {
            user_sgpr,
            byte_offset,
        } if byte_offset >= 0 => Some((user_sgpr, 1, byte_offset as u32)),
        SgprOrigin::ScaledUserSgpr {
            user_sgpr,
            stride,
            byte_offset,
            ..
        } => Some((user_sgpr, stride, byte_offset)),
        _ => None,
    }
}

pub(super) fn make_scaled_user_sgpr_with_offset(
    user_sgpr: u32,
    stride: u32,
    byte_offset: u32,
) -> SgprOrigin {
    if stride == 0 {
        return SgprOrigin::Unknown;
    }
    SgprOrigin::ScaledUserSgpr {
        user_sgpr,
        stride,
        shift: if stride.is_power_of_two() {
            stride.trailing_zeros()
        } else {
            0
        },
        byte_offset,
    }
}

pub(super) fn scale_user_sgpr_by_shift(origin: SgprOrigin, shift: u32) -> SgprOrigin {
    if shift >= 32 {
        return SgprOrigin::Unknown;
    }
    if shift == 0 {
        return match origin {
            SgprOrigin::UserTable { byte_offset: 0, .. }
            | SgprOrigin::MaskedUserSgpr { .. }
            | SgprOrigin::ScaledUserSgpr { .. }
            | SgprOrigin::CbvDword { .. }
            | SgprOrigin::BoundedCbvDword { .. }
            | SgprOrigin::BoundedScaledCbvDword { .. }
            | SgprOrigin::ScaledCbvDword(_)
            | SgprOrigin::LaneIndex { .. }
            | SgprOrigin::ScaledLaneIndex(_)
            | SgprOrigin::TableDesc {
                cbv_dword: Some(_),
                addr_offset: 0,
                ..
            } => origin,
            _ => SgprOrigin::Unknown,
        };
    }
    let mult = 1u32 << shift;
    match origin {
        // 32-bit SALU low-word unpack of a `RightShiftedPtr`:
        // `s_lshl_b32 lo, packed, sh; s_lshr_b32 hi, packed, 32 - sh`.
        SgprOrigin::RightShiftedPtr {
            def_inst_idx,
            user_sgpr,
            table_byte_offset,
            shift: packed_sh,
            is_hi: false,
        } if (1..=16).contains(&packed_sh) && shift == u32::from(packed_sh) => {
            match table_byte_offset {
                Some(off) => SgprOrigin::TableDesc {
                    def_inst_idx,
                    user_sgpr,
                    table_byte_offset: off,
                    addr_offset: 0,
                    cbv_dword: None,
                },
                None => SgprOrigin::UserTable {
                    user_sgpr,
                    byte_offset: 0,
                },
            }
        }
        SgprOrigin::UserTable {
            user_sgpr,
            byte_offset,
        } if byte_offset >= 0 => match (byte_offset as u32).checked_mul(mult) {
            Some(new_off) if new_off <= 0x0100_0000 => SgprOrigin::ScaledUserSgpr {
                user_sgpr,
                stride: mult,
                shift,
                byte_offset: new_off,
            },
            _ => SgprOrigin::Unknown,
        },
        SgprOrigin::MaskedUserSgpr { user_sgpr, mask }
            if (!mask).wrapping_shl(shift) == 0 =>
        {
            SgprOrigin::ScaledUserSgpr {
                user_sgpr,
                stride: mult,
                shift,
                byte_offset: 0,
            }
        }
        SgprOrigin::MaskedUserSgpr { user_sgpr, mask } if mask != 0 => {
            SgprOrigin::ScaledCbvDword(HeapOffset::new(CbvIndexedHeapSource {
                cbv: CbvRefSource::RootConstants { user_sgpr },
                byte_offset: 0,
                shift,
                bit_offset: 0,
                mask,
                stride: mult,
                index_offset: None,
            }))
        }
        SgprOrigin::ScaledUserSgpr {
            user_sgpr,
            stride,
            byte_offset,
            ..
        } => match stride
            .checked_mul(mult)
            .zip(byte_offset.checked_mul(mult))
        {
            Some((new_stride, new_off)) if new_stride > 0 && new_off <= 0x0100_0000 => {
                make_scaled_user_sgpr_with_offset(user_sgpr, new_stride, new_off)
            }
            _ => SgprOrigin::Unknown,
        },
        SgprOrigin::CbvDword {
            cbv,
            byte_offset,
            bit_offset,
            mask,
            index_offset,
        } => SgprOrigin::ScaledCbvDword(HeapOffset::new(CbvIndexedHeapSource {
            cbv,
            byte_offset,
            shift,
            bit_offset,
            mask,
            stride: mult,
            index_offset,
        })),
        SgprOrigin::BoundedCbvDword {
            load_inst_idx,
            idx_sgpr,
            cbv,
            base_byte_offset,
            max_elems,
            idx_shifted_by_2,
        } => SgprOrigin::BoundedScaledCbvDword {
            load_inst_idx,
            idx_sgpr,
            cbv,
            base_byte_offset,
            max_elems,
            shift: shift as u8,
            slot_byte_offset: 0,
            idx_shifted_by_2,
        },
        SgprOrigin::BoundedScaledCbvDword {
            load_inst_idx,
            idx_sgpr,
            cbv,
            base_byte_offset,
            max_elems,
            shift: prev_shift,
            slot_byte_offset: 0,
            idx_shifted_by_2,
        } => match u32::from(prev_shift).checked_add(shift) {
            Some(new_shift) if new_shift < 32 => SgprOrigin::BoundedScaledCbvDword {
                load_inst_idx,
                idx_sgpr,
                cbv,
                base_byte_offset,
                max_elems,
                shift: new_shift as u8,
                slot_byte_offset: 0,
                idx_shifted_by_2,
            },
            _ => SgprOrigin::Unknown,
        },
        SgprOrigin::TableDesc {
            cbv_dword: Some((cbv, byte_offset)),
            addr_offset: 0,
            ..
        } => SgprOrigin::ScaledCbvDword(HeapOffset::new(CbvIndexedHeapSource {
            cbv,
            byte_offset,
            shift,
            bit_offset: 0,
            mask: u32::MAX,
            stride: mult,
            index_offset: None,
        })),
        SgprOrigin::ScaledCbvDword(h) if h.slot_byte_offset == 0 => {
            if h.origin.stride == 0 || h.origin.stride == (1u32 << h.origin.shift) {
                match h.origin.shift.checked_add(shift) {
                    Some(new_shift) if new_shift < 32 => {
                        SgprOrigin::ScaledCbvDword(HeapOffset::new(CbvIndexedHeapSource {
                            shift: new_shift,
                            stride: 1u32 << new_shift,
                            ..h.origin
                        }))
                    }
                    _ => SgprOrigin::Unknown,
                }
            } else {
                match h.origin.stride.checked_mul(mult) {
                    Some(new_stride) if new_stride > 0 => {
                        SgprOrigin::ScaledCbvDword(HeapOffset::new(CbvIndexedHeapSource {
                            shift: 0,
                            stride: new_stride,
                            ..h.origin
                        }))
                    }
                    _ => SgprOrigin::Unknown,
                }
            }
        }
        SgprOrigin::LaneIndex {
            max_count,
            window_base,
        } => SgprOrigin::ScaledLaneIndex(HeapOffset::new(LaneIndexedHeapSource {
            max_count: finalize_lane_max_count(max_count),
            shift,
            stride: mult,
            window_base,
        })),
        SgprOrigin::ScaledLaneIndex(h) if h.slot_byte_offset == 0 => {
            if h.origin.stride == 0 || h.origin.stride == (1u32 << h.origin.shift) {
                match h.origin.shift.checked_add(shift) {
                    Some(new_shift) if new_shift < 32 => {
                        SgprOrigin::ScaledLaneIndex(HeapOffset::new(LaneIndexedHeapSource {
                            shift: new_shift,
                            stride: 1u32 << new_shift,
                            ..h.origin
                        }))
                    }
                    _ => SgprOrigin::Unknown,
                }
            } else {
                match h.origin.stride.checked_mul(mult) {
                    Some(new_stride) if new_stride > 0 => {
                        SgprOrigin::ScaledLaneIndex(HeapOffset::new(LaneIndexedHeapSource {
                            shift: 0,
                            stride: new_stride,
                            ..h.origin
                        }))
                    }
                    _ => SgprOrigin::Unknown,
                }
            }
        }
        _ => SgprOrigin::Unknown,
    }
}

pub(super) fn scale_user_sgpr_by_mul(origin: SgprOrigin, factor: i32) -> SgprOrigin {
    if factor <= 0 {
        return SgprOrigin::Unknown;
    }
    let f = factor as u32;
    if f == 1 {
        return scale_user_sgpr_by_shift(origin, 0);
    }
    match origin {
        SgprOrigin::UserTable {
            user_sgpr,
            byte_offset,
        } if byte_offset >= 0 => match (byte_offset as u32).checked_mul(f) {
            Some(new_off) if new_off <= 0x0100_0000 => {
                make_scaled_user_sgpr_with_offset(user_sgpr, f, new_off)
            }
            _ => SgprOrigin::Unknown,
        },
        SgprOrigin::ScaledUserSgpr {
            user_sgpr,
            stride,
            byte_offset,
            ..
        } => match stride.checked_mul(f).zip(byte_offset.checked_mul(f)) {
            Some((new_stride, new_off)) if new_stride > 0 && new_off <= 0x0100_0000 => {
                make_scaled_user_sgpr_with_offset(user_sgpr, new_stride, new_off)
            }
            _ => SgprOrigin::Unknown,
        },
        SgprOrigin::BoundedCbvDword { .. }
        | SgprOrigin::BoundedScaledCbvDword {
            slot_byte_offset: 0,
            ..
        } if f.is_power_of_two() => scale_user_sgpr_by_shift(origin, f.trailing_zeros()),
        SgprOrigin::MaskedUserSgpr { user_sgpr, mask } if mask != 0 => {
            if f.is_power_of_two() {
                scale_user_sgpr_by_shift(origin, f.trailing_zeros())
            } else {
                SgprOrigin::ScaledCbvDword(HeapOffset::new(CbvIndexedHeapSource {
                    cbv: CbvRefSource::RootConstants { user_sgpr },
                    byte_offset: 0,
                    shift: 0,
                    bit_offset: 0,
                    mask,
                    stride: f,
                    index_offset: None,
                }))
            }
        }
        SgprOrigin::CbvDword {
            cbv,
            byte_offset,
            bit_offset,
            mask,
            index_offset,
        } => {
            if f.is_power_of_two() {
                scale_user_sgpr_by_shift(origin, f.trailing_zeros())
            } else {
                SgprOrigin::ScaledCbvDword(HeapOffset::new(CbvIndexedHeapSource {
                    cbv,
                    byte_offset,
                    shift: 0,
                    bit_offset,
                    mask,
                    stride: f,
                    index_offset,
                }))
            }
        }
        SgprOrigin::TableDesc {
            cbv_dword: Some((cbv, byte_offset)),
            addr_offset: 0,
            ..
        } => {
            if f.is_power_of_two() {
                scale_user_sgpr_by_shift(origin, f.trailing_zeros())
            } else {
                SgprOrigin::ScaledCbvDword(HeapOffset::new(CbvIndexedHeapSource {
                    cbv,
                    byte_offset,
                    shift: 0,
                    bit_offset: 0,
                    mask: u32::MAX,
                    stride: f,
                    index_offset: None,
                }))
            }
        }
        SgprOrigin::ScaledCbvDword(h) if h.slot_byte_offset == 0 => {
            if f.is_power_of_two()
                && (h.origin.stride == 0 || h.origin.stride == (1u32 << h.origin.shift))
            {
                scale_user_sgpr_by_shift(origin, f.trailing_zeros())
            } else {
                let base_stride = effective_heap_stride(h.origin.stride, h.origin.shift);
                match base_stride.checked_mul(f) {
                    Some(new_stride) if new_stride > 0 => {
                        let new_shift = if new_stride.is_power_of_two() {
                            new_stride.trailing_zeros()
                        } else {
                            0
                        };
                        SgprOrigin::ScaledCbvDword(HeapOffset::new(CbvIndexedHeapSource {
                            shift: new_shift,
                            stride: new_stride,
                            ..h.origin
                        }))
                    }
                    _ => SgprOrigin::Unknown,
                }
            }
        }
        SgprOrigin::LaneIndex {
            max_count,
            window_base,
        } => {
            if f.is_power_of_two() {
                scale_user_sgpr_by_shift(origin, f.trailing_zeros())
            } else {
                SgprOrigin::ScaledLaneIndex(HeapOffset::new(LaneIndexedHeapSource {
                    max_count: finalize_lane_max_count(max_count),
                    shift: 0,
                    stride: f,
                    window_base,
                }))
            }
        }
        SgprOrigin::ScaledLaneIndex(h) if h.slot_byte_offset == 0 => {
            if f.is_power_of_two()
                && (h.origin.stride == 0 || h.origin.stride == (1u32 << h.origin.shift))
            {
                scale_user_sgpr_by_shift(origin, f.trailing_zeros())
            } else {
                let base_stride = if h.origin.stride != 0 {
                    h.origin.stride
                } else {
                    1u32 << h.origin.shift
                };
                match base_stride.checked_mul(f) {
                    Some(new_stride) if new_stride > 0 => {
                        let new_shift = if new_stride.is_power_of_two() {
                            new_stride.trailing_zeros()
                        } else {
                            0
                        };
                        SgprOrigin::ScaledLaneIndex(HeapOffset::new(LaneIndexedHeapSource {
                            shift: new_shift,
                            stride: new_stride,
                            ..h.origin
                        }))
                    }
                    _ => SgprOrigin::Unknown,
                }
            }
        }
        _ => SgprOrigin::Unknown,
    }
}

pub(super) fn sop1_writes_pair(op: u8) -> bool {
    matches!(
        op,
        0x04 | 0x06
            | 0x08
            | 0x0A
            | 0x0C
            | 0x1C
            | 0x1E
            | 0x1F
            | 0x21
            | 0x24..=0x2B
            | 0x2D
            | 0x2F
            | 0x31
            | 0x37..=0x3B
    )
}

pub(super) fn sop1_reads_pair(op: u8) -> bool {
    matches!(
        op,
        0x04 | 0x06
            | 0x08
            | 0x0A
            | 0x0C
            | 0x0E
            | 0x10
            | 0x12
            | 0x14
            | 0x16
            | 0x18
            | 0x20
            | 0x22
            | 0x24..=0x2B
            | 0x2D
            | 0x2F
            | 0x31
            | 0x37..=0x3A
    )
}

pub(super) fn taint_def_and_aliases(
    tainted_defs: &mut BTreeSet<usize>,
    def_aliases: &BTreeMap<usize, BTreeSet<usize>>,
    divergent_def_aliases: Option<&BTreeMap<usize, BTreeSet<usize>>>,
    start_def: usize,
) {
    // Fast path: 99% of descriptor defs have no CFG-join aliases, avoiding BTreeSet/Vec allocs.
    if !def_aliases.contains_key(&start_def)
        && divergent_def_aliases.is_none_or(|m| !m.contains_key(&start_def))
    {
        tainted_defs.insert(start_def);
        return;
    }
    let mut visited: BTreeSet<usize> = BTreeSet::new();
    let mut stack: Vec<usize> = vec![start_def];
    while let Some(cur) = stack.pop() {
        if visited.len() >= 128 || !visited.insert(cur) {
            continue;
        }
        tainted_defs.insert(cur);
        if let Some(aliases) = def_aliases.get(&cur) {
            for &alias in aliases {
                if !visited.contains(&alias) {
                    stack.push(alias);
                }
            }
        }
        if let Some(div_aliases) = divergent_def_aliases.and_then(|m| m.get(&cur)) {
            for &alias in div_aliases {
                if !visited.contains(&alias) {
                    stack.push(alias);
                }
            }
        }
    }
}

/// Returns `true` when a `v_cmp(x)_eq_{i32,i64,u32,u64}` compares a `v_readfirstlane_b32`-extracted
/// descriptor SGPR against the VGPR holding the exact same loaded descriptor origin (the standard
/// RDNA2 non-uniform descriptor waterfall loop predicate: `v_readfirstlane_b32 s_d, v_d;
/// v_cmp_eq_u64 mask, s_d, v_d; s_and_saveexec; image_sample/buffer_load ... s_d`).
/// Such lane-equality predicates do not consume loaded CBV data and must not taint descriptor defs.
pub(super) fn is_waterfall_desc_cmp(state: &OriginState, vopc_op: u16, src0: u16, src1: u16) -> bool {
    if !matches!(vopc_op, 0x82 | 0x92 | 0xA2 | 0xB2 | 0xC2 | 0xD2 | 0xE2 | 0xF2) {
        return false;
    }
    let (s_reg, v_reg) = if src0 <= u16::from(MAX_TRACKED_SGPR) && (256..=511).contains(&src1) {
        (src0 as u8, (src1 - 256) as u8)
    } else if src1 <= u16::from(MAX_TRACKED_SGPR) && (256..=511).contains(&src0) {
        (src1 as u8, (src0 - 256) as u8)
    } else {
        return false;
    };
    let s_defs = loaded_desc_defs(state.sgpr_origin(s_reg));
    if s_defs.is_none() {
        return false;
    }
    let v_orig = state
        .lane_origins
        .get(&(v_reg, 0))
        .copied()
        .unwrap_or_else(|| state.vgpr_origin(v_reg));
    loaded_desc_defs(v_orig) == s_defs
}

pub(super) fn taint_sgpr_if_loaded(
    collector: &mut Option<&mut AnalysisCollector>,
    origins: &[SgprOrigin; TRACKED_SGPR_COUNT],
    src: u16,
) {
    if let Some(col) = collector.as_deref_mut()
        && src <= u16::from(MAX_TRACKED_SGPR)
    {
        match origin_at(origins, usize::from(src)) {
            SgprOrigin::TableDesc { def_inst_idx, .. }
            | SgprOrigin::DynamicHeapDesc { def_inst_idx, .. }
            | SgprOrigin::CbvIndexedHeapDesc { def_inst_idx, .. }
            | SgprOrigin::LaneIndexedHeapDesc { def_inst_idx, .. }
            | SgprOrigin::BoundedCbvIndexedHeapDesc { def_inst_idx, .. }
            | SgprOrigin::RawTableDesc { def_inst_idx, .. }
            | SgprOrigin::VbDesc { def_inst_idx, .. }
            | SgprOrigin::PatchedDescWord { def_inst_idx, .. } => {
                col.tainted_defs.insert(def_inst_idx);
            }
            SgprOrigin::TableDescChoice { def_insts, .. } => {
                taint_def_and_aliases(&mut col.tainted_defs, &col.def_aliases, None, def_insts[0]);
                taint_def_and_aliases(&mut col.tainted_defs, &col.def_aliases, None, def_insts[1]);
            }
            SgprOrigin::DivergentDesc { def_inst_idx } => {
                taint_def_and_aliases(
                    &mut col.tainted_defs,
                    &col.def_aliases,
                    Some(&col.divergent_def_aliases),
                    def_inst_idx,
                );
            }
            _ => {}
        }
    }
}

pub(super) fn clear_vgpr_origins(state: &mut OriginState, vdst: u8) {
    state.set_vgpr_origin(vdst, SgprOrigin::Unknown);
    if !state.lane_origins.is_empty()
        && state
            .lane_origins
            .range((vdst, 0)..=(vdst, u8::MAX))
            .next()
            .is_some()
    {
        state.lane_origins.retain(|&(v, _), _| v != vdst);
    }
}

pub(super) fn copy_vgpr_origins(state: &mut OriginState, vdst: u8, vsrc: u8) {
    if vdst == vsrc {
        return;
    }
    let src_origin = state.vgpr_origin(vsrc);
    state.set_vgpr_origin(vdst, src_origin);
    if !state.lane_origins.is_empty() {
        if state
            .lane_origins
            .range((vdst, 0)..=(vdst, u8::MAX))
            .next()
            .is_some()
        {
            state.lane_origins.retain(|&(v, _), _| v != vdst);
        }
        if state
            .lane_origins
            .range((vsrc, 0)..=(vsrc, u8::MAX))
            .next()
            .is_some()
        {
            let copied: Vec<(u8, SgprOrigin)> = state
                .lane_origins
                .range((vsrc, 0)..=(vsrc, u8::MAX))
                .map(|(&(_, lane), &orig)| (lane, orig))
                .collect();
            for (lane, orig) in copied {
                state.lane_origins.insert((vdst, lane), orig);
            }
        }
    }
}

pub(super) fn swap_vgpr_origins(state: &mut OriginState, va: u8, vb: u8) {
    if va == vb {
        return;
    }
    let orig_a = state.vgpr_origin(va);
    let orig_b = state.vgpr_origin(vb);
    state.set_vgpr_origin(va, orig_b);
    state.set_vgpr_origin(vb, orig_a);
    if !state.lane_origins.is_empty() {
        let a_lanes: Vec<(u8, SgprOrigin)> = state
            .lane_origins
            .range((va, 0)..=(va, u8::MAX))
            .map(|(&(_, lane), &orig)| (lane, orig))
            .collect();
        let b_lanes: Vec<(u8, SgprOrigin)> = state
            .lane_origins
            .range((vb, 0)..=(vb, u8::MAX))
            .map(|(&(_, lane), &orig)| (lane, orig))
            .collect();
        state.lane_origins.retain(|&(v, _), _| v != va && v != vb);
        for (lane, orig) in a_lanes {
            state.lane_origins.insert((vb, lane), orig);
        }
        for (lane, orig) in b_lanes {
            state.lane_origins.insert((va, lane), orig);
        }
    }
}

pub(super) fn is_synthesized_root_vsharp(
    origins: &[SgprOrigin; TRACKED_SGPR_COUNT],
    rsrc_sgpr: u8,
) -> bool {
    let idx = usize::from(rsrc_sgpr);
    let Some(w2) = idx.checked_add(2).and_then(|i| origins.get(i)) else {
        return false;
    };
    let Some(w3) = idx.checked_add(3).and_then(|i| origins.get(i)) else {
        return false;
    };
    matches!(w2, SgprOrigin::ConstImmediate { .. })
        || matches!(w3, SgprOrigin::ConstImmediate { .. })
}

/// Returns `true` when word 1 of a synthesized root-descriptor V# matches the high 32-bit word
/// of a 64-bit Root Descriptor VA (`user_sgpr + 1`, optionally masked/OR'd with stride/swizzle
/// bits) or a 32-bit constant high address word.
pub(super) fn is_root_vsharp_hi_word(w1: SgprOrigin, lo_user_sgpr: u32) -> bool {
    let hi_user_sgpr = lo_user_sgpr.saturating_add(1);
    match w1 {
        SgprOrigin::UserTable { user_sgpr, .. }
        | SgprOrigin::MaskedUserSgpr { user_sgpr, .. }
        | SgprOrigin::CbvDword {
            cbv: CbvRefSource::RootConstants { user_sgpr },
            byte_offset: 0,
            bit_offset: 0,
            ..
        }
        | SgprOrigin::PatchedDescWord {
            base: PatchedDescBase::RootDescriptor { user_sgpr },
            ..
        } => user_sgpr == hi_user_sgpr,
        SgprOrigin::ConstImmediate { .. } => true,
        _ => false,
    }
}

fn desc_word_or_table_cbv_of(origin: SgprOrigin) -> Option<(Option<usize>, PatchedDescBase)> {
    if let Some((def_inst_idx, base)) = patched_desc_word_of(origin) {
        Some((Some(def_inst_idx), base))
    } else if let SgprOrigin::CbvDword {
        cbv,
        byte_offset,
        bit_offset: 0,
        ..
    } = origin
        && let Some((user_sgpr, table_byte_offset)) = cbv_table_slot_offset(cbv, byte_offset)
    {
        Some((
            None,
            PatchedDescBase::Table {
                user_sgpr,
                table_byte_offset,
            },
        ))
    } else {
        None
    }
}

pub(super) fn recover_desc_origin_from_word_pair(
    origins: &[SgprOrigin; TRACKED_SGPR_COUNT],
    idx: usize,
    wi: usize,
    wj: usize,
) -> Option<SgprOrigin> {
    let byte_delta_i = (wi * 4) as u32;
    let byte_delta_diff = ((wj - wi) * 4) as u32;
    let (di, bi) = desc_word_or_table_cbv_of(origin_at(origins, idx + wi))?;
    let (dj, bj) = desc_word_or_table_cbv_of(origin_at(origins, idx + wj))?;
    let rep_def = match (di, dj) {
        (Some(a), Some(b)) => a.min(b),
        (Some(a), None) | (None, Some(a)) => a,
        // Require at least one genuine loaded/patched descriptor word (never pair two bare
        // CBV dword reads from unrelated constant-buffer accesses).
        (None, None) => return None,
    };
    match (bi, bj) {
        (
            PatchedDescBase::Table {
                user_sgpr: ui,
                table_byte_offset: oi,
            },
            PatchedDescBase::Table {
                user_sgpr: uj,
                table_byte_offset: oj,
            },
        ) if ui == uj
            && oi >= byte_delta_i
            && oj == oi.saturating_add(byte_delta_diff) =>
        {
            Some(SgprOrigin::TableDesc {
                def_inst_idx: rep_def,
                user_sgpr: ui,
                table_byte_offset: oi - byte_delta_i,
                addr_offset: 0,
                cbv_dword: None,
            })
        }
        (PatchedDescBase::DynamicHeap(hi), PatchedDescBase::DynamicHeap(hj)) if hi == hj => {
            Some(SgprOrigin::DynamicHeapDesc {
                def_inst_idx: rep_def,
                origin: hi,
            })
        }
        (PatchedDescBase::CbvIndexedHeap(hi), PatchedDescBase::CbvIndexedHeap(hj)) if hi == hj => {
            Some(SgprOrigin::CbvIndexedHeapDesc {
                def_inst_idx: rep_def,
                origin: hi,
                cbv2_dword_id: None,
            })
        }
        (PatchedDescBase::Cbv2IndexedHeap(hi), PatchedDescBase::Cbv2IndexedHeap(hj)) if hi == hj => {
            Some(SgprOrigin::Cbv2IndexedHeapDesc {
                def_inst_idx: rep_def,
                id: hi,
            })
        }
        (PatchedDescBase::LaneIndexedHeap(hi), PatchedDescBase::LaneIndexedHeap(hj))
            if hi == hj =>
        {
            Some(SgprOrigin::LaneIndexedHeapDesc {
                def_inst_idx: rep_def,
                origin: hi,
            })
        }
        (
            PatchedDescBase::LaneIndexedHeapWithCbv2(hi),
            PatchedDescBase::LaneIndexedHeapWithCbv2(hj),
        ) if hi == hj => Some(SgprOrigin::LaneIndexedHeapDescWithCbv2 {
            def_inst_idx: rep_def,
            id: hi,
        }),
        (PatchedDescBase::Vb { vb_slot: vi }, PatchedDescBase::Vb { vb_slot: vj }) if vi == vj => {
            Some(SgprOrigin::VbDesc {
                def_inst_idx: rep_def,
                vb_slot: vi,
            })
        }
        _ => None,
    }
}

/// Resolve the 4-SGPR V# or S# descriptor origin at `s[rsrc_sgpr .. rsrc_sgpr+3]`.
///
/// Checks word 0 (`origins[rsrc_sgpr]`) first; when word 0 is `Unknown`/`Unwritten`/`PatchedDescWord`
/// (e.g. after dynamic base-address arithmetic or partial self-overwrite across a CFG merge), falls
/// back to synthesized root-descriptor verification or matching descriptor word pairs (including
/// GFX10.3 `PatchedDescWord` words) from the same defining instruction.
pub(super) fn resolve_vsharp_origin(origins: &[SgprOrigin; TRACKED_SGPR_COUNT], rsrc_sgpr: u8) -> SgprOrigin {
    let idx = usize::from(rsrc_sgpr);
    let Some(&w0) = origins.get(idx) else {
        return SgprOrigin::Unknown;
    };
    if let SgprOrigin::DivergentDesc { def_inst_idx: d0 } = w0 {
        // When only word 0 (or words 0..1) was dynamically mutated/clobbered on one path (turning
        // w0 into `DivergentDesc { def_inst_idx: d0 }`) while sibling word(s) in `1..4` remain
        // intact, non-divergent descriptor word(s) from the exact same defining load `d0`, recover
        // that unique descriptor soundly. If two distinct full descriptors merged across CFG
        // branches, all 4 words are `DivergentDesc` or `TableDescChoice`, so neither recovery runs.
        if idx.checked_add(3).is_some_and(|end| end < origins.len()) {
            for (wi, wj) in [(2usize, 3usize), (1, 3), (1, 2)] {
                if let Some(recovered) = recover_desc_origin_from_word_pair(origins, idx, wi, wj) {
                    return recovered;
                }
            }
            for wk in [3usize, 1, 2] {
                if let Some((dk, base)) = patched_desc_word_of(origin_at(origins, idx + wk))
                    && dk == d0
                {
                    let byte_delta = (wk * 4) as u32;
                    match base {
                        PatchedDescBase::Table {
                            user_sgpr,
                            table_byte_offset,
                        } if table_byte_offset >= byte_delta
                            && (table_byte_offset - byte_delta) % 16 == 0 =>
                        {
                            return SgprOrigin::TableDesc {
                                def_inst_idx: d0,
                                user_sgpr,
                                table_byte_offset: table_byte_offset - byte_delta,
                                addr_offset: 0,
                                cbv_dword: None,
                            };
                        }
                        PatchedDescBase::DynamicHeap(origin) => {
                            return SgprOrigin::DynamicHeapDesc {
                                def_inst_idx: d0,
                                origin,
                            };
                        }
                        PatchedDescBase::CbvIndexedHeap(origin) => {
                            return SgprOrigin::CbvIndexedHeapDesc {
                                def_inst_idx: d0,
                                origin,
                                cbv2_dword_id: None,
                            };
                        }
                        PatchedDescBase::Cbv2IndexedHeap(id) => {
                            return SgprOrigin::Cbv2IndexedHeapDesc {
                                def_inst_idx: d0,
                                id,
                            };
                        }
                        PatchedDescBase::LaneIndexedHeap(origin) => {
                            return SgprOrigin::LaneIndexedHeapDesc {
                                def_inst_idx: d0,
                                origin,
                            };
                        }
                        PatchedDescBase::LaneIndexedHeapWithCbv2(id) => {
                            return SgprOrigin::LaneIndexedHeapDescWithCbv2 {
                                def_inst_idx: d0,
                                id,
                            };
                        }
                        PatchedDescBase::Vb { vb_slot } => {
                            return SgprOrigin::VbDesc {
                                def_inst_idx: d0,
                                vb_slot,
                            };
                        }
                        _ => {}
                    }
                }
            }
        }
        return w0;
    }
    if !matches!(
        w0,
        SgprOrigin::Unknown
            | SgprOrigin::ExeczScratch
            | SgprOrigin::Unwritten
            | SgprOrigin::PatchedDescWord { .. }
            | SgprOrigin::CbvDword { .. }
            | SgprOrigin::ScaledCbvDword(_)
            | SgprOrigin::LaneIndex { .. }
            | SgprOrigin::ScaledLaneIndex(_)
            | SgprOrigin::MaskedUserSgpr { .. }
            | SgprOrigin::ScaledUserSgpr { .. }
            | SgprOrigin::RightShiftedPtr { .. }
            | SgprOrigin::BoundedByteOffset { .. }
            | SgprOrigin::BoundedCbvDword { .. }
            | SgprOrigin::BoundedScaledCbvDword { .. }
            | SgprOrigin::BoundedCbvIndexedHeapPtr { .. }
            | SgprOrigin::Cbv2ByteOffset { .. }
            | SgprOrigin::Cbv2Dword { .. }
            | SgprOrigin::ScaledCbv2Dword { .. }
            | SgprOrigin::Cbv2IndexedHeapPtr { .. }
            | SgprOrigin::LaneIndexWithCbv2 { .. }
            | SgprOrigin::ScaledLaneIndexWithCbv2 { .. }
            | SgprOrigin::LaneIndexedHeapPtrWithCbv2 { .. }
            | SgprOrigin::CbvDwordChoice { .. }
            | SgprOrigin::ScaledCbvDwordChoice { .. }
            | SgprOrigin::CbvIndexedHeapPtrChoice { .. }
            | SgprOrigin::ExeczCbvDword { .. }
            | SgprOrigin::ExeczCbv2Dword { .. }
            | SgprOrigin::UnshiftedOrShifted { .. }
    ) {
        return w0;
    }
    if idx.checked_add(3).is_some_and(|end| end < origins.len()) {
        if let SgprOrigin::PatchedDescWord {
            base: PatchedDescBase::RootDescriptor { user_sgpr },
            ..
        } = w0
            && is_synthesized_root_vsharp(origins, rsrc_sgpr)
            && is_root_vsharp_hi_word(origin_at(origins, idx + 1), user_sgpr)
        {
            return SgprOrigin::UserTable {
                user_sgpr,
                byte_offset: 0,
            };
        }
        if let SgprOrigin::PatchedDescWord {
            def_inst_idx,
            base:
                PatchedDescBase::Table {
                    user_sgpr,
                    table_byte_offset,
                },
        } = w0
            && is_synthesized_root_vsharp(origins, rsrc_sgpr)
        {
            let hi_off = table_byte_offset.saturating_add(4);
            let w1 = origin_at(origins, idx + 1);
            let w1_matches = match w1 {
                SgprOrigin::TableDesc {
                    user_sgpr: hu,
                    table_byte_offset: ho,
                    ..
                }
                | SgprOrigin::PatchedDescWord {
                    base:
                        PatchedDescBase::Table {
                            user_sgpr: hu,
                            table_byte_offset: ho,
                        },
                    ..
                } => hu == user_sgpr && ho == hi_off,
                SgprOrigin::CbvDword {
                    cbv,
                    byte_offset,
                    bit_offset: 0,
                    ..
                } => cbv_table_slot_offset(cbv, byte_offset) == Some((user_sgpr, hi_off)),
                SgprOrigin::ConstImmediate { .. } => table_byte_offset % 32 == 0,
                _ => false,
            };
            if w1_matches {
                return SgprOrigin::TableDesc {
                    def_inst_idx,
                    user_sgpr,
                    table_byte_offset,
                    addr_offset: 0,
                    cbv_dword: None,
                };
            }
        }
        for (wi, wj) in [(2usize, 3usize), (1, 3), (1, 2), (0, 1), (0, 2), (0, 3)] {
            if let Some(recovered) = recover_desc_origin_from_word_pair(origins, idx, wi, wj) {
                return recovered;
            }
        }
        for (wi, wj) in [(2usize, 3usize), (1, 3), (1, 2), (0, 1), (0, 2), (0, 3)] {
            match (origin_at(origins, idx + wi), origin_at(origins, idx + wj)) {
                (
                    SgprOrigin::TableDescChoice {
                        user_sgpr: ui,
                        offsets: oi,
                        def_insts: di,
                    },
                    SgprOrigin::TableDescChoice {
                        user_sgpr: uj,
                        offsets: oj,
                        def_insts: dj,
                    },
                ) if ui == uj && di == dj => {
                    let byte_delta_i = (wi * 4) as u32;
                    let byte_delta_diff = ((wj - wi) * 4) as u32;
                    if oi[0] >= byte_delta_i
                        && oi[1] >= byte_delta_i
                        && oj[0] == oi[0].saturating_add(byte_delta_diff)
                        && oj[1] == oi[1].saturating_add(byte_delta_diff)
                    {
                        return SgprOrigin::TableDescChoice {
                            user_sgpr: ui,
                            offsets: [oi[0] - byte_delta_i, oi[1] - byte_delta_i],
                            def_insts: di,
                        };
                    }
                }
                (
                    orig @ SgprOrigin::BoundedCbvIndexedHeapDesc {
                        def_inst_idx: di, ..
                    },
                    SgprOrigin::BoundedCbvIndexedHeapDesc {
                        def_inst_idx: dj, ..
                    },
                ) if di == dj => {
                    return orig;
                }
                (
                    SgprOrigin::DivergentDesc { def_inst_idx: di },
                    SgprOrigin::DivergentDesc { def_inst_idx: dj },
                ) if di == dj => {
                    return SgprOrigin::DivergentDesc { def_inst_idx: di };
                }
                _ => {}
            }
        }
    }
    w0
}

/// Resolve the 8-SGPR (or 4-SGPR when `r128 == true`) T# image descriptor origin at
/// `s[rsrc_sgpr .. rsrc_sgpr + word_count]`.
///
/// Checks word 0 first; if word 0 was overwritten/patched/clobbered, recovers from any matching
/// pair of intact or `PatchedDescWord` words within the T# from the same defining instruction.
pub(super) fn resolve_tsharp_origin(
    origins: &[SgprOrigin; TRACKED_SGPR_COUNT],
    rsrc_sgpr: u8,
    r128: bool,
) -> SgprOrigin {
    let idx = usize::from(rsrc_sgpr);
    let Some(&w0) = origins.get(idx) else {
        return SgprOrigin::Unknown;
    };
    let word_count = if r128 { 4usize } else { 8usize };
    if let SgprOrigin::DivergentDesc { def_inst_idx: d0 } = w0 {
        if idx
            .checked_add(word_count - 1)
            .is_some_and(|end| end < origins.len())
        {
            for wi in 1..word_count {
                for wj in (wi + 1)..word_count {
                    if let Some(recovered) = recover_desc_origin_from_word_pair(origins, idx, wi, wj)
                    {
                        return recovered;
                    }
                }
            }
            for wk in 1..word_count {
                if let Some((dk, base)) = patched_desc_word_of(origin_at(origins, idx + wk))
                    && dk == d0
                {
                    let byte_delta = (wk * 4) as u32;
                    match base {
                        PatchedDescBase::Table {
                            user_sgpr,
                            table_byte_offset,
                        } if table_byte_offset >= byte_delta
                            && (table_byte_offset - byte_delta) % 16 == 0 =>
                        {
                            return SgprOrigin::TableDesc {
                                def_inst_idx: d0,
                                user_sgpr,
                                table_byte_offset: table_byte_offset - byte_delta,
                                addr_offset: 0,
                                cbv_dword: None,
                            };
                        }
                        PatchedDescBase::DynamicHeap(origin) => {
                            return SgprOrigin::DynamicHeapDesc {
                                def_inst_idx: d0,
                                origin,
                            };
                        }
                        PatchedDescBase::CbvIndexedHeap(origin) => {
                            return SgprOrigin::CbvIndexedHeapDesc {
                                def_inst_idx: d0,
                                origin,
                                cbv2_dword_id: None,
                            };
                        }
                        PatchedDescBase::Cbv2IndexedHeap(id) => {
                            return SgprOrigin::Cbv2IndexedHeapDesc {
                                def_inst_idx: d0,
                                id,
                            };
                        }
                        PatchedDescBase::LaneIndexedHeap(origin) => {
                            return SgprOrigin::LaneIndexedHeapDesc {
                                def_inst_idx: d0,
                                origin,
                            };
                        }
                        PatchedDescBase::LaneIndexedHeapWithCbv2(id) => {
                            return SgprOrigin::LaneIndexedHeapDescWithCbv2 {
                                def_inst_idx: d0,
                                id,
                            };
                        }
                        _ => {}
                    }
                }
            }
        }
        return w0;
    }
    if !matches!(
        w0,
        SgprOrigin::Unknown
            | SgprOrigin::ExeczScratch
            | SgprOrigin::Unwritten
            | SgprOrigin::PatchedDescWord { .. }
            | SgprOrigin::CbvDword { .. }
            | SgprOrigin::ScaledCbvDword(_)
            | SgprOrigin::LaneIndex { .. }
            | SgprOrigin::ScaledLaneIndex(_)
            | SgprOrigin::MaskedUserSgpr { .. }
            | SgprOrigin::ScaledUserSgpr { .. }
            | SgprOrigin::RightShiftedPtr { .. }
            | SgprOrigin::BoundedByteOffset { .. }
            | SgprOrigin::BoundedCbvDword { .. }
            | SgprOrigin::BoundedScaledCbvDword { .. }
            | SgprOrigin::BoundedCbvIndexedHeapPtr { .. }
            | SgprOrigin::Cbv2ByteOffset { .. }
            | SgprOrigin::Cbv2Dword { .. }
            | SgprOrigin::ScaledCbv2Dword { .. }
            | SgprOrigin::Cbv2IndexedHeapPtr { .. }
            | SgprOrigin::LaneIndexWithCbv2 { .. }
            | SgprOrigin::ScaledLaneIndexWithCbv2 { .. }
            | SgprOrigin::LaneIndexedHeapPtrWithCbv2 { .. }
            | SgprOrigin::CbvDwordChoice { .. }
            | SgprOrigin::ScaledCbvDwordChoice { .. }
            | SgprOrigin::CbvIndexedHeapPtrChoice { .. }
            | SgprOrigin::ExeczCbvDword { .. }
            | SgprOrigin::ExeczCbv2Dword { .. }
            | SgprOrigin::UnshiftedOrShifted { .. }
    ) {
        return w0;
    }
    if idx
        .checked_add(word_count - 1)
        .is_some_and(|end| end < origins.len())
    {
        for wi in 0..word_count {
            for wj in (wi + 1)..word_count {
                if let Some(recovered) = recover_desc_origin_from_word_pair(origins, idx, wi, wj) {
                    return recovered;
                }
            }
        }
        for wi in 0..word_count {
            for wj in (wi + 1)..word_count {
                match (origin_at(origins, idx + wi), origin_at(origins, idx + wj)) {
                    (
                        SgprOrigin::TableDescChoice {
                            user_sgpr: ui,
                            offsets: oi,
                            def_insts: di,
                        },
                        SgprOrigin::TableDescChoice {
                            user_sgpr: uj,
                            offsets: oj,
                            def_insts: dj,
                        },
                    ) if ui == uj && di == dj => {
                        let byte_delta_i = (wi * 4) as u32;
                        let byte_delta_diff = ((wj - wi) * 4) as u32;
                        if oi[0] >= byte_delta_i
                            && oi[1] >= byte_delta_i
                            && oj[0] == oi[0].saturating_add(byte_delta_diff)
                            && oj[1] == oi[1].saturating_add(byte_delta_diff)
                        {
                            return SgprOrigin::TableDescChoice {
                                user_sgpr: ui,
                                offsets: [oi[0] - byte_delta_i, oi[1] - byte_delta_i],
                                def_insts: di,
                            };
                        }
                    }
                    (
                        orig @ SgprOrigin::BoundedCbvIndexedHeapDesc {
                            def_inst_idx: di, ..
                        },
                        SgprOrigin::BoundedCbvIndexedHeapDesc {
                            def_inst_idx: dj, ..
                        },
                    ) if di == dj => {
                        return orig;
                    }
                    (
                        orig @ SgprOrigin::CbvIndexedHeapDescChoice {
                            def_inst_idx: di,
                            select_inst_idx: si,
                            id: id_i,
                        },
                        SgprOrigin::CbvIndexedHeapDescChoice {
                            def_inst_idx: dj,
                            select_inst_idx: sj,
                            id: id_j,
                        },
                    ) if di == dj && si == sj && id_i == id_j => {
                        return orig;
                    }
                    (
                        SgprOrigin::DivergentDesc { def_inst_idx: di },
                        SgprOrigin::DivergentDesc { def_inst_idx: dj },
                    ) if di == dj => {
                        return SgprOrigin::DivergentDesc { def_inst_idx: di };
                    }
                    _ => {}
                }
            }
        }
    }
    w0
}

/// Detect whether the decoded GFX10.3 instruction stream executes in Wave32 mode.
///
/// In Wave32, `v_cmp_*` and VOP3 carry-out `sdst` write a single 32-bit SGPR rather than a 64-bit
/// SGPR pair, so we must not clobber `sd + 1` (which often holds a live descriptor or table ptr).
pub(super) fn detect_wave32_program(active: &[Rdna2Instruction]) -> bool {
    let mut has_wave32 = false;
    let mut has_wave64_exec = false;
    let mut has_wave64_vcc = false;
    let mut has_vcc_lo_32 = false;
    let mut uses_vcc_hi_mask = false;
    for inst in active {
        if inst.truncated {
            continue;
        }
        match &inst.detail {
            Rdna2Detail::Sop1 {
                op, sdst, ssrc0, ..
            } => {
                if matches!(*op, 0x09 | 0x2C | 0x3C..=0x47)
                    || (matches!(*op, 0x03 | 0x05 | 0x07) && (*sdst == 126 || *ssrc0 == 126))
                    || (matches!(*op, 0x0D | 0x0F | 0x11 | 0x13 | 0x15 | 0x17) && *ssrc0 == 126)
                {
                    has_wave32 = true;
                } else if matches!(*op, 0x0A | 0x24..=0x2B | 0x2D | 0x37..=0x3A)
                    || (matches!(*op, 0x04 | 0x06 | 0x08) && (*sdst == 126 || *ssrc0 == 126))
                    || (matches!(*op, 0x0E | 0x10 | 0x12 | 0x14 | 0x16) && *ssrc0 == 126)
                {
                    has_wave64_exec = true;
                } else if (matches!(*op, 0x04 | 0x06 | 0x08) && (*sdst == 106 || *ssrc0 == 106))
                    || (matches!(*op, 0x0E | 0x10 | 0x12 | 0x14 | 0x16) && *ssrc0 == 106)
                {
                    // In Wave32, `vcc_lo:vcc_hi` (`s[106:107]`) is frequently used as a 64-bit
                    // scratch/descriptor pair (e.g. `s_mov_b64 vcc, s[90:91]`). Do not let a
                    // 64-bit op on `vcc` override an explicit architectural Wave32 proof (`exec_lo`
                    // or odd VOP3 mask SGPRs).
                    has_wave64_vcc = true;
                } else if (matches!(*op, 0x03 | 0x05 | 0x07) && (*sdst == 106 || *ssrc0 == 106))
                    || (matches!(*op, 0x0D | 0x0F | 0x11 | 0x13 | 0x15) && *ssrc0 == 106)
                {
                    has_vcc_lo_32 = true;
                }
                if (matches!(*op, 0x05 | 0x07 | 0x0D | 0x0F | 0x11 | 0x13 | 0x15)
                    && (*sdst == 107 || *ssrc0 == 107))
                    || *sdst == 127
                    || *ssrc0 == 127
                {
                    uses_vcc_hi_mask = true;
                }
            }
            Rdna2Detail::Sop2 {
                op,
                sdst,
                ssrc0,
                ssrc1,
                ..
            } => {
                let is_32_mask_op = matches!(
                    *op,
                    0x0A | 0x0E | 0x10 | 0x12 | 0x14 | 0x16 | 0x18 | 0x1A | 0x1C
                );
                let is_64_mask_op = matches!(
                    *op,
                    0x0B | 0x0F | 0x11 | 0x13 | 0x15 | 0x17 | 0x19 | 0x1B | 0x1D
                );
                if *sdst == 126 || *ssrc0 == 126 || *ssrc1 == 126 {
                    if is_32_mask_op {
                        has_wave32 = true;
                    } else if is_64_mask_op {
                        has_wave64_exec = true;
                    }
                } else if *sdst == 106 || *ssrc0 == 106 || *ssrc1 == 106 {
                    if is_32_mask_op {
                        has_vcc_lo_32 = true;
                    } else if is_64_mask_op {
                        has_wave64_vcc = true;
                    }
                }
                if (is_32_mask_op && (*sdst == 107 || *ssrc0 == 107 || *ssrc1 == 107))
                    || *sdst == 127
                    || *ssrc0 == 127
                    || *ssrc1 == 127
                {
                    uses_vcc_hi_mask = true;
                }
            }
            Rdna2Detail::Vop3 {
                op,
                vdst,
                sdst,
                src2,
                ..
            } => {
                if let Some(sd) = sdst {
                    let sd7 = *sd & 0x7F;
                    if sd7 <= 105 && sd7 % 2 == 1 {
                        has_wave32 = true;
                    }
                }
                if *op <= 0xFF && (*op & 0x10) == 0 {
                    let sd = *vdst & 0x7F;
                    if sd <= 105 && sd % 2 == 1 {
                        has_wave32 = true;
                    }
                }
                // `v_cndmask_b32_e64` and `v_add/sub/subrev_co_ci_u32_e64` take a wave lane mask
                // in `src2`; an odd SGPR (`<= 105`) is only legal in Wave32 mode.
                if matches!(*op, 0x100 | 0x101 | 0x128..=0x12A) && *src2 <= 105 && *src2 % 2 == 1 {
                    has_wave32 = true;
                }
            }
            _ => {}
        }
    }
    if has_wave64_exec {
        return false;
    }
    if has_wave32 {
        return true;
    }
    has_vcc_lo_32 && !uses_vcc_hi_mask && !has_wave64_vcc
}

pub(super) fn clear_pending_xor_if(state: &mut OriginState, reg: u8) {
    if let Some((r, _, _)) = state.pending_xor
        && r == reg
    {
        state.pending_xor = None;
    }
    if let Some((r, _, _)) = state.pending_xor_pair
        && (reg == r || reg == r.saturating_add(1))
    {
        state.pending_xor_pair = None;
    }
}

/// Returns `true` when `s_addc_u32` / `s_subb_u32` / `s_add_u32 ..., src_scc` writing `sdst`
/// from `origin` is provably carry/borrow propagation into the high 32-bit word of a 64-bit
/// pointer or descriptor VA (never a 1-byte mutation of a low 32-bit pointer word).
pub(super) fn is_valid_carry_hi(sdst: u8, origin: SgprOrigin, last_carry_lo_reg: Option<u8>) -> bool {
    if !is_known_descriptor_or_table(origin) {
        return false;
    }
    if sdst > 0 && last_carry_lo_reg == Some(sdst - 1) {
        return true;
    }
    if last_carry_lo_reg.is_some()
        && matches!(
            origin,
            SgprOrigin::UserTable { user_sgpr, .. } if user_sgpr % 2 == 1 && sdst % 2 == 1
        )
    {
        return true;
    }
    matches!(
        origin,
        SgprOrigin::TableDesc {
            table_byte_offset,
            ..
        } if table_byte_offset % 8 == 4
    ) || matches!(
        origin,
        SgprOrigin::PcRelative { is_hi: true, .. }
            | SgprOrigin::DynamicHeapDesc { .. }
            | SgprOrigin::CbvIndexedHeapDesc { .. }
            | SgprOrigin::Cbv2IndexedHeapDesc { .. }
            | SgprOrigin::LaneIndexedHeapDesc { .. }
            | SgprOrigin::LaneIndexedHeapDescWithCbv2 { .. }
            | SgprOrigin::CbvIndexedHeapDescChoice { .. }
            | SgprOrigin::VbDesc { .. }
            | SgprOrigin::PatchedDescWord { .. }
            | SgprOrigin::DivergentDesc { .. }
    )
}

pub(super) fn is_swappable_origin(o: SgprOrigin) -> bool {
    is_known_descriptor_or_table(o) || matches!(o, SgprOrigin::ConstImmediate { .. })
}

pub(super) fn resolve_readfirstlane_origin(state: &OriginState, src0: u16) -> SgprOrigin {
    if (256..=511).contains(&src0) {
        let vsrc = (src0 - 256) as u8;
        if let Some(&lane0) = state.lane_origins.get(&(vsrc, 0)) {
            return normalize_read_origin(lane0);
        }
        let restored = normalize_read_origin(state.vgpr_origin(vsrc));
        if restored == SgprOrigin::Unknown {
            // Genuine per-lane VGPR value (not a uniform SGPR spill or constant):
            // candidate for SM 6.6 per-lane waterfall descriptor-heap indexing (#482 / #1394).
            SgprOrigin::LaneIndex {
                max_count: None,
                window_base: None,
            }
        } else {
            restored
        }
    } else if src0 <= u16::from(MAX_TRACKED_SGPR) {
        normalize_read_origin(state.sgpr_origin(src0 as u8))
    } else {
        SgprOrigin::Unknown
    }
}

pub(super) fn resolve_valu_const_u32(src: u16, literal: Option<u32>, state: &OriginState) -> Option<u32> {
    if src <= u16::from(MAX_TRACKED_SGPR) {
        if let SgprOrigin::ConstImmediate { value: Some(v), .. } = state.sgpr_origin(src as u8) {
            Some(v)
        } else {
            None
        }
    } else if (256..=511).contains(&src) {
        if let SgprOrigin::ConstImmediate { value: Some(v), .. } =
            state.vgpr_origin((src - 256) as u8)
        {
            Some(v)
        } else {
            None
        }
    } else if let Some(v) = decode_inline_u32_src(src, literal) {
        Some(v as u32)
    } else {
        decode_inline_float_u32(src)
    }
}

pub(super) fn resolve_valu_lane_operand(
    src: u16,
    literal: Option<u32>,
    inst_idx: usize,
    state: &OriginState,
) -> SgprOrigin {
    if src <= u16::from(MAX_TRACKED_SGPR) {
        normalize_read_origin(state.sgpr_origin(src as u8))
    } else if (256..=511).contains(&src) {
        let v = (src - 256) as u8;
        let o = normalize_read_origin(state.vgpr_origin(v));
        if o == SgprOrigin::Unknown {
            SgprOrigin::LaneIndex {
                max_count: None,
                window_base: None,
            }
        } else {
            o
        }
    } else if let Some(v) = decode_inline_u32_src(src, literal) {
        SgprOrigin::ConstImmediate {
            def_inst_idx: inst_idx,
            value: Some(v as u32),
        }
    } else if let Some(bits) = decode_inline_float_u32(src) {
        SgprOrigin::ConstImmediate {
            def_inst_idx: inst_idx,
            value: Some(bits),
        }
    } else {
        SgprOrigin::Unknown
    }
}

#[inline]
pub(super) fn is_trackable_valu_origin(o: SgprOrigin) -> bool {
    !matches!(o, SgprOrigin::Unknown | SgprOrigin::Unwritten)
}

pub(super) fn eval_valu_add_origins(
    o0: SgprOrigin,
    o1: SgprOrigin,
    c0: Option<u32>,
    c1: Option<u32>,
    inst_idx: usize,
) -> SgprOrigin {
    if let (Some(v0), Some(v1)) = (c0, c1) {
        SgprOrigin::ConstImmediate {
            def_inst_idx: inst_idx,
            value: Some(v0.wrapping_add(v1)),
        }
    } else if let Some(imm) = c0 {
        apply_const_offset(o1, imm as i32)
    } else if let Some(imm) = c1 {
        apply_const_offset(o0, imm as i32)
    } else {
        combine_add_origins(o0, o1).unwrap_or(SgprOrigin::Unknown)
    }
}

/// Returns `(max_inclusive, bit_upper_mask, is_lane_origin)` when `o` is statically proven to lie
/// in `[0, max_inclusive]` with every possible 1-bit contained in `bit_upper_mask`.
#[inline]
fn bounded_nonneg_bits(o: SgprOrigin) -> Option<(u32, u32, bool)> {
    let bit_ub = |hi: u32| -> u32 {
        if hi == 0 {
            0
        } else {
            u32::MAX >> hi.leading_zeros()
        }
    };
    match o {
        SgprOrigin::ConstImmediate { value: Some(v), .. } => Some((v, v, false)),
        SgprOrigin::LaneIndex {
            max_count: Some(m),
            window_base: None,
        } if m >= 1 => {
            let hi = m - 1;
            Some((hi, bit_ub(hi), true))
        }
        SgprOrigin::ScaledLaneIndex(h)
            if h.origin.window_base.is_none() && h.origin.max_count >= 1 =>
        {
            let eff_stride = effective_heap_stride(h.origin.stride, h.origin.shift);
            if eff_stride == 0 {
                return None;
            }
            let max_idx = h.origin.max_count - 1;
            let scaled_hi = max_idx.checked_mul(eff_stride)?;
            let max_val = scaled_hi.checked_add(u32::from(h.slot_byte_offset))?;
            let mask = if h.slot_byte_offset == 0 && eff_stride.is_power_of_two() {
                bit_ub(max_idx).checked_shl(eff_stride.trailing_zeros())?
            } else {
                bit_ub(max_val)
            };
            Some((max_val, mask, true))
        }
        SgprOrigin::CbvDword { mask, .. } | SgprOrigin::MaskedUserSgpr { mask, .. } => {
            Some((mask, mask, false))
        }
        _ => None,
    }
}

/// Combine two bounded non-negative origins under bitwise OR when at least one is a lane index
/// (e.g. `((lane_hi & 3) << 2) | (lane_lo & 3)` or `(lane << 1) | 1`), keeping the resulting
/// upper bound strictly within `MAX_LANE_INDEXED_WINDOW`.
#[inline]
fn try_combine_bounded_lane_or(o0: SgprOrigin, o1: SgprOrigin) -> Option<SgprOrigin> {
    let (max0, bits0, lane0) = bounded_nonneg_bits(o0)?;
    let (max1, bits1, lane1) = bounded_nonneg_bits(o1)?;
    if !lane0 && !lane1 {
        return None;
    }
    let upper = max0.saturating_add(max1).min(bits0 | bits1);
    (upper < MAX_LANE_INDEXED_WINDOW).then_some(SgprOrigin::LaneIndex {
        max_count: Some(upper + 1),
        window_base: None,
    })
}

pub(super) fn eval_valu_or_origins(
    o0: SgprOrigin,
    o1: SgprOrigin,
    c0: Option<u32>,
    c1: Option<u32>,
    inst_idx: usize,
) -> SgprOrigin {
    if let (Some(v0), Some(v1)) = (c0, c1) {
        SgprOrigin::ConstImmediate {
            def_inst_idx: inst_idx,
            value: Some(v0 | v1),
        }
    } else if let Some(imm) = c0 {
        let res = apply_or_const(o1, imm, inst_idx);
        if res != SgprOrigin::Unknown {
            res
        } else {
            let imm_orig = SgprOrigin::ConstImmediate {
                def_inst_idx: inst_idx,
                value: Some(imm),
            };
            try_combine_bounded_lane_or(imm_orig, o1).unwrap_or(SgprOrigin::Unknown)
        }
    } else if let Some(imm) = c1 {
        let res = apply_or_const(o0, imm, inst_idx);
        if res != SgprOrigin::Unknown {
            res
        } else {
            let imm_orig = SgprOrigin::ConstImmediate {
                def_inst_idx: inst_idx,
                value: Some(imm),
            };
            try_combine_bounded_lane_or(o0, imm_orig).unwrap_or(SgprOrigin::Unknown)
        }
    } else if let Some(combined) = try_combine_disjoint_or_heap(o0, o1) {
        combined
    } else {
        try_combine_bounded_lane_or(o0, o1).unwrap_or(SgprOrigin::Unknown)
    }
}

/// Zero-alloc partition of ternary VALU operands into non-constant origins and known `u32` constants.
#[inline]
fn partition_ternary_consts(
    operands: [(SgprOrigin, Option<u32>); 3],
) -> ([SgprOrigin; 3], usize, [u32; 3], usize) {
    let mut non_consts = [SgprOrigin::Unknown; 3];
    let mut non_const_len = 0usize;
    let mut consts = [0u32; 3];
    let mut const_len = 0usize;
    for (o, c) in operands {
        if let Some(v) = c {
            consts[const_len] = v;
            const_len += 1;
        } else {
            non_consts[non_const_len] = o;
            non_const_len += 1;
        }
    }
    (non_consts, non_const_len, consts, const_len)
}

pub(super) fn eval_valu_lane_origin_vop2_like(
    state: &OriginState,
    vop2_op: u8,
    src0: u16,
    src1: u16,
    literal: Option<u32>,
    inst_idx: usize,
) -> Option<SgprOrigin> {
    let o0 = resolve_valu_lane_operand(src0, literal, inst_idx, state);
    let o1 = resolve_valu_lane_operand(src1, literal, inst_idx, state);
    let c0 = resolve_valu_const_u32(src0, literal, state);
    let c1 = resolve_valu_const_u32(src1, literal, state);
    let res = match vop2_op {
        // v_cndmask_b32: preserve identical proven origin, 0-clamped descriptor/lane origin,
        // or bounded lane index merged with a matching lane index or small constant fallback.
        0x00 | 0x01 => {
            if o0 == o1 {
                o0
            } else if is_const_zero(o0) && is_known_descriptor_or_table(o1) {
                o1
            } else if is_const_zero(o1) && is_known_descriptor_or_table(o0) {
                o0
            } else {
                match (o0, o1) {
                    (
                        SgprOrigin::LaneIndex {
                            max_count: m0,
                            window_base: w0,
                        },
                        SgprOrigin::LaneIndex {
                            max_count: m1,
                            window_base: w1,
                        },
                    ) if w0 == w1 => SgprOrigin::LaneIndex {
                        max_count: m0.zip(m1).map(|(a, b)| a.max(b)),
                        window_base: w0,
                    },
                    (
                        SgprOrigin::LaneIndex {
                            max_count,
                            window_base: None,
                        },
                        SgprOrigin::ConstImmediate { value: Some(c), .. },
                    )
                    | (
                        SgprOrigin::ConstImmediate { value: Some(c), .. },
                        SgprOrigin::LaneIndex {
                            max_count,
                            window_base: None,
                        },
                    ) if c < MAX_LANE_INDEXED_WINDOW => SgprOrigin::LaneIndex {
                        max_count: max_count.map(|m| m.max(c + 1).min(MAX_LANE_INDEXED_WINDOW)),
                        window_base: None,
                    },
                    (
                        SgprOrigin::TableDesc {
                            def_inst_idx: d0,
                            user_sgpr: u0,
                            table_byte_offset: o0,
                            addr_offset: ao0,
                            cbv_dword: c0,
                        },
                        SgprOrigin::TableDesc {
                            def_inst_idx: d1,
                            user_sgpr: u1,
                            table_byte_offset: o1,
                            addr_offset: ao1,
                            cbv_dword: c1,
                        },
                    ) if u0 == u1 && o0 == o1 && ao0 == ao1 => SgprOrigin::TableDesc {
                        def_inst_idx: d0.min(d1),
                        user_sgpr: u0,
                        table_byte_offset: o0,
                        addr_offset: ao0,
                        cbv_dword: if c0 == c1 { c0 } else { None },
                    },
                    (
                        SgprOrigin::DynamicHeapDesc {
                            def_inst_idx: d0,
                            origin: h0,
                        },
                        SgprOrigin::DynamicHeapDesc {
                            def_inst_idx: d1,
                            origin: h1,
                        },
                    ) if h0 == h1 => SgprOrigin::DynamicHeapDesc {
                        def_inst_idx: d0.min(d1),
                        origin: h0,
                    },
                    (
                        SgprOrigin::CbvIndexedHeapDesc {
                            def_inst_idx: d0,
                            origin: h0,
                            cbv2_dword_id: c0,
                        },
                        SgprOrigin::CbvIndexedHeapDesc {
                            def_inst_idx: d1,
                            origin: h1,
                            cbv2_dword_id: c1,
                        },
                    ) if h0 == h1 => SgprOrigin::CbvIndexedHeapDesc {
                        def_inst_idx: d0.min(d1),
                        origin: h0,
                        cbv2_dword_id: if c0 == c1 { c0 } else { None },
                    },
                    (
                        SgprOrigin::Cbv2IndexedHeapDesc {
                            def_inst_idx: d0,
                            id: i0,
                        },
                        SgprOrigin::Cbv2IndexedHeapDesc {
                            def_inst_idx: d1,
                            id: i1,
                        },
                    ) if i0 == i1 => SgprOrigin::Cbv2IndexedHeapDesc {
                        def_inst_idx: d0.min(d1),
                        id: i0,
                    },
                    (
                        SgprOrigin::LaneIndexedHeapDescWithCbv2 {
                            def_inst_idx: d0,
                            id: i0,
                        },
                        SgprOrigin::LaneIndexedHeapDescWithCbv2 {
                            def_inst_idx: d1,
                            id: i1,
                        },
                    ) if i0 == i1 => SgprOrigin::LaneIndexedHeapDescWithCbv2 {
                        def_inst_idx: d0.min(d1),
                        id: i0,
                    },
                    (
                        SgprOrigin::CbvIndexedHeapDescChoice {
                            def_inst_idx: d0,
                            select_inst_idx: s0,
                            id: i0,
                        },
                        SgprOrigin::CbvIndexedHeapDescChoice {
                            def_inst_idx: d1,
                            select_inst_idx: s1,
                            id: i1,
                        },
                    ) if s0 == s1 && i0 == i1 => SgprOrigin::CbvIndexedHeapDescChoice {
                        def_inst_idx: d0.min(d1),
                        select_inst_idx: s0,
                        id: i0,
                    },
                    (
                        SgprOrigin::RightShiftedPtr {
                            def_inst_idx: d0,
                            user_sgpr: u0,
                            table_byte_offset: o0,
                            shift: sh0,
                            is_hi: ih0,
                        },
                        SgprOrigin::RightShiftedPtr {
                            def_inst_idx: d1,
                            user_sgpr: u1,
                            table_byte_offset: o1,
                            shift: sh1,
                            is_hi: ih1,
                        },
                    ) if u0 == u1 && o0 == o1 && sh0 == sh1 && ih0 == ih1 => {
                        SgprOrigin::RightShiftedPtr {
                            def_inst_idx: d0.min(d1),
                            user_sgpr: u0,
                            table_byte_offset: o0,
                            shift: sh0,
                            is_hi: ih0,
                        }
                    }
                    (SgprOrigin::ScaledLaneIndex(h0), SgprOrigin::ScaledLaneIndex(h1))
                        if h0.slot_byte_offset == h1.slot_byte_offset
                            && h0.origin.shift == h1.origin.shift
                            && h0.origin.stride == h1.origin.stride
                            && h0.origin.window_base == h1.origin.window_base =>
                    {
                        SgprOrigin::ScaledLaneIndex(HeapOffset::with_offset(
                            LaneIndexedHeapSource {
                                max_count: h0.origin.max_count.max(h1.origin.max_count),
                                ..h0.origin
                            },
                            h0.slot_byte_offset,
                        ))
                    }
                    (SgprOrigin::LaneIndexedHeapPtr(h0), SgprOrigin::LaneIndexedHeapPtr(h1))
                        if h0.slot_byte_offset == h1.slot_byte_offset
                            && h0.origin.shift == h1.origin.shift
                            && h0.origin.stride == h1.origin.stride
                            && h0.origin.window_base == h1.origin.window_base =>
                    {
                        SgprOrigin::LaneIndexedHeapPtr(HeapOffset::with_offset(
                            LaneIndexedHeapSource {
                                max_count: h0.origin.max_count.max(h1.origin.max_count),
                                ..h0.origin
                            },
                            h0.slot_byte_offset,
                        ))
                    }
                    (
                        SgprOrigin::LaneIndexedHeapDesc {
                            def_inst_idx: d0,
                            origin: h0,
                        },
                        SgprOrigin::LaneIndexedHeapDesc {
                            def_inst_idx: d1,
                            origin: h1,
                        },
                    ) if h0.shift == h1.shift
                        && h0.stride == h1.stride
                        && h0.window_base == h1.window_base =>
                    {
                        SgprOrigin::LaneIndexedHeapDesc {
                            def_inst_idx: d0.min(d1),
                            origin: LaneIndexedHeapSource {
                                max_count: h0.max_count.max(h1.max_count),
                                ..h0
                            },
                        }
                    }
                    (
                        SgprOrigin::BoundedCbvIndexedHeapDesc {
                            def_inst_idx: d0,
                            load_inst_idx: l0,
                            idx_sgpr: i0,
                            cbv: c0,
                            base_byte_offset: b0,
                            max_elems: m0,
                            shift: sh0,
                            idx_shifted_by_2: sh2_0,
                        },
                        SgprOrigin::BoundedCbvIndexedHeapDesc {
                            def_inst_idx: d1,
                            load_inst_idx: l1,
                            idx_sgpr: i1,
                            cbv: c1,
                            base_byte_offset: b1,
                            max_elems: m1,
                            shift: sh1,
                            idx_shifted_by_2: sh2_1,
                        },
                    ) if l0 == l1
                        && i0 == i1
                        && c0 == c1
                        && b0 == b1
                        && m0 == m1
                        && sh0 == sh1
                        && sh2_0 == sh2_1 =>
                    {
                        SgprOrigin::BoundedCbvIndexedHeapDesc {
                            def_inst_idx: d0.min(d1),
                            load_inst_idx: l0,
                            idx_sgpr: i0,
                            cbv: c0,
                            base_byte_offset: b0,
                            max_elems: m0,
                            shift: sh0,
                            idx_shifted_by_2: sh2_0,
                        }
                    }
                    (
                        SgprOrigin::VbDesc {
                            def_inst_idx: d0,
                            vb_slot: v0,
                        },
                        SgprOrigin::VbDesc {
                            def_inst_idx: d1,
                            vb_slot: v1,
                        },
                    ) if v0 == v1 => SgprOrigin::VbDesc {
                        def_inst_idx: d0.min(d1),
                        vb_slot: v0,
                    },
                    (
                        SgprOrigin::PatchedDescWord {
                            def_inst_idx: d0,
                            base: b0,
                        },
                        other,
                    )
                    | (
                        other,
                        SgprOrigin::PatchedDescWord {
                            def_inst_idx: d0,
                            base: b0,
                        },
                    ) if patched_desc_word_of(other).is_some_and(|(_, b1)| b0 == b1) => {
                        if let Some((d1, _)) = patched_desc_word_of(other) {
                            SgprOrigin::PatchedDescWord {
                                def_inst_idx: d0.min(d1),
                                base: b0,
                            }
                        } else {
                            SgprOrigin::Unknown
                        }
                    }
                    _ => SgprOrigin::Unknown,
                }
            }
        }
        // v_mul_i32_i24 / v_mul_u32_u24 (RDNA2 full-rate 24-bit integer multiply for heap strides)
        0x09 | 0x0B => {
            let mask24 = |v: u32| -> i32 {
                if vop2_op == 0x09 {
                    ((v << 8) as i32) >> 8
                } else {
                    (v & 0x00FF_FFFF) as i32
                }
            };
            if let (Some(v0), Some(v1)) = (c0, c1) {
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(mask24(v0).wrapping_mul(mask24(v1)) as u32),
                }
            } else if let Some(v0) = c0 {
                let m0 = mask24(v0);
                if m0 == 0 {
                    SgprOrigin::ConstImmediate {
                        def_inst_idx: inst_idx,
                        value: Some(0),
                    }
                } else {
                    scale_user_sgpr_by_mul(o1, m0)
                }
            } else if let Some(v1) = c1 {
                let m1 = mask24(v1);
                if m1 == 0 {
                    SgprOrigin::ConstImmediate {
                        def_inst_idx: inst_idx,
                        value: Some(0),
                    }
                } else {
                    scale_user_sgpr_by_mul(o0, m1)
                }
            } else {
                SgprOrigin::Unknown
            }
        }
        // v_min_i32 / v_min_u32
        0x11 | 0x13 => {
            let signed = vop2_op == 0x11;
            if let (Some(v0), Some(v1)) = (c0, c1) {
                let folded = if signed {
                    (v0 as i32).min(v1 as i32) as u32
                } else {
                    v0.min(v1)
                };
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(folded),
                }
            } else if src0 == src1 {
                o0
            } else if let Some(lim) = c0 {
                apply_min_const(o1, lim, signed)
            } else if let Some(lim) = c1 {
                apply_min_const(o0, lim, signed)
            } else {
                SgprOrigin::Unknown
            }
        }
        // v_max_i32 / v_max_u32
        0x12 | 0x14 => {
            let signed = vop2_op == 0x12;
            if let (Some(v0), Some(v1)) = (c0, c1) {
                let folded = if signed {
                    (v0 as i32).max(v1 as i32) as u32
                } else {
                    v0.max(v1)
                };
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(folded),
                }
            } else if src0 == src1 {
                o0
            } else if let Some(floor) = c0 {
                apply_max_const(o1, floor, signed)
            } else if let Some(floor) = c1 {
                apply_max_const(o0, floor, signed)
            } else {
                SgprOrigin::Unknown
            }
        }
        // v_lshrrev_b32: src1 >> (src0 & 31)
        0x16 => {
            if let (Some(sh), Some(v1)) = (c0, c1) {
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(v1.wrapping_shr(sh & 31)),
                }
            } else if let Some(sh) = c0 {
                apply_lshr_const(o1, sh & 31, inst_idx)
            } else {
                SgprOrigin::Unknown
            }
        }
        // v_ashrrev_i32: (src1 as i32) >> (src0 & 31)
        0x18 => {
            if let (Some(sh), Some(v1)) = (c0, c1) {
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(((v1 as i32).wrapping_shr(sh & 31)) as u32),
                }
            } else if let Some(sh) = c0 {
                apply_ashr_const(o1, sh & 31, inst_idx)
            } else {
                SgprOrigin::Unknown
            }
        }
        // v_lshlrev_b32: src1 << (src0 & 31)
        0x1A => {
            if let (Some(sh), Some(v1)) = (c0, c1) {
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(v1.wrapping_shl(sh & 31)),
                }
            } else if let Some(sh) = c0 {
                scale_user_sgpr_by_shift(o1, sh & 31)
            } else {
                SgprOrigin::Unknown
            }
        }
        // v_and_b32
        0x1B => {
            if let (Some(v0), Some(v1)) = (c0, c1) {
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(v0 & v1),
                }
            } else if src0 == src1 {
                o0
            } else if let Some(m) = c0 {
                apply_and_const(o1, m, inst_idx)
            } else if let Some(m) = c1 {
                apply_and_const(o0, m, inst_idx)
            } else {
                SgprOrigin::Unknown
            }
        }
        // v_or_b32
        0x1C => {
            if src0 == src1 && c0.is_none() {
                o0
            } else {
                eval_valu_or_origins(o0, o1, c0, c1, inst_idx)
            }
        }
        // v_xor_b32
        0x1D => {
            if let (Some(v0), Some(v1)) = (c0, c1) {
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(v0 ^ v1),
                }
            } else if src0 == src1 {
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(0),
                }
            } else if c0 == Some(0) {
                o1
            } else if c1 == Some(0) {
                o0
            } else {
                SgprOrigin::Unknown
            }
        }
        // v_xnor_b32: !(src0 ^ src1)
        0x1E => {
            if let (Some(v0), Some(v1)) = (c0, c1) {
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(!(v0 ^ v1)),
                }
            } else if src0 == src1 {
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(u32::MAX),
                }
            } else {
                SgprOrigin::Unknown
            }
        }
        // v_add_nc_u32
        0x25 => eval_valu_add_origins(o0, o1, c0, c1, inst_idx),
        // v_sub_nc_u32: src0 - src1
        0x26 => {
            if let (Some(v0), Some(v1)) = (c0, c1) {
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(v0.wrapping_sub(v1)),
                }
            } else if src0 == src1 {
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(0),
                }
            } else if let Some(imm) = c1 {
                apply_const_offset(o0, (imm as i32).wrapping_neg())
            } else {
                SgprOrigin::Unknown
            }
        }
        // v_subrev_nc_u32: src1 - src0
        0x27 => {
            if let (Some(v0), Some(v1)) = (c0, c1) {
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(v1.wrapping_sub(v0)),
                }
            } else if src0 == src1 {
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(0),
                }
            } else if let Some(imm) = c0 {
                apply_const_offset(o1, (imm as i32).wrapping_neg())
            } else {
                SgprOrigin::Unknown
            }
        }
        _ => SgprOrigin::Unknown,
    };
    is_trackable_valu_origin(res).then_some(res)
}

pub(super) fn eval_valu_lane_origin_vop3(
    state: &OriginState,
    op: u16,
    src0: u16,
    src1: u16,
    src2: u16,
    literal: Option<u32>,
    inst_idx: usize,
) -> Option<SgprOrigin> {
    if (0x100..=0x13F).contains(&op) {
        return eval_valu_lane_origin_vop2_like(
            state,
            (op - 0x100) as u8,
            src0,
            src1,
            literal,
            inst_idx,
        );
    }
    let res = match op {
        // v_mad_i32_i24 / v_mad_u32_u24: src0 * src1 + src2 (common RDNA2 heap_base + idx * stride)
        0x142 | 0x143 => {
            let mask24 = |v: u32| -> i32 {
                if op == 0x142 {
                    ((v << 8) as i32) >> 8
                } else {
                    (v & 0x00FF_FFFF) as i32
                }
            };
            let o0 = resolve_valu_lane_operand(src0, literal, inst_idx, state);
            let o1 = resolve_valu_lane_operand(src1, literal, inst_idx, state);
            let o2 = resolve_valu_lane_operand(src2, literal, inst_idx, state);
            let c0 = resolve_valu_const_u32(src0, literal, state);
            let c1 = resolve_valu_const_u32(src1, literal, state);
            let c2 = resolve_valu_const_u32(src2, literal, state);
            let (prod, prod_c) = if let (Some(v0), Some(v1)) = (c0, c1) {
                let p = mask24(v0).wrapping_mul(mask24(v1)) as u32;
                (
                    SgprOrigin::ConstImmediate {
                        def_inst_idx: inst_idx,
                        value: Some(p),
                    },
                    Some(p),
                )
            } else if let Some(v0) = c0 {
                let m0 = mask24(v0);
                if m0 == 0 {
                    (
                        SgprOrigin::ConstImmediate {
                            def_inst_idx: inst_idx,
                            value: Some(0),
                        },
                        Some(0),
                    )
                } else {
                    (scale_user_sgpr_by_mul(o1, m0), None)
                }
            } else if let Some(v1) = c1 {
                let m1 = mask24(v1);
                if m1 == 0 {
                    (
                        SgprOrigin::ConstImmediate {
                            def_inst_idx: inst_idx,
                            value: Some(0),
                        },
                        Some(0),
                    )
                } else {
                    (scale_user_sgpr_by_mul(o0, m1), None)
                }
            } else {
                (SgprOrigin::Unknown, None)
            };
            eval_valu_add_origins(prod, o2, prod_c, c2, inst_idx)
        }
        // v_bfe_u32 vdst, src0, off(src1), width(src2): GFX10.3 masks BOTH off and width to 5 bits [4:0]
        0x148 => {
            let o0 = resolve_valu_lane_operand(src0, literal, inst_idx, state);
            if let (Some(off), Some(width)) = (
                resolve_valu_const_u32(src1, literal, state),
                resolve_valu_const_u32(src2, literal, state),
            ) {
                let o = off & 31;
                let w = width & 31;
                if let Some(v0) = resolve_valu_const_u32(src0, literal, state) {
                    let folded = if w == 0 {
                        0
                    } else {
                        v0.wrapping_shr(o) & ((1u32 << w) - 1)
                    };
                    SgprOrigin::ConstImmediate {
                        def_inst_idx: inst_idx,
                        value: Some(folded),
                    }
                } else {
                    let param = o | (w << 16);
                    apply_bfe_u32_const(o0, param, inst_idx)
                }
            } else {
                SgprOrigin::Unknown
            }
        }
        // v_bfe_i32 vdst, src0, off(src1), width(src2): GFX10.3 masks BOTH off and width to 5 bits [4:0]
        0x149 => {
            let o0 = resolve_valu_lane_operand(src0, literal, inst_idx, state);
            if let (Some(off), Some(width)) = (
                resolve_valu_const_u32(src1, literal, state),
                resolve_valu_const_u32(src2, literal, state),
            ) {
                let o = off & 31;
                let w = width & 31;
                if let Some(v0) = resolve_valu_const_u32(src0, literal, state) {
                    let folded = if w == 0 {
                        0
                    } else if o + w >= 32 {
                        ((v0 as i32).wrapping_shr(o)) as u32
                    } else {
                        (((v0.wrapping_shl(32 - o - w)) as i32).wrapping_shr(32 - w)) as u32
                    };
                    SgprOrigin::ConstImmediate {
                        def_inst_idx: inst_idx,
                        value: Some(folded),
                    }
                } else {
                    let param = o | (w << 16);
                    apply_bfe_i32_const(o0, param, inst_idx)
                }
            } else {
                SgprOrigin::Unknown
            }
        }
        // v_bfi_b32: (src0 & src1) | (~src0 & src2)
        0x14A => {
            let o1 = resolve_valu_lane_operand(src1, literal, inst_idx, state);
            let o2 = resolve_valu_lane_operand(src2, literal, inst_idx, state);
            let c0 = resolve_valu_const_u32(src0, literal, state);
            let c1 = resolve_valu_const_u32(src1, literal, state);
            let c2 = resolve_valu_const_u32(src2, literal, state);
            if let (Some(m), Some(v1), Some(v2)) = (c0, c1, c2) {
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some((m & v1) | (!m & v2)),
                }
            } else if src1 == src2 {
                o1
            } else if let Some(m) = c0 {
                let lhs = if let Some(v1) = c1 {
                    SgprOrigin::ConstImmediate {
                        def_inst_idx: inst_idx,
                        value: Some(m & v1),
                    }
                } else {
                    apply_and_const(o1, m, inst_idx)
                };
                let rhs = if let Some(v2) = c2 {
                    SgprOrigin::ConstImmediate {
                        def_inst_idx: inst_idx,
                        value: Some(!m & v2),
                    }
                } else {
                    apply_and_const(o2, !m, inst_idx)
                };
                let lhs_c = match lhs {
                    SgprOrigin::ConstImmediate { value, .. } => value,
                    _ => None,
                };
                let rhs_c = match rhs {
                    SgprOrigin::ConstImmediate { value, .. } => value,
                    _ => None,
                };
                eval_valu_or_origins(lhs, rhs, lhs_c, rhs_c, inst_idx)
            } else {
                SgprOrigin::Unknown
            }
        }
        // v_min3_i32 / v_min3_u32
        0x152 | 0x153 => {
            let signed = op == 0x152;
            let o0 = resolve_valu_lane_operand(src0, literal, inst_idx, state);
            let o1 = resolve_valu_lane_operand(src1, literal, inst_idx, state);
            let o2 = resolve_valu_lane_operand(src2, literal, inst_idx, state);
            let c0 = resolve_valu_const_u32(src0, literal, state);
            let c1 = resolve_valu_const_u32(src1, literal, state);
            let c2 = resolve_valu_const_u32(src2, literal, state);
            let (non_consts, non_const_len, consts, const_len) =
                partition_ternary_consts([(o0, c0), (o1, c1), (o2, c2)]);
            if non_const_len == 0 && const_len == 3 {
                let folded = if signed {
                    (consts[0] as i32)
                        .min(consts[1] as i32)
                        .min(consts[2] as i32) as u32
                } else {
                    consts[0].min(consts[1]).min(consts[2])
                };
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(folded),
                }
            } else if non_const_len == 1 && const_len > 0 {
                let mut cur = non_consts[0];
                for &lim in &consts[..const_len] {
                    cur = apply_min_const(cur, lim, signed);
                }
                cur
            } else {
                SgprOrigin::Unknown
            }
        }
        // v_max3_i32 / v_max3_u32
        0x155 | 0x156 => {
            let signed = op == 0x155;
            let o0 = resolve_valu_lane_operand(src0, literal, inst_idx, state);
            let o1 = resolve_valu_lane_operand(src1, literal, inst_idx, state);
            let o2 = resolve_valu_lane_operand(src2, literal, inst_idx, state);
            let c0 = resolve_valu_const_u32(src0, literal, state);
            let c1 = resolve_valu_const_u32(src1, literal, state);
            let c2 = resolve_valu_const_u32(src2, literal, state);
            let (non_consts, non_const_len, consts, const_len) =
                partition_ternary_consts([(o0, c0), (o1, c1), (o2, c2)]);
            if non_const_len == 0 && const_len == 3 {
                let folded = if signed {
                    (consts[0] as i32)
                        .max(consts[1] as i32)
                        .max(consts[2] as i32) as u32
                } else {
                    consts[0].max(consts[1]).max(consts[2])
                };
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(folded),
                }
            } else if non_const_len == 1 && const_len > 0 {
                let mut cur = non_consts[0];
                for &floor in &consts[..const_len] {
                    cur = apply_max_const(cur, floor, signed);
                }
                cur
            } else {
                SgprOrigin::Unknown
            }
        }
        // v_med3_i32 / v_med3_u32: HLSL `clamp(x, lo, hi)` lowers to `v_med3_u32/i32(x, lo, hi)`
        0x158 | 0x159 => {
            let signed = op == 0x158;
            let o0 = resolve_valu_lane_operand(src0, literal, inst_idx, state);
            let o1 = resolve_valu_lane_operand(src1, literal, inst_idx, state);
            let o2 = resolve_valu_lane_operand(src2, literal, inst_idx, state);
            let c0 = resolve_valu_const_u32(src0, literal, state);
            let c1 = resolve_valu_const_u32(src1, literal, state);
            let c2 = resolve_valu_const_u32(src2, literal, state);
            let (non_consts, non_const_len, consts, const_len) =
                partition_ternary_consts([(o0, c0), (o1, c1), (o2, c2)]);
            if non_const_len == 0 && const_len == 3 {
                let folded = if signed {
                    let mut vals = [consts[0] as i32, consts[1] as i32, consts[2] as i32];
                    vals.sort_unstable();
                    vals[1] as u32
                } else {
                    let mut vals = consts;
                    vals.sort_unstable();
                    vals[1]
                };
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(folded),
                }
            } else if non_const_len == 1 && const_len == 2 {
                if signed {
                    let a = consts[0] as i32;
                    let b = consts[1] as i32;
                    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                    if lo == 0 {
                        apply_min_const(
                            apply_max_const(non_consts[0], 0, true),
                            hi as u32,
                            true,
                        )
                    } else if lo > 0 && (hi as u32) < MAX_LANE_INDEXED_WINDOW {
                        if let SgprOrigin::LaneIndex {
                            max_count,
                            window_base,
                        } = non_consts[0]
                        {
                            let upper = if window_base.is_none()
                                && let Some(m) = max_count
                                && m >= 1
                            {
                                (m - 1).clamp(lo as u32, hi as u32)
                            } else {
                                hi as u32
                            };
                            SgprOrigin::LaneIndex {
                                max_count: Some(lane_bound_from_upper_inclusive(upper)),
                                window_base: None,
                            }
                        } else {
                            SgprOrigin::Unknown
                        }
                    } else {
                        SgprOrigin::Unknown
                    }
                } else {
                    let a = consts[0];
                    let b = consts[1];
                    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                    if lo == 0 {
                        apply_min_const(non_consts[0], hi, false)
                    } else if hi < MAX_LANE_INDEXED_WINDOW {
                        if let SgprOrigin::LaneIndex {
                            max_count,
                            window_base,
                        } = non_consts[0]
                        {
                            let upper = if window_base.is_none()
                                && let Some(m) = max_count
                                && m >= 1
                            {
                                (m - 1).clamp(lo, hi)
                            } else {
                                hi
                            };
                            SgprOrigin::LaneIndex {
                                max_count: Some(lane_bound_from_upper_inclusive(upper)),
                                window_base: None,
                            }
                        } else {
                            SgprOrigin::Unknown
                        }
                    } else {
                        SgprOrigin::Unknown
                    }
                }
            } else {
                SgprOrigin::Unknown
            }
        }
        // v_mul_lo_u32 vdst, src0, src1
        0x169 => {
            let o0 = resolve_valu_lane_operand(src0, literal, inst_idx, state);
            let o1 = resolve_valu_lane_operand(src1, literal, inst_idx, state);
            let c0 = resolve_valu_const_u32(src0, literal, state);
            let c1 = resolve_valu_const_u32(src1, literal, state);
            if let (Some(v0), Some(v1)) = (c0, c1) {
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(v0.wrapping_mul(v1)),
                }
            } else if c0 == Some(0) || c1 == Some(0) {
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(0),
                }
            } else if let Some(f) = c1 {
                scale_user_sgpr_by_mul(o0, f as i32)
            } else if let Some(f) = c0 {
                scale_user_sgpr_by_mul(o1, f as i32)
            } else {
                SgprOrigin::Unknown
            }
        }
        // v_xor3_b32: src0 ^ src1 ^ src2
        0x178 => {
            let o0 = resolve_valu_lane_operand(src0, literal, inst_idx, state);
            let o1 = resolve_valu_lane_operand(src1, literal, inst_idx, state);
            let o2 = resolve_valu_lane_operand(src2, literal, inst_idx, state);
            let c0 = resolve_valu_const_u32(src0, literal, state);
            let c1 = resolve_valu_const_u32(src1, literal, state);
            let c2 = resolve_valu_const_u32(src2, literal, state);
            if let (Some(v0), Some(v1), Some(v2)) = (c0, c1, c2) {
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(v0 ^ v1 ^ v2),
                }
            } else if src0 == src1 {
                o2
            } else if src0 == src2 {
                o1
            } else if src1 == src2 {
                o0
            } else {
                let (non_consts, non_const_len, consts, const_len) =
                    partition_ternary_consts([(o0, c0), (o1, c1), (o2, c2)]);
                if non_const_len == 1 && const_len == 2 && (consts[0] ^ consts[1]) == 0 {
                    non_consts[0]
                } else {
                    SgprOrigin::Unknown
                }
            }
        }
        // v_lshlrev_b64 v[vdst:vdst+1], shift(src0), src1_pair: low word shift
        0x2FF => {
            if let Some(raw_sh) = resolve_valu_const_u32(src0, literal, state) {
                let sh = raw_sh & 63;
                if sh < 32 {
                    let o1 = resolve_valu_lane_operand(src1, literal, inst_idx, state);
                    if let Some(v1) = resolve_valu_const_u32(src1, literal, state) {
                        SgprOrigin::ConstImmediate {
                            def_inst_idx: inst_idx,
                            value: Some(v1.wrapping_shl(sh)),
                        }
                    } else {
                        scale_user_sgpr_by_shift(o1, sh)
                    }
                } else {
                    // Shifting a 64-bit value left by 32..=63 always clears the low 32-bit word.
                    SgprOrigin::ConstImmediate {
                        def_inst_idx: inst_idx,
                        value: Some(0),
                    }
                }
            } else {
                SgprOrigin::Unknown
            }
        }
        // v_add_co_u32 / v_sub_co_u32 / v_subrev_co_u32
        0x30F => {
            return eval_valu_lane_origin_vop2_like(state, 0x25, src0, src1, literal, inst_idx);
        }
        0x310 => {
            return eval_valu_lane_origin_vop2_like(state, 0x26, src0, src1, literal, inst_idx);
        }
        0x319 => {
            return eval_valu_lane_origin_vop2_like(state, 0x27, src0, src1, literal, inst_idx);
        }
        // v_xad_u32: (src0 ^ src1) + src2
        0x345 => {
            let o0 = resolve_valu_lane_operand(src0, literal, inst_idx, state);
            let o1 = resolve_valu_lane_operand(src1, literal, inst_idx, state);
            let o2 = resolve_valu_lane_operand(src2, literal, inst_idx, state);
            let c0 = resolve_valu_const_u32(src0, literal, state);
            let c1 = resolve_valu_const_u32(src1, literal, state);
            let c2 = resolve_valu_const_u32(src2, literal, state);
            let xored = if let (Some(v0), Some(v1)) = (c0, c1) {
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(v0 ^ v1),
                }
            } else if src0 == src1 {
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(0),
                }
            } else if c0 == Some(0) {
                o1
            } else if c1 == Some(0) {
                o0
            } else {
                SgprOrigin::Unknown
            };
            let xored_c = match xored {
                SgprOrigin::ConstImmediate { value, .. } => value,
                _ => None,
            };
            eval_valu_add_origins(xored, o2, xored_c, c2, inst_idx)
        }
        // v_lshl_add_u32 vdst, src0, shift(src1), src2: (src0 << (src1 & 31)) + src2
        0x346 => {
            let o0 = resolve_valu_lane_operand(src0, literal, inst_idx, state);
            let o2 = resolve_valu_lane_operand(src2, literal, inst_idx, state);
            let c0 = resolve_valu_const_u32(src0, literal, state);
            let c2 = resolve_valu_const_u32(src2, literal, state);
            if c0 == Some(0) {
                o2
            } else if let Some(sh) = resolve_valu_const_u32(src1, literal, state) {
                let sh = sh & 31;
                let (scaled, scaled_c) = if let Some(v0) = c0 {
                    let s = v0.wrapping_shl(sh);
                    (
                        SgprOrigin::ConstImmediate {
                            def_inst_idx: inst_idx,
                            value: Some(s),
                        },
                        Some(s),
                    )
                } else {
                    (scale_user_sgpr_by_shift(o0, sh), None)
                };
                eval_valu_add_origins(scaled, o2, scaled_c, c2, inst_idx)
            } else {
                SgprOrigin::Unknown
            }
        }
        // v_add_lshl_u32 vdst, src0, src1, shift(src2): (src0 + src1) << (src2 & 31)
        0x347 => {
            if let Some(sh) = resolve_valu_const_u32(src2, literal, state) {
                let sh = sh & 31;
                let o0 = resolve_valu_lane_operand(src0, literal, inst_idx, state);
                let o1 = resolve_valu_lane_operand(src1, literal, inst_idx, state);
                let c0 = resolve_valu_const_u32(src0, literal, state);
                let c1 = resolve_valu_const_u32(src1, literal, state);
                let sum = eval_valu_add_origins(o0, o1, c0, c1, inst_idx);
                if let SgprOrigin::ConstImmediate { value: Some(v), .. } = sum {
                    SgprOrigin::ConstImmediate {
                        def_inst_idx: inst_idx,
                        value: Some(v.wrapping_shl(sh)),
                    }
                } else {
                    scale_user_sgpr_by_shift(sum, sh)
                }
            } else {
                SgprOrigin::Unknown
            }
        }
        // v_bfm_b32: ((1u << (src0 & 31)) - 1) << (src1 & 31)
        0x363 => {
            if let Some(w_raw) = resolve_valu_const_u32(src0, literal, state) {
                let w = w_raw & 31;
                if w == 0 {
                    SgprOrigin::ConstImmediate {
                        def_inst_idx: inst_idx,
                        value: Some(0),
                    }
                } else if let Some(o_raw) = resolve_valu_const_u32(src1, literal, state) {
                    let o = o_raw & 31;
                    let base = (1u32 << w).wrapping_sub(1);
                    SgprOrigin::ConstImmediate {
                        def_inst_idx: inst_idx,
                        value: Some(base.wrapping_shl(o)),
                    }
                } else {
                    SgprOrigin::Unknown
                }
            } else {
                SgprOrigin::Unknown
            }
        }
        // v_add3_u32: src0 + src1 + src2
        0x36D => {
            let o0 = resolve_valu_lane_operand(src0, literal, inst_idx, state);
            let o1 = resolve_valu_lane_operand(src1, literal, inst_idx, state);
            let o2 = resolve_valu_lane_operand(src2, literal, inst_idx, state);
            let c0 = resolve_valu_const_u32(src0, literal, state);
            let c1 = resolve_valu_const_u32(src1, literal, state);
            let c2 = resolve_valu_const_u32(src2, literal, state);
            let s01 = eval_valu_add_origins(o0, o1, c0, c1, inst_idx);
            let c01 = match s01 {
                SgprOrigin::ConstImmediate { value, .. } => value,
                _ => None,
            };
            let direct = eval_valu_add_origins(s01, o2, c01, c2, inst_idx);
            if direct != SgprOrigin::Unknown {
                direct
            } else if c1.is_some() && c0.is_none() && c2.is_none() {
                let s02 = eval_valu_add_origins(o0, o2, c0, c2, inst_idx);
                let c02 = match s02 {
                    SgprOrigin::ConstImmediate { value, .. } => value,
                    _ => None,
                };
                eval_valu_add_origins(s02, o1, c02, c1, inst_idx)
            } else if c0.is_some() && c1.is_none() && c2.is_none() {
                let s12 = eval_valu_add_origins(o1, o2, c1, c2, inst_idx);
                let c12 = match s12 {
                    SgprOrigin::ConstImmediate { value, .. } => value,
                    _ => None,
                };
                eval_valu_add_origins(s12, o0, c12, c0, inst_idx)
            } else {
                SgprOrigin::Unknown
            }
        }
        // v_lshl_or_b32: (src0 << (src1 & 31)) | src2
        // GFX10.3 canonical opcode is 0x36F; 0x36E is retained as a legacy compat alias.
        0x36E | 0x36F => {
            let o0 = resolve_valu_lane_operand(src0, literal, inst_idx, state);
            let o2 = resolve_valu_lane_operand(src2, literal, inst_idx, state);
            let c0 = resolve_valu_const_u32(src0, literal, state);
            let c2 = resolve_valu_const_u32(src2, literal, state);
            if c2 == Some(u32::MAX) {
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(u32::MAX),
                }
            } else if c0 == Some(0) {
                o2
            } else if let Some(sh) = resolve_valu_const_u32(src1, literal, state) {
                let sh = sh & 31;
                let (scaled, scaled_c) = if let Some(v0) = c0 {
                    let s = v0.wrapping_shl(sh);
                    (
                        SgprOrigin::ConstImmediate {
                            def_inst_idx: inst_idx,
                            value: Some(s),
                        },
                        Some(s),
                    )
                } else {
                    (scale_user_sgpr_by_shift(o0, sh), None)
                };
                eval_valu_or_origins(scaled, o2, scaled_c, c2, inst_idx)
            } else {
                SgprOrigin::Unknown
            }
        }
        // v_or3_b32: src0 | src1 | src2 (GFX10.3 canonical opcode 0x372; 0x370 retained for compat)
        0x370 | 0x372 => {
            let o0 = resolve_valu_lane_operand(src0, literal, inst_idx, state);
            let o1 = resolve_valu_lane_operand(src1, literal, inst_idx, state);
            let o2 = resolve_valu_lane_operand(src2, literal, inst_idx, state);
            let c0 = resolve_valu_const_u32(src0, literal, state);
            let c1 = resolve_valu_const_u32(src1, literal, state);
            let c2 = resolve_valu_const_u32(src2, literal, state);
            let s01 = eval_valu_or_origins(o0, o1, c0, c1, inst_idx);
            let c01 = match s01 {
                SgprOrigin::ConstImmediate { value, .. } => value,
                _ => None,
            };
            let direct = eval_valu_or_origins(s01, o2, c01, c2, inst_idx);
            if direct != SgprOrigin::Unknown {
                direct
            } else if c1.is_some() && c0.is_none() && c2.is_none() {
                let s02 = eval_valu_or_origins(o0, o2, c0, c2, inst_idx);
                let c02 = match s02 {
                    SgprOrigin::ConstImmediate { value, .. } => value,
                    _ => None,
                };
                eval_valu_or_origins(s02, o1, c02, c1, inst_idx)
            } else if c0.is_some() && c1.is_none() && c2.is_none() {
                let s12 = eval_valu_or_origins(o1, o2, c1, c2, inst_idx);
                let c12 = match s12 {
                    SgprOrigin::ConstImmediate { value, .. } => value,
                    _ => None,
                };
                eval_valu_or_origins(s12, o0, c12, c0, inst_idx)
            } else {
                SgprOrigin::Unknown
            }
        }
        // v_and_or_b32: (src0 & src1) | src2 (GFX10.3 canonical opcode 0x371)
        0x371 => {
            let o0 = resolve_valu_lane_operand(src0, literal, inst_idx, state);
            let o1 = resolve_valu_lane_operand(src1, literal, inst_idx, state);
            let o2 = resolve_valu_lane_operand(src2, literal, inst_idx, state);
            let c0 = resolve_valu_const_u32(src0, literal, state);
            let c1 = resolve_valu_const_u32(src1, literal, state);
            let c2 = resolve_valu_const_u32(src2, literal, state);
            let masked = if let (Some(v0), Some(v1)) = (c0, c1) {
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(v0 & v1),
                }
            } else if src0 == src1 {
                o0
            } else if let Some(m) = c0 {
                apply_and_const(o1, m, inst_idx)
            } else if let Some(m) = c1 {
                apply_and_const(o0, m, inst_idx)
            } else {
                SgprOrigin::Unknown
            };
            let masked_c = match masked {
                SgprOrigin::ConstImmediate { value, .. } => value,
                _ => None,
            };
            eval_valu_or_origins(masked, o2, masked_c, c2, inst_idx)
        }
        _ => SgprOrigin::Unknown,
    };
    is_trackable_valu_origin(res).then_some(res)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_state() -> OriginState {
        OriginState::initial(
            ShaderStage::Compute,
            false,
            &[false; MAX_USER_DATA_SGPR_LIMIT],
        )
    }

    #[test]
    fn vop3_0x36f_lshl_or_and_0x371_and_or_const_fold_diverge_bit_exactly() {
        let mut state = test_state();
        // v0 = 0x13, v1 = 16, v2 = 0x42
        state.set_vgpr_origin(
            0,
            SgprOrigin::ConstImmediate {
                def_inst_idx: 1,
                value: Some(0x13),
            },
        );
        state.set_vgpr_origin(
            1,
            SgprOrigin::ConstImmediate {
                def_inst_idx: 2,
                value: Some(16),
            },
        );
        state.set_vgpr_origin(
            2,
            SgprOrigin::ConstImmediate {
                def_inst_idx: 3,
                value: Some(0x42),
            },
        );

        // 0x36F (canonical GFX10.3 v_lshl_or_b32): (0x13 << (16 & 31)) | 0x42 == 0x0013_0042
        let lshl_or_36f = eval_valu_lane_origin_vop3(&state, 0x36F, 256, 257, 258, None, 10);
        assert_eq!(
            lshl_or_36f,
            Some(SgprOrigin::ConstImmediate {
                def_inst_idx: 10,
                value: Some(0x0013_0042),
            })
        );
        // Legacy alias 0x36E must match 0x36F identically.
        let lshl_or_36e = eval_valu_lane_origin_vop3(&state, 0x36E, 256, 257, 258, None, 10);
        assert_eq!(lshl_or_36e, lshl_or_36f);

        // 0x371 (canonical GFX10.3 v_and_or_b32): (0x13 & 16) | 0x42 == 0x52
        let and_or_371 = eval_valu_lane_origin_vop3(&state, 0x371, 256, 257, 258, None, 11);
        assert_eq!(
            and_or_371,
            Some(SgprOrigin::ConstImmediate {
                def_inst_idx: 11,
                value: Some(0x0000_0052),
            })
        );
        // Negative check: 0x36F must NEVER produce the v_and_or_b32 result (0x52),
        // and 0x371 must NEVER produce the v_lshl_or_b32 result (0x0013_0042).
        assert_ne!(lshl_or_36f, and_or_371);

        // Shift amount masking (& 31): (0x13 << (36 & 31)) | 0x42 == (0x13 << 4) | 0x42 == 0x172
        let lshl_or_shift36 = eval_valu_lane_origin_vop3(&state, 0x36F, 256, 128 + 36, 258, None, 12);
        assert_eq!(
            lshl_or_shift36,
            Some(SgprOrigin::ConstImmediate {
                def_inst_idx: 12,
                value: Some(0x0000_0172),
            })
        );
        // Shift by 32 masks to 0: (0x13 << 0) | 0x42 == 0x53 (no shift-by-32 overflow)
        let lshl_or_shift32 = eval_valu_lane_origin_vop3(&state, 0x36F, 256, 128 + 32, 258, None, 13);
        assert_eq!(
            lshl_or_shift32,
            Some(SgprOrigin::ConstImmediate {
                def_inst_idx: 13,
                value: Some(0x0000_0053),
            })
        );
    }

    #[test]
    fn vop3_0x36f_lshl_or_and_0x371_and_or_propagate_descriptor_and_lane_provenance() {
        let mut state = test_state();
        // v0 = bounded LaneIndex (0..8)
        state.set_vgpr_origin(
            0,
            SgprOrigin::LaneIndex {
                max_count: Some(8),
                window_base: None,
            },
        );
        // v1 = unbounded LaneIndex (unknown VGPR)
        // v2 = bounded LaneIndex (0..4)
        state.set_vgpr_origin(
            2,
            SgprOrigin::LaneIndex {
                max_count: Some(4),
                window_base: None,
            },
        );
        // v3 = CbvDword { mask: 0xF }
        let cbv_origin = SgprOrigin::CbvDword {
            cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
            byte_offset: 16,
            bit_offset: 0,
            mask: 0xF,
            index_offset: None,
        };
        state.set_vgpr_origin(3, cbv_origin);

        // 1) 0x36F scales LaneIndex by << 5 and ORs in-slot T# word-4..7 offset 16.
        let scaled_slot = eval_valu_lane_origin_vop3(&state, 0x36F, 256, 128 + 5, 128 + 16, None, 20);
        assert_eq!(
            scaled_slot,
            Some(SgprOrigin::ScaledLaneIndex(HeapOffset::with_offset(
                LaneIndexedHeapSource {
                    max_count: 8,
                    shift: 5,
                    stride: 32,
                    window_base: None,
                },
                16,
            )))
        );
        // Negative check: 0x371 with the exact same operands is (lane & 5) | 16 -> bounded LaneIndex
        // (max = 5 | 16 = 21 -> max_count = 22), NOT ScaledLaneIndex!
        let and_or_same = eval_valu_lane_origin_vop3(&state, 0x371, 256, 128 + 5, 128 + 16, None, 21);
        assert_eq!(
            and_or_same,
            Some(SgprOrigin::LaneIndex {
                max_count: Some(22),
                window_base: None,
            })
        );

        // 2) 0x36F disjoint-OR with UserTable heap base (s4): (lane << 5) | heap_base
        let heap_ptr = eval_valu_lane_origin_vop3(&state, 0x36F, 256, 128 + 5, 4, None, 22);
        assert_eq!(
            heap_ptr,
            Some(SgprOrigin::LaneIndexedHeapPtr(HeapOffset::new(
                LaneIndexedHeapSource {
                    max_count: 8,
                    shift: 5,
                    stride: 32,
                    window_base: None,
                },
            )))
        );

        // 3) 0x36F bit-packing two bounded lane indices: ((v2 << 2) | v2) -> max 15 -> max_count=16
        let packed_lane = eval_valu_lane_origin_vop3(&state, 0x36F, 258, 128 + 2, 258, None, 23);
        assert_eq!(
            packed_lane,
            Some(SgprOrigin::LaneIndex {
                max_count: Some(16),
                window_base: None,
            })
        );

        // 4) 0x36F with const src0=1, src1=4 and non-const src2=(v3 << 5): (1 << 4) | scaled_cbv
        let scaled_cbv = scale_user_sgpr_by_shift(cbv_origin, 5);
        state.set_vgpr_origin(4, scaled_cbv);
        let const_lhs_or = eval_valu_lane_origin_vop3(&state, 0x36F, 128 + 1, 128 + 4, 260, None, 24);
        assert_eq!(
            const_lhs_or,
            Some(SgprOrigin::ScaledCbvDword(HeapOffset::with_offset(
                CbvIndexedHeapSource {
                    cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
                    byte_offset: 16,
                    shift: 5,
                    bit_offset: 0,
                    mask: 0xF,
                    stride: 32,
                    index_offset: None,
                },
                16,
            )))
        );

        // 5) 0x36F with src0=0 and runtime shift (v1 unknown) preserves src2 exactly.
        let zero_shl_or = eval_valu_lane_origin_vop3(&state, 0x36F, 128, 257, 259, None, 25);
        assert_eq!(zero_shl_or, Some(cbv_origin));

        // 6) 0x371 with src1=0 preserves src2 even when src0 is unknown.
        let zero_and_or = eval_valu_lane_origin_vop3(&state, 0x371, 257, 128, 259, None, 26);
        assert_eq!(zero_and_or, Some(cbv_origin));

        // 7) 0x371 masking an unbounded VGPR (v1) to 0..7 and ORing 8 -> LaneIndex max_count=16
        let masked_lane_or = eval_valu_lane_origin_vop3(&state, 0x371, 257, 128 + 7, 128 + 8, None, 27);
        assert_eq!(
            masked_lane_or,
            Some(SgprOrigin::LaneIndex {
                max_count: Some(16),
                window_base: None,
            })
        );

        // 8) Negative check: 0x36F with unknown shift and non-zero src0 must return None (Unknown).
        let dyn_shift = eval_valu_lane_origin_vop3(&state, 0x36F, 256, 257, 128 + 16, None, 28);
        assert_eq!(dyn_shift, None);

        // 9) Negative check: 0x371 ORing out-of-window constant >= 256 onto a bounded LaneIndex must NOT fabricate a bound.
        let oob_lane = eval_valu_lane_origin_vop3(&state, 0x371, 257, 128 + 7, 255, Some(0x200), 29);
        assert_eq!(oob_lane, None);
    }

    #[test]
    fn vop3_bfe_5bit_width_and_origin_proven_bitmask_power_of_two_soundness() {
        let mut state = test_state();
        state.set_vgpr_origin(
            0,
            SgprOrigin::ConstImmediate {
                def_inst_idx: 1,
                value: Some(0xABCD_1234),
            },
        );
        // GFX10.3 v_bfe_u32 (0x148) masks width to [4:0]: width=32 -> 32 & 31 = 0 -> returns 0!
        let bfe_u32_w32 = eval_valu_lane_origin_vop3(&state, 0x148, 256, 128, 128 + 32, None, 30);
        assert_eq!(
            bfe_u32_w32,
            Some(SgprOrigin::ConstImmediate {
                def_inst_idx: 30,
                value: Some(0),
            })
        );
        // width=36 -> 36 & 31 = 4: (0xABCD_1234 >> 4) & 0xF == 3
        let bfe_u32_w36 = eval_valu_lane_origin_vop3(&state, 0x148, 256, 128 + 4, 128 + 36, None, 31);
        assert_eq!(
            bfe_u32_w36,
            Some(SgprOrigin::ConstImmediate {
                def_inst_idx: 31,
                value: Some(0x3),
            })
        );
        // v_bfe_i32 (0x149): extract 4 signed bits at offset 12 from 0xABCD_8000 -> -8 (0xFFFF_FFF8)
        state.set_vgpr_origin(
            1,
            SgprOrigin::ConstImmediate {
                def_inst_idx: 2,
                value: Some(0xABCD_8000),
            },
        );
        let bfe_i32_neg = eval_valu_lane_origin_vop3(&state, 0x149, 257, 128 + 12, 128 + 4, None, 32);
        assert_eq!(
            bfe_i32_neg,
            Some(SgprOrigin::ConstImmediate {
                def_inst_idx: 32,
                value: Some((-8i32) as u32),
            })
        );

        // origin_proven_bitmask soundness for max_count = 5 (values 0..=4):
        // bits 0..=2 can all be 1 (e.g. 3 = 0b011, 4 = 0b100), so mask MUST be 0b111 (7), NOT 0b100 (4)!
        let lane_5 = SgprOrigin::LaneIndex {
            max_count: Some(5),
            window_base: None,
        };
        assert_eq!(origin_proven_bitmask(lane_5), Some(0b111));
        state.set_vgpr_origin(2, lane_5);
        // Signed 2-bit extract on values 0..=4 can see bit 1 == 1 (val 2/3 -> sign-extends to -2/-1),
        // so v_bfe_i32 MUST return None (Unknown), NOT unsigned LaneIndex!
        assert_eq!(
            eval_valu_lane_origin_vop3(&state, 0x149, 258, 128, 128 + 2, None, 33),
            None
        );
        // Signed 4-bit extract on values 0..=4 has sign bit (bit 3) guaranteed 0 -> sound unsigned extract!
        assert_eq!(
            eval_valu_lane_origin_vop3(&state, 0x149, 258, 128, 128 + 4, None, 34),
            Some(lane_5)
        );
    }

    #[test]
    fn vop3_med3_bfm_or3_xor3_bfi_xad_and_lshl64_rules() {
        let mut state = test_state();
        let cbv_origin = SgprOrigin::CbvDword {
            cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
            byte_offset: 0,
            bit_offset: 0,
            mask: 7,
            index_offset: None,
        };
        state.set_vgpr_origin(0, cbv_origin);
        state.set_vgpr_origin(
            1,
            SgprOrigin::LaneIndex {
                max_count: Some(2),
                window_base: None,
            },
        );

        // v_med3_i32 (0x158) with lo=5, hi=15 on CbvDword(mask=7) MUST NOT falsely preserve CbvDword!
        assert_eq!(
            eval_valu_lane_origin_vop3(&state, 0x158, 256, 128 + 5, 128 + 15, None, 40),
            None
        );
        // v_med3_i32 (0x158) with lo=5, hi=15 on LaneIndex(max_count=2) clamps 0..=1 up to 5 -> max_count=6 (NOT 2!)
        assert_eq!(
            eval_valu_lane_origin_vop3(&state, 0x158, 257, 128 + 5, 128 + 15, None, 41),
            Some(SgprOrigin::LaneIndex {
                max_count: Some(6),
                window_base: None,
            })
        );
        // v_med3_i32 (0x158) with lo=0, hi=15 preserves non-negative CbvDword(mask=7 <= 15).
        assert_eq!(
            eval_valu_lane_origin_vop3(&state, 0x158, 256, 128, 128 + 15, None, 42),
            Some(cbv_origin)
        );
        // v_med3_i32 3-constant fold: med3(-5, 10, 3) == 3
        assert_eq!(
            eval_valu_lane_origin_vop3(&state, 0x158, 192 + 5, 128 + 10, 128 + 3, None, 43),
            Some(SgprOrigin::ConstImmediate {
                def_inst_idx: 43,
                value: Some(3),
            })
        );

        // v_bfm_b32 (0x363): width=5, offset=3 -> 0xF8; width=32 -> 0
        assert_eq!(
            eval_valu_lane_origin_vop3(&state, 0x363, 128 + 5, 128 + 3, 0, None, 44),
            Some(SgprOrigin::ConstImmediate {
                def_inst_idx: 44,
                value: Some(0xF8),
            })
        );
        assert_eq!(
            eval_valu_lane_origin_vop3(&state, 0x363, 128 + 32, 257, 0, None, 45),
            Some(SgprOrigin::ConstImmediate {
                def_inst_idx: 45,
                value: Some(0),
            })
        );

        // v_or3_b32 (0x372): (heap_base s4) | 16 | (v1 << 5) -> associative heap ptr + slot 16
        state.set_vgpr_origin(
            2,
            SgprOrigin::ScaledLaneIndex(HeapOffset::new(LaneIndexedHeapSource {
                max_count: 8,
                shift: 5,
                stride: 32,
                window_base: None,
            })),
        );
        assert_eq!(
            eval_valu_lane_origin_vop3(&state, 0x372, 4, 128 + 16, 258, None, 46),
            Some(SgprOrigin::LaneIndexedHeapPtr(HeapOffset::with_offset(
                LaneIndexedHeapSource {
                    max_count: 8,
                    shift: 5,
                    stride: 32,
                    window_base: None,
                },
                16,
            )))
        );

        // v_bfi_b32 (0x14A): (0xFF & v0) | (~0xFF & 0) -> CbvDword(mask=7)
        assert_eq!(
            eval_valu_lane_origin_vop3(&state, 0x14A, 255, 256, 128, Some(0xFF), 47),
            Some(cbv_origin)
        );
        // v_xor3_b32 (0x178): v0 ^ 7 ^ 7 == v0
        assert_eq!(
            eval_valu_lane_origin_vop3(&state, 0x178, 256, 128 + 7, 128 + 7, None, 48),
            Some(cbv_origin)
        );
        // v_xad_u32 (0x345): (v1 ^ v1) + v0 == v0
        assert_eq!(
            eval_valu_lane_origin_vop3(&state, 0x345, 257, 257, 256, None, 49),
            Some(cbv_origin)
        );
        // v_lshlrev_b64 (0x2FF): shift by 32 clears low 32-bit word to 0
        assert_eq!(
            eval_valu_lane_origin_vop3(&state, 0x2FF, 128 + 32, 257, 0, None, 50),
            Some(SgprOrigin::ConstImmediate {
                def_inst_idx: 50,
                value: Some(0),
            })
        );
    }

    #[test]
    fn origin_state_join_exec_narrowed_monotonic_and_execz_scratch_drops_scaled_lane_vgpr() {
        let unused = [false; MAX_USER_DATA_SGPR_LIMIT];
        let mut a = OriginState::initial(ShaderStage::Fragment, false, &unused);
        let mut b = OriginState::initial(ShaderStage::Fragment, false, &unused);

        a.set_full_exec_save(20, true);
        a.set_full_exec_save(21, true);
        b.set_full_exec_save(20, true);
        b.exec_narrowed = true;

        let scaled_lane = SgprOrigin::ScaledLaneIndex(HeapOffset::new(LaneIndexedHeapSource {
            max_count: DEFAULT_LANE_INDEXED_WINDOW,
            shift: 2,
            stride: 4,
            window_base: None,
        }));
        let table_desc = SgprOrigin::TableDesc {
            def_inst_idx: 3,
            user_sgpr: 8,
            table_byte_offset: 0x20,
            addr_offset: 0,
            cbv_dword: None,
        };
        a.set_vgpr_origin(8, SgprOrigin::ExeczScratch);
        b.set_vgpr_origin(8, scaled_lane);
        a.set_vgpr_origin(9, scaled_lane);
        b.set_vgpr_origin(9, SgprOrigin::ExeczScratch);
        a.set_vgpr_origin(10, SgprOrigin::ExeczScratch);
        b.set_vgpr_origin(10, table_desc);

        let mut aliases = BTreeMap::new();
        let mut div_aliases = BTreeMap::new();
        assert!(a.join_from(&b, &mut aliases, &mut div_aliases));

        // `exec_narrowed` joins monotonically (`false | true = true`), `full_exec_save_sgprs`
        // intersects (`{20, 21} & {20} = {20}`).
        assert!(a.exec_narrowed);
        assert!(a.is_full_exec_save(20));
        assert!(!a.is_full_exec_save(21));

        // VGPR `ExeczScratch ⊔ ScaledLaneIndex` MUST drop to `Unknown` in both operand orders,
        // while `ExeczScratch ⊔ TableDesc` still preserves uniform descriptor spills.
        assert_eq!(a.vgpr_origin(8), SgprOrigin::Unknown);
        assert_eq!(a.vgpr_origin(9), SgprOrigin::Unknown);
        assert_eq!(a.vgpr_origin(10), table_desc);

        // Idempotence: joining the same state again reports no change.
        assert!(!a.join_from(&b, &mut aliases, &mut div_aliases));
    }
}

