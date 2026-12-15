//! 2-level CBV-to-CBV indirection (`cbv_index_offset`), 2-way `s_cselect_b32` CBV choice (C5),
//! and mutually-exclusive guarded in-place shift-reuse joins (C7) for `origin_analysis`
//! (`#663`, `#2419`).
//!
//! Keeps `origin_analysis.rs` and `origin_lattice.rs` hooks minimal and `SgprOrigin` zero-growth
//! by interning 2-level CBV, 2-way CBV choice, and C7 shift-join descriptors in a bounded
//! per-shader [`Cbv2Pool`] addressed by compact `u16` IDs.
//!
//! Strictly enforces every PR #2834 shared ABI invariant:
//! * Max indirection depth strictly 1 (a `Cbv2Dword` can NEVER feed another `Cbv2ByteOffset`).
//! * `index_offset` and `cbv_index_offset` are mutually exclusive on the inner CBV.
//! * `byte_offset % 4 == 0`, `bit_offset < 32`, `mask != 0`, `shift < 32`.
//! * `stride == 1 || (stride > 0 && stride % 4 == 0)`.
//! * Table CBV offsets are 32-byte aligned (`table_byte_offset % 32 == 0`).

use std::collections::BTreeMap;

use super::isa_helpers::ResourceKey;
use super::origin_lattice::{
    HeapOffset, SgprOrigin, add_in_slot_offset, effective_heap_stride, finalize_lane_max_count,
    or_in_slot_offset,
};
use super::types::{
    CbvDwordSource, CbvIndexedHeapSource, CbvRefSource, DEFAULT_LANE_INDEXED_WINDOW,
    LaneIndexedHeapSource, MAX_LANE_INDEXED_WINDOW,
};

/// Maximum byte offset tracked for CBV offset arithmetic (16 MiB, matching `origin_lattice.rs`).
pub(super) const MAX_CBV2_BYTE_OFFSET: u32 = 0x0100_0000;

/// Per-table cap on interned pool entries so pathological shaders remain bounded and fast.
const MAX_CBV2_POOL_ENTRIES: usize = 4096;

/// Outer CBV-derived byte offset `outer_val * stride + byte_offset` (or `(outer_val & !3) + byte_offset`
/// when `stride == 1`), strictly depth 1 (`outer` is a 1-level [`CbvDwordSource`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Cbv2ByteOffset {
    pub(super) outer: CbvDwordSource,
    pub(super) stride: u32,
    pub(super) byte_offset: u32,
}

impl Cbv2ByteOffset {
    #[inline]
    pub(super) const fn is_valid(self) -> bool {
        self.byte_offset % 4 == 0
            && self.byte_offset <= MAX_CBV2_BYTE_OFFSET
            && self.outer.is_valid_cbv_index_offset(self.stride)
    }

    #[inline]
    pub(super) fn add_const_offset(self, delta: i32) -> Option<Self> {
        if delta == 0 {
            return self.is_valid().then_some(self);
        }
        if delta % 4 != 0 {
            return None;
        }
        let next = i64::from(self.byte_offset) + i64::from(delta);
        if (0..=i64::from(MAX_CBV2_BYTE_OFFSET)).contains(&next) {
            let out = Self {
                byte_offset: next as u32,
                ..self
            };
            out.is_valid().then_some(out)
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn or_const_offset(self, imm: u32) -> Option<Self> {
        if imm == 0 {
            return self.is_valid().then_some(self);
        }
        if imm % 4 != 0 || (self.byte_offset & imm) != 0 {
            return None;
        }
        let align_stride = if self.stride == 1 { 4 } else { self.stride };
        let tz = align_stride.trailing_zeros();
        if tz == 0 {
            return None;
        }
        let align = 1u32 << tz.min(31);
        if imm < align {
            let next = self.byte_offset.checked_add(imm)?;
            let out = Self {
                byte_offset: next,
                ..self
            };
            out.is_valid().then_some(out)
        } else {
            None
        }
    }
}

/// Inner CBV pointer offset by a 1-level outer CBV index/byte offset (`cbvB_base + cbv2_off`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Cbv2PtrEntry {
    pub(super) cbv: CbvRefSource,
    pub(super) base_byte_offset: u32,
    pub(super) outer: CbvDwordSource,
    pub(super) outer_stride: u32,
}

impl Cbv2PtrEntry {
    #[inline]
    pub(super) const fn is_valid(self) -> bool {
        self.base_byte_offset % 4 == 0
            && self.base_byte_offset <= MAX_CBV2_BYTE_OFFSET
            && self.outer.is_valid_cbv_index_offset(self.outer_stride)
            && match self.cbv {
                CbvRefSource::Table {
                    table_byte_offset, ..
                } => table_byte_offset % 32 == 0,
                CbvRefSource::RootDescriptor { .. } | CbvRefSource::RootConstants { .. } => true,
            }
    }
}

/// 32-bit dword loaded from `cbv` at `byte_offset + scaled(outer)` (2-level CBV-to-CBV).
/// Inner `index_offset` is absent by construction (mutually exclusive with `outer`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Cbv2DwordEntry {
    pub(super) cbv: CbvRefSource,
    pub(super) byte_offset: u32,
    pub(super) bit_offset: u32,
    pub(super) mask: u32,
    pub(super) outer: CbvDwordSource,
    pub(super) outer_stride: u32,
}

impl Cbv2DwordEntry {
    #[inline]
    pub(super) const fn is_valid(self) -> bool {
        CbvDwordSource::is_valid_dword_fields(self.byte_offset, self.bit_offset, self.mask, None)
            && self.outer.is_valid_cbv_index_offset(self.outer_stride)
            && match self.cbv {
                CbvRefSource::Table {
                    table_byte_offset, ..
                } => table_byte_offset % 32 == 0,
                CbvRefSource::RootDescriptor { .. } | CbvRefSource::RootConstants { .. } => true,
            }
    }

    #[inline]
    pub(super) const fn to_heap_entry(self, shift: u32, stride: u32) -> Option<Cbv2HeapEntry> {
        let entry = Cbv2HeapEntry {
            heap: CbvIndexedHeapSource {
                cbv: self.cbv,
                byte_offset: self.byte_offset,
                shift,
                bit_offset: self.bit_offset,
                mask: self.mask,
                stride,
                index_offset: None,
            },
            outer: self.outer,
            outer_stride: self.outer_stride,
        };
        if entry.is_valid() { Some(entry) } else { None }
    }

    #[inline]
    pub(super) const fn to_window_base(self) -> CbvDwordSource {
        CbvDwordSource {
            cbv: self.cbv,
            byte_offset: self.byte_offset,
            bit_offset: self.bit_offset,
            mask: self.mask,
            index_offset: None,
        }
    }
}

/// Complete 2-level CBV-to-CBV descriptor-heap source (`cbv_indexed_*_heap` + `cbv_index_offset`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Cbv2HeapEntry {
    pub(super) heap: CbvIndexedHeapSource,
    pub(super) outer: CbvDwordSource,
    pub(super) outer_stride: u32,
}

impl Cbv2HeapEntry {
    #[inline]
    pub(super) const fn is_valid(self) -> bool {
        self.heap.index_offset.is_none()
            && self.heap.shift < 32
            && CbvDwordSource::is_valid_dword_fields(
                self.heap.byte_offset,
                self.heap.bit_offset,
                self.heap.mask,
                None,
            )
            && self.outer.is_valid_cbv_index_offset(self.outer_stride)
            && match self.heap.cbv {
                CbvRefSource::Table {
                    table_byte_offset, ..
                } => table_byte_offset % 32 == 0,
                CbvRefSource::RootDescriptor { .. } | CbvRefSource::RootConstants { .. } => true,
            }
    }

    #[inline]
    pub(super) const fn to_resource_key(self, is_sampler: bool) -> ResourceKey {
        if is_sampler {
            ResourceKey::Cbv2IndexedSamplerHeap {
                heap: self.heap,
                cbv_index_offset: self.outer,
                cbv_index_stride: self.outer_stride,
            }
        } else {
            ResourceKey::Cbv2IndexedResourceHeap {
                heap: self.heap,
                cbv_index_offset: self.outer,
                cbv_index_stride: self.outer_stride,
            }
        }
    }
}

/// Complete per-lane descriptor-heap source whose `window_base` uses 2-level `cbv_index_offset`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Cbv2LaneHeapEntry {
    pub(super) heap: LaneIndexedHeapSource,
    pub(super) outer: CbvDwordSource,
    pub(super) outer_stride: u32,
}

impl Cbv2LaneHeapEntry {
    #[inline]
    pub(super) const fn is_valid(self) -> bool {
        if self.heap.shift >= 32
            || self.heap.max_count == 0
            || self.heap.max_count > MAX_LANE_INDEXED_WINDOW
            || !self.outer.is_valid_cbv_index_offset(self.outer_stride)
        {
            return false;
        }
        match self.heap.window_base {
            Some(wb) => {
                wb.index_offset.is_none()
                    && CbvDwordSource::is_valid_dword_fields(
                        wb.byte_offset,
                        wb.bit_offset,
                        wb.mask,
                        None,
                    )
                    && match wb.cbv {
                        CbvRefSource::Table {
                            table_byte_offset, ..
                        } => table_byte_offset % 32 == 0,
                        CbvRefSource::RootDescriptor { .. }
                        | CbvRefSource::RootConstants { .. } => true,
                    }
            }
            None => false,
        }
    }

    #[inline]
    pub(super) const fn to_resource_key(self, is_sampler: bool) -> ResourceKey {
        if is_sampler {
            ResourceKey::LaneIndexedSamplerHeapWithCbvOffset {
                heap: self.heap,
                cbv_index_offset: self.outer,
                cbv_index_stride: self.outer_stride,
            }
        } else {
            ResourceKey::LaneIndexedResourceHeapWithCbvOffset {
                heap: self.heap,
                cbv_index_offset: self.outer,
                cbv_index_stride: self.outer_stride,
            }
        }
    }
}

/// One arm of a 2-way `s_cselect_b32` CBV dword choice (C5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum CbvChoiceDwordArm {
    Cbv1(CbvDwordSource),
    Cbv2(Cbv2DwordEntry),
}

impl CbvChoiceDwordArm {
    fn apply_and(self, mask: u32) -> Option<Self> {
        if mask == 0 {
            return None;
        }
        match self {
            Self::Cbv1(mut d) => {
                let combined = d.mask & mask;
                if combined == 0 {
                    None
                } else {
                    d.mask = combined;
                    Some(Self::Cbv1(d))
                }
            }
            Self::Cbv2(mut d) => {
                let combined = d.mask & mask;
                if combined == 0 {
                    None
                } else {
                    d.mask = combined;
                    d.is_valid().then_some(Self::Cbv2(d))
                }
            }
        }
    }

    fn apply_lshr(self, shr: u32) -> Option<Self> {
        if shr >= 32 {
            return None;
        }
        if shr == 0 {
            return Some(self);
        }
        match self {
            Self::Cbv1(mut d) => {
                let new_mask = d.mask >> shr;
                let new_bit = d.bit_offset.checked_add(shr)?;
                if new_mask == 0 || new_bit >= 32 {
                    None
                } else {
                    d.bit_offset = new_bit;
                    d.mask = new_mask;
                    Some(Self::Cbv1(d))
                }
            }
            Self::Cbv2(mut d) => {
                let new_mask = d.mask >> shr;
                let new_bit = d.bit_offset.checked_add(shr)?;
                if new_mask == 0 || new_bit >= 32 {
                    None
                } else {
                    d.bit_offset = new_bit;
                    d.mask = new_mask;
                    d.is_valid().then_some(Self::Cbv2(d))
                }
            }
        }
    }

    fn apply_bfe_u32(self, param: u32) -> Option<Self> {
        let off = param & 31;
        let width = (param >> 16) & 0x7F;
        if width == 0 {
            return None;
        }
        let bfe_mask = if width >= 32 {
            u32::MAX
        } else {
            (1u32 << width) - 1
        };
        self.apply_lshr(off)?.apply_and(bfe_mask)
    }

    fn scale_shift(self, shift: u32) -> Option<CbvChoiceHeapArm> {
        if shift == 0 || shift >= 32 {
            return None;
        }
        let mult = 1u32 << shift;
        match self {
            Self::Cbv1(d) => Some(CbvChoiceHeapArm::Cbv1(CbvIndexedHeapSource {
                cbv: d.cbv,
                byte_offset: d.byte_offset,
                shift,
                bit_offset: d.bit_offset,
                mask: d.mask,
                stride: mult,
                index_offset: d.index_offset,
            })),
            Self::Cbv2(d) => d.to_heap_entry(shift, mult).map(CbvChoiceHeapArm::Cbv2),
        }
    }

    fn scale_mul(self, factor: i32) -> Option<CbvChoiceHeapArm> {
        if factor <= 1 {
            return None;
        }
        let f = factor as u32;
        if f.is_power_of_two() {
            return self.scale_shift(f.trailing_zeros());
        }
        match self {
            Self::Cbv1(d) => Some(CbvChoiceHeapArm::Cbv1(CbvIndexedHeapSource {
                cbv: d.cbv,
                byte_offset: d.byte_offset,
                shift: 0,
                bit_offset: d.bit_offset,
                mask: d.mask,
                stride: f,
                index_offset: d.index_offset,
            })),
            Self::Cbv2(d) => d.to_heap_entry(0, f).map(CbvChoiceHeapArm::Cbv2),
        }
    }
}

/// One scaled/heap arm of a 2-way `s_cselect_b32` CBV choice (C5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum CbvChoiceHeapArm {
    Cbv1(CbvIndexedHeapSource),
    Cbv2(Cbv2HeapEntry),
}

impl CbvChoiceHeapArm {
    #[inline]
    pub(super) const fn eff_stride(self) -> u32 {
        match self {
            Self::Cbv1(h) => effective_heap_stride(h.stride, h.shift),
            Self::Cbv2(e) => effective_heap_stride(e.heap.stride, e.heap.shift),
        }
    }

    #[inline]
    pub(super) const fn to_resource_key(self, is_sampler: bool) -> ResourceKey {
        match self {
            Self::Cbv1(h) => {
                if is_sampler {
                    ResourceKey::CbvIndexedSamplerHeap(h)
                } else {
                    ResourceKey::CbvIndexedResourceHeap(h)
                }
            }
            Self::Cbv2(e) => e.to_resource_key(is_sampler),
        }
    }

    fn scale_shift(self, shift: u32) -> Option<Self> {
        if shift >= 32 {
            return None;
        }
        if shift == 0 {
            return Some(self);
        }
        let mult = 1u32 << shift;
        let scale_h = |mut h: CbvIndexedHeapSource| -> Option<CbvIndexedHeapSource> {
            if h.stride == 0 || h.stride == (1u32 << h.shift) {
                let ns = h.shift.checked_add(shift)?;
                if ns >= 32 {
                    return None;
                }
                h.shift = ns;
                h.stride = 1u32 << ns;
                Some(h)
            } else {
                let ns = h.stride.checked_mul(mult)?;
                if ns == 0 {
                    return None;
                }
                h.shift = 0;
                h.stride = ns;
                Some(h)
            }
        };
        match self {
            Self::Cbv1(h) => scale_h(h).map(Self::Cbv1),
            Self::Cbv2(mut e) => {
                e.heap = scale_h(e.heap)?;
                e.is_valid().then_some(Self::Cbv2(e))
            }
        }
    }

    fn scale_mul(self, factor: i32) -> Option<Self> {
        if factor <= 0 {
            return None;
        }
        let f = factor as u32;
        if f == 1 {
            return Some(self);
        }
        if f.is_power_of_two() {
            return self.scale_shift(f.trailing_zeros());
        }
        let scale_h = |mut h: CbvIndexedHeapSource| -> Option<CbvIndexedHeapSource> {
            let base = effective_heap_stride(h.stride, h.shift);
            let ns = base.checked_mul(f)?;
            if ns == 0 {
                return None;
            }
            h.shift = if ns.is_power_of_two() {
                ns.trailing_zeros()
            } else {
                0
            };
            h.stride = ns;
            Some(h)
        };
        match self {
            Self::Cbv1(h) => scale_h(h).map(Self::Cbv1),
            Self::Cbv2(mut e) => {
                e.heap = scale_h(e.heap)?;
                e.is_valid().then_some(Self::Cbv2(e))
            }
        }
    }
}

/// 2-way `s_cselect_b32 sDst, sTrue, sFalse` CBV dword choice (`arms[0]` = true, `arms[1]` = false).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct CbvDwordChoiceEntry {
    pub(super) arms: [CbvChoiceDwordArm; 2],
}

/// 2-way `s_cselect_b32` scaled/heap CBV choice (`arms[0]` = true, `arms[1]` = false).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct CbvHeapChoiceEntry {
    pub(super) arms: [CbvChoiceHeapArm; 2],
}

/// Unshifted index provenance preserved across a mutually-exclusive guarded in-place
/// `s_lshl_b32 sR, sR, 5` / `<< 4` branch join (C7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum UnshiftedOriginEntry {
    UserTable {
        user_sgpr: u32,
    },
    CbvDword(CbvDwordSource),
    Cbv2Dword(Cbv2DwordEntry),
    LaneIndex {
        max_count: Option<u32>,
        window_base: Option<CbvDwordSource>,
    },
    LaneIndexWithCbv2 {
        max_count: Option<u32>,
        window_base: Cbv2DwordEntry,
    },
}

/// Compact deduplicating interner for a single `analyze_descriptor_origins` run.
///
/// Guarantees value equality via `u16` ID equality while keeping `SgprOrigin` zero-growth.
#[derive(Debug, Default)]
pub(super) struct Cbv2Pool {
    byte_offsets: Vec<Cbv2ByteOffset>,
    byte_offset_map: BTreeMap<Cbv2ByteOffset, u16>,
    ptrs: Vec<Cbv2PtrEntry>,
    ptr_map: BTreeMap<Cbv2PtrEntry, u16>,
    dwords: Vec<Cbv2DwordEntry>,
    dword_map: BTreeMap<Cbv2DwordEntry, u16>,
    heaps: Vec<Cbv2HeapEntry>,
    heap_map: BTreeMap<Cbv2HeapEntry, u16>,
    lane_heaps: Vec<Cbv2LaneHeapEntry>,
    lane_heap_map: BTreeMap<Cbv2LaneHeapEntry, u16>,
    dword_choices: Vec<CbvDwordChoiceEntry>,
    dword_choice_map: BTreeMap<CbvDwordChoiceEntry, u16>,
    heap_choices: Vec<CbvHeapChoiceEntry>,
    heap_choice_map: BTreeMap<CbvHeapChoiceEntry, u16>,
    cbv1_dwords: Vec<CbvDwordSource>,
    cbv1_dword_map: BTreeMap<CbvDwordSource, u16>,
    unshifted: Vec<UnshiftedOriginEntry>,
    unshifted_map: BTreeMap<UnshiftedOriginEntry, u16>,
}

fn intern_in<T: Copy + Ord>(vec: &mut Vec<T>, map: &mut BTreeMap<T, u16>, val: T) -> Option<u16> {
    if let Some(&id) = map.get(&val) {
        return Some(id);
    }
    if vec.len() >= MAX_CBV2_POOL_ENTRIES {
        return None;
    }
    let id = u16::try_from(vec.len()).ok()?;
    vec.push(val);
    map.insert(val, id);
    Some(id)
}

impl Cbv2Pool {
    #[inline]
    pub(super) fn intern_byte_offset(&mut self, e: Cbv2ByteOffset) -> Option<u16> {
        e.is_valid()
            .then(|| intern_in(&mut self.byte_offsets, &mut self.byte_offset_map, e))
            .flatten()
    }

    #[inline]
    pub(super) fn byte_offset(&self, id: u16) -> Option<Cbv2ByteOffset> {
        self.byte_offsets.get(usize::from(id)).copied()
    }

    #[inline]
    pub(super) fn intern_ptr(&mut self, e: Cbv2PtrEntry) -> Option<u16> {
        e.is_valid()
            .then(|| intern_in(&mut self.ptrs, &mut self.ptr_map, e))
            .flatten()
    }

    #[inline]
    pub(super) fn ptr(&self, id: u16) -> Option<Cbv2PtrEntry> {
        self.ptrs.get(usize::from(id)).copied()
    }

    #[inline]
    pub(super) fn intern_dword(&mut self, e: Cbv2DwordEntry) -> Option<u16> {
        e.is_valid()
            .then(|| intern_in(&mut self.dwords, &mut self.dword_map, e))
            .flatten()
    }

    #[inline]
    pub(super) fn dword(&self, id: u16) -> Option<Cbv2DwordEntry> {
        self.dwords.get(usize::from(id)).copied()
    }

    #[inline]
    pub(super) fn intern_heap(&mut self, e: Cbv2HeapEntry) -> Option<u16> {
        e.is_valid()
            .then(|| intern_in(&mut self.heaps, &mut self.heap_map, e))
            .flatten()
    }

    #[inline]
    pub(super) fn heap(&self, id: u16) -> Option<Cbv2HeapEntry> {
        self.heaps.get(usize::from(id)).copied()
    }

    #[inline]
    pub(super) fn intern_lane_heap(&mut self, e: Cbv2LaneHeapEntry) -> Option<u16> {
        e.is_valid()
            .then(|| intern_in(&mut self.lane_heaps, &mut self.lane_heap_map, e))
            .flatten()
    }

    #[inline]
    pub(super) fn lane_heap(&self, id: u16) -> Option<Cbv2LaneHeapEntry> {
        self.lane_heaps.get(usize::from(id)).copied()
    }

    #[inline]
    pub(super) fn intern_dword_choice(&mut self, e: CbvDwordChoiceEntry) -> Option<u16> {
        intern_in(&mut self.dword_choices, &mut self.dword_choice_map, e)
    }

    #[inline]
    pub(super) fn dword_choice(&self, id: u16) -> Option<CbvDwordChoiceEntry> {
        self.dword_choices.get(usize::from(id)).copied()
    }

    #[inline]
    pub(super) fn intern_heap_choice(&mut self, e: CbvHeapChoiceEntry) -> Option<u16> {
        intern_in(&mut self.heap_choices, &mut self.heap_choice_map, e)
    }

    #[inline]
    pub(super) fn heap_choice(&self, id: u16) -> Option<CbvHeapChoiceEntry> {
        self.heap_choices.get(usize::from(id)).copied()
    }

    #[inline]
    pub(super) fn intern_cbv1_dword(&mut self, e: CbvDwordSource) -> Option<u16> {
        intern_in(&mut self.cbv1_dwords, &mut self.cbv1_dword_map, e)
    }

    #[inline]
    pub(super) fn cbv1_dword(&self, id: u16) -> Option<CbvDwordSource> {
        self.cbv1_dwords.get(usize::from(id)).copied()
    }

    #[inline]
    pub(super) fn intern_unshifted(&mut self, e: UnshiftedOriginEntry) -> Option<u16> {
        intern_in(&mut self.unshifted, &mut self.unshifted_map, e)
    }

    #[inline]
    pub(super) fn unshifted(&self, id: u16) -> Option<UnshiftedOriginEntry> {
        self.unshifted.get(usize::from(id)).copied()
    }
}

/// Extract a strictly depth-1 outer CBV byte offset `(outer, stride, byte_offset)` from `origin`.
///
/// Intentionally returns `None` for `Cbv2Dword` / `ScaledCbv2Dword` to guarantee max depth 1.
pub(super) fn extract_cbv2_byte_offset(
    origin: SgprOrigin,
    pool: &Cbv2Pool,
) -> Option<Cbv2ByteOffset> {
    match origin {
        SgprOrigin::Cbv2ByteOffset { id } => pool.byte_offset(id).filter(|e| e.is_valid()),
        SgprOrigin::ScaledCbvDword(h) if h.slot_byte_offset % 4 == 0 => {
            let eff_stride = effective_heap_stride(h.origin.stride, h.origin.shift);
            if eff_stride < 4 || eff_stride % 4 != 0 {
                return None;
            }
            let outer = CbvDwordSource {
                cbv: h.origin.cbv,
                byte_offset: h.origin.byte_offset,
                bit_offset: h.origin.bit_offset,
                mask: h.origin.mask,
                index_offset: h.origin.index_offset,
            };
            let out = Cbv2ByteOffset {
                outer,
                stride: eff_stride,
                byte_offset: u32::from(h.slot_byte_offset),
            };
            out.is_valid().then_some(out)
        }
        SgprOrigin::CbvDword {
            cbv,
            byte_offset,
            bit_offset,
            mask,
            index_offset,
        } if mask != 0 && (mask & 3) == 0 => {
            let outer_mask = if mask == 0xFFFF_FFFC { u32::MAX } else { mask };
            let outer = CbvDwordSource {
                cbv,
                byte_offset,
                bit_offset,
                mask: outer_mask,
                index_offset,
            };
            let out = Cbv2ByteOffset {
                outer,
                stride: 1,
                byte_offset: 0,
            };
            out.is_valid().then_some(out)
        }
        SgprOrigin::ExeczCbvDword { id } => {
            let d = pool.cbv1_dword(id)?;
            if d.mask == 0 || (d.mask & 3) != 0 {
                return None;
            }
            let outer_mask = if d.mask == 0xFFFF_FFFC {
                u32::MAX
            } else {
                d.mask
            };
            let out = Cbv2ByteOffset {
                outer: CbvDwordSource {
                    mask: outer_mask,
                    ..d
                },
                stride: 1,
                byte_offset: 0,
            };
            out.is_valid().then_some(out)
        }
        _ => None,
    }
}

/// Extract an outer 1-level [`CbvDwordSource`] with optional scale `(outer, stride, byte_offset)`
/// for combining two affine expressions on the exact same outer CBV dword (e.g. LLVM shift-add
/// multiply strength reduction `sIdx * 32 + sIdx * 16 = sIdx * 48`).
fn extract_same_outer_affine(
    origin: SgprOrigin,
    pool: &Cbv2Pool,
) -> Option<(CbvDwordSource, u32, u32)> {
    match origin {
        SgprOrigin::CbvDword {
            cbv,
            byte_offset,
            bit_offset,
            mask,
            index_offset,
        } => Some((
            CbvDwordSource {
                cbv,
                byte_offset,
                bit_offset,
                mask,
                index_offset,
            },
            1,
            0,
        )),
        SgprOrigin::ExeczCbvDword { id } => Some((pool.cbv1_dword(id)?, 1, 0)),
        SgprOrigin::TableDesc {
            cbv_dword: Some((cbv, byte_offset)),
            addr_offset: 0,
            ..
        } => Some((
            CbvDwordSource {
                cbv,
                byte_offset,
                bit_offset: 0,
                mask: u32::MAX,
                index_offset: None,
            },
            1,
            0,
        )),
        SgprOrigin::ScaledCbvDword(h) if h.slot_byte_offset % 4 == 0 => {
            let eff = effective_heap_stride(h.origin.stride, h.origin.shift);
            if eff == 0 {
                return None;
            }
            Some((
                CbvDwordSource {
                    cbv: h.origin.cbv,
                    byte_offset: h.origin.byte_offset,
                    bit_offset: h.origin.bit_offset,
                    mask: h.origin.mask,
                    index_offset: h.origin.index_offset,
                },
                eff,
                u32::from(h.slot_byte_offset),
            ))
        }
        SgprOrigin::Cbv2ByteOffset { id } => {
            let e = pool.byte_offset(id)?;
            if e.stride >= 4 {
                Some((e.outer, e.stride, e.byte_offset))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Resolve a 2-level CBV-to-CBV dword read `(cbvB, total_byte_offset, outer, outer_stride)`
/// for `s_buffer_load_*` or `s_load_dword*`.
pub(super) fn resolve_cbv2_load_base(
    raw_base_w0: SgprOrigin,
    resolved_cbv_base: Option<(CbvRefSource, i32)>,
    const_soffset: Option<i32>,
    is_dynamic: bool,
    soffset_origin: SgprOrigin,
    smem_offset: i32,
    pool: &Cbv2Pool,
) -> Option<(CbvRefSource, u32, CbvDwordSource, u32)> {
    if let SgprOrigin::Cbv2Ptr { id, .. } = raw_base_w0
        && let Some(s_off) = const_soffset
        && let Some(ptr) = pool.ptr(id)
    {
        let total = i64::from(ptr.base_byte_offset) + i64::from(smem_offset) + i64::from(s_off);
        if (0..=i64::from(MAX_CBV2_BYTE_OFFSET)).contains(&total) && (total as u32) % 4 == 0 {
            return Some((ptr.cbv, total as u32, ptr.outer, ptr.outer_stride));
        }
        return None;
    }
    if is_dynamic
        && let Some((cbv, base_off)) = resolved_cbv_base
        && let Some(cbv2_off) = extract_cbv2_byte_offset(soffset_origin, pool)
    {
        if let CbvRefSource::Table {
            table_byte_offset, ..
        } = cbv
            && table_byte_offset % 32 != 0
        {
            return None;
        }
        let total = i64::from(base_off) + i64::from(smem_offset) + i64::from(cbv2_off.byte_offset);
        if (0..=i64::from(MAX_CBV2_BYTE_OFFSET)).contains(&total)
            && (total as u32) % 4 == 0
            && cbv2_off.outer.is_valid_cbv_index_offset(cbv2_off.stride)
        {
            return Some((cbv, total as u32, cbv2_off.outer, cbv2_off.stride));
        }
    }
    None
}

/// Apply a constant byte offset (`s_add_u32`, `s_add_i32`, `s_sub_u32`, `s_addk_i32`, `s_lshl*_add_u32`)
/// to 2-level CBV, C5 choice, or C7 origins (or promote `ScaledCbvDword`/`CbvDword(& -4)` when
/// `origin_lattice::apply_const_offset` fell back to `Unknown`).
pub(super) fn apply_cbv2_const_offset(
    origin: SgprOrigin,
    delta: i32,
    pool: &mut Cbv2Pool,
) -> Option<SgprOrigin> {
    if delta.unsigned_abs() > MAX_CBV2_BYTE_OFFSET {
        return None;
    }
    match origin {
        SgprOrigin::Cbv2ByteOffset { id } => {
            let next = pool.byte_offset(id)?.add_const_offset(delta)?;
            let nid = pool.intern_byte_offset(next)?;
            Some(SgprOrigin::Cbv2ByteOffset { id: nid })
        }
        SgprOrigin::ScaledCbvDword(_) | SgprOrigin::CbvDword { .. } | SgprOrigin::ExeczCbvDword { .. } => {
            if delta == 0 {
                return None;
            }
            let off = extract_cbv2_byte_offset(origin, pool)?;
            let next = off.add_const_offset(delta)?;
            let nid = pool.intern_byte_offset(next)?;
            Some(SgprOrigin::Cbv2ByteOffset { id: nid })
        }
        SgprOrigin::Cbv2Ptr { def_inst_idx, id } => {
            if delta % 4 != 0 {
                return None;
            }
            let mut ptr = pool.ptr(id)?;
            let next = i64::from(ptr.base_byte_offset) + i64::from(delta);
            if !(0..=i64::from(MAX_CBV2_BYTE_OFFSET)).contains(&next) {
                return None;
            }
            ptr.base_byte_offset = next as u32;
            let nid = pool.intern_ptr(ptr)?;
            Some(SgprOrigin::Cbv2Ptr {
                def_inst_idx,
                id: nid,
            })
        }
        SgprOrigin::Cbv2Dword { .. } | SgprOrigin::ExeczCbv2Dword { .. } if delta == 0 => {
            Some(origin)
        }
        SgprOrigin::ScaledCbv2Dword {
            id,
            slot_byte_offset,
        } => {
            let e = pool.heap(id)?;
            let eff = effective_heap_stride(e.heap.stride, e.heap.shift);
            let next_slot = add_in_slot_offset(slot_byte_offset, delta, eff)?;
            Some(SgprOrigin::ScaledCbv2Dword {
                id,
                slot_byte_offset: next_slot,
            })
        }
        SgprOrigin::Cbv2IndexedHeapPtr {
            id,
            slot_byte_offset,
        } => {
            let e = pool.heap(id)?;
            let eff = effective_heap_stride(e.heap.stride, e.heap.shift);
            let next_slot = add_in_slot_offset(slot_byte_offset, delta, eff)?;
            Some(SgprOrigin::Cbv2IndexedHeapPtr {
                id,
                slot_byte_offset: next_slot,
            })
        }
        SgprOrigin::LaneIndexWithCbv2 {
            max_count,
            window_base_id,
        } => {
            if delta == 0 {
                Some(origin)
            } else if delta > 0 && (delta as u32) < MAX_LANE_INDEXED_WINDOW {
                Some(SgprOrigin::LaneIndexWithCbv2 {
                    max_count: max_count
                        .map(|m| m.saturating_add(delta as u32).min(MAX_LANE_INDEXED_WINDOW)),
                    window_base_id,
                })
            } else {
                None
            }
        }
        SgprOrigin::ScaledLaneIndexWithCbv2 {
            id,
            slot_byte_offset,
        } => {
            let e = pool.lane_heap(id)?;
            let eff = effective_heap_stride(e.heap.stride, e.heap.shift);
            let next_slot = add_in_slot_offset(slot_byte_offset, delta, eff)?;
            Some(SgprOrigin::ScaledLaneIndexWithCbv2 {
                id,
                slot_byte_offset: next_slot,
            })
        }
        SgprOrigin::LaneIndexedHeapPtrWithCbv2 {
            id,
            slot_byte_offset,
        } => {
            let e = pool.lane_heap(id)?;
            let eff = effective_heap_stride(e.heap.stride, e.heap.shift);
            let next_slot = add_in_slot_offset(slot_byte_offset, delta, eff)?;
            Some(SgprOrigin::LaneIndexedHeapPtrWithCbv2 {
                id,
                slot_byte_offset: next_slot,
            })
        }
        SgprOrigin::CbvDwordChoice { .. } if delta == 0 => Some(origin),
        SgprOrigin::ScaledCbvDwordChoice {
            select_inst_idx,
            id,
            slot_byte_offset,
        } => {
            let ch = pool.heap_choice(id)?;
            let eff = ch.arms[0].eff_stride().min(ch.arms[1].eff_stride());
            let next_slot = add_in_slot_offset(slot_byte_offset, delta, eff)?;
            Some(SgprOrigin::ScaledCbvDwordChoice {
                select_inst_idx,
                id,
                slot_byte_offset: next_slot,
            })
        }
        SgprOrigin::CbvIndexedHeapPtrChoice {
            select_inst_idx,
            id,
            slot_byte_offset,
        } => {
            let ch = pool.heap_choice(id)?;
            let eff = ch.arms[0].eff_stride().min(ch.arms[1].eff_stride());
            let next_slot = add_in_slot_offset(slot_byte_offset, delta, eff)?;
            Some(SgprOrigin::CbvIndexedHeapPtrChoice {
                select_inst_idx,
                id,
                slot_byte_offset: next_slot,
            })
        }
        SgprOrigin::Cbv2IndexedHeapDesc { .. }
        | SgprOrigin::LaneIndexedHeapDescWithCbv2 { .. }
        | SgprOrigin::CbvIndexedHeapDescChoice { .. } => Some(origin),
        _ => None,
    }
}

/// Apply a constant bitwise OR (`s_or_b32`) to 2-level CBV or C5 choice origins.
pub(super) fn apply_cbv2_or_const(
    origin: SgprOrigin,
    imm: u32,
    pool: &mut Cbv2Pool,
) -> Option<SgprOrigin> {
    match origin {
        SgprOrigin::Cbv2ByteOffset { id } => {
            let next = pool.byte_offset(id)?.or_const_offset(imm)?;
            let nid = pool.intern_byte_offset(next)?;
            Some(SgprOrigin::Cbv2ByteOffset { id: nid })
        }
        SgprOrigin::ScaledCbvDword(_) | SgprOrigin::CbvDword { .. } | SgprOrigin::ExeczCbvDword { .. } => {
            if imm == 0 {
                return None;
            }
            let off = extract_cbv2_byte_offset(origin, pool)?;
            let next = off.or_const_offset(imm)?;
            let nid = pool.intern_byte_offset(next)?;
            Some(SgprOrigin::Cbv2ByteOffset { id: nid })
        }
        SgprOrigin::ScaledCbv2Dword {
            id,
            slot_byte_offset,
        } => {
            let e = pool.heap(id)?;
            let eff = effective_heap_stride(e.heap.stride, e.heap.shift);
            let next_slot = or_in_slot_offset(slot_byte_offset, imm, eff)?;
            Some(SgprOrigin::ScaledCbv2Dword {
                id,
                slot_byte_offset: next_slot,
            })
        }
        SgprOrigin::Cbv2IndexedHeapPtr {
            id,
            slot_byte_offset,
        } => {
            let e = pool.heap(id)?;
            let eff = effective_heap_stride(e.heap.stride, e.heap.shift);
            let next_slot = or_in_slot_offset(slot_byte_offset, imm, eff)?;
            Some(SgprOrigin::Cbv2IndexedHeapPtr {
                id,
                slot_byte_offset: next_slot,
            })
        }
        SgprOrigin::ScaledLaneIndexWithCbv2 {
            id,
            slot_byte_offset,
        } => {
            let e = pool.lane_heap(id)?;
            let eff = effective_heap_stride(e.heap.stride, e.heap.shift);
            let next_slot = or_in_slot_offset(slot_byte_offset, imm, eff)?;
            Some(SgprOrigin::ScaledLaneIndexWithCbv2 {
                id,
                slot_byte_offset: next_slot,
            })
        }
        SgprOrigin::LaneIndexedHeapPtrWithCbv2 {
            id,
            slot_byte_offset,
        } => {
            let e = pool.lane_heap(id)?;
            let eff = effective_heap_stride(e.heap.stride, e.heap.shift);
            let next_slot = or_in_slot_offset(slot_byte_offset, imm, eff)?;
            Some(SgprOrigin::LaneIndexedHeapPtrWithCbv2 {
                id,
                slot_byte_offset: next_slot,
            })
        }
        SgprOrigin::ScaledCbvDwordChoice {
            select_inst_idx,
            id,
            slot_byte_offset,
        } => {
            let ch = pool.heap_choice(id)?;
            let eff = ch.arms[0].eff_stride().min(ch.arms[1].eff_stride());
            let next_slot = or_in_slot_offset(slot_byte_offset, imm, eff)?;
            Some(SgprOrigin::ScaledCbvDwordChoice {
                select_inst_idx,
                id,
                slot_byte_offset: next_slot,
            })
        }
        SgprOrigin::CbvIndexedHeapPtrChoice {
            select_inst_idx,
            id,
            slot_byte_offset,
        } => {
            let ch = pool.heap_choice(id)?;
            let eff = ch.arms[0].eff_stride().min(ch.arms[1].eff_stride());
            let next_slot = or_in_slot_offset(slot_byte_offset, imm, eff)?;
            Some(SgprOrigin::CbvIndexedHeapPtrChoice {
                select_inst_idx,
                id,
                slot_byte_offset: next_slot,
            })
        }
        _ => None,
    }
}

/// Apply a constant bitwise AND (`s_and_b32`, `s_andn2_b32`, `s_pack_ll/lh_b32_b16(..., 0)`)
/// to 2-level CBV, C5 choice, or `ExeczCbv*` origins.
pub(super) fn apply_cbv2_and_const(
    origin: SgprOrigin,
    mask: u32,
    inst_idx: usize,
    pool: &mut Cbv2Pool,
) -> Option<SgprOrigin> {
    if mask == u32::MAX {
        return match origin {
            SgprOrigin::Cbv2ByteOffset { .. }
            | SgprOrigin::Cbv2Dword { .. }
            | SgprOrigin::ScaledCbv2Dword { .. }
            | SgprOrigin::CbvDwordChoice { .. }
            | SgprOrigin::ExeczCbvDword { .. }
            | SgprOrigin::ExeczCbv2Dword { .. } => Some(origin),
            _ => None,
        };
    }
    if mask == 0 {
        return None;
    }
    match origin {
        SgprOrigin::Cbv2ByteOffset { id } if mask == 0xFFFF_FFFC => {
            // `Cbv2ByteOffset` is already guaranteed 4-byte aligned.
            Some(SgprOrigin::Cbv2ByteOffset { id })
        }
        SgprOrigin::Cbv2Dword { id } | SgprOrigin::ExeczCbv2Dword { id } => {
            let mut d = pool.dword(id)?;
            let combined = d.mask & mask;
            if combined == 0 {
                return Some(SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(0),
                });
            }
            d.mask = combined;
            let nid = pool.intern_dword(d)?;
            Some(SgprOrigin::Cbv2Dword { id: nid })
        }
        SgprOrigin::ExeczCbvDword { id } => {
            let d = pool.cbv1_dword(id)?;
            let combined = d.mask & mask;
            if combined == 0 {
                return Some(SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(0),
                });
            }
            Some(SgprOrigin::CbvDword {
                cbv: d.cbv,
                byte_offset: d.byte_offset,
                bit_offset: d.bit_offset,
                mask: combined,
                index_offset: d.index_offset,
            })
        }
        SgprOrigin::CbvIndexedHeapDesc {
            cbv2_dword_id: Some(id),
            ..
        } => {
            let mut d = pool.dword(id)?;
            let combined = d.mask & mask;
            if combined == 0 {
                return Some(SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(0),
                });
            }
            d.mask = combined;
            let nid = pool.intern_dword(d)?;
            Some(SgprOrigin::Cbv2Dword { id: nid })
        }
        SgprOrigin::ScaledCbv2Dword {
            id,
            slot_byte_offset: 0,
        } => {
            let mut e = pool.heap(id)?;
            if e.heap.shift < 32 && (mask & ((1u32 << e.heap.shift).wrapping_sub(1))) == 0 {
                let combined = e.heap.mask & (mask >> e.heap.shift);
                if combined == 0 {
                    return Some(SgprOrigin::ConstImmediate {
                        def_inst_idx: inst_idx,
                        value: Some(0),
                    });
                }
                e.heap.mask = combined;
                let nid = pool.intern_heap(e)?;
                Some(SgprOrigin::ScaledCbv2Dword {
                    id: nid,
                    slot_byte_offset: 0,
                })
            } else {
                None
            }
        }
        SgprOrigin::CbvDwordChoice {
            select_inst_idx,
            id,
        } => {
            let ch = pool.dword_choice(id)?;
            let a0 = ch.arms[0].apply_and(mask)?;
            let a1 = ch.arms[1].apply_and(mask)?;
            if a0 == a1 {
                return Some(arm_to_origin(a0, pool)?);
            }
            let nid = pool.intern_dword_choice(CbvDwordChoiceEntry { arms: [a0, a1] })?;
            Some(SgprOrigin::CbvDwordChoice {
                select_inst_idx,
                id: nid,
            })
        }
        _ => None,
    }
}

/// Apply logical right shift (`s_lshr_b32`, `s_pack_hh_b32_b16(..., 0)`) to 2-level CBV,
/// C5 choice, or `ExeczCbv*` origins.
pub(super) fn apply_cbv2_lshr_const(
    origin: SgprOrigin,
    shr: u32,
    inst_idx: usize,
    pool: &mut Cbv2Pool,
) -> Option<SgprOrigin> {
    if shr >= 32 {
        return None;
    }
    if shr == 0 {
        return match origin {
            SgprOrigin::Cbv2Dword { .. }
            | SgprOrigin::ScaledCbv2Dword { .. }
            | SgprOrigin::CbvDwordChoice { .. }
            | SgprOrigin::ExeczCbvDword { .. }
            | SgprOrigin::ExeczCbv2Dword { .. } => Some(origin),
            _ => None,
        };
    }
    match origin {
        SgprOrigin::Cbv2Dword { id }
        | SgprOrigin::ExeczCbv2Dword { id }
        | SgprOrigin::CbvIndexedHeapDesc {
            cbv2_dword_id: Some(id),
            ..
        } => {
            let mut d = pool.dword(id)?;
            let new_mask = d.mask >> shr;
            if new_mask == 0 {
                return Some(SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(0),
                });
            }
            let new_bit = d.bit_offset.checked_add(shr)?;
            if new_bit >= 32 {
                return None;
            }
            d.bit_offset = new_bit;
            d.mask = new_mask;
            let nid = pool.intern_dword(d)?;
            Some(SgprOrigin::Cbv2Dword { id: nid })
        }
        SgprOrigin::ExeczCbvDword { id } => {
            let d = pool.cbv1_dword(id)?;
            let new_mask = d.mask >> shr;
            if new_mask == 0 {
                return Some(SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(0),
                });
            }
            let new_bit = d.bit_offset.checked_add(shr)?;
            if new_bit >= 32 {
                return None;
            }
            Some(SgprOrigin::CbvDword {
                cbv: d.cbv,
                byte_offset: d.byte_offset,
                bit_offset: new_bit,
                mask: new_mask,
                index_offset: d.index_offset,
            })
        }
        SgprOrigin::ScaledCbv2Dword {
            id,
            slot_byte_offset: 0,
        } => {
            let mut e = pool.heap(id)?;
            if e.heap.shift >= 32 {
                return None;
            }
            let eff_mask = e.heap.mask & (u32::MAX >> e.heap.shift);
            if eff_mask == 0 {
                return Some(SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(0),
                });
            }
            if shr <= e.heap.shift {
                let ns = e.heap.shift - shr;
                e.heap.shift = ns;
                e.heap.stride = 1u32 << ns;
                e.heap.mask = eff_mask;
                let nid = pool.intern_heap(e)?;
                Some(SgprOrigin::ScaledCbv2Dword {
                    id: nid,
                    slot_byte_offset: 0,
                })
            } else {
                let extra = shr - e.heap.shift;
                let new_mask = eff_mask >> extra;
                if new_mask == 0 {
                    return Some(SgprOrigin::ConstImmediate {
                        def_inst_idx: inst_idx,
                        value: Some(0),
                    });
                }
                let new_bit = e.heap.bit_offset.checked_add(extra)?;
                if new_bit >= 32 {
                    return None;
                }
                let d = Cbv2DwordEntry {
                    cbv: e.heap.cbv,
                    byte_offset: e.heap.byte_offset,
                    bit_offset: new_bit,
                    mask: new_mask,
                    outer: e.outer,
                    outer_stride: e.outer_stride,
                };
                let nid = pool.intern_dword(d)?;
                Some(SgprOrigin::Cbv2Dword { id: nid })
            }
        }
        SgprOrigin::CbvDwordChoice {
            select_inst_idx,
            id,
        } => {
            let ch = pool.dword_choice(id)?;
            let a0 = ch.arms[0].apply_lshr(shr)?;
            let a1 = ch.arms[1].apply_lshr(shr)?;
            if a0 == a1 {
                return Some(arm_to_origin(a0, pool)?);
            }
            let nid = pool.intern_dword_choice(CbvDwordChoiceEntry { arms: [a0, a1] })?;
            Some(SgprOrigin::CbvDwordChoice {
                select_inst_idx,
                id: nid,
            })
        }
        _ => None,
    }
}

/// Apply unsigned bitfield extract (`s_bfe_u32`) to 2-level CBV, C5 choice, or `ExeczCbv*` origins.
pub(super) fn apply_cbv2_bfe_u32_const(
    origin: SgprOrigin,
    param: u32,
    inst_idx: usize,
    pool: &mut Cbv2Pool,
) -> Option<SgprOrigin> {
    let off = param & 31;
    let width = (param >> 16) & 0x7F;
    if width == 0 {
        return None;
    }
    let bfe_mask = if width >= 32 {
        u32::MAX
    } else {
        (1u32 << width) - 1
    };
    match origin {
        SgprOrigin::Cbv2Dword { .. }
        | SgprOrigin::ExeczCbv2Dword { .. }
        | SgprOrigin::ExeczCbvDword { .. }
        | SgprOrigin::ScaledCbv2Dword { .. }
        | SgprOrigin::CbvIndexedHeapDesc {
            cbv2_dword_id: Some(_),
            ..
        } => {
            let shifted = if off == 0 {
                origin
            } else {
                apply_cbv2_lshr_const(origin, off, inst_idx, pool)?
            };
            if matches!(shifted, SgprOrigin::ConstImmediate { .. }) {
                return Some(shifted);
            }
            if bfe_mask == u32::MAX {
                Some(shifted)
            } else {
                apply_cbv2_and_const(shifted, bfe_mask, inst_idx, pool)
            }
        }
        SgprOrigin::CbvDwordChoice {
            select_inst_idx,
            id,
        } => {
            let ch = pool.dword_choice(id)?;
            let a0 = ch.arms[0].apply_bfe_u32(param)?;
            let a1 = ch.arms[1].apply_bfe_u32(param)?;
            if a0 == a1 {
                return Some(arm_to_origin(a0, pool)?);
            }
            let nid = pool.intern_dword_choice(CbvDwordChoiceEntry { arms: [a0, a1] })?;
            Some(SgprOrigin::CbvDwordChoice {
                select_inst_idx,
                id: nid,
            })
        }
        _ => None,
    }
}

/// Apply left shift (`s_lshl_b32`) to 2-level CBV, C5 choice, `ExeczCbv*`, or C7 `UnshiftedOrShifted` origins.
pub(super) fn scale_cbv2_by_shift(
    origin: SgprOrigin,
    shift: u32,
    pool: &mut Cbv2Pool,
) -> Option<SgprOrigin> {
    if shift >= 32 {
        return None;
    }
    if shift == 0 {
        return match origin {
            SgprOrigin::Cbv2ByteOffset { .. }
            | SgprOrigin::Cbv2Dword { .. }
            | SgprOrigin::ScaledCbv2Dword { .. }
            | SgprOrigin::LaneIndexWithCbv2 { .. }
            | SgprOrigin::ScaledLaneIndexWithCbv2 { .. }
            | SgprOrigin::CbvDwordChoice { .. }
            | SgprOrigin::ScaledCbvDwordChoice { .. } => Some(origin),
            SgprOrigin::ExeczCbvDword { id } => {
                let d = pool.cbv1_dword(id)?;
                Some(SgprOrigin::CbvDword {
                    cbv: d.cbv,
                    byte_offset: d.byte_offset,
                    bit_offset: d.bit_offset,
                    mask: d.mask,
                    index_offset: d.index_offset,
                })
            }
            SgprOrigin::ExeczCbv2Dword { id } => Some(SgprOrigin::Cbv2Dword { id }),
            _ => None,
        };
    }
    let mult = 1u32 << shift;
    match origin {
        SgprOrigin::Cbv2ByteOffset { id } => {
            let e = pool.byte_offset(id)?;
            if e.stride < 4 {
                return None;
            }
            let new_stride = e.stride.checked_mul(mult)?;
            let new_off = e.byte_offset.checked_mul(mult)?;
            let next = Cbv2ByteOffset {
                outer: e.outer,
                stride: new_stride,
                byte_offset: new_off,
            };
            let nid = pool.intern_byte_offset(next)?;
            Some(SgprOrigin::Cbv2ByteOffset { id: nid })
        }
        SgprOrigin::Cbv2Dword { id }
        | SgprOrigin::ExeczCbv2Dword { id }
        | SgprOrigin::CbvIndexedHeapDesc {
            cbv2_dword_id: Some(id),
            ..
        } => {
            let d = pool.dword(id)?;
            let he = d.to_heap_entry(shift, mult)?;
            let nid = pool.intern_heap(he)?;
            Some(SgprOrigin::ScaledCbv2Dword {
                id: nid,
                slot_byte_offset: 0,
            })
        }
        SgprOrigin::ExeczCbvDword { id } => {
            let d = pool.cbv1_dword(id)?;
            Some(SgprOrigin::ScaledCbvDword(HeapOffset::new(
                CbvIndexedHeapSource {
                    cbv: d.cbv,
                    byte_offset: d.byte_offset,
                    shift,
                    bit_offset: d.bit_offset,
                    mask: d.mask,
                    stride: mult,
                    index_offset: d.index_offset,
                },
            )))
        }
        SgprOrigin::ScaledCbv2Dword {
            id,
            slot_byte_offset: 0,
        } => {
            let mut e = pool.heap(id)?;
            if e.heap.stride == 0 || e.heap.stride == (1u32 << e.heap.shift) {
                let ns = e.heap.shift.checked_add(shift)?;
                if ns >= 32 {
                    return None;
                }
                e.heap.shift = ns;
                e.heap.stride = 1u32 << ns;
            } else {
                let ns = e.heap.stride.checked_mul(mult)?;
                if ns == 0 {
                    return None;
                }
                e.heap.shift = 0;
                e.heap.stride = ns;
            }
            let nid = pool.intern_heap(e)?;
            Some(SgprOrigin::ScaledCbv2Dword {
                id: nid,
                slot_byte_offset: 0,
            })
        }
        SgprOrigin::LaneIndexWithCbv2 {
            max_count,
            window_base_id,
        } => {
            let wb = pool.dword(window_base_id)?;
            let le = Cbv2LaneHeapEntry {
                heap: LaneIndexedHeapSource {
                    max_count: finalize_lane_max_count(max_count),
                    shift,
                    stride: mult,
                    window_base: Some(wb.to_window_base()),
                },
                outer: wb.outer,
                outer_stride: wb.outer_stride,
            };
            let nid = pool.intern_lane_heap(le)?;
            Some(SgprOrigin::ScaledLaneIndexWithCbv2 {
                id: nid,
                slot_byte_offset: 0,
            })
        }
        SgprOrigin::ScaledLaneIndexWithCbv2 {
            id,
            slot_byte_offset: 0,
        } => {
            let mut e = pool.lane_heap(id)?;
            if e.heap.stride == 0 || e.heap.stride == (1u32 << e.heap.shift) {
                let ns = e.heap.shift.checked_add(shift)?;
                if ns >= 32 {
                    return None;
                }
                e.heap.shift = ns;
                e.heap.stride = 1u32 << ns;
            } else {
                let ns = e.heap.stride.checked_mul(mult)?;
                if ns == 0 {
                    return None;
                }
                e.heap.shift = 0;
                e.heap.stride = ns;
            }
            let nid = pool.intern_lane_heap(e)?;
            Some(SgprOrigin::ScaledLaneIndexWithCbv2 {
                id: nid,
                slot_byte_offset: 0,
            })
        }
        SgprOrigin::CbvDwordChoice {
            select_inst_idx,
            id,
        } => {
            let ch = pool.dword_choice(id)?;
            let a0 = ch.arms[0].scale_shift(shift)?;
            let a1 = ch.arms[1].scale_shift(shift)?;
            let nid = pool.intern_heap_choice(CbvHeapChoiceEntry { arms: [a0, a1] })?;
            Some(SgprOrigin::ScaledCbvDwordChoice {
                select_inst_idx,
                id: nid,
                slot_byte_offset: 0,
            })
        }
        SgprOrigin::ScaledCbvDwordChoice {
            select_inst_idx,
            id,
            slot_byte_offset: 0,
        } => {
            let ch = pool.heap_choice(id)?;
            let a0 = ch.arms[0].scale_shift(shift)?;
            let a1 = ch.arms[1].scale_shift(shift)?;
            let nid = pool.intern_heap_choice(CbvHeapChoiceEntry { arms: [a0, a1] })?;
            Some(SgprOrigin::ScaledCbvDwordChoice {
                select_inst_idx,
                id: nid,
                slot_byte_offset: 0,
            })
        }
        // C7: mutually-exclusive guarded in-place `s_lshl_b32 sR, sR, 5/4` reuse.
        SgprOrigin::UnshiftedOrShifted {
            id,
            shift: prev_shift,
        } if shift == u32::from(prev_shift) => {
            let entry = pool.unshifted(id)?;
            unwrap_unshifted_scaled(entry, shift, pool)
        }
        _ => None,
    }
}

/// Apply constant multiply (`s_mul_i32`, `s_mulk_i32`) to 2-level CBV, C5 choice, `ExeczCbv*`,
/// or C7 `UnshiftedOrShifted` origins.
pub(super) fn scale_cbv2_by_mul(
    origin: SgprOrigin,
    factor: i32,
    pool: &mut Cbv2Pool,
) -> Option<SgprOrigin> {
    if factor <= 0 {
        return None;
    }
    let f = factor as u32;
    if f == 1 {
        return scale_cbv2_by_shift(origin, 0, pool);
    }
    if f.is_power_of_two() {
        return scale_cbv2_by_shift(origin, f.trailing_zeros(), pool);
    }
    match origin {
        SgprOrigin::Cbv2ByteOffset { id } => {
            let e = pool.byte_offset(id)?;
            if e.stride < 4 {
                return None;
            }
            let new_stride = e.stride.checked_mul(f)?;
            let new_off = e.byte_offset.checked_mul(f)?;
            let next = Cbv2ByteOffset {
                outer: e.outer,
                stride: new_stride,
                byte_offset: new_off,
            };
            let nid = pool.intern_byte_offset(next)?;
            Some(SgprOrigin::Cbv2ByteOffset { id: nid })
        }
        SgprOrigin::Cbv2Dword { id }
        | SgprOrigin::ExeczCbv2Dword { id }
        | SgprOrigin::CbvIndexedHeapDesc {
            cbv2_dword_id: Some(id),
            ..
        } => {
            let d = pool.dword(id)?;
            let he = d.to_heap_entry(0, f)?;
            let nid = pool.intern_heap(he)?;
            Some(SgprOrigin::ScaledCbv2Dword {
                id: nid,
                slot_byte_offset: 0,
            })
        }
        SgprOrigin::ExeczCbvDword { id } => {
            let d = pool.cbv1_dword(id)?;
            Some(SgprOrigin::ScaledCbvDword(HeapOffset::new(
                CbvIndexedHeapSource {
                    cbv: d.cbv,
                    byte_offset: d.byte_offset,
                    shift: 0,
                    bit_offset: d.bit_offset,
                    mask: d.mask,
                    stride: f,
                    index_offset: d.index_offset,
                },
            )))
        }
        SgprOrigin::ScaledCbv2Dword {
            id,
            slot_byte_offset: 0,
        } => {
            let mut e = pool.heap(id)?;
            let base = effective_heap_stride(e.heap.stride, e.heap.shift);
            let ns = base.checked_mul(f)?;
            if ns == 0 {
                return None;
            }
            e.heap.shift = if ns.is_power_of_two() {
                ns.trailing_zeros()
            } else {
                0
            };
            e.heap.stride = ns;
            let nid = pool.intern_heap(e)?;
            Some(SgprOrigin::ScaledCbv2Dword {
                id: nid,
                slot_byte_offset: 0,
            })
        }
        SgprOrigin::LaneIndexWithCbv2 {
            max_count,
            window_base_id,
        } => {
            let wb = pool.dword(window_base_id)?;
            let le = Cbv2LaneHeapEntry {
                heap: LaneIndexedHeapSource {
                    max_count: finalize_lane_max_count(max_count),
                    shift: 0,
                    stride: f,
                    window_base: Some(wb.to_window_base()),
                },
                outer: wb.outer,
                outer_stride: wb.outer_stride,
            };
            let nid = pool.intern_lane_heap(le)?;
            Some(SgprOrigin::ScaledLaneIndexWithCbv2 {
                id: nid,
                slot_byte_offset: 0,
            })
        }
        SgprOrigin::CbvDwordChoice {
            select_inst_idx,
            id,
        } => {
            let ch = pool.dword_choice(id)?;
            let a0 = ch.arms[0].scale_mul(factor)?;
            let a1 = ch.arms[1].scale_mul(factor)?;
            let nid = pool.intern_heap_choice(CbvHeapChoiceEntry { arms: [a0, a1] })?;
            Some(SgprOrigin::ScaledCbvDwordChoice {
                select_inst_idx,
                id: nid,
                slot_byte_offset: 0,
            })
        }
        SgprOrigin::ScaledCbvDwordChoice {
            select_inst_idx,
            id,
            slot_byte_offset: 0,
        } => {
            let ch = pool.heap_choice(id)?;
            let a0 = ch.arms[0].scale_mul(factor)?;
            let a1 = ch.arms[1].scale_mul(factor)?;
            let nid = pool.intern_heap_choice(CbvHeapChoiceEntry { arms: [a0, a1] })?;
            Some(SgprOrigin::ScaledCbvDwordChoice {
                select_inst_idx,
                id: nid,
                slot_byte_offset: 0,
            })
        }
        _ => None,
    }
}

/// Combine two origins under `s_add_u32` / `s_add_i32` for 2-level CBV, C5 choice, or affine
/// same-outer CBV stride sums (`sIdx * a + sIdx * b = sIdx * (a + b)`).
pub(super) fn combine_cbv2_add(
    a: SgprOrigin,
    b: SgprOrigin,
    pool: &mut Cbv2Pool,
) -> Option<SgprOrigin> {
    // 1. Heap base UserTable + ScaledCbv2Dword / ScaledLaneIndexWithCbv2 / ScaledCbvDwordChoice
    //    / UnshiftedOrShifted(LaneIndex | LaneIndexWithCbv2)
    for (x, y) in [(a, b), (b, a)] {
        if let SgprOrigin::UserTable {
            user_sgpr,
            byte_offset: 0,
        } = x
        {
            match y {
                SgprOrigin::ScaledCbv2Dword {
                    id,
                    slot_byte_offset,
                } => {
                    return Some(SgprOrigin::Cbv2IndexedHeapPtr {
                        id,
                        slot_byte_offset,
                    });
                }
                SgprOrigin::ScaledLaneIndexWithCbv2 {
                    id,
                    slot_byte_offset,
                } => {
                    return Some(SgprOrigin::LaneIndexedHeapPtrWithCbv2 {
                        id,
                        slot_byte_offset,
                    });
                }
                SgprOrigin::ScaledCbvDwordChoice {
                    select_inst_idx,
                    id,
                    slot_byte_offset,
                } => {
                    return Some(SgprOrigin::CbvIndexedHeapPtrChoice {
                        select_inst_idx,
                        id,
                        slot_byte_offset,
                    });
                }
                SgprOrigin::UnshiftedOrShifted { id, .. } => match pool.unshifted(id) {
                    Some(UnshiftedOriginEntry::LaneIndex {
                        max_count,
                        window_base,
                    }) => {
                        return Some(match window_base {
                            None => SgprOrigin::LaneIndex {
                                max_count,
                                window_base: Some(CbvDwordSource {
                                    cbv: CbvRefSource::RootConstants { user_sgpr },
                                    byte_offset: 0,
                                    bit_offset: 0,
                                    mask: u32::MAX,
                                    index_offset: None,
                                }),
                            },
                            Some(_) => SgprOrigin::LaneIndexedHeapPtr(HeapOffset::new(
                                LaneIndexedHeapSource {
                                    max_count: finalize_lane_max_count(max_count),
                                    shift: 0,
                                    stride: 0,
                                    window_base,
                                },
                            )),
                        });
                    }
                    Some(UnshiftedOriginEntry::LaneIndexWithCbv2 {
                        max_count,
                        window_base,
                    }) => {
                        let le = Cbv2LaneHeapEntry {
                            heap: LaneIndexedHeapSource {
                                max_count: finalize_lane_max_count(max_count),
                                shift: 0,
                                stride: 0,
                                window_base: Some(window_base.to_window_base()),
                            },
                            outer: window_base.outer,
                            outer_stride: window_base.outer_stride,
                        };
                        if let Some(nid) = pool.intern_lane_heap(le) {
                            return Some(SgprOrigin::LaneIndexedHeapPtrWithCbv2 {
                                id: nid,
                                slot_byte_offset: 0,
                            });
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
        }
        // 2. LaneIndex(window_base: None) + Cbv2Dword -> LaneIndexWithCbv2
        if let (
            SgprOrigin::LaneIndex {
                max_count,
                window_base: None,
            },
            SgprOrigin::Cbv2Dword { id }
            | SgprOrigin::ExeczCbv2Dword { id }
            | SgprOrigin::CbvIndexedHeapDesc {
                cbv2_dword_id: Some(id),
                ..
            },
        ) = (x, y)
        {
            return Some(SgprOrigin::LaneIndexWithCbv2 {
                max_count,
                window_base_id: id,
            });
        }
        // 3. ScaledLaneIndex(window_base: None) + ScaledCbv2Dword (matching stride/shift)
        if let (
            SgprOrigin::ScaledLaneIndex(lh),
            SgprOrigin::ScaledCbv2Dword {
                id,
                slot_byte_offset: 0,
            },
        ) = (x, y)
            && lh.slot_byte_offset == 0
            && lh.origin.window_base.is_none()
            && let Some(ch) = pool.heap(id)
            && effective_heap_stride(lh.origin.stride, lh.origin.shift)
                == effective_heap_stride(ch.heap.stride, ch.heap.shift)
        {
            let le = Cbv2LaneHeapEntry {
                heap: LaneIndexedHeapSource {
                    max_count: lh.origin.max_count,
                    shift: lh.origin.shift,
                    stride: lh.origin.stride,
                    window_base: Some(CbvDwordSource {
                        cbv: ch.heap.cbv,
                        byte_offset: ch.heap.byte_offset,
                        bit_offset: ch.heap.bit_offset,
                        mask: ch.heap.mask,
                        index_offset: None,
                    }),
                },
                outer: ch.outer,
                outer_stride: ch.outer_stride,
            };
            if let Some(nid) = pool.intern_lane_heap(le) {
                return Some(SgprOrigin::ScaledLaneIndexWithCbv2 {
                    id: nid,
                    slot_byte_offset: 0,
                });
            }
        }
        // 4. Inner CBV base pointer (TableDesc or UserTable) + Cbv2ByteOffset -> Cbv2Ptr
        if let Some(off) = extract_cbv2_byte_offset(y, pool) {
            match x {
                SgprOrigin::TableDesc {
                    def_inst_idx,
                    user_sgpr,
                    table_byte_offset,
                    addr_offset,
                    ..
                } if table_byte_offset % 32 == 0 => {
                    let total = i64::from(addr_offset) + i64::from(off.byte_offset);
                    if (0..=i64::from(MAX_CBV2_BYTE_OFFSET)).contains(&total)
                        && (total as u32) % 4 == 0
                    {
                        let ptr = Cbv2PtrEntry {
                            cbv: CbvRefSource::Table {
                                user_sgpr,
                                table_byte_offset,
                            },
                            base_byte_offset: total as u32,
                            outer: off.outer,
                            outer_stride: off.stride,
                        };
                        if let Some(nid) = pool.intern_ptr(ptr) {
                            return Some(SgprOrigin::Cbv2Ptr {
                                def_inst_idx,
                                id: nid,
                            });
                        }
                    }
                }
                SgprOrigin::UserTable {
                    user_sgpr,
                    byte_offset,
                } => {
                    let total = i64::from(byte_offset) + i64::from(off.byte_offset);
                    if (0..=i64::from(MAX_CBV2_BYTE_OFFSET)).contains(&total)
                        && (total as u32) % 4 == 0
                    {
                        let ptr = Cbv2PtrEntry {
                            cbv: CbvRefSource::RootDescriptor { user_sgpr },
                            base_byte_offset: total as u32,
                            outer: off.outer,
                            outer_stride: off.stride,
                        };
                        if let Some(nid) = pool.intern_ptr(ptr) {
                            return Some(SgprOrigin::Cbv2Ptr {
                                def_inst_idx: 0,
                                id: nid,
                            });
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // 5. Same-outer affine sum: `(outer * s0 + off0) + (outer * s1 + off1) = outer * (s0 + s1) + (off0 + off1)`
    if let (Some((o0, s0, off0)), Some((o1, s1, off1))) = (
        extract_same_outer_affine(a, pool),
        extract_same_outer_affine(b, pool),
    ) && o0 == o1
        && let Some(sum_s) = s0.checked_add(s1)
        && let Some(sum_off) = off0.checked_add(off1)
        && sum_s > 0
        && sum_off <= MAX_CBV2_BYTE_OFFSET
    {
        if sum_off == 0 {
            let shift = if sum_s.is_power_of_two() {
                sum_s.trailing_zeros()
            } else {
                0
            };
            return Some(SgprOrigin::ScaledCbvDword(HeapOffset::new(
                CbvIndexedHeapSource {
                    cbv: o0.cbv,
                    byte_offset: o0.byte_offset,
                    shift,
                    bit_offset: o0.bit_offset,
                    mask: o0.mask,
                    stride: sum_s,
                    index_offset: o0.index_offset,
                },
            )));
        } else if sum_s % 4 == 0 && sum_off % 4 == 0 {
            let e = Cbv2ByteOffset {
                outer: o0,
                stride: sum_s,
                byte_offset: sum_off,
            };
            if let Some(nid) = pool.intern_byte_offset(e) {
                return Some(SgprOrigin::Cbv2ByteOffset { id: nid });
            }
        }
    }
    None
}

/// Handle `s_lshl{1..4}_add_u32 dst, src0, src1` (`(src0 << shift) + src1`) for 1/2-level CBV
/// shift-add multiply strength reduction (`(sIdx << k) + sIdx`), `+ imm` offsets, and C5 choices.
pub(super) fn combine_cbv2_shift_add(
    src0: SgprOrigin,
    src1: SgprOrigin,
    shift: u32,
    c1: Option<u32>,
    pool: &mut Cbv2Pool,
) -> Option<SgprOrigin> {
    let scaled0 = scale_cbv2_by_shift(src0, shift, pool).unwrap_or_else(|| {
        super::origin_lattice::scale_user_sgpr_by_shift(src0, shift)
    });
    if matches!(scaled0, SgprOrigin::Unknown) {
        return None;
    }
    if let Some(imm) = c1 {
        return apply_cbv2_const_offset(scaled0, imm as i32, pool);
    }
    combine_cbv2_add(scaled0, src1, pool)
}

/// Extract a C5 `CbvChoiceDwordArm` from a single operand origin.
fn extract_choice_dword_arm(origin: SgprOrigin, pool: &Cbv2Pool) -> Option<CbvChoiceDwordArm> {
    match origin {
        SgprOrigin::CbvDword {
            cbv,
            byte_offset,
            bit_offset,
            mask,
            index_offset,
        } => Some(CbvChoiceDwordArm::Cbv1(CbvDwordSource {
            cbv,
            byte_offset,
            bit_offset,
            mask,
            index_offset,
        })),
        SgprOrigin::ExeczCbvDword { id } => Some(CbvChoiceDwordArm::Cbv1(pool.cbv1_dword(id)?)),
        SgprOrigin::TableDesc {
            cbv_dword: Some((cbv, byte_offset)),
            addr_offset: 0,
            ..
        } => Some(CbvChoiceDwordArm::Cbv1(CbvDwordSource {
            cbv,
            byte_offset,
            bit_offset: 0,
            mask: u32::MAX,
            index_offset: None,
        })),
        SgprOrigin::Cbv2Dword { id }
        | SgprOrigin::ExeczCbv2Dword { id }
        | SgprOrigin::CbvIndexedHeapDesc {
            cbv2_dword_id: Some(id),
            ..
        } => Some(CbvChoiceDwordArm::Cbv2(pool.dword(id)?)),
        _ => None,
    }
}

fn arm_to_origin(arm: CbvChoiceDwordArm, pool: &mut Cbv2Pool) -> Option<SgprOrigin> {
    match arm {
        CbvChoiceDwordArm::Cbv1(d) => Some(SgprOrigin::CbvDword {
            cbv: d.cbv,
            byte_offset: d.byte_offset,
            bit_offset: d.bit_offset,
            mask: d.mask,
            index_offset: d.index_offset,
        }),
        CbvChoiceDwordArm::Cbv2(d) => Some(SgprOrigin::Cbv2Dword {
            id: pool.intern_dword(d)?,
        }),
    }
}

fn extract_choice_heap_arm(
    origin: SgprOrigin,
    pool: &Cbv2Pool,
) -> Option<(CbvChoiceHeapArm, u8, bool)> {
    match origin {
        SgprOrigin::ScaledCbvDword(h) => {
            Some((CbvChoiceHeapArm::Cbv1(h.origin), h.slot_byte_offset, false))
        }
        SgprOrigin::ScaledCbv2Dword {
            id,
            slot_byte_offset,
        } => Some((CbvChoiceHeapArm::Cbv2(pool.heap(id)?), slot_byte_offset, false)),
        SgprOrigin::CbvIndexedHeapPtr(h) => {
            Some((CbvChoiceHeapArm::Cbv1(h.origin), h.slot_byte_offset, true))
        }
        SgprOrigin::Cbv2IndexedHeapPtr {
            id,
            slot_byte_offset,
        } => Some((CbvChoiceHeapArm::Cbv2(pool.heap(id)?), slot_byte_offset, true)),
        _ => None,
    }
}

/// C5: Lower `s_cselect_b32 sDst, sTrue, sFalse` between two distinct CBV dwords, scaled CBV
/// dwords, or CBV-indexed heap pointers into a tracked 2-way choice origin.
pub(super) fn try_make_cbv_choice_select(
    s0: SgprOrigin,
    s1: SgprOrigin,
    select_inst_idx: usize,
    pool: &mut Cbv2Pool,
) -> Option<SgprOrigin> {
    if let (Some(a0), Some(a1)) = (
        extract_choice_dword_arm(s0, pool),
        extract_choice_dword_arm(s1, pool),
    ) && a0 != a1
    {
        let id = pool.intern_dword_choice(CbvDwordChoiceEntry { arms: [a0, a1] })?;
        return Some(SgprOrigin::CbvDwordChoice {
            select_inst_idx,
            id,
        });
    }
    if let (Some((a0, off0, is_ptr0)), Some((a1, off1, is_ptr1))) = (
        extract_choice_heap_arm(s0, pool),
        extract_choice_heap_arm(s1, pool),
    ) && is_ptr0 == is_ptr1
        && off0 == off1
        && a0 != a1
    {
        let id = pool.intern_heap_choice(CbvHeapChoiceEntry { arms: [a0, a1] })?;
        return Some(if is_ptr0 {
            SgprOrigin::CbvIndexedHeapPtrChoice {
                select_inst_idx,
                id,
                slot_byte_offset: off0,
            }
        } else {
            SgprOrigin::ScaledCbvDwordChoice {
                select_inst_idx,
                id,
                slot_byte_offset: off0,
            }
        });
    }
    None
}

/// Extract an unshifted descriptor-index origin for C7 shift-reuse joining.
fn extract_unshifted_for_c7(origin: SgprOrigin, pool: &Cbv2Pool) -> Option<UnshiftedOriginEntry> {
    match origin {
        SgprOrigin::UserTable {
            user_sgpr,
            byte_offset: 0,
        } => Some(UnshiftedOriginEntry::UserTable { user_sgpr }),
        SgprOrigin::CbvDword {
            cbv,
            byte_offset,
            bit_offset,
            mask,
            index_offset,
        } => Some(UnshiftedOriginEntry::CbvDword(CbvDwordSource {
            cbv,
            byte_offset,
            bit_offset,
            mask,
            index_offset,
        })),
        SgprOrigin::ExeczCbvDword { id } => {
            Some(UnshiftedOriginEntry::CbvDword(pool.cbv1_dword(id)?))
        }
        SgprOrigin::Cbv2Dword { id }
        | SgprOrigin::ExeczCbv2Dword { id }
        | SgprOrigin::CbvIndexedHeapDesc {
            cbv2_dword_id: Some(id),
            ..
        } => Some(UnshiftedOriginEntry::Cbv2Dword(pool.dword(id)?)),
        SgprOrigin::LaneIndex {
            max_count,
            window_base,
        } => Some(UnshiftedOriginEntry::LaneIndex {
            max_count,
            window_base,
        }),
        SgprOrigin::LaneIndexWithCbv2 {
            max_count,
            window_base_id,
        } => Some(UnshiftedOriginEntry::LaneIndexWithCbv2 {
            max_count,
            window_base: pool.dword(window_base_id)?,
        }),
        _ => None,
    }
}

/// Extract `(unshifted_origin, descriptor_shift)` from a shifted/heap-ptr origin (`shift in {4, 5}`).
fn extract_shifted_for_c7(
    origin: SgprOrigin,
    pool: &Cbv2Pool,
) -> Option<(UnshiftedOriginEntry, u8)> {
    let valid_shift = |stride: u32, shift: u32| -> Option<u8> {
        let eff = effective_heap_stride(stride, shift);
        match eff {
            16 => Some(4),
            32 => Some(5),
            _ => None,
        }
    };
    match origin {
        SgprOrigin::ScaledUserSgpr {
            user_sgpr,
            stride,
            shift,
            ..
        } => Some((
            UnshiftedOriginEntry::UserTable { user_sgpr },
            valid_shift(stride, shift)?,
        )),
        SgprOrigin::ScaledCbvDword(h) | SgprOrigin::CbvIndexedHeapPtr(h) => Some((
            UnshiftedOriginEntry::CbvDword(CbvDwordSource {
                cbv: h.origin.cbv,
                byte_offset: h.origin.byte_offset,
                bit_offset: h.origin.bit_offset,
                mask: h.origin.mask,
                index_offset: h.origin.index_offset,
            }),
            valid_shift(h.origin.stride, h.origin.shift)?,
        )),
        SgprOrigin::ScaledCbv2Dword { id, .. } | SgprOrigin::Cbv2IndexedHeapPtr { id, .. } => {
            let e = pool.heap(id)?;
            let sh = valid_shift(e.heap.stride, e.heap.shift)?;
            Some((
                UnshiftedOriginEntry::Cbv2Dword(Cbv2DwordEntry {
                    cbv: e.heap.cbv,
                    byte_offset: e.heap.byte_offset,
                    bit_offset: e.heap.bit_offset,
                    mask: e.heap.mask,
                    outer: e.outer,
                    outer_stride: e.outer_stride,
                }),
                sh,
            ))
        }
        SgprOrigin::ScaledLaneIndex(h) | SgprOrigin::LaneIndexedHeapPtr(h) => Some((
            UnshiftedOriginEntry::LaneIndex {
                max_count: Some(h.origin.max_count),
                window_base: h.origin.window_base,
            },
            valid_shift(h.origin.stride, h.origin.shift)?,
        )),
        SgprOrigin::ScaledLaneIndexWithCbv2 { id, .. }
        | SgprOrigin::LaneIndexedHeapPtrWithCbv2 { id, .. } => {
            let e = pool.lane_heap(id)?;
            let sh = valid_shift(e.heap.stride, e.heap.shift)?;
            let wb = e.heap.window_base?;
            Some((
                UnshiftedOriginEntry::LaneIndexWithCbv2 {
                    max_count: Some(e.heap.max_count),
                    window_base: Cbv2DwordEntry {
                        cbv: wb.cbv,
                        byte_offset: wb.byte_offset,
                        bit_offset: wb.bit_offset,
                        mask: wb.mask,
                        outer: e.outer,
                        outer_stride: e.outer_stride,
                    },
                },
                sh,
            ))
        }
        _ => None,
    }
}

fn join_unshifted_entries(
    a: UnshiftedOriginEntry,
    b: UnshiftedOriginEntry,
) -> Option<UnshiftedOriginEntry> {
    if a == b {
        return Some(a);
    }
    match (a, b) {
        (
            UnshiftedOriginEntry::LaneIndex {
                max_count: m1,
                window_base: w1,
            },
            UnshiftedOriginEntry::LaneIndex {
                max_count: m2,
                window_base: w2,
            },
        ) if w1 == w2 => Some(UnshiftedOriginEntry::LaneIndex {
            max_count: match (m1, m2) {
                (Some(x), Some(y)) => Some(x.max(y)),
                _ => None,
            },
            window_base: w1,
        }),
        (
            UnshiftedOriginEntry::LaneIndexWithCbv2 {
                max_count: m1,
                window_base: w1,
            },
            UnshiftedOriginEntry::LaneIndexWithCbv2 {
                max_count: m2,
                window_base: w2,
            },
        ) if w1 == w2 => Some(UnshiftedOriginEntry::LaneIndexWithCbv2 {
            max_count: match (m1, m2) {
                (Some(x), Some(y)) => Some(x.max(y)),
                _ => None,
            },
            window_base: w1,
        }),
        _ => None,
    }
}

/// C7: Strictly monotonic CFG join for mutually-exclusive guarded in-place `s_lshl_b32 sR, sR, 5/4`
/// reuse (`unshifted(X) ⊔ scaled(X, sh) = UnshiftedOrShifted(X, sh)`).
pub(super) fn try_join_unshifted_or_shifted(
    a: SgprOrigin,
    b: SgprOrigin,
    pool: &mut Cbv2Pool,
) -> Option<SgprOrigin> {
    let as_pair = |x: SgprOrigin| -> Option<(UnshiftedOriginEntry, Option<u8>)> {
        if let SgprOrigin::UnshiftedOrShifted { id, shift } = x {
            return Some((pool.unshifted(id)?, Some(shift)));
        }
        if let Some((u, sh)) = extract_shifted_for_c7(x, pool) {
            return Some((u, Some(sh)));
        }
        extract_unshifted_for_c7(x, pool).map(|u| (u, None))
    };
    let (ua, sha) = as_pair(a)?;
    let (ub, shb) = as_pair(b)?;
    let sh = match (sha, shb) {
        (Some(s1), Some(s2)) if s1 == s2 => s1,
        (Some(s), None) | (None, Some(s)) => s,
        _ => return None,
    };
    let joined = join_unshifted_entries(ua, ub)?;
    let id = pool.intern_unshifted(joined)?;
    Some(SgprOrigin::UnshiftedOrShifted { id, shift: sh })
}

fn unwrap_unshifted_scaled(
    entry: UnshiftedOriginEntry,
    shift: u32,
    pool: &mut Cbv2Pool,
) -> Option<SgprOrigin> {
    let mult = 1u32 << shift;
    match entry {
        UnshiftedOriginEntry::UserTable { user_sgpr } => Some(SgprOrigin::ScaledUserSgpr {
            user_sgpr,
            stride: mult,
            shift,
            byte_offset: 0,
        }),
        UnshiftedOriginEntry::CbvDword(d) => Some(SgprOrigin::ScaledCbvDword(HeapOffset::new(
            CbvIndexedHeapSource {
                cbv: d.cbv,
                byte_offset: d.byte_offset,
                shift,
                bit_offset: d.bit_offset,
                mask: d.mask,
                stride: mult,
                index_offset: d.index_offset,
            },
        ))),
        UnshiftedOriginEntry::Cbv2Dword(d) => {
            let he = d.to_heap_entry(shift, mult)?;
            let id = pool.intern_heap(he)?;
            Some(SgprOrigin::ScaledCbv2Dword {
                id,
                slot_byte_offset: 0,
            })
        }
        UnshiftedOriginEntry::LaneIndex {
            max_count,
            window_base,
        } => Some(SgprOrigin::ScaledLaneIndex(HeapOffset::new(
            LaneIndexedHeapSource {
                max_count: max_count.unwrap_or(DEFAULT_LANE_INDEXED_WINDOW),
                shift,
                stride: mult,
                window_base,
            },
        ))),
        UnshiftedOriginEntry::LaneIndexWithCbv2 {
            max_count,
            window_base,
        } => {
            let le = Cbv2LaneHeapEntry {
                heap: LaneIndexedHeapSource {
                    max_count: max_count.unwrap_or(DEFAULT_LANE_INDEXED_WINDOW),
                    shift,
                    stride: mult,
                    window_base: Some(window_base.to_window_base()),
                },
                outer: window_base.outer,
                outer_stride: window_base.outer_stride,
            };
            let id = pool.intern_lane_heap(le)?;
            Some(SgprOrigin::ScaledLaneIndexWithCbv2 {
                id,
                slot_byte_offset: 0,
            })
        }
    }
}
