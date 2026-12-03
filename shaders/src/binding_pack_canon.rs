//! Canonical descriptor-source normalization and table-SGPR tracking for binding deduplication.

use std::collections::BTreeSet;

use crate::rdna2_to_wgsl::{
    CbvDwordSource, CbvIndexedHeapSource, CbvRefSource, LaneIndexedHeapSource, WgslBindingInfo,
    WgslBindingSource,
};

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

#[inline]
const fn canonicalize_cbv_ref_for_hint(cbv: CbvRefSource) -> CbvRefSource {
    match cbv {
        CbvRefSource::RootDescriptor { user_sgpr } => CbvRefSource::Table {
            user_sgpr,
            table_byte_offset: 0,
        },
        other => other,
    }
}

/// Canonicalize a non-table resource-heap [`WgslBindingSource`] into a hint-lookup key invariant
/// to `binding_pack` canonicalization (`stride`/`shift`, `mask`, zero-stride `index_offset`,
/// `RootConstants` dword offset folding, and `RootDescriptor` <-> `Table(offset=0)` promotion).
pub const fn canonicalize_source_hint_key(src: WgslBindingSource) -> Option<WgslBindingSource> {
    match src {
        WgslBindingSource::CbvIndexedResourceHeap(h) => {
            let mut h = canonicalize_cbv_indexed_heap(h);
            h.cbv = canonicalize_cbv_ref_for_hint(h.cbv);
            Some(WgslBindingSource::CbvIndexedResourceHeap(h))
        }
        WgslBindingSource::Cbv2IndexedResourceHeap {
            heap,
            cbv_index_offset,
            cbv_index_stride,
        } => {
            let mut heap = canonicalize_cbv_indexed_heap(heap);
            heap.cbv = canonicalize_cbv_ref_for_hint(heap.cbv);
            let mut outer = canonicalize_cbv_dword(cbv_index_offset);
            outer.cbv = canonicalize_cbv_ref_for_hint(outer.cbv);
            Some(WgslBindingSource::Cbv2IndexedResourceHeap {
                heap,
                cbv_index_offset: outer,
                cbv_index_stride,
            })
        }
        WgslBindingSource::ResourceHeap {
            base_user_sgpr,
            stride,
            index_user_sgpr,
            index_shift,
        } => {
            let (stride, index_shift) = canonicalize_heap_stride_shift(stride, index_shift);
            Some(WgslBindingSource::ResourceHeap {
                base_user_sgpr,
                stride,
                index_user_sgpr,
                index_shift,
            })
        }
        WgslBindingSource::LaneIndexedResourceHeap(h) => {
            let mut h = canonicalize_lane_indexed_heap(h);
            if let Some(mut wb) = h.window_base {
                wb.cbv = canonicalize_cbv_ref_for_hint(wb.cbv);
                h.window_base = Some(wb);
            }
            Some(WgslBindingSource::LaneIndexedResourceHeap(h))
        }
        WgslBindingSource::LaneIndexedResourceHeapWithCbvOffset {
            heap,
            cbv_index_offset,
            cbv_index_stride,
        } => {
            let mut heap = canonicalize_lane_indexed_heap(heap);
            if let Some(mut wb) = heap.window_base {
                wb.cbv = canonicalize_cbv_ref_for_hint(wb.cbv);
                heap.window_base = Some(wb);
            }
            let mut outer = canonicalize_cbv_dword(cbv_index_offset);
            outer.cbv = canonicalize_cbv_ref_for_hint(outer.cbv);
            Some(WgslBindingSource::LaneIndexedResourceHeapWithCbvOffset {
                heap,
                cbv_index_offset: outer,
                cbv_index_stride,
            })
        }
        _ => None,
    }
}

/// Fast bitset for user-data SGPRs proven to hold descriptor-table pointers.
/// SGPRs `0..64` (all RDNA2 user SGPRs) are tracked in a stack `u64` with zero heap allocations.
#[derive(Default)]
pub(super) struct KnownTableSgprs {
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

    pub(super) fn from_bindings(bindings: &[WgslBindingInfo]) -> Self {
        let mut set = Self::default();
        for b in bindings {
            if let Some(src) = b.source {
                set.insert_source(src);
            }
        }
        set
    }

    #[inline]
    pub(super) fn contains(&self, sgpr: u32) -> bool {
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
pub(super) fn canonicalize_binding_source_with(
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
pub(super) fn merge_lane_max_count(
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
pub(super) fn dedup_alias_source(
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
