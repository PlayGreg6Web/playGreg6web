//! `s_load_dword*` transfer function (offset resolution and `sdata` state propagation) for `origin_analysis`.

use super::super::isa_helpers::{DynamicHeapOrigin, checked_tracked_sgpr_reg};
use super::super::origin_analysis_cbv2::{
    Cbv2DwordEntry, Cbv2LaneHeapEntry, Cbv2Pool, resolve_cbv2_load_base,
};
use super::super::origin_lattice::*;
use super::super::rodata_pool::{read_rodata_dwords, resolve_pc_relative_pool};
use super::super::types::{
    CbvDwordSource, CbvIndexedHeapSource, CbvRefSource, CbvRootIndexOffset,
    LaneIndexedHeapSource,
};
use super::super::unresolved_reason::UnresolvedReason;
use super::origin_analysis_lane::{
    LaneAuxState, is_valid_lane_heap_stride, resolve_waterfall_lane_base_sload,
};
use super::origin_step_helpers::{CbvByteOffsetState, CbvMaskedByteOffset};

#[allow(clippy::too_many_arguments)]
pub(super) fn step_smem_sload(
    op: &u8,
    count: u8,
    sdata: &u8,
    sbase: &u8,
    soffset: &u8,
    offset: &i32,
    const_soffset: Option<i32>,
    is_dynamic: bool,
    sbase_sgpr: Option<u8>,
    raw_base_w0: SgprOrigin,
    raw_base_w0_reason: UnresolvedReason,
    raw_base_w1: SgprOrigin,
    base_origin: SgprOrigin,
    base_hi_is_const: bool,
    soffset_origin: SgprOrigin,
    soffset_cbv_byte_offset: Option<CbvMaskedByteOffset>,
    soffset_is_lane: bool,
    shader_bytes: &[u8],
    state: &mut OriginState,
    aux: &mut LaneAuxState,
    cbv_byte_off: &mut CbvByteOffsetState,
    cbv2_pool: &mut Cbv2Pool,
    inst_idx: usize,
    mut collector: Option<&mut AnalysisCollector>,
) {
    // s_load_dword / x2 / x4 / x8 / x16
    if let SgprOrigin::PcRelative {
        byte_offset,
        is_hi: false,
    } = base_origin
    {
        if let Some(s_off) = const_soffset {
            let eff_off = byte_offset.saturating_add(offset.saturating_add(s_off));
            if let Some(dwords) = read_rodata_dwords(shader_bytes, eff_off, count, None)
            {
                if let Some(col) = collector.as_deref_mut() {
                    col.out
                        .rodata_smem_const_loads
                        .insert(inst_idx, dwords.clone());
                }
                for (k, &word) in dwords.iter().enumerate() {
                    if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k as u8) {
                        state.set_sgpr_origin(
                            reg,
                            SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(word),
                            },
                        );
                        aux.clear(reg);
                        clear_pending_xor_if(state, reg);
                    }
                }
                return;
            }
        } else if let Some(spec) =
            resolve_pc_relative_pool(shader_bytes, byte_offset, None, false)
        {
            if let Some(col) = collector.as_deref_mut() {
                col.out.rodata_smem_pool_loads.insert(inst_idx, spec);
            }
            for k in 0..count {
                if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                    state.set_sgpr_origin_with_reason(
                        reg,
                        SgprOrigin::Unknown,
                        UnresolvedReason::DescriptorLoadedFromCbvOrBuffer,
                    );
                    aux.clear(reg);
                    cbv_byte_off.clear(reg);
                    clear_pending_xor_if(state, reg);
                }
            }
            return;
        }
    }
    let dynamic_heap_from_soffset = if is_dynamic {
        match (base_origin, soffset_origin) {
            (
                SgprOrigin::UserTable {
                    user_sgpr: base_user_sgpr,
                    byte_offset: 0,
                },
                SgprOrigin::ScaledUserSgpr {
                    user_sgpr: index_user_sgpr,
                    stride,
                    shift: index_shift,
                    byte_offset: slot_byte_offset,
                },
            ) if count >= 2
                && effective_heap_stride(stride, index_shift) <= 64
                && load_fits_in_heap_slot_u32(
                    slot_byte_offset,
                    *offset,
                    count,
                    effective_heap_stride(stride, index_shift),
                ) =>
            {
                Some(DynamicHeapOrigin {
                    base_user_sgpr,
                    stride,
                    index_user_sgpr,
                    index_shift,
                })
            }
            (
                SgprOrigin::UserTable {
                    user_sgpr: base_user_sgpr,
                    byte_offset: 0,
                },
                SgprOrigin::UserTable {
                    user_sgpr: index_user_sgpr,
                    byte_offset: 0,
                },
            ) if soffset_cbv_byte_offset.is_none() => Some(DynamicHeapOrigin {
                base_user_sgpr,
                stride: 1,
                index_user_sgpr,
                index_shift: 0,
            }),
            _ => None,
        }
    } else {
        None
    };
    let offset_in_single_desc_slot = *offset == 0
        || (*offset >= 0 && offset.saturating_add(i32::from(count) * 4) <= 32);
    let cbv_heap_from_soffset = if is_dynamic
        && dynamic_heap_from_soffset.is_none()
        && !matches!(base_origin, SgprOrigin::VbTablePtr { .. })
    {
        match soffset_origin {
            SgprOrigin::ScaledCbvDword(h)
                if load_fits_in_heap_slot(
                    h.slot_byte_offset,
                    *offset,
                    count,
                    effective_heap_stride(h.origin.stride, h.origin.shift),
                ) =>
            {
                Some(h.origin)
            }
            SgprOrigin::ScaledUserSgpr {
                user_sgpr,
                stride,
                shift,
                byte_offset: slot_byte_offset,
            } if count >= 2
                && effective_heap_stride(stride, shift) > 1
                && effective_heap_stride(stride, shift) <= 64
                && (matches!(base_origin, SgprOrigin::TableDesc { .. })
                    || effective_heap_stride(stride, shift) >= 16)
                && load_fits_in_heap_slot_u32(
                    slot_byte_offset,
                    *offset,
                    count,
                    effective_heap_stride(stride, shift),
                ) =>
            {
                let eff_stride = effective_heap_stride(stride, shift);
                let eff_shift = if eff_stride.is_power_of_two() {
                    eff_stride.trailing_zeros()
                } else {
                    0
                };
                Some(CbvIndexedHeapSource {
                    cbv: CbvRefSource::RootConstants { user_sgpr },
                    byte_offset: 0,
                    shift: eff_shift,
                    bit_offset: 0,
                    mask: u32::MAX,
                    stride: eff_stride,
                    index_offset: None,
                })
            }
            SgprOrigin::CbvDword {
                cbv,
                byte_offset,
                bit_offset,
                mask,
                index_offset,
            } if offset_in_single_desc_slot
                && matches!(base_origin, SgprOrigin::UserTable { byte_offset: 0, .. }) =>
            {
                Some(CbvIndexedHeapSource {
                    cbv,
                    byte_offset,
                    shift: 0,
                    bit_offset,
                    mask,
                    stride: 0,
                    index_offset,
                })
            }
            SgprOrigin::MaskedUserSgpr { user_sgpr, mask }
                if offset_in_single_desc_slot
                    && mask != 0
                    && matches!(
                        base_origin,
                        SgprOrigin::UserTable { byte_offset: 0, .. }
                    ) =>
            {
                Some(CbvIndexedHeapSource {
                    cbv: CbvRefSource::RootConstants { user_sgpr },
                    byte_offset: 0,
                    shift: 0,
                    bit_offset: 0,
                    mask,
                    stride: 0,
                    index_offset: None,
                })
            }
            SgprOrigin::TableDesc {
                cbv_dword: Some((cbv, byte_offset)),
                addr_offset: 0,
                ..
            } if offset_in_single_desc_slot
                && matches!(base_origin, SgprOrigin::UserTable { byte_offset: 0, .. }) =>
            {
                Some(CbvIndexedHeapSource {
                    cbv,
                    byte_offset,
                    shift: 0,
                    bit_offset: 0,
                    mask: u32::MAX,
                    stride: 0,
                    index_offset: None,
                })
            }
            _ => None,
        }
    } else {
        None
    };
    let lane_heap_from_soffset = if is_dynamic
        && dynamic_heap_from_soffset.is_none()
        && cbv_heap_from_soffset.is_none()
        && !matches!(base_origin, SgprOrigin::VbTablePtr { .. })
    {
        match soffset_origin {
            SgprOrigin::ScaledLaneIndex(h)
                if is_valid_lane_heap_stride(h.origin.stride, h.origin.shift)
                    && load_fits_in_heap_slot(
                        h.slot_byte_offset,
                        *offset,
                        count,
                        effective_heap_stride(h.origin.stride, h.origin.shift),
                    ) =>
            {
                Some(h.origin)
            }
            SgprOrigin::LaneIndex {
                max_count,
                window_base,
            } if offset_in_single_desc_slot
                && matches!(base_origin, SgprOrigin::UserTable { byte_offset: 0, .. }) =>
            {
                Some(LaneIndexedHeapSource {
                    max_count: finalize_lane_max_count(max_count),
                    shift: 0,
                    stride: 0,
                    window_base,
                })
            }
            _ => None,
        }
    } else {
        None
    };
    let cbv2_heap_from_soffset: Option<u16> = if is_dynamic
        && dynamic_heap_from_soffset.is_none()
        && cbv_heap_from_soffset.is_none()
        && lane_heap_from_soffset.is_none()
        && !matches!(base_origin, SgprOrigin::VbTablePtr { .. })
    {
        match soffset_origin {
            SgprOrigin::ScaledCbv2Dword {
                id,
                slot_byte_offset,
            } if cbv2_pool.heap(id).is_some_and(|e| {
                load_fits_in_heap_slot(
                    slot_byte_offset,
                    *offset,
                    count,
                    effective_heap_stride(e.heap.stride, e.heap.shift),
                )
            }) =>
            {
                Some(id)
            }
            SgprOrigin::Cbv2Dword { id }
            | SgprOrigin::ExeczCbv2Dword { id }
            | SgprOrigin::CbvIndexedHeapDesc {
                cbv2_dword_id: Some(id),
                ..
            } if offset_in_single_desc_slot
                && matches!(base_origin, SgprOrigin::UserTable { byte_offset: 0, .. }) =>
            {
                cbv2_pool
                    .dword(id)
                    .and_then(|d| d.to_heap_entry(0, 0))
                    .and_then(|he| cbv2_pool.intern_heap(he))
            }
            _ => None,
        }
    } else {
        None
    };
    let cbv2_lane_heap_from_soffset: Option<u16> = if is_dynamic
        && dynamic_heap_from_soffset.is_none()
        && cbv_heap_from_soffset.is_none()
        && lane_heap_from_soffset.is_none()
        && cbv2_heap_from_soffset.is_none()
        && !matches!(base_origin, SgprOrigin::VbTablePtr { .. })
    {
        match soffset_origin {
            SgprOrigin::ScaledLaneIndexWithCbv2 {
                id,
                slot_byte_offset,
            } if cbv2_pool.lane_heap(id).is_some_and(|e| {
                is_valid_lane_heap_stride(e.heap.stride, e.heap.shift)
                    && load_fits_in_heap_slot(
                        slot_byte_offset,
                        *offset,
                        count,
                        effective_heap_stride(e.heap.stride, e.heap.shift),
                    )
            }) =>
            {
                Some(id)
            }
            SgprOrigin::LaneIndexWithCbv2 {
                max_count,
                window_base_id,
            } if offset_in_single_desc_slot
                && matches!(base_origin, SgprOrigin::UserTable { byte_offset: 0, .. }) =>
            {
                cbv2_pool.dword(window_base_id).and_then(|wb| {
                    cbv2_pool.intern_lane_heap(
                        Cbv2LaneHeapEntry {
                            heap: LaneIndexedHeapSource {
                                max_count: finalize_lane_max_count(max_count),
                                shift: 0,
                                stride: 0,
                                window_base: Some(wb.to_window_base()),
                            },
                            outer: wb.outer,
                            outer_stride: wb.outer_stride,
                        },
                    )
                })
            }
            _ => None,
        }
    } else {
        None
    };
    let cbv_choice_heap_from_soffset: Option<(usize, u16)> = if is_dynamic
        && dynamic_heap_from_soffset.is_none()
        && cbv_heap_from_soffset.is_none()
        && lane_heap_from_soffset.is_none()
        && cbv2_heap_from_soffset.is_none()
        && cbv2_lane_heap_from_soffset.is_none()
        && !matches!(base_origin, SgprOrigin::VbTablePtr { .. })
    {
        match soffset_origin {
            SgprOrigin::ScaledCbvDwordChoice {
                select_inst_idx,
                id,
                slot_byte_offset,
            } if cbv2_pool.heap_choice(id).is_some_and(|ch| {
                let eff = ch.arms[0].eff_stride().min(ch.arms[1].eff_stride());
                load_fits_in_heap_slot(slot_byte_offset, *offset, count, eff)
            }) =>
            {
                Some((select_inst_idx, id))
            }
            _ => None,
        }
    } else {
        None
    };
    let sload_cbv_base = match base_origin {
        SgprOrigin::TableDesc {
            user_sgpr,
            table_byte_offset,
            addr_offset,
            ..
        } if table_byte_offset % 32 == 0 => Some((
            CbvRefSource::Table {
                user_sgpr,
                table_byte_offset,
            },
            addr_offset,
        )),
        SgprOrigin::UserTable {
            user_sgpr,
            byte_offset,
        } => Some((CbvRefSource::RootDescriptor { user_sgpr }, byte_offset)),
        _ => None,
    };
    let sload_cbv2_indexed = resolve_cbv2_load_base(
        raw_base_w0,
        sload_cbv_base,
        const_soffset,
        is_dynamic,
        soffset_origin,
        *offset,
        cbv2_pool,
    );
    let sload_bounded_cbv = if is_dynamic
        && count == 1
        && let Some((cbv, base_off)) = sload_cbv_base
        && let Some((idx_sgpr, base_byte_offset, max_elems, idx_shifted_by_2)) =
            match soffset_origin {
                SgprOrigin::BoundedByteOffset {
                    idx_sgpr,
                    base_byte_offset,
                    max_elems,
                    idx_shifted_by_2,
                } => Some((idx_sgpr, base_byte_offset, max_elems, idx_shifted_by_2)),
                SgprOrigin::ScaledUserSgpr {
                    user_sgpr,
                    stride: 4,
                    byte_offset: 0,
                    ..
                } if user_sgpr <= u32::from(MAX_TRACKED_SGPR)
                    && state.sgpr_bound(user_sgpr as u8) > 0 =>
                {
                    Some((user_sgpr as u8, 0, state.sgpr_bound(user_sgpr as u8), false))
                }
                _ => None,
            }
    {
        let eff_base = base_off.saturating_add(*offset);
        if eff_base >= 0 && eff_base % 4 == 0 {
            base_byte_offset.checked_add(eff_base as u32).map(|total_base| {
                SgprOrigin::BoundedCbvDword {
                    load_inst_idx: inst_idx,
                    idx_sgpr,
                    cbv,
                    base_byte_offset: total_base,
                    max_elems,
                    idx_shifted_by_2,
                }
            })
        } else {
            None
        }
    } else {
        None
    };
    if is_dynamic
        && dynamic_heap_from_soffset.is_none()
        && cbv_heap_from_soffset.is_none()
        && lane_heap_from_soffset.is_none()
        && cbv2_heap_from_soffset.is_none()
        && cbv2_lane_heap_from_soffset.is_none()
        && cbv_choice_heap_from_soffset.is_none()
    {
        taint_sgpr_if_loaded(&mut collector, &state.origins, u16::from(*soffset));
    }

    if let Some(col) = collector.as_deref_mut() {
        super::origin_step_smem_collect::record_sload_collector(
            col,
            inst_idx,
            count,
            offset,
            const_soffset,
            sbase_sgpr,
            raw_base_w1,
            base_origin,
            base_hi_is_const,
            state,
            cbv2_pool,
        );
    }

    // Determine fallback unresolved reason for `s_load_dword*` outputs before clearing.
    let smem_load_from_cbv = matches!(
        base_origin,
        SgprOrigin::CbvDword { .. } | SgprOrigin::BoundedCbvDword { .. }
    ) || raw_base_w0_reason
        == UnresolvedReason::DescriptorLoadedFromCbvOrBuffer;
    let default_sload_reason = if is_dynamic {
        UnresolvedReason::DynamicOffsetUnbounded
    } else if smem_load_from_cbv {
        UnresolvedReason::DescriptorLoadedFromCbvOrBuffer
    } else {
        UnresolvedReason::LoadedFromUnknownPtr
    };

    // Clear destination origins before populating derived descriptor/pointer origins.
    for k in 0..count {
        if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
            state.set_sgpr_origin_with_reason(
                reg,
                SgprOrigin::Unknown,
                default_sload_reason,
            );
            aux.clear(reg);
            cbv_byte_off.clear(reg);
            clear_pending_xor_if(state, reg);
        }
    }

    // Track descriptor & nested-table-pointer loads (`s_load_dword` / `x2` / `x4` /
    // `x8` / `x16`), including SM 6.6 dynamic & CB-indexed heap fetches, 2-level table
    // chains, and descriptors spanning `s104..=vcc_hi` (`s[104:107]`, `s[100:107]`).
    if *sdata <= MAX_TRACKED_SGPR {
        if let Some(s_off) = const_soffset {
            let raw_off = offset.saturating_add(s_off);
            let raw_in_single_desc_slot = raw_off == 0
                || (raw_off >= 0
                    && raw_off.saturating_add(i32::from(count) * 4) <= 32);
            match base_origin {
                SgprOrigin::DynamicHeapPtr(h)
                    if load_fits_in_heap_slot(
                        h.slot_byte_offset,
                        raw_off,
                        count,
                        effective_heap_stride(h.origin.stride, h.origin.index_shift),
                    ) =>
                {
                    for k in 0..count {
                        if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                            state.set_sgpr_origin(
                                reg,
                                SgprOrigin::DynamicHeapDesc {
                                    def_inst_idx: inst_idx,
                                    origin: h.origin,
                                },
                            );
                        }
                    }
                }
                SgprOrigin::DynamicHeapDesc { origin: heap, .. } => {
                    for k in 0..count {
                        if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                            state.set_sgpr_origin(
                                reg,
                                SgprOrigin::DynamicHeapDesc {
                                    def_inst_idx: inst_idx,
                                    origin: heap,
                                },
                            );
                        }
                    }
                }
                SgprOrigin::CbvIndexedHeapPtr(h)
                    if load_fits_in_heap_slot(
                        h.slot_byte_offset,
                        raw_off,
                        count,
                        effective_heap_stride(h.origin.stride, h.origin.shift),
                    ) =>
                {
                    for k in 0..count {
                        if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                            state.set_sgpr_origin(
                                reg,
                                SgprOrigin::CbvIndexedHeapDesc {
                                    def_inst_idx: inst_idx,
                                    origin: h.origin,
                                    cbv2_dword_id: None,
                                },
                            );
                        }
                    }
                }
                SgprOrigin::Cbv2IndexedHeapPtr {
                    id,
                    slot_byte_offset,
                } if cbv2_pool.heap(id).is_some_and(|e| {
                    load_fits_in_heap_slot(
                        slot_byte_offset,
                        raw_off,
                        count,
                        effective_heap_stride(e.heap.stride, e.heap.shift),
                    )
                }) =>
                {
                    for k in 0..count {
                        if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                            state.set_sgpr_origin(
                                reg,
                                SgprOrigin::Cbv2IndexedHeapDesc {
                                    def_inst_idx: inst_idx,
                                    id,
                                },
                            );
                        }
                    }
                }
                SgprOrigin::Cbv2IndexedHeapDesc { id, .. } => {
                    for k in 0..count {
                        if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                            state.set_sgpr_origin(
                                reg,
                                SgprOrigin::Cbv2IndexedHeapDesc {
                                    def_inst_idx: inst_idx,
                                    id,
                                },
                            );
                        }
                    }
                }
                SgprOrigin::LaneIndexedHeapPtrWithCbv2 {
                    id,
                    slot_byte_offset,
                } if cbv2_pool.lane_heap(id).is_some_and(|e| {
                    load_fits_in_heap_slot(
                        slot_byte_offset,
                        raw_off,
                        count,
                        effective_heap_stride(e.heap.stride, e.heap.shift),
                    )
                }) =>
                {
                    for k in 0..count {
                        if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                            state.set_sgpr_origin(
                                reg,
                                SgprOrigin::LaneIndexedHeapDescWithCbv2 {
                                    def_inst_idx: inst_idx,
                                    id,
                                },
                            );
                        }
                    }
                }
                SgprOrigin::LaneIndexedHeapDescWithCbv2 { id, .. } => {
                    for k in 0..count {
                        if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                            state.set_sgpr_origin(
                                reg,
                                SgprOrigin::LaneIndexedHeapDescWithCbv2 {
                                    def_inst_idx: inst_idx,
                                    id,
                                },
                            );
                        }
                    }
                }
                SgprOrigin::CbvIndexedHeapPtrChoice {
                    select_inst_idx,
                    id,
                    slot_byte_offset,
                } if cbv2_pool.heap_choice(id).is_some_and(|ch| {
                    let eff = ch.arms[0].eff_stride().min(ch.arms[1].eff_stride());
                    load_fits_in_heap_slot(slot_byte_offset, raw_off, count, eff)
                }) =>
                {
                    for k in 0..count {
                        if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                            state.set_sgpr_origin(
                                reg,
                                SgprOrigin::CbvIndexedHeapDescChoice {
                                    def_inst_idx: inst_idx,
                                    select_inst_idx,
                                    id,
                                },
                            );
                        }
                    }
                }
                SgprOrigin::CbvIndexedHeapDescChoice {
                    select_inst_idx,
                    id,
                    ..
                } => {
                    for k in 0..count {
                        if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                            state.set_sgpr_origin(
                                reg,
                                SgprOrigin::CbvIndexedHeapDescChoice {
                                    def_inst_idx: inst_idx,
                                    select_inst_idx,
                                    id,
                                },
                            );
                        }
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
                } if matches!(*op, 0x02 | 0x03)
                    && load_fits_in_heap_slot(
                        slot_byte_offset,
                        raw_off,
                        count,
                        effective_heap_stride(0, u32::from(shift)),
                    ) =>
                {
                    for k in 0..count {
                        if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                            state.set_sgpr_origin(
                                reg,
                                SgprOrigin::BoundedCbvIndexedHeapDesc {
                                    def_inst_idx: inst_idx,
                                    load_inst_idx,
                                    idx_sgpr,
                                    cbv,
                                    base_byte_offset,
                                    max_elems,
                                    shift,
                                    idx_shifted_by_2,
                                },
                            );
                        }
                    }
                }
                SgprOrigin::CbvIndexedHeapDesc { origin: heap, .. } => {
                    for k in 0..count {
                        if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                            state.set_sgpr_origin(
                                reg,
                                SgprOrigin::CbvIndexedHeapDesc {
                                    def_inst_idx: inst_idx,
                                    origin: heap,
                                    cbv2_dword_id: None,
                                },
                            );
                        }
                    }
                }
                SgprOrigin::LaneIndexedHeapPtr(h)
                    if load_fits_in_heap_slot(
                        h.slot_byte_offset,
                        raw_off,
                        count,
                        effective_heap_stride(h.origin.stride, h.origin.shift),
                    ) =>
                {
                    for k in 0..count {
                        if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                            state.set_sgpr_origin(
                                reg,
                                SgprOrigin::LaneIndexedHeapDesc {
                                    def_inst_idx: inst_idx,
                                    origin: h.origin,
                                },
                            );
                        }
                    }
                }
                SgprOrigin::LaneIndex {
                    max_count,
                    window_base:
                        Some(CbvDwordSource {
                            cbv: CbvRefSource::RootConstants { .. },
                            byte_offset: 0,
                            bit_offset: 0,
                            mask: u32::MAX,
                            index_offset: None,
                        }),
                } if raw_in_single_desc_slot => {
                    let heap = LaneIndexedHeapSource {
                        max_count: finalize_lane_max_count(max_count),
                        shift: 0,
                        stride: 0,
                        window_base: None,
                    };
                    for k in 0..count {
                        if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                            state.set_sgpr_origin(
                                reg,
                                SgprOrigin::LaneIndexedHeapDesc {
                                    def_inst_idx: inst_idx,
                                    origin: heap,
                                },
                            );
                        }
                    }
                }
                other
                    if resolve_waterfall_lane_base_sload(
                        other,
                        count,
                        base_hi_is_const,
                        raw_in_single_desc_slot,
                    )
                    .is_some() =>
                {
                    if let Some(heap) = resolve_waterfall_lane_base_sload(
                        other,
                        count,
                        base_hi_is_const,
                        raw_in_single_desc_slot,
                    ) {
                        for k in 0..count {
                            if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                                state.set_sgpr_origin(
                                    reg,
                                    SgprOrigin::LaneIndexedHeapDesc {
                                        def_inst_idx: inst_idx,
                                        origin: heap,
                                    },
                                );
                            }
                        }
                    }
                }
                SgprOrigin::LaneIndexedHeapDesc { origin: heap, .. } => {
                    for k in 0..count {
                        if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                            state.set_sgpr_origin(
                                reg,
                                SgprOrigin::LaneIndexedHeapDesc {
                                    def_inst_idx: inst_idx,
                                    origin: heap,
                                },
                            );
                        }
                    }
                }
                SgprOrigin::VbTablePtr { byte_offset } => {
                    let eff = byte_offset.saturating_add(raw_off);
                    for k in 0..count {
                        if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                            let vb_slot = (eff.saturating_add(i32::from(k) * 4)).max(0)
                                as u32
                                / 16;
                            state.set_sgpr_origin(
                                reg,
                                SgprOrigin::VbDesc {
                                    def_inst_idx: inst_idx,
                                    vb_slot,
                                },
                            );
                        }
                    }
                }
                SgprOrigin::UserTable {
                    user_sgpr,
                    byte_offset,
                } => {
                    let eff = byte_offset.saturating_add(raw_off);
                    for k in 0..count {
                        if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                            let eff_k = eff.saturating_add(i32::from(k) * 4);
                            let byte_off = eff_k.max(0) as u32;
                            let cbv_dword = if eff_k >= 0 && eff_k % 4 == 0 {
                                Some((
                                    CbvRefSource::RootDescriptor { user_sgpr },
                                    eff_k as u32,
                                ))
                            } else {
                                None
                            };
                            state.set_sgpr_origin(
                                reg,
                                SgprOrigin::TableDesc {
                                    def_inst_idx: inst_idx,
                                    user_sgpr,
                                    table_byte_offset: byte_off,
                                    addr_offset: 0,
                                    cbv_dword,
                                },
                            );
                        }
                    }
                }
                SgprOrigin::TableDesc {
                    user_sgpr,
                    table_byte_offset,
                    addr_offset,
                    ..
                } => {
                    // 2-level nested descriptor-table load: accumulate outer table
                    // offset + pointer SALU offset + inner SMEM offset, and also record
                    // the `(Table(user_sgpr, outer_off), inner_off)` CBV dword identity
                    // for SM 6.6 CB-indexed descriptor heaps (#1383).
                    let eff = (table_byte_offset as i32)
                        .saturating_add(addr_offset)
                        .saturating_add(raw_off);
                    let inner_base = addr_offset.saturating_add(raw_off);
                    for k in 0..count {
                        if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                            let byte_off =
                                (eff.saturating_add(i32::from(k) * 4)).max(0) as u32;
                            let inner_k = inner_base.saturating_add(i32::from(k) * 4);
                            let cbv_dword = if table_byte_offset % 32 == 0
                                && inner_k >= 0
                                && inner_k % 4 == 0
                            {
                                Some((
                                    CbvRefSource::Table {
                                        user_sgpr,
                                        table_byte_offset,
                                    },
                                    inner_k as u32,
                                ))
                            } else {
                                None
                            };
                            state.set_sgpr_origin(
                                reg,
                                SgprOrigin::TableDesc {
                                    def_inst_idx: inst_idx,
                                    user_sgpr,
                                    table_byte_offset: byte_off,
                                    addr_offset: 0,
                                    cbv_dword,
                                },
                            );
                        }
                    }
                }
                SgprOrigin::IndexedCbvPtr {
                    cbv,
                    base_byte_offset,
                    index_offset,
                    ..
                } => {
                    let eff = (base_byte_offset as i32).saturating_add(raw_off);
                    for k in 0..count {
                        if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                            let eff_k = eff.saturating_add(i32::from(k) * 4);
                            if eff_k >= 0 && eff_k % 4 == 0 {
                                state.set_sgpr_origin(
                                    reg,
                                    SgprOrigin::CbvDword {
                                        cbv,
                                        byte_offset: eff_k as u32,
                                        bit_offset: 0,
                                        mask: u32::MAX,
                                        index_offset: Some(index_offset),
                                    },
                                );
                            }
                        }
                    }
                }
                SgprOrigin::Cbv2Ptr { id, .. } => {
                    if let Some(ptr) = cbv2_pool.ptr(id) {
                        let eff =
                            (ptr.base_byte_offset as i32).saturating_add(raw_off);
                        for k in 0..count {
                            if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                                let eff_k = eff.saturating_add(i32::from(k) * 4);
                                if eff_k >= 0
                                    && eff_k % 4 == 0
                                    && let Some(did) =
                                        cbv2_pool.intern_dword(Cbv2DwordEntry {
                                            cbv: ptr.cbv,
                                            byte_offset: eff_k as u32,
                                            bit_offset: 0,
                                            mask: u32::MAX,
                                            outer: ptr.outer,
                                            outer_stride: ptr.outer_stride,
                                        })
                                {
                                    state.set_sgpr_origin(
                                        reg,
                                        SgprOrigin::Cbv2Dword { id: did },
                                    );
                                }
                            }
                        }
                    }
                }
                SgprOrigin::DivergentDesc { .. }
                | SgprOrigin::TableDescChoice { .. } => {
                    if matches!(*op, 0x02 | 0x03 | 0x04) && (*sdata % 2 == 0) {
                        for k in 0..count {
                            if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                                state.set_sgpr_origin_with_reason(
                                    reg,
                                    SgprOrigin::DivergentDesc {
                                        def_inst_idx: inst_idx,
                                    },
                                    UnresolvedReason::CfgJoinConflict,
                                );
                            }
                        }
                    }
                }
                SgprOrigin::ExeczScratch => {
                    for k in 0..count {
                        if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                            state.set_sgpr_origin_with_reason(
                                reg,
                                SgprOrigin::ExeczScratch,
                                default_sload_reason,
                            );
                        }
                    }
                }
                _ => {
                    if matches!(*op, 0x02 | 0x03 | 0x04) && (*sdata % 2 == 0) {
                        for k in 0..count {
                            if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                                state.set_sgpr_origin_with_reason(
                                    reg,
                                    SgprOrigin::RawTableDesc {
                                        def_inst_idx: inst_idx,
                                        table_sbase: *sbase,
                                        table_offset: raw_off
                                            .saturating_add(i32::from(k) * 4),
                                        is_dynamic: false,
                                    },
                                    default_sload_reason,
                                );
                            }
                        }
                    }
                }
            }
        } else if let Some(heap) = dynamic_heap_from_soffset {
            for k in 0..count {
                if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                    state.set_sgpr_origin(
                        reg,
                        SgprOrigin::DynamicHeapDesc {
                            def_inst_idx: inst_idx,
                            origin: heap,
                        },
                    );
                }
            }
        } else if let Some(heap) = cbv_heap_from_soffset {
            for k in 0..count {
                if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                    let cbv2_dword_id = sload_cbv2_indexed.and_then(
                        |(cbv, base_off, outer, outer_stride)| {
                            cbv2_pool.intern_dword(Cbv2DwordEntry {
                                cbv,
                                byte_offset: base_off
                                    .saturating_add(u32::from(k) * 4),
                                bit_offset: 0,
                                mask: u32::MAX,
                                outer,
                                outer_stride,
                            })
                        },
                    );
                    state.set_sgpr_origin(
                        reg,
                        SgprOrigin::CbvIndexedHeapDesc {
                            def_inst_idx: inst_idx,
                            origin: heap,
                            cbv2_dword_id,
                        },
                    );
                }
            }
        } else if let Some(id) = cbv2_heap_from_soffset {
            for k in 0..count {
                if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                    state.set_sgpr_origin(
                        reg,
                        SgprOrigin::Cbv2IndexedHeapDesc {
                            def_inst_idx: inst_idx,
                            id,
                        },
                    );
                }
            }
        } else if let Some(heap) = lane_heap_from_soffset {
            for k in 0..count {
                if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                    state.set_sgpr_origin(
                        reg,
                        SgprOrigin::LaneIndexedHeapDesc {
                            def_inst_idx: inst_idx,
                            origin: heap,
                        },
                    );
                }
            }
        } else if let Some(id) = cbv2_lane_heap_from_soffset {
            for k in 0..count {
                if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                    state.set_sgpr_origin(
                        reg,
                        SgprOrigin::LaneIndexedHeapDescWithCbv2 {
                            def_inst_idx: inst_idx,
                            id,
                        },
                    );
                }
            }
        } else if let Some((select_inst_idx, id)) = cbv_choice_heap_from_soffset {
            for k in 0..count {
                if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                    state.set_sgpr_origin(
                        reg,
                        SgprOrigin::CbvIndexedHeapDescChoice {
                            def_inst_idx: inst_idx,
                            select_inst_idx,
                            id,
                        },
                    );
                }
            }
        } else if matches!(*op, 0x02 | 0x03)
            && matches!(
                base_origin,
                SgprOrigin::UserTable { byte_offset: 0, .. }
                    | SgprOrigin::TableDesc { .. }
                    | SgprOrigin::Unknown
                    | SgprOrigin::Unwritten
            )
            && let SgprOrigin::BoundedScaledCbvDword {
                load_inst_idx,
                idx_sgpr,
                cbv,
                base_byte_offset,
                max_elems,
                shift,
                slot_byte_offset,
                idx_shifted_by_2,
            } = soffset_origin
            && shift > 0
            && load_fits_in_heap_slot(
                slot_byte_offset,
                *offset,
                count,
                effective_heap_stride(0, u32::from(shift)),
            )
        {
            for k in 0..count {
                if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                    state.set_sgpr_origin(
                        reg,
                        SgprOrigin::BoundedCbvIndexedHeapDesc {
                            def_inst_idx: inst_idx,
                            load_inst_idx,
                            idx_sgpr,
                            cbv,
                            base_byte_offset,
                            max_elems,
                            shift,
                            idx_shifted_by_2,
                        },
                    );
                }
            }
        } else if let Some(b_orig) = sload_bounded_cbv {
            state.set_sgpr_origin_with_reason(
                *sdata,
                b_orig,
                UnresolvedReason::DescriptorLoadedFromCbvOrBuffer,
            );
        } else if let Some((idx_sgpr, eff_stride, scaled_off)) = match soffset_origin {
            SgprOrigin::ScaledUserSgpr {
                user_sgpr,
                stride,
                shift,
                byte_offset,
            } if effective_heap_stride(stride, shift) > 0
                && effective_heap_stride(stride, shift) % 4 == 0 =>
            {
                Some((user_sgpr, effective_heap_stride(stride, shift), byte_offset))
            }
            _ => soffset_cbv_byte_offset.map(|m| (m.user_sgpr, 1u32, m.byte_offset)),
        } && matches!(
            base_origin,
            SgprOrigin::UserTable { .. } | SgprOrigin::TableDesc { .. }
        ) {
            let indexed = match base_origin {
                SgprOrigin::UserTable {
                    user_sgpr,
                    byte_offset: base_off,
                } => {
                    let eff = base_off
                        .saturating_add(scaled_off as i32)
                        .saturating_add(*offset);
                    if eff >= 0 && eff % 4 == 0 {
                        Some((
                            CbvRefSource::RootDescriptor { user_sgpr },
                            eff as u32,
                            CbvRootIndexOffset {
                                user_sgpr: idx_sgpr,
                                stride: eff_stride,
                            },
                        ))
                    } else {
                        None
                    }
                }
                SgprOrigin::TableDesc {
                    user_sgpr,
                    table_byte_offset,
                    addr_offset,
                    ..
                } if table_byte_offset % 32 == 0 => {
                    let eff = addr_offset
                        .saturating_add(scaled_off as i32)
                        .saturating_add(*offset);
                    if eff >= 0 && eff % 4 == 0 {
                        Some((
                            CbvRefSource::Table {
                                user_sgpr,
                                table_byte_offset,
                            },
                            eff as u32,
                            CbvRootIndexOffset {
                                user_sgpr: idx_sgpr,
                                stride: eff_stride,
                            },
                        ))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some((cbv, base_off, index_offset)) = indexed {
                for k in 0..count {
                    if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                        state.set_sgpr_origin(
                            reg,
                            SgprOrigin::CbvDword {
                                cbv,
                                byte_offset: base_off.saturating_add(u32::from(k) * 4),
                                bit_offset: 0,
                                mask: u32::MAX,
                                index_offset: Some(index_offset),
                            },
                        );
                    }
                }
            } else if matches!(*op, 0x02 | 0x03 | 0x04) && (*sdata % 2 == 0) {
                for k in 0..count {
                    if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                        state.set_sgpr_origin_with_reason(
                            reg,
                            SgprOrigin::RawTableDesc {
                                def_inst_idx: inst_idx,
                                table_sbase: *sbase,
                                table_offset: 0,
                                is_dynamic: true,
                            },
                            UnresolvedReason::DynamicOffsetUnbounded,
                        );
                    }
                }
            }
        } else if let Some((cbv, base_off, outer, outer_stride)) = sload_cbv2_indexed {
            for k in 0..count {
                if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k)
                    && let Some(id) = cbv2_pool.intern_dword(Cbv2DwordEntry {
                        cbv,
                        byte_offset: base_off.saturating_add(u32::from(k) * 4),
                        bit_offset: 0,
                        mask: u32::MAX,
                        outer,
                        outer_stride,
                    })
                {
                    state.set_sgpr_origin(reg, SgprOrigin::Cbv2Dword { id });
                }
            }
        } else if count <= 2
            && soffset_is_lane
            && matches!(
                base_origin,
                SgprOrigin::UserTable { .. }
                    | SgprOrigin::TableDesc { .. }
                    | SgprOrigin::LaneIndexedHeapDesc { .. }
            )
        {
            for k in 0..count {
                if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                    let lane_orig = SgprOrigin::LaneIndex {
                        max_count: None,
                        window_base: None,
                    };
                    state.set_sgpr_origin_with_reason(
                        reg,
                        lane_orig,
                        default_sload_reason,
                    );
                    aux.set(reg, true);
                }
            }
        } else if base_origin == SgprOrigin::ExeczScratch
            || soffset_origin == SgprOrigin::ExeczScratch
        {
            for k in 0..count {
                if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                    state.set_sgpr_origin_with_reason(
                        reg,
                        SgprOrigin::ExeczScratch,
                        default_sload_reason,
                    );
                }
            }
        } else if matches!(*op, 0x02 | 0x03 | 0x04) && (*sdata % 2 == 0) {
            for k in 0..count {
                if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                    state.set_sgpr_origin_with_reason(
                        reg,
                        SgprOrigin::RawTableDesc {
                            def_inst_idx: inst_idx,
                            table_sbase: *sbase,
                            table_offset: 0,
                            is_dynamic: true,
                        },
                        UnresolvedReason::DynamicOffsetUnbounded,
                    );
                }
            }
        }
    }
}
