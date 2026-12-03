//! `SMEM` transfer function: preamble, `s_buffer_load_dword*`, and dispatch to `s_load_dword*`.

use crate::rdna2::{Rdna2Detail, Rdna2Instruction};

use super::super::isa_helpers::{
    CbvKey, DynamicHeapOrigin, checked_descriptor_sgpr, checked_tracked_sgpr_reg,
    smem_load_dword_count,
};
use super::super::origin_analysis_cbv2::{
    Cbv2DwordEntry, Cbv2Pool, resolve_cbv2_load_base,
};
use super::super::origin_lattice::*;
use super::super::rodata_pool::{read_rodata_dwords, resolve_pc_relative_pool};
use super::super::types::{
    CbvIndexedHeapSource, CbvRefSource, CbvRootIndexOffset, WgslBindingSource,
};
use super::super::unresolved_reason::{UnresolvedReason, classify_unresolved_descriptor};
use super::origin_analysis_lane::{
    LaneAuxState, is_lane_cbv_base_origin, is_lane_derived_sgpr, is_valid_lane_heap_stride,
};
use super::origin_step_helpers::{CbvByteOffsetState, record_matching_desc_word_defs};

#[allow(clippy::too_many_arguments)]
pub(super) fn step_smem(
    shader_bytes: &[u8],
    state: &mut OriginState,
    aux: &mut LaneAuxState,
    cbv_byte_off: &mut CbvByteOffsetState,
    cbv2_pool: &mut Cbv2Pool,
    inst_idx: usize,
    inst: &Rdna2Instruction,
    mut collector: Option<&mut AnalysisCollector>,
) {
    let Rdna2Detail::Smem {
        op,
        sdata,
        sbase,
        soffset,
        offset,
        ..
    } = &inst.detail else {
        return;
    };
    let const_soffset: Option<i32> = if *soffset == 0x7D {
        Some(0)
    } else if *soffset == 124 {
        state.m0_const.map(|v| v as i32)
    } else if let Some(v) = decode_inline_u32_src(u16::from(*soffset), None) {
        Some(v)
    } else if *soffset <= MAX_TRACKED_SGPR
        && let SgprOrigin::ConstImmediate { value: Some(v), .. } =
            state.sgpr_origin(*soffset)
    {
        Some(v as i32)
    } else {
        None
    };
    let is_dynamic = const_soffset.is_none();
    let sbase_sgpr = checked_descriptor_sgpr(*sbase, 2);

    // Snapshot base & dynamic-offset origins BEFORE overwriting sdata (since sdata can
    // alias sbase_sgpr and/or soffset, e.g. `s_load_dwordx4 s[8:11], s[8:9], s10`).
    let raw_base_w0 = sbase_sgpr.map_or(SgprOrigin::Unknown, |sgpr| state.sgpr_origin(sgpr));
    let raw_base_w0_reason =
        sbase_sgpr.map_or(UnresolvedReason::SystemOrUnmappedSgpr, |sgpr| {
            state.sgpr_reason(sgpr)
        });
    let raw_base_w1 = sbase_sgpr
        .and_then(|sgpr| checked_tracked_sgpr_reg(sgpr, 1))
        .map_or(SgprOrigin::Unknown, |hi_reg| state.sgpr_origin(hi_reg));
    let base_origin = match sbase_sgpr {
        Some(sgpr) if matches!(*op, 0x08..=0x0C) => {
            resolve_vsharp_origin(&state.origins, sgpr)
        }
        Some(_) => raw_base_w0,
        None => SgprOrigin::Unknown,
    };
    let base_hi_is_const = matches!(raw_base_w1, SgprOrigin::ConstImmediate { .. });
    let soffset_origin = if is_dynamic {
        state.sgpr_origin(*soffset)
    } else {
        SgprOrigin::Unknown
    };
    let soffset_cbv_byte_offset = if is_dynamic {
        cbv_byte_off.get(*soffset)
    } else {
        None
    };
    let soffset_is_lane = is_dynamic && is_lane_derived_sgpr(state, aux, *soffset);

    if matches!(*op, 0x08..=0x0C) {
        // s_buffer_load_* consuming a V# in s[sbase_sgpr .. sbase_sgpr+3]
        if let Some(count) = smem_load_dword_count(*op)
            && let SgprOrigin::PcRelative {
                byte_offset: pc_base,
                is_hi: false,
            } = base_origin
        {
            let num_records = sbase_sgpr
                .and_then(|s| checked_tracked_sgpr_reg(s, 2))
                .and_then(|r| match state.sgpr_origin(r) {
                    SgprOrigin::ConstImmediate { value, .. } => value,
                    _ => None,
                });
            if let Some(s_off) = const_soffset
                && let Some(dwords) = read_rodata_dwords(
                    shader_bytes,
                    pc_base.saturating_add(offset.saturating_add(s_off)),
                    count,
                    num_records,
                )
            {
                if let Some(col) = collector.as_deref_mut() {
                    col.out.rodata_smem_const_loads.insert(inst_idx, dwords.clone());
                }
                for (k, &val) in dwords.iter().enumerate() {
                    if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k as u8) {
                        state.set_sgpr_origin(
                            reg,
                            SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(val),
                            },
                        );
                        aux.clear(reg);
                        cbv_byte_off.clear(reg);
                        clear_pending_xor_if(state, reg);
                    }
                }
                return;
            } else if let Some(spec) =
                resolve_pc_relative_pool(shader_bytes, pc_base, num_records, false)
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
        if is_dynamic {
            taint_sgpr_if_loaded(&mut collector, &state.origins, u16::from(*soffset));
        }
        if let Some(col) = collector.as_deref_mut() {
            if let Some(sgpr) = sbase_sgpr {
                record_matching_desc_word_defs(
                    &state.origins,
                    sgpr,
                    4,
                    base_origin,
                    &mut col.direct_descriptor_defs,
                );
            }
            match base_origin {
                SgprOrigin::TableDesc {
                    def_inst_idx,
                    user_sgpr,
                    table_byte_offset,
                    ..
                } => {
                    let key = CbvKey {
                        base_sbase: 0,
                        user_sgpr: Some(user_sgpr),
                        table_offset: Some(table_byte_offset as i32),
                        dynamic_heap: None,
                        cbv_indexed_heap: None,
                        lane_indexed_heap: None,
                        cbv2_outer: None,
                    };
                    col.buffer_load_uses.push(BufferLoadUse {
                        inst_idx,
                        def_inst_idx,
                        cbv_key: Some(key),
                        source: Some(WgslBindingSource::Table {
                            user_sgpr,
                            table_byte_offset,
                        }),
                    });
                }
                SgprOrigin::DynamicHeapDesc {
                    def_inst_idx,
                    origin: heap,
                } => {
                    let key = CbvKey {
                        base_sbase: 0,
                        user_sgpr: None,
                        table_offset: None,
                        dynamic_heap: Some(heap),
                        cbv_indexed_heap: None,
                        lane_indexed_heap: None,
                        cbv2_outer: None,
                    };
                    col.buffer_load_uses.push(BufferLoadUse {
                        inst_idx,
                        def_inst_idx,
                        cbv_key: Some(key),
                        source: Some(WgslBindingSource::ResourceHeap {
                            base_user_sgpr: heap.base_user_sgpr,
                            stride: heap.stride,
                            index_user_sgpr: heap.index_user_sgpr,
                            index_shift: heap.index_shift,
                        }),
                    });
                }
                SgprOrigin::CbvIndexedHeapDesc {
                    def_inst_idx,
                    origin: heap,
                    ..
                } => {
                    let key = CbvKey {
                        base_sbase: 0,
                        user_sgpr: None,
                        table_offset: None,
                        dynamic_heap: None,
                        cbv_indexed_heap: Some(heap),
                        lane_indexed_heap: None,
                        cbv2_outer: None,
                    };
                    col.buffer_load_uses.push(BufferLoadUse {
                        inst_idx,
                        def_inst_idx,
                        cbv_key: Some(key),
                        source: Some(WgslBindingSource::CbvIndexedResourceHeap(heap)),
                    });
                }
                SgprOrigin::Cbv2IndexedHeapDesc { def_inst_idx, id } => {
                    if let Some(entry) = cbv2_pool.heap(id) {
                        let key = CbvKey {
                            base_sbase: 0,
                            user_sgpr: None,
                            table_offset: None,
                            dynamic_heap: None,
                            cbv_indexed_heap: Some(entry.heap),
                            lane_indexed_heap: None,
                            cbv2_outer: Some((entry.outer, entry.outer_stride)),
                        };
                        col.buffer_load_uses.push(BufferLoadUse {
                            inst_idx,
                            def_inst_idx,
                            cbv_key: Some(key),
                            source: Some(WgslBindingSource::Cbv2IndexedResourceHeap {
                                heap: entry.heap,
                                cbv_index_offset: entry.outer,
                                cbv_index_stride: entry.outer_stride,
                            }),
                        });
                    }
                }
                SgprOrigin::LaneIndexedHeapDesc {
                    def_inst_idx,
                    origin: heap,
                } => {
                    let key = CbvKey {
                        base_sbase: 0,
                        user_sgpr: None,
                        table_offset: None,
                        dynamic_heap: None,
                        cbv_indexed_heap: None,
                        lane_indexed_heap: Some(heap),
                        cbv2_outer: None,
                    };
                    col.buffer_load_uses.push(BufferLoadUse {
                        inst_idx,
                        def_inst_idx,
                        cbv_key: Some(key),
                        source: Some(WgslBindingSource::LaneIndexedResourceHeap(heap)),
                    });
                }
                SgprOrigin::LaneIndexedHeapDescWithCbv2 { def_inst_idx, id } => {
                    if let Some(entry) = cbv2_pool.lane_heap(id) {
                        let key = CbvKey {
                            base_sbase: 0,
                            user_sgpr: None,
                            table_offset: None,
                            dynamic_heap: None,
                            cbv_indexed_heap: None,
                            lane_indexed_heap: Some(entry.heap),
                            cbv2_outer: Some((entry.outer, entry.outer_stride)),
                        };
                        col.buffer_load_uses.push(BufferLoadUse {
                            inst_idx,
                            def_inst_idx,
                            cbv_key: Some(key),
                            source: Some(
                                WgslBindingSource::LaneIndexedResourceHeapWithCbvOffset {
                                    heap: entry.heap,
                                    cbv_index_offset: entry.outer,
                                    cbv_index_stride: entry.outer_stride,
                                },
                            ),
                        });
                    }
                }
                SgprOrigin::RawTableDesc {
                    def_inst_idx,
                    table_sbase,
                    table_offset,
                    is_dynamic: raw_dyn,
                } => {
                    let cbv_key = if raw_dyn {
                        None
                    } else {
                        Some(CbvKey {
                            base_sbase: table_sbase,
                            user_sgpr: None,
                            table_offset: Some(table_offset),
                            dynamic_heap: None,
                            cbv_indexed_heap: None,
                            lane_indexed_heap: None,
                            cbv2_outer: None,
                        })
                    };
                    col.buffer_load_uses.push(BufferLoadUse {
                        inst_idx,
                        def_inst_idx,
                        cbv_key,
                        source: None,
                    });
                    let reason = classify_unresolved_descriptor(
                        state,
                        sbase_sgpr,
                        4,
                        base_origin,
                        false,
                    );
                    col.out.inst_cbv_unresolved_reasons.insert(inst_idx, reason);
                }
                SgprOrigin::TableDescChoice { def_insts, .. } => {
                    col.raw_descriptor_defs.insert(def_insts[0]);
                    col.raw_descriptor_defs.insert(def_insts[1]);
                    col.out
                        .inst_cbv_unresolved_reasons
                        .insert(inst_idx, UnresolvedReason::CfgJoinConflict);
                }
                SgprOrigin::BoundedCbvIndexedHeapDesc {
                    def_inst_idx,
                    cbv,
                    base_byte_offset,
                    max_elems: 1,
                    shift,
                    ..
                } if shift < 32 => {
                    let heap = CbvIndexedHeapSource {
                        cbv,
                        byte_offset: base_byte_offset,
                        shift: u32::from(shift),
                        bit_offset: 0,
                        mask: u32::MAX,
                        stride: 1u32 << shift,
                        index_offset: None,
                    };
                    let key = CbvKey {
                        base_sbase: 0,
                        user_sgpr: None,
                        table_offset: None,
                        dynamic_heap: None,
                        cbv_indexed_heap: Some(heap),
                        lane_indexed_heap: None,
                        cbv2_outer: None,
                    };
                    col.buffer_load_uses.push(BufferLoadUse {
                        inst_idx,
                        def_inst_idx,
                        cbv_key: Some(key),
                        source: Some(WgslBindingSource::CbvIndexedResourceHeap(heap)),
                    });
                }
                SgprOrigin::BoundedCbvIndexedHeapDesc { def_inst_idx, .. } => {
                    col.direct_descriptor_defs.insert(def_inst_idx);
                    col.out
                        .inst_cbv_unresolved_reasons
                        .insert(inst_idx, UnresolvedReason::DynamicOffsetUnbounded);
                }
                SgprOrigin::DivergentDesc { def_inst_idx } => {
                    col.divergent_descriptor_defs.insert(def_inst_idx);
                    col.out
                        .inst_cbv_unresolved_reasons
                        .insert(inst_idx, UnresolvedReason::CfgJoinConflict);
                }
                SgprOrigin::UserTable {
                    user_sgpr,
                    byte_offset,
                } => {
                    col.direct_root_cbvs.push(DirectRootCbvLoad {
                        inst_idx,
                        user_sgpr,
                        is_32bit_table_ptr: base_hi_is_const,
                        const_byte_offset: None,
                        ptr_byte_offset: byte_offset,
                        load_dwords: 0,
                    });
                }
                SgprOrigin::IndexedCbvPtr {
                    def_inst_idx,
                    cbv,
                    base_byte_offset,
                    ..
                } => match cbv {
                    CbvRefSource::RootDescriptor { user_sgpr } => {
                        col.direct_root_cbvs.push(DirectRootCbvLoad {
                            inst_idx,
                            user_sgpr,
                            is_32bit_table_ptr: base_hi_is_const,
                            const_byte_offset: None,
                            ptr_byte_offset: base_byte_offset as i32,
                            load_dwords: 0,
                        });
                    }
                    CbvRefSource::Table {
                        user_sgpr,
                        table_byte_offset,
                    } => {
                        let key = CbvKey {
                            base_sbase: 0,
                            user_sgpr: Some(user_sgpr),
                            table_offset: Some(table_byte_offset as i32),
                            dynamic_heap: None,
                            cbv_indexed_heap: None,
                            lane_indexed_heap: None,
                            cbv2_outer: None,
                        };
                        col.buffer_load_uses.push(BufferLoadUse {
                            inst_idx,
                            def_inst_idx,
                            cbv_key: Some(key),
                            source: Some(WgslBindingSource::Table {
                                user_sgpr,
                                table_byte_offset,
                            }),
                        });
                    }
                    CbvRefSource::RootConstants { .. } => {}
                },
                SgprOrigin::Cbv2Ptr { def_inst_idx, id } => {
                    if let Some(ptr) = cbv2_pool.ptr(id) {
                        match ptr.cbv {
                            CbvRefSource::RootDescriptor { user_sgpr } => {
                                col.direct_root_cbvs.push(DirectRootCbvLoad {
                                    inst_idx,
                                    user_sgpr,
                                    is_32bit_table_ptr: base_hi_is_const,
                                    const_byte_offset: None,
                                    ptr_byte_offset: ptr.base_byte_offset as i32,
                                    load_dwords: 0,
                                });
                            }
                            CbvRefSource::Table {
                                user_sgpr,
                                table_byte_offset,
                            } => {
                                let key = CbvKey {
                                    base_sbase: 0,
                                    user_sgpr: Some(user_sgpr),
                                    table_offset: Some(table_byte_offset as i32),
                                    dynamic_heap: None,
                                    cbv_indexed_heap: None,
                                    lane_indexed_heap: None,
                                    cbv2_outer: None,
                                };
                                col.buffer_load_uses.push(BufferLoadUse {
                                    inst_idx,
                                    def_inst_idx,
                                    cbv_key: Some(key),
                                    source: Some(WgslBindingSource::Table {
                                        user_sgpr,
                                        table_byte_offset,
                                    }),
                                });
                            }
                            CbvRefSource::RootConstants { .. } => {}
                        }
                    }
                }
                _ => {
                    let reason = classify_unresolved_descriptor(
                        state,
                        sbase_sgpr,
                        4,
                        base_origin,
                        false,
                    );
                    col.out.inst_cbv_unresolved_reasons.insert(inst_idx, reason);
                }
            }
        }
        if let Some(count) = smem_load_dword_count(*op) {
            // Track loaded CBV dwords for SM 6.6 CB-indexed descriptor heaps (#1383).
            let resolved_cbv_base = match base_origin {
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
                } if !matches!(raw_base_w0, SgprOrigin::PatchedDescWord { .. }) => {
                    Some((CbvRefSource::RootDescriptor { user_sgpr }, byte_offset))
                }
                _ => None,
            };
            let loaded_cbv = if let Some(s_off) = const_soffset
                && !matches!(
                    raw_base_w0,
                    SgprOrigin::IndexedCbvPtr { .. } | SgprOrigin::Cbv2Ptr { .. }
                )
            {
                let raw_off = offset.saturating_add(s_off);
                resolved_cbv_base.map(|(cbv, base_off)| (cbv, base_off.saturating_add(raw_off)))
            } else {
                None
            };
            let cbv2_indexed = resolve_cbv2_load_base(
                raw_base_w0,
                resolved_cbv_base,
                const_soffset,
                is_dynamic,
                soffset_origin,
                *offset,
                cbv2_pool,
            );
            // Root-constant-indexed CBV struct-array dword read (e.g. `cbv[s8 * 336 + field_off]`),
            // either via `soffset = ScaledUserSgpr` or via V# word-0 `IndexedCbvPtr` (#663).
            let indexed_cbv: Option<(CbvRefSource, u32, CbvRootIndexOffset)> =
                if let SgprOrigin::IndexedCbvPtr {
                    cbv,
                    base_byte_offset,
                    index_offset,
                    ..
                } = raw_base_w0
                    && let Some(s_off) = const_soffset
                {
                    let total = (base_byte_offset as i32)
                        .saturating_add(offset.saturating_add(s_off));
                    (total >= 0 && total % 4 == 0).then_some((cbv, total as u32, index_offset))
                } else if is_dynamic
                    && let Some((cbv, base_off)) = resolved_cbv_base
                    && let Some((idx_sgpr, eff_stride, scaled_off)) = match soffset_origin {
                        SgprOrigin::ScaledUserSgpr {
                            user_sgpr,
                            stride,
                            shift,
                            byte_offset,
                        } if effective_heap_stride(stride, shift) >= 4
                            && effective_heap_stride(stride, shift) % 4 == 0 =>
                        {
                            Some((
                                user_sgpr,
                                effective_heap_stride(stride, shift),
                                byte_offset,
                            ))
                        }
                        // SMEM ignores the two address LSBs, so an exact unmasked `rc + k`
                        // soffset (`k % 4 == 0`) reads `(rc & !3) + k` like the masked form.
                        // The origin must still agree, as a guard against a stale entry.
                        _ => soffset_cbv_byte_offset
                            .or_else(|| {
                                cbv_byte_off.get_exact(*soffset).filter(|m| {
                                    soffset_origin
                                        == SgprOrigin::UserTable {
                                            user_sgpr: m.user_sgpr,
                                            byte_offset: m.byte_offset as i32,
                                        }
                                })
                            })
                            .map(|m| (m.user_sgpr, 1u32, m.byte_offset)),
                    }
                {
                    let total = base_off
                        .saturating_add(*offset)
                        .saturating_add(scaled_off as i32);
                    (CbvRootIndexOffset::is_valid_stride(eff_stride)
                        && scaled_off % 4 == 0
                        && total >= 0
                        && total % 4 == 0)
                        .then_some((
                            cbv,
                            total as u32,
                            CbvRootIndexOffset {
                                user_sgpr: idx_sgpr,
                                stride: eff_stride,
                            },
                        ))
                } else {
                    None
                };
            let bounded_offset = match soffset_origin {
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
            };
            // Descriptor-heap fetch via `s_buffer_load_dwordx4/x8/x16` from a synthesized
            // root-descriptor V# whose `soffset` is a descriptor-aligned (`shift >= 4`)
            // heap index. Suppressed only if consumed as a hardware V#/T#/S# descriptor.
            let synthesized_heap_desc = if is_dynamic
                && count >= 4
                && let SgprOrigin::UserTable {
                    user_sgpr: base_user_sgpr,
                    byte_offset: 0,
                } = base_origin
                && !matches!(raw_base_w0, SgprOrigin::PatchedDescWord { .. })
                && sbase_sgpr
                    .is_some_and(|sgpr| is_synthesized_root_vsharp(&state.origins, sgpr))
            {
                match soffset_origin {
                    SgprOrigin::ScaledUserSgpr {
                        user_sgpr: index_user_sgpr,
                        stride,
                        shift: index_shift,
                        byte_offset,
                    } if (16..=64).contains(&effective_heap_stride(stride, index_shift))
                        && load_fits_in_heap_slot_u32(
                            byte_offset,
                            *offset,
                            count,
                            effective_heap_stride(stride, index_shift),
                        ) =>
                    {
                        Some(SgprOrigin::DynamicHeapDesc {
                            def_inst_idx: inst_idx,
                            origin: DynamicHeapOrigin {
                                base_user_sgpr,
                                stride,
                                index_user_sgpr,
                                index_shift,
                            },
                        })
                    }
                    SgprOrigin::ScaledCbvDword(h)
                        if effective_heap_stride(h.origin.stride, h.origin.shift) >= 16
                            && load_fits_in_heap_slot(
                                h.slot_byte_offset,
                                *offset,
                                count,
                                effective_heap_stride(h.origin.stride, h.origin.shift),
                            ) =>
                    {
                        Some(SgprOrigin::CbvIndexedHeapDesc {
                            def_inst_idx: inst_idx,
                            origin: h.origin,
                            cbv2_dword_id: None,
                        })
                    }
                    SgprOrigin::ScaledCbv2Dword {
                        id,
                        slot_byte_offset,
                    } if cbv2_pool.heap(id).is_some_and(|e| {
                        let eff = effective_heap_stride(e.heap.stride, e.heap.shift);
                        eff >= 16
                            && load_fits_in_heap_slot(slot_byte_offset, *offset, count, eff)
                    }) =>
                    {
                        Some(SgprOrigin::Cbv2IndexedHeapDesc {
                            def_inst_idx: inst_idx,
                            id,
                        })
                    }
                    SgprOrigin::ScaledLaneIndex(h)
                        if (h.origin.shift >= 4 || h.origin.stride >= 16)
                            && is_valid_lane_heap_stride(h.origin.stride, h.origin.shift)
                            && load_fits_in_heap_slot(
                                h.slot_byte_offset,
                                *offset,
                                count,
                                effective_heap_stride(h.origin.stride, h.origin.shift),
                            ) =>
                    {
                        Some(SgprOrigin::LaneIndexedHeapDesc {
                            def_inst_idx: inst_idx,
                            origin: h.origin,
                        })
                    }
                    SgprOrigin::ScaledLaneIndexWithCbv2 {
                        id,
                        slot_byte_offset,
                    } if cbv2_pool.lane_heap(id).is_some_and(|e| {
                        (e.heap.shift >= 4 || e.heap.stride >= 16)
                            && is_valid_lane_heap_stride(e.heap.stride, e.heap.shift)
                            && load_fits_in_heap_slot(
                                slot_byte_offset,
                                *offset,
                                count,
                                effective_heap_stride(e.heap.stride, e.heap.shift),
                            )
                    }) =>
                    {
                        Some(SgprOrigin::LaneIndexedHeapDescWithCbv2 {
                            def_inst_idx: inst_idx,
                            id,
                        })
                    }
                    SgprOrigin::ScaledCbvDwordChoice {
                        select_inst_idx,
                        id,
                        slot_byte_offset,
                    } if cbv2_pool.heap_choice(id).is_some_and(|ch| {
                        let eff = ch.arms[0].eff_stride().min(ch.arms[1].eff_stride());
                        eff >= 16
                            && load_fits_in_heap_slot(slot_byte_offset, *offset, count, eff)
                    }) =>
                    {
                        Some(SgprOrigin::CbvIndexedHeapDescChoice {
                            def_inst_idx: inst_idx,
                            select_inst_idx,
                            id,
                        })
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
                    } if matches!(*op, 0x0A | 0x0B)
                        && shift >= 4
                        && load_fits_in_heap_slot(
                            slot_byte_offset,
                            *offset,
                            count,
                            effective_heap_stride(0, u32::from(shift)),
                        ) =>
                    {
                        Some(SgprOrigin::BoundedCbvIndexedHeapDesc {
                            def_inst_idx: inst_idx,
                            load_inst_idx,
                            idx_sgpr,
                            cbv,
                            base_byte_offset,
                            max_elems,
                            shift,
                            idx_shifted_by_2,
                        })
                    }
                    _ => None,
                }
            } else {
                None
            };
            let bounded_cbv = if loaded_cbv.is_none()
                && count == 1
                && let Some((cbv, base_off)) = resolved_cbv_base
                && let Some((idx_sgpr, base_byte_offset, max_elems, idx_shifted_by_2)) =
                    bounded_offset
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
            let is_lane_cbv_read = soffset_is_lane
                && (resolved_cbv_base.is_some() || is_lane_cbv_base_origin(base_origin));
            for k in 0..count {
                if let Some(reg) = checked_tracked_sgpr_reg(*sdata, k) {
                    let next_orig = if let Some((cbv, base_off)) = loaded_cbv {
                        let eff = base_off.saturating_add(i32::from(k) * 4);
                        if eff >= 0 && eff % 4 == 0 {
                            SgprOrigin::CbvDword {
                                cbv,
                                byte_offset: eff as u32,
                                bit_offset: 0,
                                mask: u32::MAX,
                                index_offset: None,
                            }
                        } else {
                            SgprOrigin::Unknown
                        }
                    } else if let Some(b_orig) = bounded_cbv {
                        b_orig
                    } else if let Some(mut h_orig) = synthesized_heap_desc {
                        if let SgprOrigin::CbvIndexedHeapDesc {
                            cbv2_dword_id, ..
                        } = &mut h_orig
                            && let Some((cbv, base_off, outer, outer_stride)) = cbv2_indexed
                        {
                            *cbv2_dword_id = cbv2_pool.intern_dword(Cbv2DwordEntry {
                                cbv,
                                byte_offset: base_off.saturating_add(u32::from(k) * 4),
                                bit_offset: 0,
                                mask: u32::MAX,
                                outer,
                                outer_stride,
                            });
                        }
                        h_orig
                    } else if let Some((cbv, base_off, index_offset)) = indexed_cbv {
                        SgprOrigin::CbvDword {
                            cbv,
                            byte_offset: base_off.saturating_add(u32::from(k) * 4),
                            bit_offset: 0,
                            mask: u32::MAX,
                            index_offset: Some(index_offset),
                        }
                    } else if let Some((cbv, base_off, outer, outer_stride)) = cbv2_indexed
                        && let Some(id) = cbv2_pool.intern_dword(Cbv2DwordEntry {
                            cbv,
                            byte_offset: base_off.saturating_add(u32::from(k) * 4),
                            bit_offset: 0,
                            mask: u32::MAX,
                            outer,
                            outer_stride,
                        })
                    {
                        SgprOrigin::Cbv2Dword { id }
                    } else if is_lane_cbv_read {
                        SgprOrigin::LaneIndex {
                            max_count: None,
                            window_base: None,
                        }
                    } else {
                        SgprOrigin::Unknown
                    };
                    state.set_sgpr_origin_with_reason(
                        reg,
                        next_orig,
                        UnresolvedReason::DescriptorLoadedFromCbvOrBuffer,
                    );
                    aux.sync(reg, next_orig, false);
                    cbv_byte_off.clear(reg);
                    clear_pending_xor_if(state, reg);
                }
            }
        }
    } else if let Some(count) = smem_load_dword_count(*op) {
        super::origin_step_smem_load::step_smem_sload(
            op,
            count,
            sdata,
            sbase,
            soffset,
            offset,
            const_soffset,
            is_dynamic,
            sbase_sgpr,
            raw_base_w0,
            raw_base_w0_reason,
            raw_base_w1,
            base_origin,
            base_hi_is_const,
            soffset_origin,
            soffset_cbv_byte_offset,
            soffset_is_lane,
            shader_bytes,
            state,
            aux,
            cbv_byte_off,
            cbv2_pool,
            inst_idx,
            collector,
        );
    }
}
