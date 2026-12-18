//! `MIMG`, `MUBUF`, `MTBUF`, `FLAT`, `VINTRP`, and `DS` transfer functions for `origin_analysis`.

use crate::convert::ShaderStage;
use crate::rdna2::{Rdna2Detail, Rdna2Instruction};

use super::super::isa_helpers::{
    DsLdsOp, ResourceKey, StorageBufOpKind, StorageDispatch, checked_descriptor_sgpr,
    checked_vgpr_reg, ds_lds_op, mimg_addr_layout_including_resinfo, mtbuf_load_components,
    mtbuf_storage_op, mubuf_is_atomic, mubuf_load_components, mubuf_storage_op,
};
use super::super::origin_analysis_cbv2::Cbv2Pool;
use super::super::origin_lattice::*;
use super::super::rodata_pool::resolve_pc_relative_pool;
use super::super::types::{CbvIndexedHeapSource, CbvRefSource};
use super::super::unresolved_reason::{UnresolvedReason, classify_unresolved_descriptor};
use super::origin_analysis_lane::{LaneAuxState, WritelaneSpillMap};
use super::origin_step_helpers::record_matching_desc_word_defs;

fn is_non_vb_synthesized_root_vsharp(
    origins: &[SgprOrigin; TRACKED_SGPR_COUNT],
    rsrc_sgpr: u8,
) -> bool {
    let idx = usize::from(rsrc_sgpr);
    is_synthesized_root_vsharp(origins, rsrc_sgpr)
        && !(0..4).any(|w| {
            idx.checked_add(w)
                .and_then(|i| origins.get(i))
                .is_some_and(|o| matches!(o, SgprOrigin::VbDesc { .. }))
        })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn step_vmem(
    shader_bytes: &[u8],
    state: &mut OriginState,
    aux: &mut LaneAuxState,
    cbv2_pool: &Cbv2Pool,
    spill_map: &WritelaneSpillMap,
    inst_idx: usize,
    inst: &Rdna2Instruction,
    stage: ShaderStage,
    mut collector: Option<&mut AnalysisCollector>,
) {
    match &inst.detail {
        Rdna2Detail::Mimg {
            op,
            r128,
            srsrc,
            ssamp,
            vdata,
            dmask,
            d16,
            glc,
            ..
        } => {
            if let Some(layout) = mimg_addr_layout_including_resinfo(*op) {
                if !layout.is_store || (layout.is_atomic && *glc) {
                    let eff_mask = if *dmask == 0 { 0xF } else { *dmask };
                    let comp_cnt = if layout.is_gather4 {
                        4
                    } else {
                        eff_mask.count_ones()
                    };
                    let out_cnt = if *d16 { comp_cnt.div_ceil(2) } else { comp_cnt } as u8;
                    for d in 0..out_cnt {
                        if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                            clear_vgpr_origins(state, reg);
                            aux.clear_vgpr(spill_map, reg);
                        }
                    }
                }
                if let Some(col) = collector.as_deref_mut() {
                    let tsharp_sgpr_opt = checked_descriptor_sgpr(*srsrc, 4);
                    let tsharp_origin = tsharp_sgpr_opt.map_or(SgprOrigin::Unknown, |rsrc_sgpr| {
                        resolve_tsharp_origin(&state.origins, rsrc_sgpr, *r128)
                    });
                    if let Some(rsrc_sgpr) = tsharp_sgpr_opt {
                        record_matching_desc_word_defs(
                            &state.origins,
                            rsrc_sgpr,
                            if *r128 { 4 } else { 8 },
                            tsharp_origin,
                            &mut col.direct_descriptor_defs,
                        );
                    }
                    match tsharp_origin {
                        SgprOrigin::TableDesc {
                            def_inst_idx,
                            user_sgpr,
                            table_byte_offset,
                            ..
                        } => {
                            col.direct_descriptor_defs.insert(def_inst_idx);
                            let key = ResourceKey::Table {
                                user_sgpr,
                                table_byte_offset,
                            };
                            if layout.is_store {
                                col.out.inst_storage_tex_keys.insert(inst_idx, key);
                                super::super::tsharp_dims::record_smem_tsharp_def(
                                    &mut col.out.smem_tsharp_defs,
                                    def_inst_idx,
                                    tsharp_sgpr_opt,
                                    key,
                                    true,
                                );
                            } else if !layout.is_get_lod {
                                col.out.inst_tex_keys.insert(inst_idx, key);
                                super::super::tsharp_dims::record_smem_tsharp_def(
                                    &mut col.out.smem_tsharp_defs,
                                    def_inst_idx,
                                    tsharp_sgpr_opt,
                                    key,
                                    false,
                                );
                            }
                        }
                        SgprOrigin::DynamicHeapDesc {
                            def_inst_idx,
                            origin,
                        } => {
                            col.direct_descriptor_defs.insert(def_inst_idx);
                            let key = ResourceKey::ResourceHeap {
                                base_user_sgpr: origin.base_user_sgpr,
                                stride: origin.stride,
                                index_user_sgpr: origin.index_user_sgpr,
                                index_shift: origin.index_shift,
                            };
                            if layout.is_store {
                                col.out.inst_storage_tex_keys.insert(inst_idx, key);
                                super::super::tsharp_dims::record_smem_tsharp_def(
                                    &mut col.out.smem_tsharp_defs,
                                    def_inst_idx,
                                    tsharp_sgpr_opt,
                                    key,
                                    true,
                                );
                            } else if !layout.is_get_lod {
                                col.out.inst_tex_keys.insert(inst_idx, key);
                                super::super::tsharp_dims::record_smem_tsharp_def(
                                    &mut col.out.smem_tsharp_defs,
                                    def_inst_idx,
                                    tsharp_sgpr_opt,
                                    key,
                                    false,
                                );
                            }
                        }
                        SgprOrigin::CbvIndexedHeapDesc {
                            def_inst_idx,
                            origin,
                            ..
                        } => {
                            col.direct_descriptor_defs.insert(def_inst_idx);
                            let key = ResourceKey::CbvIndexedResourceHeap(origin);
                            if layout.is_store {
                                col.out.inst_storage_tex_keys.insert(inst_idx, key);
                                super::super::tsharp_dims::record_smem_tsharp_def(
                                    &mut col.out.smem_tsharp_defs,
                                    def_inst_idx,
                                    tsharp_sgpr_opt,
                                    key,
                                    true,
                                );
                            } else if !layout.is_get_lod {
                                col.out.inst_tex_keys.insert(inst_idx, key);
                                super::super::tsharp_dims::record_smem_tsharp_def(
                                    &mut col.out.smem_tsharp_defs,
                                    def_inst_idx,
                                    tsharp_sgpr_opt,
                                    key,
                                    false,
                                );
                            }
                        }
                        SgprOrigin::Cbv2IndexedHeapDesc { def_inst_idx, id } => {
                            col.direct_descriptor_defs.insert(def_inst_idx);
                            if let Some(entry) = cbv2_pool.heap(id) {
                                let key = entry.to_resource_key(false);
                                if layout.is_store {
                                    col.out.inst_storage_tex_keys.insert(inst_idx, key);
                                    super::super::tsharp_dims::record_smem_tsharp_def(
                                        &mut col.out.smem_tsharp_defs,
                                        def_inst_idx,
                                        tsharp_sgpr_opt,
                                        key,
                                        true,
                                    );
                                } else if !layout.is_get_lod {
                                    col.out.inst_tex_keys.insert(inst_idx, key);
                                    super::super::tsharp_dims::record_smem_tsharp_def(
                                        &mut col.out.smem_tsharp_defs,
                                        def_inst_idx,
                                        tsharp_sgpr_opt,
                                        key,
                                        false,
                                    );
                                }
                            }
                        }
                        SgprOrigin::LaneIndexedHeapDesc {
                            def_inst_idx,
                            origin,
                        } => {
                            col.direct_descriptor_defs.insert(def_inst_idx);
                            let key = ResourceKey::LaneIndexedResourceHeap(origin);
                            if layout.is_store {
                                col.out.inst_storage_tex_keys.insert(inst_idx, key);
                            } else if !layout.is_get_lod {
                                col.out.inst_tex_keys.insert(inst_idx, key);
                            }
                        }
                        SgprOrigin::LaneIndexedHeapDescWithCbv2 { def_inst_idx, id } => {
                            col.direct_descriptor_defs.insert(def_inst_idx);
                            if let Some(entry) = cbv2_pool.lane_heap(id) {
                                let key = entry.to_resource_key(false);
                                if layout.is_store {
                                    col.out.inst_storage_tex_keys.insert(inst_idx, key);
                                } else if !layout.is_get_lod {
                                    col.out.inst_tex_keys.insert(inst_idx, key);
                                }
                            }
                        }
                        SgprOrigin::CbvIndexedHeapDescChoice {
                            def_inst_idx,
                            select_inst_idx,
                            id,
                        } if !layout.is_get_lod => {
                            if let Some(ch) = cbv2_pool.heap_choice(id) {
                                let choice_id = col.alloc_c5_choice(select_inst_idx, def_inst_idx);
                                let keys = [
                                    ch.arms[0].to_resource_key(false),
                                    ch.arms[1].to_resource_key(false),
                                ];
                                if layout.is_store {
                                    col.out.inst_storage_tex_dispatches.insert(
                                        inst_idx,
                                        StorageDispatch::TwoWayChoice { choice_id, keys },
                                    );
                                } else {
                                    col.out.inst_tex_dispatches.insert(
                                        inst_idx,
                                        StorageDispatch::TwoWayChoice { choice_id, keys },
                                    );
                                }
                            }
                        }
                        SgprOrigin::TableDescChoice {
                            user_sgpr,
                            offsets,
                            def_insts,
                        } if layout.is_store && offsets[0] % 32 == 0 && offsets[1] % 32 == 0 => {
                            let choice_id = col.alloc_two_way_choice(user_sgpr, offsets, def_insts);
                            let keys = [
                                ResourceKey::Table {
                                    user_sgpr,
                                    table_byte_offset: offsets[0],
                                },
                                ResourceKey::Table {
                                    user_sgpr,
                                    table_byte_offset: offsets[1],
                                },
                            ];
                            col.out.inst_storage_tex_dispatches.insert(
                                inst_idx,
                                StorageDispatch::TwoWayChoice { choice_id, keys },
                            );
                        }
                        SgprOrigin::BoundedCbvIndexedHeapDesc {
                            def_inst_idx,
                            cbv,
                            base_byte_offset,
                            max_elems: 1,
                            shift,
                            ..
                        } if shift < 32 => {
                            col.direct_descriptor_defs.insert(def_inst_idx);
                            let key = ResourceKey::CbvIndexedResourceHeap(CbvIndexedHeapSource {
                                cbv,
                                byte_offset: base_byte_offset,
                                shift: u32::from(shift),
                                bit_offset: 0,
                                mask: u32::MAX,
                                stride: 1u32 << shift,
                                index_offset: None,
                            });
                            if layout.is_store {
                                col.out.inst_storage_tex_keys.insert(inst_idx, key);
                            } else if !layout.is_get_lod {
                                col.out.inst_tex_keys.insert(inst_idx, key);
                            }
                        }
                        SgprOrigin::BoundedCbvIndexedHeapDesc {
                            def_inst_idx,
                            load_inst_idx,
                            idx_sgpr,
                            cbv,
                            base_byte_offset,
                            max_elems,
                            shift,
                            idx_shifted_by_2,
                        } if (((layout.is_store || layout.is_load || layout.is_resinfo)
                            && (2..=MAX_BOUNDED_CBV_HEAP_ELEMS).contains(&max_elems))
                            || (!layout.is_get_lod && max_elems == 2))
                            && shift < 32 =>
                        {
                            col.direct_descriptor_defs.insert(def_inst_idx);
                            let stride = 1u32 << shift;
                            let choice_id = col.alloc_bounded_choice(
                                load_inst_idx,
                                idx_sgpr,
                                idx_shifted_by_2,
                            );
                            let mut keys = Vec::with_capacity(usize::from(max_elems));
                            for k in 0..u32::from(max_elems) {
                                keys.push(ResourceKey::CbvIndexedResourceHeap(
                                    CbvIndexedHeapSource {
                                        cbv,
                                        byte_offset: base_byte_offset.saturating_add(k * 4),
                                        shift: u32::from(shift),
                                        bit_offset: 0,
                                        mask: u32::MAX,
                                        stride,
                                        index_offset: None,
                                    },
                                ));
                            }
                            if layout.is_store {
                                col.out.inst_storage_tex_dispatches.insert(
                                    inst_idx,
                                    StorageDispatch::BoundedIndexed { choice_id, keys },
                                );
                            } else if !layout.is_load && keys.len() == 2 {
                                col.out.inst_tex_dispatches.insert(
                                    inst_idx,
                                    StorageDispatch::TwoWayChoice {
                                        choice_id,
                                        keys: [keys[0], keys[1]],
                                    },
                                );
                            } else {
                                col.out.inst_tex_dispatches.insert(
                                    inst_idx,
                                    StorageDispatch::BoundedIndexed { choice_id, keys },
                                );
                            }
                        }
                        SgprOrigin::TableDescChoice { def_insts, .. } => {
                            col.raw_descriptor_defs.insert(def_insts[0]);
                            col.raw_descriptor_defs.insert(def_insts[1]);
                            if layout.is_store {
                                col.out
                                    .inst_storage_tex_unresolved_reasons
                                    .insert(inst_idx, UnresolvedReason::CfgJoinConflict);
                            } else if !layout.is_get_lod {
                                col.out
                                    .inst_tex_unresolved_reasons
                                    .insert(inst_idx, UnresolvedReason::CfgJoinConflict);
                            }
                        }
                        SgprOrigin::BoundedCbvIndexedHeapDesc { def_inst_idx, .. } => {
                            col.direct_descriptor_defs.insert(def_inst_idx);
                            if layout.is_store {
                                col.out
                                    .inst_storage_tex_unresolved_reasons
                                    .insert(inst_idx, UnresolvedReason::DynamicOffsetUnbounded);
                            } else if !layout.is_get_lod {
                                col.out
                                    .inst_tex_unresolved_reasons
                                    .insert(inst_idx, UnresolvedReason::DynamicOffsetUnbounded);
                            }
                        }
                        SgprOrigin::DivergentDesc { def_inst_idx } => {
                            col.divergent_descriptor_defs.insert(def_inst_idx);
                            if layout.is_store {
                                col.out
                                    .inst_storage_tex_unresolved_reasons
                                    .insert(inst_idx, UnresolvedReason::CfgJoinConflict);
                            } else if !layout.is_get_lod {
                                col.out
                                    .inst_tex_unresolved_reasons
                                    .insert(inst_idx, UnresolvedReason::CfgJoinConflict);
                            }
                        }
                        SgprOrigin::RawTableDesc {
                            def_inst_idx,
                            is_dynamic,
                            ..
                        } => {
                            if is_dynamic {
                                col.raw_descriptor_defs.insert(def_inst_idx);
                            }
                            let reason = classify_unresolved_descriptor(
                                state,
                                tsharp_sgpr_opt,
                                if *r128 { 4 } else { 8 },
                                tsharp_origin,
                                false,
                            );
                            if layout.is_store {
                                col.out
                                    .inst_storage_tex_unresolved_reasons
                                    .insert(inst_idx, reason);
                            } else if !layout.is_get_lod {
                                col.out.inst_tex_unresolved_reasons.insert(inst_idx, reason);
                            }
                        }
                        _ => {
                            let reason = classify_unresolved_descriptor(
                                state,
                                tsharp_sgpr_opt,
                                if *r128 { 4 } else { 8 },
                                tsharp_origin,
                                false,
                            );
                            if layout.is_store {
                                col.out
                                    .inst_storage_tex_unresolved_reasons
                                    .insert(inst_idx, reason);
                            } else if !layout.is_get_lod {
                                col.out.inst_tex_unresolved_reasons.insert(inst_idx, reason);
                            }
                        }
                    }
                    if !layout.is_load && !layout.is_store && !layout.is_resinfo {
                        let samp_sgpr_opt = checked_descriptor_sgpr(*ssamp, 4);
                        let samp_origin = samp_sgpr_opt.map_or(SgprOrigin::Unknown, |samp_sgpr| {
                            resolve_vsharp_origin(&state.origins, samp_sgpr)
                        });
                        if let Some(samp_sgpr) = samp_sgpr_opt {
                            record_matching_desc_word_defs(
                                &state.origins,
                                samp_sgpr,
                                4,
                                samp_origin,
                                &mut col.direct_descriptor_defs,
                            );
                        }
                        match samp_origin {
                            SgprOrigin::TableDesc {
                                def_inst_idx,
                                user_sgpr,
                                table_byte_offset,
                                ..
                            } => {
                                col.direct_descriptor_defs.insert(def_inst_idx);
                                if !layout.is_get_lod {
                                    col.out.inst_samp_keys.insert(
                                        inst_idx,
                                        ResourceKey::Table {
                                            user_sgpr,
                                            table_byte_offset,
                                        },
                                    );
                                }
                            }
                            SgprOrigin::DynamicHeapDesc {
                                def_inst_idx,
                                origin,
                            } => {
                                col.direct_descriptor_defs.insert(def_inst_idx);
                                if !layout.is_get_lod {
                                    col.out.inst_samp_keys.insert(
                                        inst_idx,
                                        ResourceKey::SamplerHeap {
                                            base_user_sgpr: origin.base_user_sgpr,
                                            stride: origin.stride,
                                            index_user_sgpr: origin.index_user_sgpr,
                                            index_shift: origin.index_shift,
                                        },
                                    );
                                }
                            }
                            SgprOrigin::CbvIndexedHeapDesc {
                                def_inst_idx,
                                origin,
                                ..
                            } => {
                                col.direct_descriptor_defs.insert(def_inst_idx);
                                if !layout.is_get_lod {
                                    col.out.inst_samp_keys.insert(
                                        inst_idx,
                                        ResourceKey::CbvIndexedSamplerHeap(origin),
                                    );
                                }
                            }
                            SgprOrigin::Cbv2IndexedHeapDesc { def_inst_idx, id } => {
                                col.direct_descriptor_defs.insert(def_inst_idx);
                                if !layout.is_get_lod
                                    && let Some(entry) = cbv2_pool.heap(id)
                                {
                                    col.out
                                        .inst_samp_keys
                                        .insert(inst_idx, entry.to_resource_key(true));
                                }
                            }
                            SgprOrigin::LaneIndexedHeapDesc {
                                def_inst_idx,
                                origin,
                            } => {
                                col.direct_descriptor_defs.insert(def_inst_idx);
                                if !layout.is_get_lod {
                                    col.out.inst_samp_keys.insert(
                                        inst_idx,
                                        ResourceKey::LaneIndexedSamplerHeap(origin),
                                    );
                                }
                            }
                            SgprOrigin::LaneIndexedHeapDescWithCbv2 { def_inst_idx, id } => {
                                col.direct_descriptor_defs.insert(def_inst_idx);
                                if !layout.is_get_lod
                                    && let Some(entry) = cbv2_pool.lane_heap(id)
                                {
                                    col.out
                                        .inst_samp_keys
                                        .insert(inst_idx, entry.to_resource_key(true));
                                }
                            }
                            SgprOrigin::TableDescChoice { def_insts, .. } => {
                                if !super::super::samp_dispatch::try_record_samp_choice_dispatch(
                                    samp_origin,
                                    inst_idx,
                                    layout.is_get_lod,
                                    cbv2_pool,
                                    col,
                                ) {
                                    col.raw_descriptor_defs.insert(def_insts[0]);
                                    col.raw_descriptor_defs.insert(def_insts[1]);
                                    if !layout.is_get_lod {
                                        col.out
                                            .inst_samp_unresolved_reasons
                                            .insert(inst_idx, UnresolvedReason::CfgJoinConflict);
                                    }
                                }
                            }
                            SgprOrigin::CbvIndexedHeapDescChoice { .. }
                                if super::super::samp_dispatch::try_record_samp_choice_dispatch(
                                    samp_origin,
                                    inst_idx,
                                    layout.is_get_lod,
                                    cbv2_pool,
                                    col,
                                ) => {}
                            SgprOrigin::BoundedCbvIndexedHeapDesc { max_elems: 2, .. }
                                if super::super::samp_dispatch::try_record_samp_choice_dispatch(
                                    samp_origin,
                                    inst_idx,
                                    layout.is_get_lod,
                                    cbv2_pool,
                                    col,
                                ) => {}
                            SgprOrigin::BoundedCbvIndexedHeapDesc {
                                def_inst_idx,
                                cbv,
                                base_byte_offset,
                                max_elems: 1,
                                shift,
                                ..
                            } if shift < 32 => {
                                col.direct_descriptor_defs.insert(def_inst_idx);
                                if !layout.is_get_lod {
                                    col.out.inst_samp_keys.insert(
                                        inst_idx,
                                        ResourceKey::CbvIndexedSamplerHeap(CbvIndexedHeapSource {
                                            cbv,
                                            byte_offset: base_byte_offset,
                                            shift: u32::from(shift),
                                            bit_offset: 0,
                                            mask: u32::MAX,
                                            stride: 1u32 << shift,
                                            index_offset: None,
                                        }),
                                    );
                                }
                            }
                            SgprOrigin::BoundedCbvIndexedHeapDesc { def_inst_idx, .. } => {
                                col.direct_descriptor_defs.insert(def_inst_idx);
                                if !layout.is_get_lod {
                                    col.out
                                        .inst_samp_unresolved_reasons
                                        .insert(inst_idx, UnresolvedReason::DynamicOffsetUnbounded);
                                }
                            }
                            SgprOrigin::DivergentDesc { def_inst_idx } => {
                                col.divergent_descriptor_defs.insert(def_inst_idx);
                                if !layout.is_get_lod {
                                    col.out
                                        .inst_samp_unresolved_reasons
                                        .insert(inst_idx, UnresolvedReason::CfgJoinConflict);
                                }
                            }
                            SgprOrigin::ConstImmediate { def_inst_idx, .. } => {
                                if !layout.is_get_lod {
                                    let key = if let Some(sdwords) = samp_sgpr_opt.and_then(|s| {
                                        resolve_inline_sampler_sdwords(&state.origins, s)
                                    }) {
                                        ResourceKey::InlineSampler(sdwords)
                                    } else {
                                        let idx = *col
                                            .static_sampler_by_def
                                            .entry(def_inst_idx)
                                            .or_insert_with(|| {
                                                let i = col.next_static_sampler_index;
                                                col.next_static_sampler_index += 1;
                                                i
                                            });
                                        ResourceKey::StaticSampler(idx)
                                    };
                                    col.out.inst_samp_keys.insert(inst_idx, key);
                                }
                            }
                            SgprOrigin::RawTableDesc {
                                def_inst_idx,
                                is_dynamic,
                                ..
                            } => {
                                if is_dynamic {
                                    col.raw_descriptor_defs.insert(def_inst_idx);
                                }
                                if !layout.is_get_lod {
                                    let reason = classify_unresolved_descriptor(
                                        state,
                                        samp_sgpr_opt,
                                        4,
                                        samp_origin,
                                        false,
                                    );
                                    col.out
                                        .inst_samp_unresolved_reasons
                                        .insert(inst_idx, reason);
                                }
                            }
                            _ => {
                                if !layout.is_get_lod {
                                    let reason = classify_unresolved_descriptor(
                                        state,
                                        samp_sgpr_opt,
                                        4,
                                        samp_origin,
                                        false,
                                    );
                                    col.out
                                        .inst_samp_unresolved_reasons
                                        .insert(inst_idx, reason);
                                }
                            }
                        }
                    }
                }
            }
        }
        Rdna2Detail::Mubuf {
            op,
            idxen,
            glc,
            srsrc,
            soffset,
            vdata,
            ..
        } => {
            taint_sgpr_if_loaded(&mut collector, &state.origins, u16::from(*soffset));
            if let Some(buf_op) = mubuf_storage_op(*op)
                && !buf_op.is_store()
            {
                for d in 0..buf_op.vdata_count() {
                    if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                        clear_vgpr_origins(state, reg);
                        aux.clear_vgpr(spill_map, reg);
                    }
                }
            } else if mubuf_is_atomic(*op) && *glc {
                clear_vgpr_origins(state, *vdata);
                aux.clear_vgpr(spill_map, *vdata);
            }
            if let Some(col) = collector.as_deref_mut() {
                let rsrc_sgpr_opt = checked_descriptor_sgpr(*srsrc, 4);
                let origin = rsrc_sgpr_opt.map_or(SgprOrigin::Unknown, |rsrc_sgpr| {
                    resolve_vsharp_origin(&state.origins, rsrc_sgpr)
                });
                if let Some(rsrc_sgpr) = rsrc_sgpr_opt {
                    record_matching_desc_word_defs(
                        &state.origins,
                        rsrc_sgpr,
                        4,
                        origin,
                        &mut col.direct_descriptor_defs,
                    );
                }
                match origin {
                    SgprOrigin::VbDesc {
                        def_inst_idx,
                        vb_slot,
                    } if stage == ShaderStage::Vertex && mubuf_load_components(*op).is_some() => {
                        col.direct_descriptor_defs.insert(def_inst_idx);
                        col.out.vertex_fetch_vb_slots.insert(inst_idx, vb_slot);
                    }
                    SgprOrigin::TableDesc {
                        def_inst_idx,
                        user_sgpr,
                        table_byte_offset,
                        ..
                    } => {
                        col.direct_descriptor_defs.insert(def_inst_idx);
                        col.out.inst_storage_buf_keys.insert(
                            inst_idx,
                            ResourceKey::Table {
                                user_sgpr,
                                table_byte_offset,
                            },
                        );
                        if stage == ShaderStage::Vertex && mubuf_storage_op(*op).is_some() {
                            col.out.vertex_storage_buf_insts.insert(inst_idx);
                        }
                    }
                    SgprOrigin::DynamicHeapDesc {
                        def_inst_idx,
                        origin,
                    } => {
                        col.direct_descriptor_defs.insert(def_inst_idx);
                        col.out.inst_storage_buf_keys.insert(
                            inst_idx,
                            ResourceKey::ResourceHeap {
                                base_user_sgpr: origin.base_user_sgpr,
                                stride: origin.stride,
                                index_user_sgpr: origin.index_user_sgpr,
                                index_shift: origin.index_shift,
                            },
                        );
                        if stage == ShaderStage::Vertex && mubuf_storage_op(*op).is_some() {
                            col.out.vertex_storage_buf_insts.insert(inst_idx);
                        }
                    }
                    SgprOrigin::CbvIndexedHeapDesc {
                        def_inst_idx,
                        origin,
                        ..
                    } => {
                        col.direct_descriptor_defs.insert(def_inst_idx);
                        col.out.inst_storage_buf_keys.insert(
                            inst_idx,
                            ResourceKey::CbvIndexedResourceHeap(origin),
                        );
                        if stage == ShaderStage::Vertex && mubuf_storage_op(*op).is_some() {
                            col.out.vertex_storage_buf_insts.insert(inst_idx);
                        }
                    }
                    SgprOrigin::Cbv2IndexedHeapDesc { def_inst_idx, id } => {
                        col.direct_descriptor_defs.insert(def_inst_idx);
                        if let Some(entry) = cbv2_pool.heap(id) {
                            col.out
                                .inst_storage_buf_keys
                                .insert(inst_idx, entry.to_resource_key(false));
                            if stage == ShaderStage::Vertex && mubuf_storage_op(*op).is_some() {
                                col.out.vertex_storage_buf_insts.insert(inst_idx);
                            }
                        }
                    }
                    SgprOrigin::LaneIndexedHeapDesc {
                        def_inst_idx,
                        origin,
                    } => {
                        col.direct_descriptor_defs.insert(def_inst_idx);
                        col.out.inst_storage_buf_keys.insert(
                            inst_idx,
                            ResourceKey::LaneIndexedResourceHeap(origin),
                        );
                        if stage == ShaderStage::Vertex && mubuf_storage_op(*op).is_some() {
                            col.out.vertex_storage_buf_insts.insert(inst_idx);
                        }
                    }
                    SgprOrigin::LaneIndexedHeapDescWithCbv2 { def_inst_idx, id } => {
                        col.direct_descriptor_defs.insert(def_inst_idx);
                        if let Some(entry) = cbv2_pool.lane_heap(id) {
                            col.out
                                .inst_storage_buf_keys
                                .insert(inst_idx, entry.to_resource_key(false));
                            if stage == ShaderStage::Vertex && mubuf_storage_op(*op).is_some() {
                                col.out.vertex_storage_buf_insts.insert(inst_idx);
                            }
                        }
                    }
                    SgprOrigin::CbvIndexedHeapDescChoice {
                        def_inst_idx,
                        select_inst_idx,
                        id,
                    } if mubuf_storage_op(*op).is_some_and(|b| {
                        (!b.is_store() || stage != ShaderStage::Vertex)
                            && !matches!(
                                b,
                                StorageBufOpKind::StoreByte | StorageBufOpKind::StoreShort
                            )
                    }) || (stage != ShaderStage::Vertex && mubuf_is_atomic(*op)) =>
                    {
                        if let Some(ch) = cbv2_pool.heap_choice(id) {
                            let choice_id = col.alloc_c5_choice(select_inst_idx, def_inst_idx);
                            let keys = [
                                ch.arms[0].to_resource_key(false),
                                ch.arms[1].to_resource_key(false),
                            ];
                            col.out.inst_storage_buf_dispatches.insert(
                                inst_idx,
                                StorageDispatch::TwoWayChoice { choice_id, keys },
                            );
                            if stage == ShaderStage::Vertex && mubuf_storage_op(*op).is_some() {
                                col.out.vertex_storage_buf_insts.insert(inst_idx);
                            }
                        }
                    }
                    SgprOrigin::TableDescChoice {
                        user_sgpr,
                        offsets,
                        def_insts,
                    } if offsets[0] % 32 == 0
                        && offsets[1] % 32 == 0
                        && (mubuf_storage_op(*op).is_some_and(|b| {
                            (!b.is_store() || stage != ShaderStage::Vertex)
                                && !matches!(
                                    b,
                                    StorageBufOpKind::StoreByte | StorageBufOpKind::StoreShort
                                )
                        }) || (stage != ShaderStage::Vertex && mubuf_is_atomic(*op))) =>
                    {
                        let choice_id = col.alloc_two_way_choice(user_sgpr, offsets, def_insts);
                        let keys = [
                            ResourceKey::Table {
                                user_sgpr,
                                table_byte_offset: offsets[0],
                            },
                            ResourceKey::Table {
                                user_sgpr,
                                table_byte_offset: offsets[1],
                            },
                        ];
                        col.out.inst_storage_buf_dispatches.insert(
                            inst_idx,
                            StorageDispatch::TwoWayChoice { choice_id, keys },
                        );
                        if stage == ShaderStage::Vertex && mubuf_storage_op(*op).is_some() {
                            col.out.vertex_storage_buf_insts.insert(inst_idx);
                        }
                    }
                    SgprOrigin::TableDescChoice { def_insts, .. } => {
                        col.raw_descriptor_defs.insert(def_insts[0]);
                        col.raw_descriptor_defs.insert(def_insts[1]);
                        col.out
                            .inst_storage_buf_unresolved_reasons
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
                        col.direct_descriptor_defs.insert(def_inst_idx);
                        col.out.inst_storage_buf_keys.insert(
                            inst_idx,
                            ResourceKey::CbvIndexedResourceHeap(CbvIndexedHeapSource {
                                cbv,
                                byte_offset: base_byte_offset,
                                shift: u32::from(shift),
                                bit_offset: 0,
                                mask: u32::MAX,
                                stride: 1u32 << shift,
                                index_offset: None,
                            }),
                        );
                        if stage == ShaderStage::Vertex && mubuf_storage_op(*op).is_some() {
                            col.out.vertex_storage_buf_insts.insert(inst_idx);
                        }
                    }
                    SgprOrigin::BoundedCbvIndexedHeapDesc {
                        def_inst_idx,
                        load_inst_idx,
                        idx_sgpr,
                        cbv,
                        base_byte_offset,
                        max_elems,
                        shift,
                        idx_shifted_by_2: false,
                    } if (mubuf_storage_op(*op).is_some_and(|b| {
                        (!b.is_store() || stage != ShaderStage::Vertex)
                            && !matches!(
                                b,
                                StorageBufOpKind::StoreByte | StorageBufOpKind::StoreShort
                            )
                    }) || (stage != ShaderStage::Vertex && mubuf_is_atomic(*op)))
                        && (2..=MAX_BOUNDED_CBV_HEAP_ELEMS).contains(&max_elems)
                        && shift < 32 =>
                    {
                        col.direct_descriptor_defs.insert(def_inst_idx);
                        let stride = 1u32 << shift;
                        let choice_id = col.alloc_bounded_choice(load_inst_idx, idx_sgpr, false);
                        let mut keys = Vec::with_capacity(usize::from(max_elems));
                        for k in 0..u32::from(max_elems) {
                            keys.push(ResourceKey::CbvIndexedResourceHeap(
                                CbvIndexedHeapSource {
                                    cbv,
                                    byte_offset: base_byte_offset.saturating_add(k * 4),
                                    shift: u32::from(shift),
                                    bit_offset: 0,
                                    mask: u32::MAX,
                                    stride,
                                    index_offset: None,
                                },
                            ));
                        }
                        col.out.inst_storage_buf_dispatches.insert(
                            inst_idx,
                            StorageDispatch::BoundedIndexed { choice_id, keys },
                        );
                        if stage == ShaderStage::Vertex && mubuf_storage_op(*op).is_some() {
                            col.out.vertex_storage_buf_insts.insert(inst_idx);
                        }
                    }
                    SgprOrigin::BoundedCbvIndexedHeapDesc { def_inst_idx, .. } => {
                        col.direct_descriptor_defs.insert(def_inst_idx);
                        col.out
                            .inst_storage_buf_unresolved_reasons
                            .insert(inst_idx, UnresolvedReason::DynamicOffsetUnbounded);
                    }
                    SgprOrigin::DivergentDesc { def_inst_idx } => {
                        col.divergent_descriptor_defs.insert(def_inst_idx);
                        col.out
                            .inst_storage_buf_unresolved_reasons
                            .insert(inst_idx, UnresolvedReason::CfgJoinConflict);
                    }
                    SgprOrigin::IndexedCbvPtr {
                        def_inst_idx,
                        cbv:
                            CbvRefSource::Table {
                                user_sgpr,
                                table_byte_offset,
                            },
                        ..
                    } => {
                        col.direct_descriptor_defs.insert(def_inst_idx);
                        col.out.inst_storage_buf_keys.insert(
                            inst_idx,
                            ResourceKey::Table {
                                user_sgpr,
                                table_byte_offset,
                            },
                        );
                        if stage == ShaderStage::Vertex && mubuf_storage_op(*op).is_some() {
                            col.out.vertex_storage_buf_insts.insert(inst_idx);
                        }
                    }
                    SgprOrigin::IndexedCbvPtr {
                        cbv: CbvRefSource::RootDescriptor { user_sgpr },
                        ..
                    } if !col.out.vertex_fetch_vb_slots.contains_key(&inst_idx)
                        && rsrc_sgpr_opt.is_some_and(|rsrc_sgpr| {
                            is_non_vb_synthesized_root_vsharp(&state.origins, rsrc_sgpr)
                        }) =>
                    {
                        col.out.inst_storage_buf_keys.insert(
                            inst_idx,
                            ResourceKey::RootDescriptor {
                                user_sgpr,
                                table_byte_offset: None,
                            },
                        );
                        if stage == ShaderStage::Vertex && mubuf_storage_op(*op).is_some() {
                            col.out.vertex_storage_buf_insts.insert(inst_idx);
                        }
                    }
                    SgprOrigin::PcRelative {
                        byte_offset,
                        is_hi: false,
                    } if mubuf_storage_op(*op).is_some_and(|b| !b.is_store())
                        && !mubuf_is_atomic(*op) =>
                    {
                        let num_records = rsrc_sgpr_opt
                            .and_then(|r| r.checked_add(2))
                            .filter(|&r| r <= MAX_TRACKED_SGPR)
                            .and_then(|r| match state.sgpr_origin(r) {
                                SgprOrigin::ConstImmediate { value, .. } => value,
                                _ => None,
                            });
                        if let Some(spec) =
                            resolve_pc_relative_pool(shader_bytes, byte_offset, num_records, *idxen)
                        {
                            col.out.rodata_buf_loads.insert(inst_idx, spec);
                            if stage == ShaderStage::Vertex {
                                col.out.vertex_storage_buf_insts.insert(inst_idx);
                            }
                        } else {
                            let reason = classify_unresolved_descriptor(
                                state,
                                rsrc_sgpr_opt,
                                4,
                                origin,
                                false,
                            );
                            col.out
                                .inst_storage_buf_unresolved_reasons
                                .insert(inst_idx, reason);
                        }
                    }
                    SgprOrigin::UserTable { user_sgpr, .. }
                        if !col.out.vertex_fetch_vb_slots.contains_key(&inst_idx)
                            && rsrc_sgpr_opt.is_some_and(|rsrc_sgpr| {
                                is_non_vb_synthesized_root_vsharp(&state.origins, rsrc_sgpr)
                            }) =>
                    {
                        col.out.inst_storage_buf_keys.insert(
                            inst_idx,
                            ResourceKey::RootDescriptor {
                                user_sgpr,
                                table_byte_offset: None,
                            },
                        );
                        if stage == ShaderStage::Vertex && mubuf_storage_op(*op).is_some() {
                            col.out.vertex_storage_buf_insts.insert(inst_idx);
                        }
                    }
                    SgprOrigin::RawTableDesc { def_inst_idx, .. } => {
                        col.raw_descriptor_defs.insert(def_inst_idx);
                        let reason = classify_unresolved_descriptor(
                            state,
                            rsrc_sgpr_opt,
                            4,
                            origin,
                            false,
                        );
                        col.out
                            .inst_storage_buf_unresolved_reasons
                            .insert(inst_idx, reason);
                    }
                    _ => {
                        let reason = classify_unresolved_descriptor(
                            state,
                            rsrc_sgpr_opt,
                            4,
                            origin,
                            false,
                        );
                        col.out
                            .inst_storage_buf_unresolved_reasons
                            .insert(inst_idx, reason);
                    }
                }
            }
        }
        Rdna2Detail::Mtbuf {
            op,
            idxen,
            srsrc,
            soffset,
            vdata,
            ..
        } => {
            taint_sgpr_if_loaded(&mut collector, &state.origins, u16::from(*soffset));
            if let Some(buf_op) = mtbuf_storage_op(*op)
                && !buf_op.is_store()
            {
                for d in 0..buf_op.vdata_count() {
                    if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                        clear_vgpr_origins(state, reg);
                        aux.clear_vgpr(spill_map, reg);
                    }
                }
            }
            if let Some(col) = collector.as_deref_mut() {
                let rsrc_sgpr_opt = checked_descriptor_sgpr(*srsrc, 4);
                let origin = rsrc_sgpr_opt.map_or(SgprOrigin::Unknown, |rsrc_sgpr| {
                    resolve_vsharp_origin(&state.origins, rsrc_sgpr)
                });
                if let Some(rsrc_sgpr) = rsrc_sgpr_opt {
                    record_matching_desc_word_defs(
                        &state.origins,
                        rsrc_sgpr,
                        4,
                        origin,
                        &mut col.direct_descriptor_defs,
                    );
                }
                match origin {
                    SgprOrigin::VbDesc {
                        def_inst_idx,
                        vb_slot,
                    } if stage == ShaderStage::Vertex && mtbuf_load_components(*op).is_some() => {
                        col.direct_descriptor_defs.insert(def_inst_idx);
                        col.out.vertex_fetch_vb_slots.insert(inst_idx, vb_slot);
                    }
                    SgprOrigin::TableDesc {
                        def_inst_idx,
                        user_sgpr,
                        table_byte_offset,
                        ..
                    } => {
                        col.direct_descriptor_defs.insert(def_inst_idx);
                        col.out.inst_storage_buf_keys.insert(
                            inst_idx,
                            ResourceKey::Table {
                                user_sgpr,
                                table_byte_offset,
                            },
                        );
                        if stage == ShaderStage::Vertex && mtbuf_storage_op(*op).is_some() {
                            col.out.vertex_storage_buf_insts.insert(inst_idx);
                        }
                    }
                    SgprOrigin::DynamicHeapDesc {
                        def_inst_idx,
                        origin,
                    } => {
                        col.direct_descriptor_defs.insert(def_inst_idx);
                        col.out.inst_storage_buf_keys.insert(
                            inst_idx,
                            ResourceKey::ResourceHeap {
                                base_user_sgpr: origin.base_user_sgpr,
                                stride: origin.stride,
                                index_user_sgpr: origin.index_user_sgpr,
                                index_shift: origin.index_shift,
                            },
                        );
                        if stage == ShaderStage::Vertex && mtbuf_storage_op(*op).is_some() {
                            col.out.vertex_storage_buf_insts.insert(inst_idx);
                        }
                    }
                    SgprOrigin::CbvIndexedHeapDesc {
                        def_inst_idx,
                        origin,
                        ..
                    } => {
                        col.direct_descriptor_defs.insert(def_inst_idx);
                        col.out.inst_storage_buf_keys.insert(
                            inst_idx,
                            ResourceKey::CbvIndexedResourceHeap(origin),
                        );
                        if stage == ShaderStage::Vertex && mtbuf_storage_op(*op).is_some() {
                            col.out.vertex_storage_buf_insts.insert(inst_idx);
                        }
                    }
                    SgprOrigin::Cbv2IndexedHeapDesc { def_inst_idx, id } => {
                        col.direct_descriptor_defs.insert(def_inst_idx);
                        if let Some(entry) = cbv2_pool.heap(id) {
                            col.out
                                .inst_storage_buf_keys
                                .insert(inst_idx, entry.to_resource_key(false));
                            if stage == ShaderStage::Vertex && mtbuf_storage_op(*op).is_some() {
                                col.out.vertex_storage_buf_insts.insert(inst_idx);
                            }
                        }
                    }
                    SgprOrigin::LaneIndexedHeapDesc {
                        def_inst_idx,
                        origin,
                    } => {
                        col.direct_descriptor_defs.insert(def_inst_idx);
                        col.out.inst_storage_buf_keys.insert(
                            inst_idx,
                            ResourceKey::LaneIndexedResourceHeap(origin),
                        );
                        if stage == ShaderStage::Vertex && mtbuf_storage_op(*op).is_some() {
                            col.out.vertex_storage_buf_insts.insert(inst_idx);
                        }
                    }
                    SgprOrigin::LaneIndexedHeapDescWithCbv2 { def_inst_idx, id } => {
                        col.direct_descriptor_defs.insert(def_inst_idx);
                        if let Some(entry) = cbv2_pool.lane_heap(id) {
                            col.out
                                .inst_storage_buf_keys
                                .insert(inst_idx, entry.to_resource_key(false));
                            if stage == ShaderStage::Vertex && mtbuf_storage_op(*op).is_some() {
                                col.out.vertex_storage_buf_insts.insert(inst_idx);
                            }
                        }
                    }
                    SgprOrigin::CbvIndexedHeapDescChoice {
                        def_inst_idx,
                        select_inst_idx,
                        id,
                    } if mtbuf_storage_op(*op)
                        .is_some_and(|b| !b.is_store() || stage != ShaderStage::Vertex) =>
                    {
                        if let Some(ch) = cbv2_pool.heap_choice(id) {
                            let choice_id = col.alloc_c5_choice(select_inst_idx, def_inst_idx);
                            let keys = [
                                ch.arms[0].to_resource_key(false),
                                ch.arms[1].to_resource_key(false),
                            ];
                            col.out.inst_storage_buf_dispatches.insert(
                                inst_idx,
                                StorageDispatch::TwoWayChoice { choice_id, keys },
                            );
                            if stage == ShaderStage::Vertex {
                                col.out.vertex_storage_buf_insts.insert(inst_idx);
                            }
                        }
                    }
                    SgprOrigin::TableDescChoice {
                        user_sgpr,
                        offsets,
                        def_insts,
                    } if offsets[0] % 32 == 0
                        && offsets[1] % 32 == 0
                        && mtbuf_storage_op(*op)
                            .is_some_and(|b| !b.is_store() || stage != ShaderStage::Vertex) =>
                    {
                        let choice_id = col.alloc_two_way_choice(user_sgpr, offsets, def_insts);
                        let keys = [
                            ResourceKey::Table {
                                user_sgpr,
                                table_byte_offset: offsets[0],
                            },
                            ResourceKey::Table {
                                user_sgpr,
                                table_byte_offset: offsets[1],
                            },
                        ];
                        col.out.inst_storage_buf_dispatches.insert(
                            inst_idx,
                            StorageDispatch::TwoWayChoice { choice_id, keys },
                        );
                        if stage == ShaderStage::Vertex {
                            col.out.vertex_storage_buf_insts.insert(inst_idx);
                        }
                    }
                    SgprOrigin::TableDescChoice { def_insts, .. } => {
                        col.raw_descriptor_defs.insert(def_insts[0]);
                        col.raw_descriptor_defs.insert(def_insts[1]);
                        col.out
                            .inst_storage_buf_unresolved_reasons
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
                        col.direct_descriptor_defs.insert(def_inst_idx);
                        col.out.inst_storage_buf_keys.insert(
                            inst_idx,
                            ResourceKey::CbvIndexedResourceHeap(CbvIndexedHeapSource {
                                cbv,
                                byte_offset: base_byte_offset,
                                shift: u32::from(shift),
                                bit_offset: 0,
                                mask: u32::MAX,
                                stride: 1u32 << shift,
                                index_offset: None,
                            }),
                        );
                        if stage == ShaderStage::Vertex && mtbuf_storage_op(*op).is_some() {
                            col.out.vertex_storage_buf_insts.insert(inst_idx);
                        }
                    }
                    SgprOrigin::BoundedCbvIndexedHeapDesc {
                        def_inst_idx,
                        load_inst_idx,
                        idx_sgpr,
                        cbv,
                        base_byte_offset,
                        max_elems,
                        shift,
                        idx_shifted_by_2: false,
                    } if mtbuf_storage_op(*op)
                        .is_some_and(|b| !b.is_store() || stage != ShaderStage::Vertex)
                        && (2..=MAX_BOUNDED_CBV_HEAP_ELEMS).contains(&max_elems)
                        && shift < 32 =>
                    {
                        col.direct_descriptor_defs.insert(def_inst_idx);
                        let stride = 1u32 << shift;
                        let choice_id = col.alloc_bounded_choice(load_inst_idx, idx_sgpr, false);
                        let mut keys = Vec::with_capacity(usize::from(max_elems));
                        for k in 0..u32::from(max_elems) {
                            keys.push(ResourceKey::CbvIndexedResourceHeap(
                                CbvIndexedHeapSource {
                                    cbv,
                                    byte_offset: base_byte_offset.saturating_add(k * 4),
                                    shift: u32::from(shift),
                                    bit_offset: 0,
                                    mask: u32::MAX,
                                    stride,
                                    index_offset: None,
                                },
                            ));
                        }
                        col.out.inst_storage_buf_dispatches.insert(
                            inst_idx,
                            StorageDispatch::BoundedIndexed { choice_id, keys },
                        );
                        if stage == ShaderStage::Vertex {
                            col.out.vertex_storage_buf_insts.insert(inst_idx);
                        }
                    }
                    SgprOrigin::BoundedCbvIndexedHeapDesc { def_inst_idx, .. } => {
                        col.direct_descriptor_defs.insert(def_inst_idx);
                        col.out
                            .inst_storage_buf_unresolved_reasons
                            .insert(inst_idx, UnresolvedReason::DynamicOffsetUnbounded);
                    }
                    SgprOrigin::DivergentDesc { def_inst_idx } => {
                        col.divergent_descriptor_defs.insert(def_inst_idx);
                        col.out
                            .inst_storage_buf_unresolved_reasons
                            .insert(inst_idx, UnresolvedReason::CfgJoinConflict);
                    }
                    SgprOrigin::IndexedCbvPtr {
                        def_inst_idx,
                        cbv:
                            CbvRefSource::Table {
                                user_sgpr,
                                table_byte_offset,
                            },
                        ..
                    } => {
                        col.direct_descriptor_defs.insert(def_inst_idx);
                        col.out.inst_storage_buf_keys.insert(
                            inst_idx,
                            ResourceKey::Table {
                                user_sgpr,
                                table_byte_offset,
                            },
                        );
                        if stage == ShaderStage::Vertex && mtbuf_storage_op(*op).is_some() {
                            col.out.vertex_storage_buf_insts.insert(inst_idx);
                        }
                    }
                    SgprOrigin::IndexedCbvPtr {
                        cbv: CbvRefSource::RootDescriptor { user_sgpr },
                        ..
                    } if !col.out.vertex_fetch_vb_slots.contains_key(&inst_idx)
                        && rsrc_sgpr_opt.is_some_and(|rsrc_sgpr| {
                            is_non_vb_synthesized_root_vsharp(&state.origins, rsrc_sgpr)
                        }) =>
                    {
                        col.out.inst_storage_buf_keys.insert(
                            inst_idx,
                            ResourceKey::RootDescriptor {
                                user_sgpr,
                                table_byte_offset: None,
                            },
                        );
                        if stage == ShaderStage::Vertex && mtbuf_storage_op(*op).is_some() {
                            col.out.vertex_storage_buf_insts.insert(inst_idx);
                        }
                    }
                    SgprOrigin::PcRelative {
                        byte_offset,
                        is_hi: false,
                    } if mtbuf_storage_op(*op).is_some_and(|b| !b.is_store()) => {
                        let num_records = rsrc_sgpr_opt
                            .and_then(|r| r.checked_add(2))
                            .filter(|&r| r <= MAX_TRACKED_SGPR)
                            .and_then(|r| match state.sgpr_origin(r) {
                                SgprOrigin::ConstImmediate { value, .. } => value,
                                _ => None,
                            });
                        if let Some(spec) =
                            resolve_pc_relative_pool(shader_bytes, byte_offset, num_records, *idxen)
                        {
                            col.out.rodata_buf_loads.insert(inst_idx, spec);
                            if stage == ShaderStage::Vertex {
                                col.out.vertex_storage_buf_insts.insert(inst_idx);
                            }
                        } else {
                            let reason = classify_unresolved_descriptor(
                                state,
                                rsrc_sgpr_opt,
                                4,
                                origin,
                                false,
                            );
                            col.out
                                .inst_storage_buf_unresolved_reasons
                                .insert(inst_idx, reason);
                        }
                    }
                    SgprOrigin::UserTable { user_sgpr, .. }
                        if !col.out.vertex_fetch_vb_slots.contains_key(&inst_idx)
                            && rsrc_sgpr_opt.is_some_and(|rsrc_sgpr| {
                                is_non_vb_synthesized_root_vsharp(&state.origins, rsrc_sgpr)
                            }) =>
                    {
                        col.out.inst_storage_buf_keys.insert(
                            inst_idx,
                            ResourceKey::RootDescriptor {
                                user_sgpr,
                                table_byte_offset: None,
                            },
                        );
                        if stage == ShaderStage::Vertex && mtbuf_storage_op(*op).is_some() {
                            col.out.vertex_storage_buf_insts.insert(inst_idx);
                        }
                    }
                    SgprOrigin::RawTableDesc { def_inst_idx, .. } => {
                        col.raw_descriptor_defs.insert(def_inst_idx);
                        let reason = classify_unresolved_descriptor(
                            state,
                            rsrc_sgpr_opt,
                            4,
                            origin,
                            false,
                        );
                        col.out
                            .inst_storage_buf_unresolved_reasons
                            .insert(inst_idx, reason);
                    }
                    _ => {
                        let reason = classify_unresolved_descriptor(
                            state,
                            rsrc_sgpr_opt,
                            4,
                            origin,
                            false,
                        );
                        col.out
                            .inst_storage_buf_unresolved_reasons
                            .insert(inst_idx, reason);
                    }
                }
            }
        }
        Rdna2Detail::Flat { saddr, vdst, .. } => {
            taint_sgpr_if_loaded(&mut collector, &state.origins, u16::from(*saddr));
            if *saddr <= MAX_TRACKED_SGPR_PAIR {
                taint_sgpr_if_loaded(&mut collector, &state.origins, u16::from(*saddr + 1));
            }
            clear_vgpr_origins(state, *vdst);
            aux.clear_vgpr(spill_map, *vdst);
        }
        Rdna2Detail::Vintrp { vdst, .. } => {
            clear_vgpr_origins(state, *vdst);
            aux.clear_vgpr(spill_map, *vdst);
        }
        Rdna2Detail::Ds { op, vdst, .. } => {
            if let Some(lds_op) = ds_lds_op(*op) {
                match lds_op {
                    DsLdsOp::ReadContiguous(n) => {
                        for k in 0..n {
                            let r = vdst.saturating_add(k);
                            clear_vgpr_origins(state, r);
                            aux.clear_vgpr(spill_map, r);
                        }
                    }
                    DsLdsOp::Read2 { .. } => {
                        clear_vgpr_origins(state, *vdst);
                        aux.clear_vgpr(spill_map, *vdst);
                        let r1 = vdst.saturating_add(1);
                        clear_vgpr_origins(state, r1);
                        aux.clear_vgpr(spill_map, r1);
                    }
                    DsLdsOp::Atomic {
                        returns_value: true,
                        ..
                    }
                    | DsLdsOp::Swizzle
                    | DsLdsOp::Permute
                    | DsLdsOp::BPermute => {
                        clear_vgpr_origins(state, *vdst);
                        aux.clear_vgpr(spill_map, *vdst);
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
}
