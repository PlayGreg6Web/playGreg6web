//! Pass-2 collector attribution for `s_load_dword*` CBV and descriptor-pointer loads.

use super::super::isa_helpers::CbvKey;
use super::super::origin_analysis_cbv2::Cbv2Pool;
use super::super::origin_lattice::*;
use super::super::types::{CbvRefSource, WgslBindingSource};
use super::super::unresolved_reason::{UnresolvedReason, classify_unresolved_descriptor};

#[allow(clippy::too_many_arguments)]
pub(super) fn record_sload_collector(
    col: &mut AnalysisCollector,
    inst_idx: usize,
    count: u8,
    offset: &i32,
    const_soffset: Option<i32>,
    sbase_sgpr: Option<u8>,
    raw_base_w1: SgprOrigin,
    base_origin: SgprOrigin,
    base_hi_is_const: bool,
    state: &OriginState,
    cbv2_pool: &Cbv2Pool,
) {
    match base_origin {
        SgprOrigin::UserTable {
            user_sgpr,
            byte_offset,
        } => {
            col.direct_root_cbvs.push(DirectRootCbvLoad {
                inst_idx,
                user_sgpr,
                is_32bit_table_ptr: base_hi_is_const,
                const_byte_offset: const_soffset
                    .map(|s_off| byte_offset.saturating_add(offset.saturating_add(s_off))),
                ptr_byte_offset: byte_offset,
                load_dwords: count,
            });
        }
        SgprOrigin::TableDesc {
            def_inst_idx: ptr_def,
            user_sgpr,
            table_byte_offset,
            ..
        } => {
            col.def_parents.insert(inst_idx, ptr_def);
            let key = CbvKey {
                base_sbase: 0,
                user_sgpr: Some(user_sgpr),
                table_offset: Some(table_byte_offset as i32),
                dynamic_heap: None,
                cbv_indexed_heap: None,
                lane_indexed_heap: None,
                cbv2_outer: None,
            };
            col.cbv_ptr_loads.push(CbvPtrLoad {
                inst_idx,
                ptr_def,
                cbv_key: key,
                source: WgslBindingSource::Table {
                    user_sgpr,
                    table_byte_offset,
                },
            });
        }
        SgprOrigin::DynamicHeapDesc {
            def_inst_idx: ptr_def,
            origin: heap,
        } => {
            col.def_parents.insert(inst_idx, ptr_def);
            let key = CbvKey {
                base_sbase: 0,
                user_sgpr: None,
                table_offset: None,
                dynamic_heap: Some(heap),
                cbv_indexed_heap: None,
                lane_indexed_heap: None,
                cbv2_outer: None,
            };
            col.cbv_ptr_loads.push(CbvPtrLoad {
                inst_idx,
                ptr_def,
                cbv_key: key,
                source: WgslBindingSource::ResourceHeap {
                    base_user_sgpr: heap.base_user_sgpr,
                    stride: heap.stride,
                    index_user_sgpr: heap.index_user_sgpr,
                    index_shift: heap.index_shift,
                },
            });
        }
        SgprOrigin::CbvIndexedHeapDesc {
            def_inst_idx: ptr_def,
            origin: heap,
            ..
        } => {
            col.def_parents.insert(inst_idx, ptr_def);
            let key = CbvKey {
                base_sbase: 0,
                user_sgpr: None,
                table_offset: None,
                dynamic_heap: None,
                cbv_indexed_heap: Some(heap),
                lane_indexed_heap: None,
                cbv2_outer: None,
            };
            col.cbv_ptr_loads.push(CbvPtrLoad {
                inst_idx,
                ptr_def,
                cbv_key: key,
                source: WgslBindingSource::CbvIndexedResourceHeap(heap),
            });
        }
        SgprOrigin::Cbv2IndexedHeapDesc {
            def_inst_idx: ptr_def,
            id,
        } => {
            if let Some(entry) = cbv2_pool.heap(id) {
                col.def_parents.insert(inst_idx, ptr_def);
                let key = CbvKey {
                    base_sbase: 0,
                    user_sgpr: None,
                    table_offset: None,
                    dynamic_heap: None,
                    cbv_indexed_heap: Some(entry.heap),
                    lane_indexed_heap: None,
                    cbv2_outer: Some((entry.outer, entry.outer_stride)),
                };
                col.cbv_ptr_loads.push(CbvPtrLoad {
                    inst_idx,
                    ptr_def,
                    cbv_key: key,
                    source: WgslBindingSource::Cbv2IndexedResourceHeap {
                        heap: entry.heap,
                        cbv_index_offset: entry.outer,
                        cbv_index_stride: entry.outer_stride,
                    },
                });
            }
        }
        SgprOrigin::LaneIndexedHeapDesc {
            def_inst_idx: ptr_def,
            origin: heap,
        } => {
            col.def_parents.insert(inst_idx, ptr_def);
            let key = CbvKey {
                base_sbase: 0,
                user_sgpr: None,
                table_offset: None,
                dynamic_heap: None,
                cbv_indexed_heap: None,
                lane_indexed_heap: Some(heap),
                cbv2_outer: None,
            };
            col.cbv_ptr_loads.push(CbvPtrLoad {
                inst_idx,
                ptr_def,
                cbv_key: key,
                source: WgslBindingSource::LaneIndexedResourceHeap(heap),
            });
        }
        SgprOrigin::LaneIndexedHeapDescWithCbv2 {
            def_inst_idx: ptr_def,
            id,
        } => {
            if let Some(entry) = cbv2_pool.lane_heap(id) {
                col.def_parents.insert(inst_idx, ptr_def);
                let key = CbvKey {
                    base_sbase: 0,
                    user_sgpr: None,
                    table_offset: None,
                    dynamic_heap: None,
                    cbv_indexed_heap: None,
                    lane_indexed_heap: Some(entry.heap),
                    cbv2_outer: Some((entry.outer, entry.outer_stride)),
                };
                col.cbv_ptr_loads.push(CbvPtrLoad {
                    inst_idx,
                    ptr_def,
                    cbv_key: key,
                    source:
                        WgslBindingSource::LaneIndexedResourceHeapWithCbvOffset {
                            heap: entry.heap,
                            cbv_index_offset: entry.outer,
                            cbv_index_stride: entry.outer_stride,
                        },
                });
            }
        }
        SgprOrigin::RawTableDesc {
            def_inst_idx: ptr_def,
            ..
        } => {
            col.def_parents.insert(inst_idx, ptr_def);
            let reason = classify_unresolved_descriptor(
                state,
                sbase_sgpr,
                2,
                base_origin,
                true,
            );
            col.out.inst_cbv_unresolved_reasons.insert(inst_idx, reason);
        }
        SgprOrigin::DivergentDesc {
            def_inst_idx: ptr_def,
        } => {
            let defs_match = |a: usize, b: usize| -> bool {
                a == b
                    || col
                        .def_aliases
                        .get(&a.min(b))
                        .is_some_and(|s| s.contains(&a.max(b)))
            };
            let recovered = if let Some((hi_def, hi_base)) =
                patched_desc_word_of(raw_base_w1)
                && defs_match(ptr_def, hi_def)
            {
                match hi_base {
                    PatchedDescBase::Table {
                        user_sgpr,
                        table_byte_offset: hi_off,
                    } if hi_off >= 4 && hi_off % 8 == 4 => {
                        let table_byte_offset = hi_off - 4;
                        Some((
                            CbvKey {
                                base_sbase: 0,
                                user_sgpr: Some(user_sgpr),
                                table_offset: Some(table_byte_offset as i32),
                                dynamic_heap: None,
                                cbv_indexed_heap: None,
                                lane_indexed_heap: None,
                                cbv2_outer: None,
                            },
                            WgslBindingSource::Table {
                                user_sgpr,
                                table_byte_offset,
                            },
                        ))
                    }
                    PatchedDescBase::DynamicHeap(heap) => Some((
                        CbvKey {
                            base_sbase: 0,
                            user_sgpr: None,
                            table_offset: None,
                            dynamic_heap: Some(heap),
                            cbv_indexed_heap: None,
                            lane_indexed_heap: None,
                            cbv2_outer: None,
                        },
                        WgslBindingSource::ResourceHeap {
                            base_user_sgpr: heap.base_user_sgpr,
                            stride: heap.stride,
                            index_user_sgpr: heap.index_user_sgpr,
                            index_shift: heap.index_shift,
                        },
                    )),
                    PatchedDescBase::CbvIndexedHeap(heap) => Some((
                        CbvKey {
                            base_sbase: 0,
                            user_sgpr: None,
                            table_offset: None,
                            dynamic_heap: None,
                            cbv_indexed_heap: Some(heap),
                            lane_indexed_heap: None,
                            cbv2_outer: None,
                        },
                        WgslBindingSource::CbvIndexedResourceHeap(heap),
                    )),
                    PatchedDescBase::Cbv2IndexedHeap(id) => {
                        cbv2_pool.heap(id).map(|entry| {
                            (
                                CbvKey {
                                    base_sbase: 0,
                                    user_sgpr: None,
                                    table_offset: None,
                                    dynamic_heap: None,
                                    cbv_indexed_heap: Some(entry.heap),
                                    lane_indexed_heap: None,
                                    cbv2_outer: Some((
                                        entry.outer,
                                        entry.outer_stride,
                                    )),
                                },
                                WgslBindingSource::Cbv2IndexedResourceHeap {
                                    heap: entry.heap,
                                    cbv_index_offset: entry.outer,
                                    cbv_index_stride: entry.outer_stride,
                                },
                            )
                        })
                    }
                    PatchedDescBase::LaneIndexedHeap(heap) => Some((
                        CbvKey {
                            base_sbase: 0,
                            user_sgpr: None,
                            table_offset: None,
                            dynamic_heap: None,
                            cbv_indexed_heap: None,
                            lane_indexed_heap: Some(heap),
                            cbv2_outer: None,
                        },
                        WgslBindingSource::LaneIndexedResourceHeap(heap),
                    )),
                    PatchedDescBase::LaneIndexedHeapWithCbv2(id) => {
                        cbv2_pool.lane_heap(id).map(|entry| {
                            (
                                CbvKey {
                                    base_sbase: 0,
                                    user_sgpr: None,
                                    table_offset: None,
                                    dynamic_heap: None,
                                    cbv_indexed_heap: None,
                                    lane_indexed_heap: Some(entry.heap),
                                    cbv2_outer: Some((
                                        entry.outer,
                                        entry.outer_stride,
                                    )),
                                },
                                WgslBindingSource::LaneIndexedResourceHeapWithCbvOffset {
                                    heap: entry.heap,
                                    cbv_index_offset: entry.outer,
                                    cbv_index_stride: entry.outer_stride,
                                },
                            )
                        })
                    }
                    _ => None,
                }
            } else {
                None
            };
            col.def_parents.insert(inst_idx, ptr_def);
            if let Some((key, source)) = recovered {
                col.cbv_ptr_loads.push(CbvPtrLoad {
                    inst_idx,
                    ptr_def,
                    cbv_key: key,
                    source,
                });
            } else {
                let reason = classify_unresolved_descriptor(
                    state,
                    sbase_sgpr,
                    2,
                    base_origin,
                    true,
                );
                col.out.inst_cbv_unresolved_reasons.insert(inst_idx, reason);
            }
        }
        SgprOrigin::TableDescChoice { def_insts, .. } => {
            let rep = def_insts[0].min(def_insts[1]);
            record_def_alias(
                Some(&mut col.divergent_def_aliases),
                def_insts[0],
                def_insts[1],
            );
            col.def_parents.insert(inst_idx, rep);
            col.out
                .inst_cbv_unresolved_reasons
                .insert(inst_idx, UnresolvedReason::CfgJoinConflict);
        }
        SgprOrigin::PatchedDescWord {
            def_inst_idx: ptr_def,
            base,
        } => {
            let defs_match = |a: usize, b: usize| -> bool {
                a == b
                    || col
                        .def_aliases
                        .get(&a.min(b))
                        .is_some_and(|s| s.contains(&a.max(b)))
            };
            match base {
            PatchedDescBase::RootDescriptor { user_sgpr }
                if !base_hi_is_const
                    && is_root_vsharp_hi_word(raw_base_w1, user_sgpr) =>
            {
                col.direct_root_cbvs.push(DirectRootCbvLoad {
                    inst_idx,
                    user_sgpr,
                    is_32bit_table_ptr: false,
                    const_byte_offset: None,
                    ptr_byte_offset: 0,
                    load_dwords: count,
                });
            }
            PatchedDescBase::Table {
                user_sgpr,
                table_byte_offset,
            } if patched_desc_word_of(raw_base_w1).is_some_and(
                |(hi_def, hi_base)| {
                    defs_match(hi_def, ptr_def)
                        && matches!(
                            hi_base,
                            PatchedDescBase::Table {
                                user_sgpr: hu,
                                table_byte_offset: ho,
                            } if hu == user_sgpr
                                && ho == table_byte_offset.saturating_add(4)
                        )
                },
            ) || matches!(
                raw_base_w1,
                SgprOrigin::CbvDword {
                    cbv,
                    byte_offset,
                    bit_offset: 0,
                    ..
                } if cbv_table_slot_offset(cbv, byte_offset)
                    == Some((user_sgpr, table_byte_offset.saturating_add(4)))
            ) || (base_hi_is_const && table_byte_offset % 32 == 0) =>
            {
                col.def_parents.insert(inst_idx, ptr_def);
                let key = CbvKey {
                    base_sbase: 0,
                    user_sgpr: Some(user_sgpr),
                    table_offset: Some(table_byte_offset as i32),
                    dynamic_heap: None,
                    cbv_indexed_heap: None,
                    lane_indexed_heap: None,
                    cbv2_outer: None,
                };
                col.cbv_ptr_loads.push(CbvPtrLoad {
                    inst_idx,
                    ptr_def,
                    cbv_key: key,
                    source: WgslBindingSource::Table {
                        user_sgpr,
                        table_byte_offset,
                    },
                });
            }
            PatchedDescBase::DynamicHeap(heap)
                if patched_desc_word_of(raw_base_w1).is_some_and(
                    |(hi_def, hi_base)| {
                        defs_match(hi_def, ptr_def) && hi_base == base
                    },
                ) =>
            {
                col.def_parents.insert(inst_idx, ptr_def);
                let key = CbvKey {
                    base_sbase: 0,
                    user_sgpr: None,
                    table_offset: None,
                    dynamic_heap: Some(heap),
                    cbv_indexed_heap: None,
                    lane_indexed_heap: None,
                    cbv2_outer: None,
                };
                col.cbv_ptr_loads.push(CbvPtrLoad {
                    inst_idx,
                    ptr_def,
                    cbv_key: key,
                    source: WgslBindingSource::ResourceHeap {
                        base_user_sgpr: heap.base_user_sgpr,
                        stride: heap.stride,
                        index_user_sgpr: heap.index_user_sgpr,
                        index_shift: heap.index_shift,
                    },
                });
            }
            PatchedDescBase::CbvIndexedHeap(heap)
                if patched_desc_word_of(raw_base_w1).is_some_and(
                    |(hi_def, hi_base)| {
                        defs_match(hi_def, ptr_def) && hi_base == base
                    },
                ) =>
            {
                col.def_parents.insert(inst_idx, ptr_def);
                let key = CbvKey {
                    base_sbase: 0,
                    user_sgpr: None,
                    table_offset: None,
                    dynamic_heap: None,
                    cbv_indexed_heap: Some(heap),
                    lane_indexed_heap: None,
                    cbv2_outer: None,
                };
                col.cbv_ptr_loads.push(CbvPtrLoad {
                    inst_idx,
                    ptr_def,
                    cbv_key: key,
                    source: WgslBindingSource::CbvIndexedResourceHeap(heap),
                });
            }
            PatchedDescBase::Cbv2IndexedHeap(id)
                if patched_desc_word_of(raw_base_w1).is_some_and(
                    |(hi_def, hi_base)| {
                        defs_match(hi_def, ptr_def) && hi_base == base
                    },
                ) =>
            {
                if let Some(entry) = cbv2_pool.heap(id) {
                    col.def_parents.insert(inst_idx, ptr_def);
                    let key = CbvKey {
                        base_sbase: 0,
                        user_sgpr: None,
                        table_offset: None,
                        dynamic_heap: None,
                        cbv_indexed_heap: Some(entry.heap),
                        lane_indexed_heap: None,
                        cbv2_outer: Some((entry.outer, entry.outer_stride)),
                    };
                    col.cbv_ptr_loads.push(CbvPtrLoad {
                        inst_idx,
                        ptr_def,
                        cbv_key: key,
                        source: WgslBindingSource::Cbv2IndexedResourceHeap {
                            heap: entry.heap,
                            cbv_index_offset: entry.outer,
                            cbv_index_stride: entry.outer_stride,
                        },
                    });
                }
            }
            PatchedDescBase::LaneIndexedHeap(heap)
                if patched_desc_word_of(raw_base_w1).is_some_and(
                    |(hi_def, hi_base)| {
                        defs_match(hi_def, ptr_def) && hi_base == base
                    },
                ) =>
            {
                col.def_parents.insert(inst_idx, ptr_def);
                let key = CbvKey {
                    base_sbase: 0,
                    user_sgpr: None,
                    table_offset: None,
                    dynamic_heap: None,
                    cbv_indexed_heap: None,
                    lane_indexed_heap: Some(heap),
                    cbv2_outer: None,
                };
                col.cbv_ptr_loads.push(CbvPtrLoad {
                    inst_idx,
                    ptr_def,
                    cbv_key: key,
                    source: WgslBindingSource::LaneIndexedResourceHeap(heap),
                });
            }
            PatchedDescBase::LaneIndexedHeapWithCbv2(id)
                if patched_desc_word_of(raw_base_w1).is_some_and(
                    |(hi_def, hi_base)| {
                        defs_match(hi_def, ptr_def) && hi_base == base
                    },
                ) =>
            {
                if let Some(entry) = cbv2_pool.lane_heap(id) {
                    col.def_parents.insert(inst_idx, ptr_def);
                    let key = CbvKey {
                        base_sbase: 0,
                        user_sgpr: None,
                        table_offset: None,
                        dynamic_heap: None,
                        cbv_indexed_heap: None,
                        lane_indexed_heap: Some(entry.heap),
                        cbv2_outer: Some((entry.outer, entry.outer_stride)),
                    };
                    col.cbv_ptr_loads.push(CbvPtrLoad {
                        inst_idx,
                        ptr_def,
                        cbv_key: key,
                        source:
                            WgslBindingSource::LaneIndexedResourceHeapWithCbvOffset {
                                heap: entry.heap,
                                cbv_index_offset: entry.outer,
                                cbv_index_stride: entry.outer_stride,
                            },
                    });
                }
            }
            _ => {
                let reason = classify_unresolved_descriptor(
                    state,
                    sbase_sgpr,
                    2,
                    base_origin,
                    true,
                );
                col.out.inst_cbv_unresolved_reasons.insert(inst_idx, reason);
            }
        }},
        SgprOrigin::IndexedCbvPtr {
            def_inst_idx: ptr_def,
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
                    load_dwords: count,
                });
            }
            CbvRefSource::Table {
                user_sgpr,
                table_byte_offset,
            } => {
                col.def_parents.insert(inst_idx, ptr_def);
                let key = CbvKey {
                    base_sbase: 0,
                    user_sgpr: Some(user_sgpr),
                    table_offset: Some(table_byte_offset as i32),
                    dynamic_heap: None,
                    cbv_indexed_heap: None,
                    lane_indexed_heap: None,
                    cbv2_outer: None,
                };
                col.cbv_ptr_loads.push(CbvPtrLoad {
                    inst_idx,
                    ptr_def,
                    cbv_key: key,
                    source: WgslBindingSource::Table {
                        user_sgpr,
                        table_byte_offset,
                    },
                });
            }
            CbvRefSource::RootConstants { .. } => {}
        },
        SgprOrigin::Cbv2Ptr {
            def_inst_idx: ptr_def,
            id,
        } => {
            if let Some(ptr) = cbv2_pool.ptr(id) {
                match ptr.cbv {
                    CbvRefSource::RootDescriptor { user_sgpr } => {
                        col.direct_root_cbvs.push(DirectRootCbvLoad {
                            inst_idx,
                            user_sgpr,
                            is_32bit_table_ptr: base_hi_is_const,
                            const_byte_offset: None,
                            ptr_byte_offset: ptr.base_byte_offset as i32,
                            load_dwords: count,
                        });
                    }
                    CbvRefSource::Table {
                        user_sgpr,
                        table_byte_offset,
                    } => {
                        col.def_parents.insert(inst_idx, ptr_def);
                        let key = CbvKey {
                            base_sbase: 0,
                            user_sgpr: Some(user_sgpr),
                            table_offset: Some(table_byte_offset as i32),
                            dynamic_heap: None,
                            cbv_indexed_heap: None,
                            lane_indexed_heap: None,
                            cbv2_outer: None,
                        };
                        col.cbv_ptr_loads.push(CbvPtrLoad {
                            inst_idx,
                            ptr_def,
                            cbv_key: key,
                            source: WgslBindingSource::Table {
                                user_sgpr,
                                table_byte_offset,
                            },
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
                2,
                base_origin,
                true,
            );
            col.out.inst_cbv_unresolved_reasons.insert(inst_idx, reason);
        }
    }
}
