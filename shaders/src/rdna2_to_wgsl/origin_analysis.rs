
use std::collections::{BTreeMap, BTreeSet};

use crate::convert::ShaderStage;
use crate::rdna2::{
    Rdna2Detail, Rdna2Instruction, sop2_src_pair_widths, sopc_src_pair_widths, vop2_is_co_ci,
    vop3_is_interp_f16,
};
use crate::rdna2_cfg::{BlockId, BranchKind, ControlFlowGraph, Terminator};

use super::isa_helpers::{
    CbvKey, DsLdsOp, DynamicHeapOrigin, ResourceKey, StorageBufOpKind, StorageDispatch,
    checked_descriptor_sgpr, checked_tracked_sgpr_reg, checked_vgpr_reg, ds_lds_op,
    mimg_addr_layout, mtbuf_load_components, mtbuf_storage_op, mubuf_is_atomic,
    mubuf_load_components, mubuf_storage_op, smem_load_dword_count, vop3p_is_ternary,
    vopc_sdwab_sdst,
};
use super::origin_analysis_cbv2::{
    Cbv2DwordEntry, Cbv2Pool, apply_cbv2_and_const, apply_cbv2_bfe_u32_const,
    apply_cbv2_const_offset, apply_cbv2_lshr_const, apply_cbv2_or_const, combine_cbv2_add,
    combine_cbv2_shift_add, resolve_cbv2_load_base, scale_cbv2_by_mul, scale_cbv2_by_shift,
    try_make_cbv_choice_select,
};
use super::origin_lattice::*;
use super::rodata_pool::{read_rodata_dwords, resolve_pc_relative_pool};
use super::types::{
    CbvDwordSource, CbvIndexedHeapSource, CbvRefSource, CbvRootIndexOffset, LaneIndexedHeapSource,
    WgslBindingSource,
};
use super::unresolved_reason::{
    UnresolvedReason, classify_unresolved_descriptor, join_unresolved_reason,
};

#[path = "origin_analysis_guard.rs"]
mod origin_analysis_guard;
use origin_analysis_guard::{GuardFacts, detect_block_guards, inst_preserves_scc};

#[path = "origin_analysis_lane.rs"]
mod origin_analysis_lane;
use origin_analysis_lane::{
    LaneAuxState, WritelaneSpillMap, collect_writelane_spill_map,
    eval_distinct_lane_add_vop2_like, eval_distinct_lane_add_vop3, eval_sop1_lane_bitscan,
    eval_unknown_plus_lane_sop2, is_const_plus_scc_carry_hi, is_distinct_lane_add_sop2,
    is_lane_cbv_base_origin, is_lane_derived_sgpr, is_valid_lane_heap_stride,
    promote_sop2_lshl_b64_lane_aux, promote_sop2_u32_lane_aux, promote_sopk_lane_aux, resolve_waterfall_lane_base_sload,
    update_sop1_pair_lane_aux, update_sop1_u32_lane_aux, update_sop2_pair_lane_aux,
    update_sop2_u32_lane_aux, update_sopk_lane_aux,
};

#[inline]
fn operand_reason(state: &OriginState, src: u8) -> UnresolvedReason {
    if src <= MAX_TRACKED_SGPR {
        state.sgpr_reason(src)
    } else {
        UnresolvedReason::UnwrittenSgpr
    }
}

#[inline]
fn salu_unknown_reason(
    state: &OriginState,
    src0: u8,
    src1: Option<u8>,
    default_reason: UnresolvedReason,
) -> UnresolvedReason {
    let r0 = operand_reason(state, src0);
    let r = match src1 {
        Some(s1) => join_unresolved_reason(r0, operand_reason(state, s1)),
        None => r0,
    };
    if r.is_specific() && r != UnresolvedReason::SystemOrUnmappedSgpr {
        r
    } else {
        default_reason
    }
}

#[inline]
const fn tighten_bound(a: u8, b: u8) -> u8 {
    match (a, b) {
        (0, x) | (x, 0) => x,
        (x, y) => {
            if x < y {
                x
            } else {
                y
            }
        }
    }
}

/// Statically proven exclusive upper bound (`1..=MAX_BOUNDED_CBV_HEAP_ELEMS`, or `0` if unbounded)
/// for scalar operand `src` from tracked `bounded_sgprs` or a small constant `< MAX_BOUNDED_CBV_HEAP_ELEMS`.
fn operand_u32_bound(state: &OriginState, src: u8, literal: Option<u32>) -> u8 {
    let from_reg = if src <= MAX_TRACKED_SGPR {
        state.sgpr_bound(src)
    } else {
        0
    };
    let from_const = resolve_const_u32(src, literal, &state.origins)
        .filter(|&v| v < u32::from(MAX_BOUNDED_CBV_HEAP_ELEMS))
        .map_or(0, |v| (v + 1) as u8);
    tighten_bound(from_reg, from_const)
}

/// Form a `BoundedByteOffset` (`idx * 4 + base_byte_offset`) when `idx_src` has a proven upper
/// bound `1..=MAX_BOUNDED_CBV_HEAP_ELEMS`, supporting `Unknown`, `CbvDword`, 1/2-level CBV
/// `TableDesc`, and in-place `s_lshl_b32 sR, sR, 2` (`idx_shifted_by_2: true` when `sdst == idx_src`).
fn try_make_bounded_byte_offset(
    sdst: u8,
    idx_src: u8,
    src_origin: SgprOrigin,
    scaled_origin: SgprOrigin,
    bound: u8,
    base_byte_offset: u32,
) -> Option<SgprOrigin> {
    if bound == 0 || idx_src > MAX_TRACKED_SGPR || base_byte_offset % 4 != 0 {
        return None;
    }
    let in_place = sdst == idx_src;
    if in_place && base_byte_offset != 0 {
        return None;
    }
    let eligible = matches!(scaled_origin, SgprOrigin::Unknown)
        || matches!(
            src_origin,
            SgprOrigin::CbvDword { .. }
                | SgprOrigin::TableDesc {
                    cbv_dword: Some(_),
                    addr_offset: 0,
                    ..
                }
        )
        || matches!(
            src_origin,
            SgprOrigin::UserTable {
                user_sgpr,
                byte_offset: 0
            } if user_sgpr != u32::from(idx_src) || in_place
        );
    eligible.then_some(SgprOrigin::BoundedByteOffset {
        idx_sgpr: idx_src,
        base_byte_offset,
        max_elems: bound,
        idx_shifted_by_2: in_place,
    })
}

/// Returns `true` when scalar operand `src` is provably all-ones (`-1`) for 32-bit or 64-bit
/// `EXEC` writes (`s_mov_b32/b64 exec, -1` or `s_or_b32/b64 exec, ..., -1`).
fn is_all_ones_exec_src(src: u8, literal: Option<u32>, is_64: bool, state: &OriginState) -> bool {
    if is_64 {
        src == 193
            || (src <= MAX_TRACKED_SGPR_PAIR
                && resolve_const_u32(src, None, &state.origins) == Some(u32::MAX)
                && resolve_const_u32(src + 1, None, &state.origins) == Some(u32::MAX))
    } else {
        resolve_const_u32(src, literal, &state.origins) == Some(u32::MAX)
    }
}

/// Update VGPR uniform/per-lane origins for `v_mov_b32` (`Vop1 0x01` / `Vop3 0x181`).
/// When `state.exec_narrowed` is `true`, only active lanes are written, so we MUST join with
/// the prior VGPR origin instead of unconditionally overwriting with `ConstImmediate` (prevents
/// predicated `if/else` sentinel writes like `v_mov_b32 v8, -1` from clobbering per-lane `Unknown`).
#[allow(clippy::too_many_arguments)]
fn apply_v_mov_b32(
    state: &mut OriginState,
    aux: &mut LaneAuxState,
    spill_map: &WritelaneSpillMap,
    vdst: u8,
    src0: u16,
    literal: Option<u32>,
    inst_idx: usize,
    collector: &mut Option<&mut AnalysisCollector>,
) {
    if !state.exec_narrowed {
        if src0 <= u16::from(MAX_TRACKED_SGPR) {
            clear_vgpr_origins(state, vdst);
            let s0 = state.sgpr_origin(src0 as u8);
            state.set_vgpr_origin(vdst, s0);
            aux.record_v_mov_sgpr(state, spill_map, vdst, src0 as u8);
        } else if (256..=511).contains(&src0) {
            let vsrc = (src0 - 256) as u8;
            copy_vgpr_origins(state, vdst, vsrc);
            aux.copy_vgpr(spill_map, vdst, vsrc);
        } else if let Some(v) = decode_inline_u32_src(src0, literal) {
            clear_vgpr_origins(state, vdst);
            aux.clear_vgpr(spill_map, vdst);
            state.set_vgpr_origin(
                vdst,
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(v as u32),
                },
            );
        } else if let Some(bits) = decode_inline_float_u32(src0) {
            clear_vgpr_origins(state, vdst);
            aux.clear_vgpr(spill_map, vdst);
            state.set_vgpr_origin(
                vdst,
                SgprOrigin::ConstImmediate {
                    def_inst_idx: inst_idx,
                    value: Some(bits),
                },
            );
        } else {
            clear_vgpr_origins(state, vdst);
            aux.clear_vgpr(spill_map, vdst);
        }
        return;
    }

    let prev_uniform = state.vgpr_origin(vdst);
    let mov_origin = if src0 <= u16::from(MAX_TRACKED_SGPR) {
        state.sgpr_origin(src0 as u8)
    } else if (256..=511).contains(&src0) {
        state.vgpr_origin((src0 - 256) as u8)
    } else if let Some(v) = decode_inline_u32_src(src0, literal) {
        SgprOrigin::ConstImmediate {
            def_inst_idx: inst_idx,
            value: Some(v as u32),
        }
    } else if let Some(bits) = decode_inline_float_u32(src0) {
        SgprOrigin::ConstImmediate {
            def_inst_idx: inst_idx,
            value: Some(bits),
        }
    } else {
        SgprOrigin::Unknown
    };
    let is_const_mov = matches!(mov_origin, SgprOrigin::ConstImmediate { .. });
    // Under a narrowed EXEC mask, writing a constant into even a previously unwritten VGPR
    // (which may be a live-on-entry thread/attribute input like v0..v7) does NOT prove all
    // lanes hold that constant; keep Unknown instead of fabricating ConstImmediate.
    let effective_prev = if prev_uniform == SgprOrigin::Unwritten && is_const_mov {
        SgprOrigin::Unknown
    } else {
        prev_uniform
    };
    let (da, dda) = match collector.as_deref_mut() {
        Some(c) => (Some(&mut c.def_aliases), Some(&mut c.divergent_def_aliases)),
        None => (None, None),
    };
    let joined = join_cfg_origin(effective_prev, mov_origin, da, dda);
    state.set_vgpr_origin(vdst, joined);

    if prev_uniform == SgprOrigin::Unwritten && !is_const_mov && (256..=511).contains(&src0) {
        let vsrc = (src0 - 256) as u8;
        if vdst != vsrc
            && !state.lane_origins.is_empty()
            && state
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
    } else if !state.lane_origins.is_empty()
        && state
            .lane_origins
            .range((vdst, 0)..=(vdst, u8::MAX))
            .next()
            .is_some()
    {
        state.lane_origins.retain(|&(v, _), orig| {
            if v != vdst {
                return true;
            }
            let (da, dda) = match collector.as_deref_mut() {
                Some(c) => (Some(&mut c.def_aliases), Some(&mut c.divergent_def_aliases)),
                None => (None, None),
            };
            let j = join_cfg_origin(*orig, mov_origin, da, dda);
            if matches!(j, SgprOrigin::Unknown | SgprOrigin::Unwritten) {
                false
            } else {
                *orig = j;
                true
            }
        });
    }

    if prev_uniform == SgprOrigin::Unwritten && !is_const_mov {
        if src0 <= u16::from(MAX_TRACKED_SGPR) {
            aux.record_v_mov_sgpr(state, spill_map, vdst, src0 as u8);
        } else if (256..=511).contains(&src0) {
            aux.copy_vgpr(spill_map, vdst, (src0 - 256) as u8);
        } else {
            aux.clear_vgpr(spill_map, vdst);
        }
    } else {
        aux.clear_vgpr(spill_map, vdst);
    }
}

/// Update VGPR uniform/per-lane origins for `v_swap_b32` (`Vop1 0x65` / `Vop3 0x1E5`).
fn apply_v_swap_b32(
    state: &mut OriginState,
    aux: &mut LaneAuxState,
    spill_map: &WritelaneSpillMap,
    vdst: u8,
    src0: u16,
    collector: &mut Option<&mut AnalysisCollector>,
) {
    if (256..=511).contains(&src0) {
        let vsrc = (src0 - 256) as u8;
        if !state.exec_narrowed {
            swap_vgpr_origins(state, vdst, vsrc);
            aux.swap_vgpr(spill_map, vdst, vsrc);
        } else if vdst != vsrc {
            let orig_a = state.vgpr_origin(vdst);
            let orig_b = state.vgpr_origin(vsrc);
            let (da, dda) = match collector.as_deref_mut() {
                Some(c) => (Some(&mut c.def_aliases), Some(&mut c.divergent_def_aliases)),
                None => (None, None),
            };
            let joined = join_cfg_origin(orig_a, orig_b, da, dda);
            clear_vgpr_origins(state, vdst);
            clear_vgpr_origins(state, vsrc);
            state.set_vgpr_origin(vdst, joined);
            state.set_vgpr_origin(vsrc, joined);
            aux.clear_vgpr(spill_map, vdst);
            aux.clear_vgpr(spill_map, vsrc);
        }
    } else {
        clear_vgpr_origins(state, vdst);
        aux.clear_vgpr(spill_map, vdst);
    }
}

fn record_matching_desc_word_defs(
    origins: &[SgprOrigin; TRACKED_SGPR_COUNT],
    rsrc_sgpr: u8,
    word_count: usize,
    resolved: SgprOrigin,
    direct_defs: &mut BTreeSet<usize>,
) {
    let base = usize::from(rsrc_sgpr);
    for w in 0..word_count {
        let Some(&orig) = origins.get(base + w) else {
            break;
        };
        let matching_def = match (resolved, patched_desc_word_of(orig)) {
            (
                SgprOrigin::TableDesc {
                    user_sgpr: u0,
                    table_byte_offset: o0,
                    ..
                },
                Some((
                    def_inst_idx,
                    PatchedDescBase::Table {
                        user_sgpr: u1,
                        table_byte_offset: o1,
                    },
                )),
            ) if u0 == u1 && o1 == o0.saturating_add((w * 4) as u32) => Some(def_inst_idx),
            (
                SgprOrigin::DynamicHeapDesc { origin: h0, .. },
                Some((def_inst_idx, PatchedDescBase::DynamicHeap(h1))),
            ) if h0 == h1 => Some(def_inst_idx),
            (
                SgprOrigin::CbvIndexedHeapDesc { origin: h0, .. },
                Some((def_inst_idx, PatchedDescBase::CbvIndexedHeap(h1))),
            ) if h0 == h1 => Some(def_inst_idx),
            (
                SgprOrigin::LaneIndexedHeapDesc { origin: h0, .. },
                Some((def_inst_idx, PatchedDescBase::LaneIndexedHeap(h1))),
            ) if h0 == h1 => Some(def_inst_idx),
            (
                SgprOrigin::Cbv2IndexedHeapDesc { id: id0, .. },
                Some((def_inst_idx, PatchedDescBase::Cbv2IndexedHeap(id1))),
            ) if id0 == id1 => Some(def_inst_idx),
            (
                SgprOrigin::LaneIndexedHeapDescWithCbv2 { id: id0, .. },
                Some((def_inst_idx, PatchedDescBase::LaneIndexedHeapWithCbv2(id1))),
            ) if id0 == id1 => Some(def_inst_idx),
            (
                SgprOrigin::VbDesc { vb_slot: v0, .. },
                Some((def_inst_idx, PatchedDescBase::Vb { vb_slot: v1 })),
            ) if v0 == v1 => Some(def_inst_idx),
            (
                SgprOrigin::BoundedCbvIndexedHeapDesc {
                    load_inst_idx: l0,
                    idx_sgpr: i0,
                    cbv: c0,
                    base_byte_offset: b0,
                    max_elems: m0,
                    shift: s0,
                    idx_shifted_by_2: sh2_0,
                    ..
                },
                _,
            ) => match orig {
                SgprOrigin::BoundedCbvIndexedHeapDesc {
                    def_inst_idx,
                    load_inst_idx: l1,
                    idx_sgpr: i1,
                    cbv: c1,
                    base_byte_offset: b1,
                    max_elems: m1,
                    shift: s1,
                    idx_shifted_by_2: sh2_1,
                } if l0 == l1
                    && i0 == i1
                    && c0 == c1
                    && b0 == b1
                    && m0 == m1
                    && s0 == s1
                    && sh2_0 == sh2_1 =>
                {
                    Some(def_inst_idx)
                }
                _ => None,
            },
            _ => None,
        };
        if let Some(def_idx) = matching_def {
            direct_defs.insert(def_idx);
        }
    }
}

#[inline]
fn resolve_const_u32_with_m0(
    src: u8,
    literal: Option<u32>,
    state: &OriginState,
) -> Option<u32> {
    if src == 124 {
        state.m0_const
    } else {
        resolve_const_u32(src, literal, &state.origins)
    }
}

#[inline]
fn resolve_src_origin_with_m0(
    src: u8,
    literal: Option<u32>,
    inst_idx: usize,
    state: &OriginState,
) -> SgprOrigin {
    if src == 124 {
        state.m0_const.map_or(SgprOrigin::Unknown, |v| {
            SgprOrigin::ConstImmediate {
                def_inst_idx: inst_idx,
                value: Some(v),
            }
        })
    } else {
        resolve_src_origin_u8(src, literal, inst_idx, &state.origins)
    }
}

/// Uniform dword-masked root-constant CBV byte offset:
/// `(root_const(user_sgpr) & !3) + byte_offset` (`CbvRootIndexOffset { stride: 1 }`, #663 / #2419).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CbvMaskedByteOffset {
    user_sgpr: u32,
    byte_offset: u32,
}

impl CbvMaskedByteOffset {
    #[inline]
    fn add_const_offset(self, delta: i32) -> Option<Self> {
        if delta % 4 != 0 || delta.unsigned_abs() > 0x0100_0000 {
            return None;
        }
        let next = i64::from(self.byte_offset) + i64::from(delta);
        (0..=0x0100_0000).contains(&next).then_some(Self {
            user_sgpr: self.user_sgpr,
            byte_offset: next as u32,
        })
    }
}

/// Compact zero-alloc per-block side-state tracking SGPRs proven to hold
/// `(root_const(user_sgpr) & !3) + byte_offset` (`stride == 1`).
///
/// Kept strictly disjoint from `LaneAuxState` (uniform root constants are NEVER promoted into
/// `LaneIndex`) and from `OriginState::UserTable` (so unmasked pointers and invalid masks such
/// as `-2`, `-3`, or `-8` never falsely emit `stride == 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CbvByteOffsetState {
    present: u128,
    slots: [Option<CbvMaskedByteOffset>; TRACKED_SGPR_COUNT],
}

impl Default for CbvByteOffsetState {
    fn default() -> Self {
        Self {
            present: 0,
            slots: [None; TRACKED_SGPR_COUNT],
        }
    }
}

impl CbvByteOffsetState {
    #[inline]
    fn get(&self, reg: u8) -> Option<CbvMaskedByteOffset> {
        if reg <= MAX_TRACKED_SGPR && ((self.present >> reg) & 1) != 0 {
            self.slots[usize::from(reg)]
        } else {
            None
        }
    }

    #[inline]
    fn set(&mut self, reg: u8, val: Option<CbvMaskedByteOffset>) {
        if reg <= MAX_TRACKED_SGPR {
            self.slots[usize::from(reg)] = val;
            if val.is_some() {
                self.present |= 1u128 << reg;
            } else {
                self.present &= !(1u128 << reg);
            }
        }
    }

    #[inline]
    fn clear(&mut self, reg: u8) {
        if reg <= MAX_TRACKED_SGPR {
            self.slots[usize::from(reg)] = None;
            self.present &= !(1u128 << reg);
        }
    }

    /// Strictly monotonic CFG join paired with `OriginState::origins` (must run BEFORE
    /// `OriginState::join_from` so `SgprOrigin::Unwritten` bottom status is visible).
    fn join_from(
        &mut self,
        dst_origins: &[SgprOrigin; TRACKED_SGPR_COUNT],
        other: &Self,
        src_origins: &[SgprOrigin; TRACKED_SGPR_COUNT],
    ) -> bool {
        let mut mask = self.present | other.present;
        if mask == 0 {
            return false;
        }
        let mut changed = false;
        while mask != 0 {
            let r = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if r >= TRACKED_SGPR_COUNT {
                break;
            }
            let cur = self.slots[r];
            let src = other.slots[r];
            let joined = if matches!(dst_origins[r], SgprOrigin::Unwritten) {
                src
            } else if matches!(src_origins[r], SgprOrigin::Unwritten) {
                cur
            } else if cur == src {
                cur
            } else {
                None
            };
            if joined != cur {
                self.set(r as u8, joined);
                changed = true;
            }
        }
        changed
    }
}

#[inline]
fn mask_dword_aligned_origin(
    src_origin: SgprOrigin,
    src_cbv_off: Option<CbvMaskedByteOffset>,
) -> Option<CbvMaskedByteOffset> {
    if let Some(m) = src_cbv_off {
        return Some(m);
    }
    match src_origin {
        SgprOrigin::UserTable {
            user_sgpr,
            byte_offset,
        } if byte_offset >= 0 && byte_offset % 4 == 0 && byte_offset <= 0x0100_0000 => {
            Some(CbvMaskedByteOffset {
                user_sgpr,
                byte_offset: byte_offset as u32,
            })
        }
        _ => None,
    }
}

#[inline]
fn combine_add_masked_cbv_byte_offset(
    src0_origin: SgprOrigin,
    src0_cbv_off: Option<CbvMaskedByteOffset>,
    src1_origin: SgprOrigin,
    src1_cbv_off: Option<CbvMaskedByteOffset>,
) -> Option<SgprOrigin> {
    let (base_origin, masked) = match (src0_cbv_off, src1_cbv_off) {
        (Some(m), None) => (src1_origin, m),
        (None, Some(m)) => (src0_origin, m),
        _ => return None,
    };
    match base_origin {
        SgprOrigin::TableDesc {
            def_inst_idx,
            user_sgpr,
            table_byte_offset,
            addr_offset,
            ..
        } if table_byte_offset % 32 == 0 => {
            let total = i64::from(addr_offset) + i64::from(masked.byte_offset);
            if (0..=0x0100_0000).contains(&total) && (total as u32) % 4 == 0 {
                Some(SgprOrigin::IndexedCbvPtr {
                    def_inst_idx,
                    cbv: CbvRefSource::Table {
                        user_sgpr,
                        table_byte_offset,
                    },
                    base_byte_offset: total as u32,
                    index_offset: CbvRootIndexOffset {
                        user_sgpr: masked.user_sgpr,
                        stride: 1,
                    },
                })
            } else {
                None
            }
        }
        SgprOrigin::UserTable {
            user_sgpr: base_sgpr,
            byte_offset: base_off,
        } if base_sgpr != masked.user_sgpr => {
            let total = i64::from(base_off) + i64::from(masked.byte_offset);
            if (0..=0x0100_0000).contains(&total) && (total as u32) % 4 == 0 {
                Some(SgprOrigin::IndexedCbvPtr {
                    def_inst_idx: 0,
                    cbv: CbvRefSource::RootDescriptor {
                        user_sgpr: base_sgpr,
                    },
                    base_byte_offset: total as u32,
                    index_offset: CbvRootIndexOffset {
                        user_sgpr: masked.user_sgpr,
                        stride: 1,
                    },
                })
            } else {
                None
            }
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn step_origin_state(
    shader_bytes: &[u8],
    state: &mut OriginState,
    aux: &mut LaneAuxState,
    cbv_byte_off: &mut CbvByteOffsetState,
    cbv2_pool: &mut Cbv2Pool,
    spill_map: &WritelaneSpillMap,
    inst_idx: usize,
    inst: &Rdna2Instruction,
    stage: ShaderStage,
    is_wave32: bool,
    mut collector: Option<&mut AnalysisCollector>,
) {
    if inst.truncated {
        aux.scc_const = None;
        return;
    }
    let incoming_scc_const = aux.scc_const;
    if !inst_preserves_scc(inst) {
        aux.scc_const = None;
    }
    match &inst.detail {
        Rdna2Detail::Sopc {
            op,
            ssrc0,
            ssrc1,
            literal,
        } => {
            state.last_carry_lo_reg = None;
            state.last_scc_bound = {
                let c0 = resolve_const_u32(*ssrc0, *literal, &state.origins);
                let c1 = resolve_const_u32(*ssrc1, *literal, &state.origins);
                let max_cap = u32::from(MAX_BOUNDED_CBV_HEAP_ELEMS);
                if *ssrc0 <= MAX_TRACKED_SGPR
                    && let Some(k) = c1
                {
                    match *op {
                        // s_cmp_eq_i32 / s_cmp_eq_u32: ssrc0 == 0 -> ssrc0 < 1 when scc == 1
                        0x00 | 0x06 if k == 0 => Some((*ssrc0, 1, true)),
                        // s_cmp_lg_i32 / s_cmp_lg_u32: !(ssrc0 != 0) => ssrc0 < 1 when scc == 0
                        0x01 | 0x07 if k == 0 => Some((*ssrc0, 1, false)),
                        // s_cmp_lt_i32 / s_cmp_lt_u32: ssrc0 < K -> in-bounds when scc == 1
                        0x04 | 0x0A if (1..=max_cap).contains(&k) => Some((*ssrc0, k as u8, true)),
                        // s_cmp_le_i32 / s_cmp_le_u32: ssrc0 <= K -> in-bounds when scc == 1
                        0x05 | 0x0B if k < max_cap => Some((*ssrc0, (k + 1) as u8, true)),
                        // s_cmp_gt_i32 / s_cmp_gt_u32: !(ssrc0 > K) => ssrc0 <= K when scc == 0
                        0x02 | 0x08 if k < max_cap => Some((*ssrc0, (k + 1) as u8, false)),
                        // s_cmp_ge_i32 / s_cmp_ge_u32: !(ssrc0 >= K) => ssrc0 < K when scc == 0
                        0x03 | 0x09 if (1..=max_cap).contains(&k) => Some((*ssrc0, k as u8, false)),
                        _ => None,
                    }
                } else if *ssrc1 <= MAX_TRACKED_SGPR
                    && let Some(k) = c0
                {
                    match *op {
                        // s_cmp_eq_i32 / s_cmp_eq_u32: 0 == ssrc1 -> ssrc1 < 1 when scc == 1
                        0x00 | 0x06 if k == 0 => Some((*ssrc1, 1, true)),
                        // s_cmp_lg_i32 / s_cmp_lg_u32: !(0 != ssrc1) => ssrc1 < 1 when scc == 0
                        0x01 | 0x07 if k == 0 => Some((*ssrc1, 1, false)),
                        // s_cmp_gt_i32 / s_cmp_gt_u32: K > ssrc1 => ssrc1 < K when scc == 1
                        0x02 | 0x08 if (1..=max_cap).contains(&k) => Some((*ssrc1, k as u8, true)),
                        // s_cmp_ge_i32 / s_cmp_ge_u32: K >= ssrc1 => ssrc1 <= K when scc == 1
                        0x03 | 0x09 if k < max_cap => Some((*ssrc1, (k + 1) as u8, true)),
                        // s_cmp_lt_i32 / s_cmp_lt_u32: !(K < ssrc1) => ssrc1 <= K when scc == 0
                        0x04 | 0x0A if k < max_cap => Some((*ssrc1, (k + 1) as u8, false)),
                        // s_cmp_le_i32 / s_cmp_le_u32: !(K <= ssrc1) => ssrc1 < K when scc == 0
                        0x05 | 0x0B if (1..=max_cap).contains(&k) => Some((*ssrc1, k as u8, false)),
                        _ => None,
                    }
                } else {
                    None
                }
            };
            taint_sgpr_if_loaded(&mut collector, &state.origins, u16::from(*ssrc0));
            taint_sgpr_if_loaded(&mut collector, &state.origins, u16::from(*ssrc1));
            let (pair0, pair1) = sopc_src_pair_widths(*op);
            if pair0 && *ssrc0 <= MAX_TRACKED_SGPR_PAIR {
                taint_sgpr_if_loaded(&mut collector, &state.origins, u16::from(*ssrc0 + 1));
            }
            if pair1 && *ssrc1 <= MAX_TRACKED_SGPR_PAIR {
                taint_sgpr_if_loaded(&mut collector, &state.origins, u16::from(*ssrc1 + 1));
            }
        }
        Rdna2Detail::Sop1 {
            op,
            sdst,
            ssrc0,
            literal,
        } => {
            // Pure moves/cmovs, relative moves, and PC control ops leave SCC untouched; other SOP1 ops overwrite SCC.
            if !matches!(*op, 0x03..=0x06 | 0x1F..=0x22 | 0x2E..=0x31 | 0x49) {
                state.last_carry_lo_reg = None;
                state.last_scc_bound = None;
            }
            // Snapshot EXEC narrowing state before modifying `exec_narrowed` or `origins`.
            let was_exec_narrowed = state.exec_narrowed;
            let src_was_full_exec =
                *ssrc0 <= MAX_TRACKED_SGPR && state.is_full_exec_save(*ssrc0);
            // Track `exec` mask updates for `s_cbranch_execz` fallthrough bound propagation
            // and `exec_narrowed` tracking.
            if matches!(*op, 0x24 | 0x3C) {
                // s_and_saveexec_b64 / s_and_saveexec_b32: `exec = exec & ssrc0`
                if let Some((mask_reg, idx_sgpr, max_elems)) = state.last_scc_mask_bound
                    && *ssrc0 == mask_reg
                {
                    state.last_exec_bound = Some((idx_sgpr, max_elems));
                }
                state.exec_narrowed = true;
            } else if matches!(*op, 0x25..=0x2B | 0x37..=0x3A | 0x3D..=0x47) {
                state.last_exec_bound = None;
                state.exec_narrowed = true;
            } else if *sdst == 126 && matches!(*op, 0x03 | 0x04) {
                // s_mov_b32/b64 exec, ssrc0
                state.last_exec_bound = match state.last_scc_mask_bound {
                    Some((mask_reg, idx_sgpr, max_elems)) if *ssrc0 == mask_reg => {
                        Some((idx_sgpr, max_elems))
                    }
                    _ => None,
                };
                let full_restore = src_was_full_exec
                    || is_all_ones_exec_src(*ssrc0, *literal, *op == 0x04, state);
                state.exec_narrowed = !full_restore;
            } else if *sdst == 126 || *sdst == 127 {
                state.last_exec_bound = None;
                state.exec_narrowed = true;
            }
            // Pure register copies, relative moves & conditional moves never taint descriptor provenance.
            let is_copy_or_cmov = matches!(*op, 0x03 | 0x04 | 0x05 | 0x06 | 0x2E..=0x31 | 0x49);
            if !is_copy_or_cmov {
                taint_sgpr_if_loaded(&mut collector, &state.origins, u16::from(*ssrc0));
                if sop1_reads_pair(*op) && *ssrc0 <= MAX_TRACKED_SGPR_PAIR {
                    taint_sgpr_if_loaded(&mut collector, &state.origins, u16::from(*ssrc0 + 1));
                }
                if matches!(*op, 0x1B..=0x1E) {
                    taint_sgpr_if_loaded(&mut collector, &state.origins, u16::from(*sdst));
                    if matches!(*op, 0x1C | 0x1E) && *sdst <= MAX_TRACKED_SGPR_PAIR {
                        taint_sgpr_if_loaded(&mut collector, &state.origins, u16::from(*sdst + 1));
                    }
                }
            }
            if *op == 0x21 && stage != ShaderStage::Vertex {
                state.has_seen_shader_call = true;
            }
            let eval_sop1_bitcount_const = |st: &OriginState, op: u8| -> Option<u32> {
                match op {
                    0x0D => resolve_const_u32_with_m0(*ssrc0, *literal, st).map(u32::count_zeros),
                    0x0F => resolve_const_u32_with_m0(*ssrc0, *literal, st).map(u32::count_ones),
                    0x11 => resolve_const_u32_with_m0(*ssrc0, *literal, st)
                        .map(|v| if v == u32::MAX { u32::MAX } else { v.trailing_ones() }),
                    0x13 => resolve_const_u32_with_m0(*ssrc0, *literal, st)
                        .map(|v| if v == 0 { u32::MAX } else { v.trailing_zeros() }),
                    0x15 => resolve_const_u32_with_m0(*ssrc0, *literal, st)
                        .map(|v| if v == 0 { u32::MAX } else { v.leading_zeros() }),
                    0x17 => resolve_const_u32_with_m0(*ssrc0, *literal, st).map(|v| {
                        let x = v ^ (((v as i32) >> 31) as u32);
                        if x == 0 { u32::MAX } else { x.leading_zeros() }
                    }),
                    0x0E | 0x10 | 0x12 | 0x14 | 0x16 | 0x18 => {
                        let (s0_lo, s0_hi) =
                            resolve_src_pair_origins(*ssrc0, *literal, inst_idx, &st.origins);
                        if let (
                            SgprOrigin::ConstImmediate { value: Some(lo), .. },
                            SgprOrigin::ConstImmediate { value: Some(hi), .. },
                        ) = (s0_lo, s0_hi)
                        {
                            let v = (u64::from(hi) << 32) | u64::from(lo);
                            Some(match op {
                                0x0E => v.count_zeros(),
                                0x10 => v.count_ones(),
                                0x12 => if v == u64::MAX { u32::MAX } else { v.trailing_ones() },
                                0x14 => if v == 0 { u32::MAX } else { v.trailing_zeros() },
                                0x16 => if v == 0 { u32::MAX } else { v.leading_zeros() },
                                _ => {
                                    let x = v ^ (((v as i64) >> 63) as u64);
                                    if x == 0 { u32::MAX } else { x.leading_zeros() }
                                }
                            })
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            };
            if *sdst == 124 && !matches!(*op, 0x20 | 0x22 | 0x30 | 0x31 | 0x49) {
                state.m0_const = match *op {
                    0x03 => resolve_const_u32_with_m0(*ssrc0, *literal, state),
                    0x07 => resolve_const_u32_with_m0(*ssrc0, *literal, state).map(|v| !v),
                    0x0B => resolve_const_u32_with_m0(*ssrc0, *literal, state)
                        .map(u32::reverse_bits),
                    0x0D..=0x18 => eval_sop1_bitcount_const(state, *op),
                    0x19 => resolve_const_u32_with_m0(*ssrc0, *literal, state)
                        .map(|v| i32::from(v as i8) as u32),
                    0x1A => resolve_const_u32_with_m0(*ssrc0, *literal, state)
                        .map(|v| i32::from(v as i16) as u32),
                    0x34 => resolve_const_u32_with_m0(*ssrc0, *literal, state)
                        .map(|v| (v as i32).wrapping_abs() as u32),
                    _ => None,
                };
            }
            if *op == 0x49 {
                // s_movrelsd_2_b32: `s[sdst + m0[15:0]] = s[ssrc0 + m0[31:16]]`
                if let Some(m0) = state.m0_const
                    && let Some(dst_reg) = u32::from(*sdst)
                        .checked_add(m0 & 0xFFFF)
                        .and_then(|v| u8::try_from(v).ok())
                    && dst_reg <= MAX_TRACKED_SGPR
                {
                    let (next, src_r, propagated_bound, src_lane, src_cbv_off) = if let Some(src_reg) =
                        u32::from(*ssrc0)
                            .checked_add(m0 >> 16)
                            .and_then(|v| u8::try_from(v).ok())
                        && src_reg <= MAX_TRACKED_SGPR
                    {
                        (
                            resolve_src_origin_u8(src_reg, None, inst_idx, &state.origins),
                            state.sgpr_reason(src_reg),
                            state.sgpr_bound(src_reg),
                            is_lane_derived_sgpr(state, aux, src_reg),
                            cbv_byte_off.get(src_reg),
                        )
                    } else {
                        (
                            SgprOrigin::Unknown,
                            UnresolvedReason::UnsupportedSaluOp,
                            0,
                            false,
                            None,
                        )
                    };
                    state.set_sgpr_origin_with_reason(dst_reg, next, src_r);
                    aux.sync(dst_reg, next, src_lane);
                    cbv_byte_off.set(dst_reg, src_cbv_off);
                    if propagated_bound > 0 {
                        state.set_sgpr_bound(dst_reg, propagated_bound);
                    }
                    clear_pending_xor_if(state, dst_reg);
                }
            } else if matches!(*op, 0x30 | 0x31) {
                // s_movreld_b32 / s_movreld_b64: relative SGPR destination write `s[sdst + m0]`.
                if let Some(m0) = state.m0_const
                    && let Some(dst_base) =
                        u32::from(*sdst).checked_add(m0).and_then(|v| u8::try_from(v).ok())
                {
                    if *op == 0x30 && dst_base <= MAX_TRACKED_SGPR {
                        let next = resolve_src_origin_with_m0(*ssrc0, *literal, inst_idx, state);
                        let src_r = operand_reason(state, *ssrc0);
                        let propagated_bound = operand_u32_bound(state, *ssrc0, *literal);
                        let src_lane = is_lane_derived_sgpr(state, aux, *ssrc0);
                        let src_cbv_off = cbv_byte_off.get(*ssrc0);
                        state.set_sgpr_origin_with_reason(dst_base, next, src_r);
                        aux.sync(dst_base, next, src_lane);
                        cbv_byte_off.set(dst_base, src_cbv_off);
                        if propagated_bound > 0 {
                            state.set_sgpr_bound(dst_base, propagated_bound);
                        }
                        clear_pending_xor_if(state, dst_base);
                    } else if *op == 0x31 && dst_base <= MAX_TRACKED_SGPR_PAIR {
                        let (new_lo, new_hi) =
                            resolve_src_pair_origins(*ssrc0, *literal, inst_idx, &state.origins);
                        let src_lo_r = operand_reason(state, *ssrc0);
                        let src_hi_r = if *ssrc0 <= MAX_TRACKED_SGPR_PAIR {
                            operand_reason(state, ssrc0.saturating_add(1))
                        } else {
                            UnresolvedReason::UnwrittenSgpr
                        };
                        let src_lo_lane = is_lane_derived_sgpr(state, aux, *ssrc0);
                        let src_hi_lane = *ssrc0 <= MAX_TRACKED_SGPR_PAIR
                            && is_lane_derived_sgpr(state, aux, ssrc0.saturating_add(1));
                        let src_lo_cbv_off = cbv_byte_off.get(*ssrc0);
                        let src_hi_cbv_off = if *ssrc0 <= MAX_TRACKED_SGPR_PAIR {
                            cbv_byte_off.get(ssrc0.saturating_add(1))
                        } else {
                            None
                        };
                        state.set_sgpr_origin_with_reason(dst_base, new_lo, src_lo_r);
                        aux.sync(dst_base, new_lo, src_lo_lane);
                        cbv_byte_off.set(dst_base, src_lo_cbv_off);
                        clear_pending_xor_if(state, dst_base);
                        if let Some(hi_reg) = checked_tracked_sgpr_reg(dst_base, 1) {
                            state.set_sgpr_origin_with_reason(hi_reg, new_hi, src_hi_r);
                            aux.sync(hi_reg, new_hi, src_hi_lane);
                            cbv_byte_off.set(hi_reg, src_hi_cbv_off);
                            clear_pending_xor_if(state, hi_reg);
                        }
                    }
                }
            } else if sop1_writes_pair(*op) {
                if *sdst <= MAX_TRACKED_SGPR_PAIR {
                    let prev_lo_orig = state.sgpr_origin(*sdst);
                    let prev_hi_orig = state.sgpr_origin(sdst.saturating_add(1));
                    let prev_lo_lane = is_lane_derived_sgpr(state, aux, *sdst);
                    let prev_hi_lane = is_lane_derived_sgpr(state, aux, sdst.saturating_add(1));
                    let (src_lo_orig, src_hi_orig) = if *op == 0x2F {
                        if let Some(m0) = state.m0_const
                            && let Some(base) =
                                u32::from(*ssrc0).checked_add(m0).and_then(|v| u8::try_from(v).ok())
                            && base <= MAX_TRACKED_SGPR_PAIR
                        {
                            resolve_src_pair_origins(base, None, inst_idx, &state.origins)
                        } else {
                            (SgprOrigin::Unknown, SgprOrigin::Unknown)
                        }
                    } else {
                        resolve_src_pair_origins(*ssrc0, *literal, inst_idx, &state.origins)
                    };
                    let (src_lo_lane, src_hi_lane) = if *op == 0x2F {
                        if let Some(m0) = state.m0_const
                            && let Some(base) =
                                u32::from(*ssrc0).checked_add(m0).and_then(|v| u8::try_from(v).ok())
                            && base <= MAX_TRACKED_SGPR_PAIR
                        {
                            (
                                is_lane_derived_sgpr(state, aux, base),
                                is_lane_derived_sgpr(state, aux, base.saturating_add(1)),
                            )
                        } else {
                            (false, false)
                        }
                    } else {
                        (
                            is_lane_derived_sgpr(state, aux, *ssrc0),
                            *ssrc0 <= MAX_TRACKED_SGPR_PAIR
                                && is_lane_derived_sgpr(state, aux, ssrc0.saturating_add(1)),
                        )
                    };
                    let prev_lo_r = state.sgpr_reason(*sdst);
                    let prev_hi_r = state.sgpr_reason(sdst.saturating_add(1));
                    let src_lo_r = operand_reason(state, *ssrc0);
                    let src_hi_r = if *ssrc0 <= MAX_TRACKED_SGPR_PAIR {
                        operand_reason(state, ssrc0.saturating_add(1))
                    } else {
                        UnresolvedReason::UnwrittenSgpr
                    };
                    let (new_lo, new_hi) = match *op {
                        0x04 => {
                            // s_mov_b64
                            resolve_src_pair_origins(*ssrc0, *literal, inst_idx, &state.origins)
                        }
                        0x2F => {
                            // s_movrels_b64: relative SGPR pair copy `s[ssrc0 + m0 .. +1]`
                            if let Some(m0) = state.m0_const
                                && let Some(base) =
                                    u32::from(*ssrc0).checked_add(m0).and_then(|v| u8::try_from(v).ok())
                                && base <= MAX_TRACKED_SGPR_PAIR
                            {
                                resolve_src_pair_origins(base, None, inst_idx, &state.origins)
                            } else {
                                (SgprOrigin::Unknown, SgprOrigin::Unknown)
                            }
                        }
                        0x06 => {
                            // s_cmov_b64
                            let (src_lo, src_hi) =
                                resolve_src_pair_origins(*ssrc0, *literal, inst_idx, &state.origins);
                            let dst_lo = state.sgpr_origin(*sdst);
                            let dst_hi = state.sgpr_origin(sdst.saturating_add(1));
                            let (da, dda) = match collector.as_deref_mut() {
                                Some(c) => (Some(&mut c.def_aliases), Some(&mut c.divergent_def_aliases)),
                                None => (None, None),
                            };
                            let lo = merge_select_origin(dst_lo, src_lo, inst_idx, da, dda);
                            let (da, dda) = match collector.as_deref_mut() {
                                Some(c) => (Some(&mut c.def_aliases), Some(&mut c.divergent_def_aliases)),
                                None => (None, None),
                            };
                            let hi = merge_select_origin(dst_hi, src_hi, inst_idx, da, dda);
                            (lo, hi)
                        }
                        0x08 => {
                            // s_not_b64
                            let (src_lo, src_hi) =
                                resolve_src_pair_origins(*ssrc0, *literal, inst_idx, &state.origins);
                            match (src_lo, src_hi) {
                                (
                                    SgprOrigin::ConstImmediate { value: lo, .. },
                                    SgprOrigin::ConstImmediate { value: hi, .. },
                                ) => (
                                    SgprOrigin::ConstImmediate {
                                        def_inst_idx: inst_idx,
                                        value: lo.map(|v| !v),
                                    },
                                    SgprOrigin::ConstImmediate {
                                        def_inst_idx: inst_idx,
                                        value: hi.map(|v| !v),
                                    },
                                ),
                                _ => (SgprOrigin::Unknown, SgprOrigin::Unknown),
                            }
                        }
                        0x0C => {
                            // s_brev_b64
                            let (src_lo, src_hi) =
                                resolve_src_pair_origins(*ssrc0, *literal, inst_idx, &state.origins);
                            match (src_lo, src_hi) {
                                (
                                    SgprOrigin::ConstImmediate { value: lo, .. },
                                    SgprOrigin::ConstImmediate { value: hi, .. },
                                ) => {
                                    let rev = lo.zip(hi).map(|(l, h)| {
                                        ((u64::from(h) << 32) | u64::from(l)).reverse_bits()
                                    });
                                    (
                                        SgprOrigin::ConstImmediate {
                                            def_inst_idx: inst_idx,
                                            value: rev.map(|v| v as u32),
                                        },
                                        SgprOrigin::ConstImmediate {
                                            def_inst_idx: inst_idx,
                                            value: rev.map(|v| (v >> 32) as u32),
                                        },
                                    )
                                }
                                _ => (SgprOrigin::Unknown, SgprOrigin::Unknown),
                            }
                        }
                        0x1C | 0x1E => {
                            // s_bitset0_b64 / s_bitset1_b64
                            let dst_lo = state.sgpr_origin(*sdst);
                            let dst_hi = state.sgpr_origin(sdst.saturating_add(1));
                            if let Some(bit) = resolve_const_u32(*ssrc0, *literal, &state.origins) {
                                let b = bit & 63;
                                if b < 32 {
                                    let bit_mask = 1u32 << b;
                                    let lo = if *op == 0x1C {
                                        apply_and_const(dst_lo, !bit_mask, inst_idx)
                                    } else {
                                        apply_or_const(dst_lo, bit_mask, inst_idx)
                                    };
                                    (lo, dst_hi)
                                } else {
                                    let bit_mask = 1u32 << (b - 32);
                                    let hi = if *op == 0x1C {
                                        apply_and_const(dst_hi, !bit_mask, inst_idx)
                                    } else {
                                        apply_or_const(dst_hi, bit_mask, inst_idx)
                                    };
                                    (dst_lo, hi)
                                }
                            } else if let (
                                SgprOrigin::ConstImmediate { .. },
                                SgprOrigin::ConstImmediate { .. },
                            ) = (dst_lo, dst_hi)
                                && is_const_src(*ssrc0, &state.origins)
                            {
                                (
                                    SgprOrigin::ConstImmediate {
                                        def_inst_idx: inst_idx,
                                        value: None,
                                    },
                                    SgprOrigin::ConstImmediate {
                                        def_inst_idx: inst_idx,
                                        value: None,
                                    },
                                )
                            } else {
                                let lo = patched_desc_word_of(dst_lo).map_or(
                                    SgprOrigin::Unknown,
                                    |(def_inst_idx, base)| SgprOrigin::PatchedDescWord {
                                        def_inst_idx,
                                        base,
                                    },
                                );
                                let hi = patched_desc_word_of(dst_hi).map_or(
                                    SgprOrigin::Unknown,
                                    |(def_inst_idx, base)| SgprOrigin::PatchedDescWord {
                                        def_inst_idx,
                                        base,
                                    },
                                );
                                (lo, hi)
                            }
                        }
                        0x1F => {
                            // s_getpc_b64: returns the 64-bit byte address of the next instruction
                            // (`pc + inst.size`, i.e. `pc + 4` per RDNA2 ISA).
                            let pc_next = inst.offset.saturating_add(inst.size) as i32;
                            (
                                SgprOrigin::PcRelative {
                                    byte_offset: pc_next,
                                    is_hi: false,
                                },
                                SgprOrigin::PcRelative {
                                    byte_offset: pc_next,
                                    is_hi: true,
                                },
                            )
                        }
                        0x3B => {
                            // s_bitreplicate_b64_b32: replicate each bit i into bits (2i, 2i+1)
                            if is_const_src(*ssrc0, &state.origins) {
                                let val64 = resolve_const_u32(*ssrc0, *literal, &state.origins)
                                    .map(|v| {
                                        let mut out = 0u64;
                                        for i in 0..32u32 {
                                            if ((v >> i) & 1) != 0 {
                                                out |= 3u64 << (i * 2);
                                            }
                                        }
                                        out
                                    });
                                (
                                    SgprOrigin::ConstImmediate {
                                        def_inst_idx: inst_idx,
                                        value: val64.map(|v| v as u32),
                                    },
                                    SgprOrigin::ConstImmediate {
                                        def_inst_idx: inst_idx,
                                        value: val64.map(|v| (v >> 32) as u32),
                                    },
                                )
                            } else {
                                (SgprOrigin::Unknown, SgprOrigin::Unknown)
                            }
                        }
                        _ => (SgprOrigin::Unknown, SgprOrigin::Unknown),
                    };
                    let (lo_reason, hi_reason) = match *op {
                        0x04 => (src_lo_r, src_hi_r),
                        0x06 => (
                            if matches!(new_lo, SgprOrigin::DivergentDesc { .. }) {
                                UnresolvedReason::CfgJoinConflict
                            } else {
                                join_unresolved_reason(prev_lo_r, src_lo_r)
                            },
                            if matches!(new_hi, SgprOrigin::DivergentDesc { .. }) {
                                UnresolvedReason::CfgJoinConflict
                            } else {
                                join_unresolved_reason(prev_hi_r, src_hi_r)
                            },
                        ),
                        0x21 => (
                            UnresolvedReason::ShaderCallClobber,
                            UnresolvedReason::ShaderCallClobber,
                        ),
                        _ => (
                            salu_unknown_reason(
                                state,
                                *ssrc0,
                                None,
                                UnresolvedReason::UnsupportedSaluOp,
                            ),
                            salu_unknown_reason(
                                state,
                                ssrc0.saturating_add(1),
                                None,
                                UnresolvedReason::UnsupportedSaluOp,
                            ),
                        ),
                    };
                    let (next_lo_cbv_off, next_hi_cbv_off) = match *op {
                        0x04 => (
                            cbv_byte_off.get(*ssrc0),
                            if *ssrc0 <= MAX_TRACKED_SGPR_PAIR {
                                cbv_byte_off.get(ssrc0.saturating_add(1))
                            } else {
                                None
                            },
                        ),
                        0x2F => {
                            if let Some(m0) = state.m0_const
                                && let Some(base) = u32::from(*ssrc0)
                                    .checked_add(m0)
                                    .and_then(|v| u8::try_from(v).ok())
                                && base <= MAX_TRACKED_SGPR_PAIR
                            {
                                (
                                    cbv_byte_off.get(base),
                                    cbv_byte_off.get(base.saturating_add(1)),
                                )
                            } else {
                                (None, None)
                            }
                        }
                        0x06 => {
                            let prev_lo_c = cbv_byte_off.get(*sdst);
                            let prev_hi_c = cbv_byte_off.get(sdst.saturating_add(1));
                            let src_lo_c = cbv_byte_off.get(*ssrc0);
                            let src_hi_c = if *ssrc0 <= MAX_TRACKED_SGPR_PAIR {
                                cbv_byte_off.get(ssrc0.saturating_add(1))
                            } else {
                                None
                            };
                            (
                                if prev_lo_c == src_lo_c { prev_lo_c } else { None },
                                if prev_hi_c == src_hi_c { prev_hi_c } else { None },
                            )
                        }
                        _ => (None, None),
                    };
                    state.set_sgpr_origin_with_reason(*sdst, new_lo, lo_reason);
                    cbv_byte_off.set(*sdst, next_lo_cbv_off);
                    if let Some(hi_reg) = checked_tracked_sgpr_reg(*sdst, 1) {
                        state.set_sgpr_origin_with_reason(hi_reg, new_hi, hi_reason);
                        cbv_byte_off.set(hi_reg, next_hi_cbv_off);
                        clear_pending_xor_if(state, hi_reg);
                    }
                    if (*op == 0x04 && ((*ssrc0 == 126 && !was_exec_narrowed) || src_was_full_exec))
                        || (matches!(*op, 0x24..=0x2B | 0x37..=0x38) && !was_exec_narrowed)
                    {
                        state.set_full_exec_save(*sdst, true);
                    }
                    update_sop1_pair_lane_aux(
                        aux,
                        *op,
                        *sdst,
                        prev_lo_orig,
                        prev_hi_orig,
                        src_lo_orig,
                        src_hi_orig,
                        new_lo,
                        new_hi,
                        prev_lo_lane,
                        prev_hi_lane,
                        src_lo_lane,
                        src_hi_lane,
                    );
                    clear_pending_xor_if(state, *sdst);
                } else if *sdst == MAX_TRACKED_SGPR {
                    let r = if *op == 0x21 {
                        UnresolvedReason::ShaderCallClobber
                    } else {
                        UnresolvedReason::UnsupportedSaluOp
                    };
                    state.set_sgpr_origin_with_reason(MAX_TRACKED_SGPR, SgprOrigin::Unknown, r);
                    aux.clear(MAX_TRACKED_SGPR);
                    cbv_byte_off.clear(MAX_TRACKED_SGPR);
                    clear_pending_xor_if(state, MAX_TRACKED_SGPR);
                }
            } else if !matches!(*op, 0x20 | 0x22) && *sdst <= MAX_TRACKED_SGPR {
                let prev = state.sgpr_origin(*sdst);
                let prev_lane = is_lane_derived_sgpr(state, aux, *sdst);
                let src_origin_for_aux = if *op == 0x2E {
                    if let Some(m0) = state.m0_const
                        && let Some(base) =
                            u32::from(*ssrc0).checked_add(m0).and_then(|v| u8::try_from(v).ok())
                        && base <= MAX_TRACKED_SGPR
                    {
                        resolve_src_origin_u8(base, None, inst_idx, &state.origins)
                    } else {
                        SgprOrigin::Unknown
                    }
                } else {
                    resolve_src_origin_with_m0(*ssrc0, *literal, inst_idx, state)
                };
                let src_lane = if *op == 0x2E {
                    state
                        .m0_const
                        .and_then(|m0| {
                            u32::from(*ssrc0)
                                .checked_add(m0)
                                .and_then(|v| u8::try_from(v).ok())
                        })
                        .is_some_and(|base| is_lane_derived_sgpr(state, aux, base))
                } else {
                    is_lane_derived_sgpr(state, aux, *ssrc0)
                };
                let src_hi_lane = *ssrc0 <= MAX_TRACKED_SGPR_PAIR
                    && is_lane_derived_sgpr(state, aux, ssrc0.saturating_add(1));
                let prev_r = state.sgpr_reason(*sdst);
                let src_r = operand_reason(state, *ssrc0);
                let next = match *op {
                    0x03 => {
                        // s_mov_b32
                        if *ssrc0 == 253
                            && let Some(scc_v) = incoming_scc_const
                        {
                            SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(u32::from(scc_v)),
                            }
                        } else {
                            resolve_src_origin_with_m0(*ssrc0, *literal, inst_idx, state)
                        }
                    }
                    0x2E => {
                        // s_movrels_b32: relative SGPR copy `s[ssrc0 + m0]`
                        if let Some(m0) = state.m0_const
                            && let Some(base) =
                                u32::from(*ssrc0).checked_add(m0).and_then(|v| u8::try_from(v).ok())
                            && base <= MAX_TRACKED_SGPR
                        {
                            resolve_src_origin_u8(base, None, inst_idx, &state.origins)
                        } else {
                            SgprOrigin::Unknown
                        }
                    }
                    0x05 => {
                        // s_cmov_b32
                        let src = resolve_src_origin_with_m0(*ssrc0, *literal, inst_idx, state);
                        let (da, dda) = match collector.as_deref_mut() {
                            Some(c) => (Some(&mut c.def_aliases), Some(&mut c.divergent_def_aliases)),
                            None => (None, None),
                        };
                        merge_select_origin(prev, src, inst_idx, da, dda)
                    }
                    0x07 => {
                        // s_not_b32
                        if let Some(v) = resolve_const_u32(*ssrc0, *literal, &state.origins) {
                            SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(!v),
                            }
                        } else if is_const_src(*ssrc0, &state.origins) {
                            SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: None,
                            }
                        } else {
                            SgprOrigin::Unknown
                        }
                    }
                    0x0B => {
                        // s_brev_b32
                        resolve_const_u32(*ssrc0, *literal, &state.origins).map_or(
                            SgprOrigin::Unknown,
                            |v| SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(v.reverse_bits()),
                            },
                        )
                    }
                    0x0D..=0x18 => {
                        // s_bcnt0/1_i32_b32/b64, s_ff0/1_i32_b32/b64, s_flbit_i32_*
                        if let Some(v) = eval_sop1_bitcount_const(state, *op) {
                            SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(v),
                            }
                        } else {
                            eval_sop1_lane_bitscan(*op, *ssrc0, state, aux)
                                .unwrap_or(SgprOrigin::Unknown)
                        }
                    }
                    0x19 => {
                        // s_sext_i32_i8
                        if let Some(v) = resolve_const_u32(*ssrc0, *literal, &state.origins) {
                            SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(i32::from(v as i8) as u32),
                            }
                        } else {
                            let src = resolve_src_origin_with_m0(*ssrc0, *literal, inst_idx, state);
                            if origin_proven_bitmask(src).is_some_and(|m| m <= 0x7F) {
                                src
                            } else {
                                SgprOrigin::Unknown
                            }
                        }
                    }
                    0x1A => {
                        // s_sext_i32_i16
                        if let Some(v) = resolve_const_u32(*ssrc0, *literal, &state.origins) {
                            SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(i32::from(v as i16) as u32),
                            }
                        } else {
                            let src = resolve_src_origin_with_m0(*ssrc0, *literal, inst_idx, state);
                            if origin_proven_bitmask(src).is_some_and(|m| m <= 0x7FFF) {
                                src
                            } else {
                                SgprOrigin::Unknown
                            }
                        }
                    }
                    0x1B => {
                        // s_bitset0_b32
                        if let Some(bit) = resolve_const_u32(*ssrc0, *literal, &state.origins) {
                            apply_and_const(prev, !(1u32 << (bit & 31)), inst_idx)
                        } else if matches!(prev, SgprOrigin::ConstImmediate { .. })
                            && is_const_src(*ssrc0, &state.origins)
                        {
                            SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: None,
                            }
                        } else if let Some((def_inst_idx, base)) = patched_desc_word_of(prev) {
                            SgprOrigin::PatchedDescWord { def_inst_idx, base }
                        } else {
                            SgprOrigin::Unknown
                        }
                    }
                    0x1D => {
                        // s_bitset1_b32
                        if let Some(bit) = resolve_const_u32(*ssrc0, *literal, &state.origins) {
                            apply_or_const(prev, 1u32 << (bit & 31), inst_idx)
                        } else if matches!(prev, SgprOrigin::ConstImmediate { .. })
                            && is_const_src(*ssrc0, &state.origins)
                        {
                            SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: None,
                            }
                        } else if let Some((def_inst_idx, base)) = patched_desc_word_of(prev) {
                            SgprOrigin::PatchedDescWord { def_inst_idx, base }
                        } else {
                            SgprOrigin::Unknown
                        }
                    }
                    0x34 => {
                        // s_abs_i32
                        if let Some(v) = resolve_const_u32(*ssrc0, *literal, &state.origins) {
                            SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some((v as i32).wrapping_abs() as u32),
                            }
                        } else {
                            let src = resolve_src_origin_with_m0(*ssrc0, *literal, inst_idx, state);
                            if is_proven_non_negative(src) {
                                src
                            } else {
                                SgprOrigin::Unknown
                            }
                        }
                    }
                    _ => SgprOrigin::Unknown,
                };
                let propagated_bound = match *op {
                    0x03 => operand_u32_bound(state, *ssrc0, *literal),
                    0x05 => {
                        let b_prev = operand_u32_bound(state, *sdst, None);
                        let b_src = operand_u32_bound(state, *ssrc0, *literal);
                        if b_prev > 0 && b_src > 0 {
                            b_prev.max(b_src)
                        } else {
                            0
                        }
                    }
                    _ => 0,
                };
                let next_reason = match *op {
                    0x03 => src_r,
                    0x05 => {
                        if matches!(next, SgprOrigin::DivergentDesc { .. }) {
                            UnresolvedReason::CfgJoinConflict
                        } else {
                            join_unresolved_reason(prev_r, src_r)
                        }
                    }
                    0x2E => {
                        if let Some(m0) = state.m0_const
                            && let Some(base) =
                                u32::from(*ssrc0).checked_add(m0).and_then(|v| u8::try_from(v).ok())
                            && base <= MAX_TRACKED_SGPR
                        {
                            state.sgpr_reason(base)
                        } else {
                            UnresolvedReason::UnsupportedSaluOp
                        }
                    }
                    _ => salu_unknown_reason(
                        state,
                        *ssrc0,
                        None,
                        UnresolvedReason::UnsupportedSaluOp,
                    ),
                };
                let next_cbv_off = match *op {
                    0x03 => {
                        if *ssrc0 == 253 && incoming_scc_const.is_some() {
                            None
                        } else {
                            cbv_byte_off.get(*ssrc0)
                        }
                    }
                    0x2E => state
                        .m0_const
                        .and_then(|m0| {
                            u32::from(*ssrc0)
                                .checked_add(m0)
                                .and_then(|v| u8::try_from(v).ok())
                        })
                        .and_then(|base| cbv_byte_off.get(base)),
                    0x05 => {
                        let prev_c = cbv_byte_off.get(*sdst);
                        let src_c = cbv_byte_off.get(*ssrc0);
                        if prev_c == src_c { prev_c } else { None }
                    }
                    _ => None,
                };
                state.set_sgpr_origin_with_reason(*sdst, next, next_reason);
                cbv_byte_off.set(*sdst, next_cbv_off);
                if (*op == 0x03 && ((*ssrc0 == 126 && !was_exec_narrowed) || src_was_full_exec))
                    || (matches!(*op, 0x3C..=0x45) && !was_exec_narrowed)
                {
                    state.set_full_exec_save(*sdst, true);
                }
                update_sop1_u32_lane_aux(
                    aux,
                    *op,
                    *sdst,
                    prev,
                    src_origin_for_aux,
                    next,
                    prev_lane,
                    src_lane,
                    src_hi_lane,
                );
                if propagated_bound > 0 {
                    state.set_sgpr_bound(*sdst, propagated_bound);
                }
                if *op == 0x03
                    && state.last_carry_lo_reg == Some(*ssrc0)
                    && *sdst <= MAX_TRACKED_SGPR_PAIR
                {
                    state.last_carry_lo_reg = Some(*sdst);
                }
                clear_pending_xor_if(state, *sdst);
            }
        }
        Rdna2Detail::Sopk {
            op, sdst, simm16, ..
        } => {
            if *op == 0x16 {
                state.has_seen_shader_call = true;
            }
            if *op == 0x0F && *sdst <= MAX_TRACKED_SGPR_PAIR {
                state.last_carry_lo_reg = Some(*sdst);
                state.last_scc_bound = None;
            } else if matches!(*op, 0x03..=0x0E) {
                state.last_carry_lo_reg = None;
                let max_cap = i32::from(MAX_BOUNDED_CBV_HEAP_ELEMS);
                let simm_i = i32::from(*simm16 as i16);
                let simm_u = i32::from(*simm16);
                state.last_scc_bound = if *sdst <= MAX_TRACKED_SGPR {
                    match *op {
                        // s_cmpk_eq_i32 (0x03) / s_cmpk_eq_u32 (0x09) against 0
                        0x03 if simm_i == 0 => Some((*sdst, 1, true)),
                        0x09 if simm_u == 0 => Some((*sdst, 1, true)),
                        // s_cmpk_lg_i32 (0x04) / s_cmpk_lg_u32 (0x0A) against 0
                        0x04 if simm_i == 0 => Some((*sdst, 1, false)),
                        0x0A if simm_u == 0 => Some((*sdst, 1, false)),
                        // s_cmpk_lt_i32 (0x07) / s_cmpk_lt_u32 (0x0D)
                        0x07 if (1..=max_cap).contains(&simm_i) => {
                            Some((*sdst, simm_i as u8, true))
                        }
                        0x0D if (1..=max_cap).contains(&simm_u) => {
                            Some((*sdst, simm_u as u8, true))
                        }
                        // s_cmpk_le_i32 (0x08) / s_cmpk_le_u32 (0x0E)
                        0x08 if (0..max_cap).contains(&simm_i) => {
                            Some((*sdst, (simm_i + 1) as u8, true))
                        }
                        0x0E if (0..max_cap).contains(&simm_u) => {
                            Some((*sdst, (simm_u + 1) as u8, true))
                        }
                        // s_cmpk_gt_i32 (0x05) / s_cmpk_gt_u32 (0x0B): !(sdst > K) => sdst <= K
                        0x05 if (0..max_cap).contains(&simm_i) => {
                            Some((*sdst, (simm_i + 1) as u8, false))
                        }
                        0x0B if (0..max_cap).contains(&simm_u) => {
                            Some((*sdst, (simm_u + 1) as u8, false))
                        }
                        // s_cmpk_ge_i32 (0x06) / s_cmpk_ge_u32 (0x0C): !(sdst >= K) => sdst < K
                        0x06 if (1..=max_cap).contains(&simm_i) => {
                            Some((*sdst, simm_i as u8, false))
                        }
                        0x0C if (1..=max_cap).contains(&simm_u) => {
                            Some((*sdst, simm_u as u8, false))
                        }
                        _ => None,
                    }
                } else {
                    None
                };
            }
            if matches!(*op, 0x03..=0x0E | 0x10 | 0x12) {
                taint_sgpr_if_loaded(&mut collector, &state.origins, u16::from(*sdst));
            }
            if *sdst == 124 && !matches!(*op, 0x01 | 0x03..=0x0E | 0x12 | 0x13 | 0x15 | 0x17..=0x1A)
            {
                let imm = i32::from(*simm16 as i16) as u32;
                state.m0_const = match *op {
                    0x00 => Some(imm),
                    0x0F => state.m0_const.map(|v| v.wrapping_add(imm)),
                    0x10 => state.m0_const.map(|v| v.wrapping_mul(imm)),
                    _ => None,
                };
            }
            if !matches!(*op, 0x01 | 0x03..=0x0E | 0x12 | 0x13 | 0x15 | 0x17..=0x1A)
                && *sdst <= MAX_TRACKED_SGPR
            {
                let prev_origin = state.sgpr_origin(*sdst);
                let prev_lane = is_lane_derived_sgpr(state, aux, *sdst);
                let prev_bound = state.sgpr_bound(*sdst);
                let prev_r = state.sgpr_reason(*sdst);
                let imm = i32::from(*simm16 as i16);
                let next_sopk = match *op {
                    0x00 => {
                        // s_movk_i32
                        SgprOrigin::ConstImmediate {
                            def_inst_idx: inst_idx,
                            value: Some(imm as u32),
                        }
                    }
                    0x02 => {
                        // s_cmovk_i32
                        let (da, dda) = match collector.as_deref_mut() {
                            Some(c) => (Some(&mut c.def_aliases), Some(&mut c.divergent_def_aliases)),
                            None => (None, None),
                        };
                        merge_select_origin(
                            prev_origin,
                            SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(imm as u32),
                            },
                            inst_idx,
                            da,
                            dda,
                        )
                    }
                    0x0F => {
                        // s_addk_i32
                        if let SgprOrigin::ConstImmediate { value, .. } = prev_origin {
                            SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: value.map(|v| v.wrapping_add(imm as u32)),
                            }
                        } else {
                            let res = apply_const_offset(prev_origin, imm);
                            if matches!(res, SgprOrigin::Unknown) {
                                apply_cbv2_const_offset(prev_origin, imm, cbv2_pool).unwrap_or(res)
                            } else {
                                res
                            }
                        }
                    }
                    0x10 => {
                        // s_mulk_i32
                        if let SgprOrigin::ConstImmediate { value, .. } = prev_origin {
                            SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: value.map(|v| v.wrapping_mul(imm as u32)),
                            }
                        } else {
                            let mut scaled = scale_user_sgpr_by_mul(prev_origin, imm);
                            if matches!(scaled, SgprOrigin::Unknown)
                                && let Some(cbv2) = scale_cbv2_by_mul(prev_origin, imm, cbv2_pool)
                            {
                                scaled = cbv2;
                            }
                            if imm == 4
                                && let Some(bounded) = try_make_bounded_byte_offset(
                                    *sdst,
                                    *sdst,
                                    prev_origin,
                                    scaled,
                                    prev_bound,
                                    0,
                                )
                            {
                                bounded
                            } else {
                                scaled
                            }
                        }
                    }
                    _ => SgprOrigin::Unknown,
                };
                let next_sopk = if matches!(
                    next_sopk,
                    SgprOrigin::BoundedByteOffset {
                        idx_sgpr,
                        base_byte_offset,
                        idx_shifted_by_2: true,
                        ..
                    } if *sdst == idx_sgpr && base_byte_offset != 0
                ) {
                    SgprOrigin::Unknown
                } else {
                    next_sopk
                };
                let next_sopk =
                    promote_sopk_lane_aux(*op, prev_origin, prev_lane, imm, next_sopk);
                let sopk_reason = match *op {
                    0x02 => {
                        if matches!(next_sopk, SgprOrigin::DivergentDesc { .. }) {
                            UnresolvedReason::CfgJoinConflict
                        } else {
                            prev_r
                        }
                    }
                    0x0F | 0x10 => {
                        if prev_r.is_specific() && prev_r != UnresolvedReason::SystemOrUnmappedSgpr
                        {
                            prev_r
                        } else {
                            UnresolvedReason::UnsupportedSaluOp
                        }
                    }
                    0x16 => UnresolvedReason::ShaderCallClobber,
                    _ => UnresolvedReason::UnsupportedSaluOp,
                };
                let next_sopk_cbv_off = match *op {
                    0x0F => cbv_byte_off.get(*sdst).and_then(|m| m.add_const_offset(imm)),
                    _ => None,
                };
                state.set_sgpr_origin_with_reason(*sdst, next_sopk, sopk_reason);
                cbv_byte_off.set(*sdst, next_sopk_cbv_off);
                update_sopk_lane_aux(aux, *op, *sdst, next_sopk, prev_lane);
                clear_pending_xor_if(state, *sdst);
                // s_call_b64 writes the 64-bit return PC into s[sdst:sdst+1].
                if *op == 0x16
                    && let Some(hi_reg) = checked_tracked_sgpr_reg(*sdst, 1)
                {
                    state.set_sgpr_origin_with_reason(
                        hi_reg,
                        SgprOrigin::Unknown,
                        UnresolvedReason::ShaderCallClobber,
                    );
                    aux.clear(hi_reg);
                    cbv_byte_off.clear(hi_reg);
                    clear_pending_xor_if(state, hi_reg);
                }
            }
        }
        Rdna2Detail::Sop2 {
            op,
            sdst,
            ssrc0,
            ssrc1,
            literal,
        } => {
            let prev_scc_bound = state.last_scc_bound;
            if !matches!(*op, 0x0A | 0x0B) {
                state.last_scc_bound = None;
            }
            let (pair0, pair1) = sop2_src_pair_widths(*op);
            // Address arithmetic, selects, and alignment masks on pointers do not taint loaded
            // descriptors (if the result is later consumed by math/compare/VALU, that taints it).
            let is_addr_or_select_op = matches!(
                *op,
                0x00..=0x05
                    | 0x0A
                    | 0x0B
                    | 0x0E
                    | 0x0F
                    | 0x10
                    | 0x11
                    | 0x14
                    | 0x15
                    | 0x2E..=0x31
            );
            let is_ptr_pack_lshr64 = *op == 0x21
                && resolve_const_u32(*ssrc1, *literal, &state.origins)
                    .is_some_and(|sh| (1..=16).contains(&(sh & 63)));
            if !is_addr_or_select_op && !is_ptr_pack_lshr64 {
                taint_sgpr_if_loaded(&mut collector, &state.origins, u16::from(*ssrc0));
                taint_sgpr_if_loaded(&mut collector, &state.origins, u16::from(*ssrc1));
                if pair0 && *ssrc0 <= MAX_TRACKED_SGPR_PAIR {
                    taint_sgpr_if_loaded(&mut collector, &state.origins, u16::from(*ssrc0 + 1));
                }
                if pair1 && *ssrc1 <= MAX_TRACKED_SGPR_PAIR {
                    taint_sgpr_if_loaded(&mut collector, &state.origins, u16::from(*ssrc1 + 1));
                }
            }
            if *sdst == 124 && !pair0 && *op != 0x25 {
                let c0 = resolve_const_u32(*ssrc0, *literal, &state.origins);
                let c1 = resolve_const_u32(*ssrc1, *literal, &state.origins);
                state.m0_const = c0.zip(c1).and_then(|(v0, v1)| match *op {
                    0x00 | 0x02 => Some(v0.wrapping_add(v1)),
                    0x01 | 0x03 => Some(v0.wrapping_sub(v1)),
                    0x0E => Some(v0 & v1),
                    0x10 => Some(v0 | v1),
                    0x12 => Some(v0 ^ v1),
                    0x1E => Some(v0.wrapping_shl(v1 & 31)),
                    0x20 => Some(v0.wrapping_shr(v1 & 31)),
                    0x26 => Some(v0.wrapping_mul(v1)),
                    0x2E..=0x31 => Some(v0.wrapping_shl(u32::from(*op - 0x2D)).wrapping_add(v1)),
                    _ => None,
                });
            }
            if *op == 0x25 && *sdst <= MAX_TRACKED_SGPR_PAIR {
                // s_bfm_b64 writes a 64-bit SGPR pair from two 32-bit operands (frequently
                // used to materialize inline static sampler S# descriptors).
                let (lo_orig, hi_orig) = if is_const_src(*ssrc0, &state.origins)
                    && is_const_src(*ssrc1, &state.origins)
                {
                    let val64 = resolve_const_u32(*ssrc0, *literal, &state.origins)
                        .zip(resolve_const_u32(*ssrc1, *literal, &state.origins))
                        .map(|(w, o)| {
                            let width = w & 63;
                            let off = o & 63;
                            let mask = if width == 0 {
                                0u64
                            } else {
                                (1u64 << width).wrapping_sub(1)
                            };
                            mask.wrapping_shl(off)
                        });
                    (
                        SgprOrigin::ConstImmediate {
                            def_inst_idx: inst_idx,
                            value: val64.map(|v| v as u32),
                        },
                        SgprOrigin::ConstImmediate {
                            def_inst_idx: inst_idx,
                            value: val64.map(|v| (v >> 32) as u32),
                        },
                    )
                } else {
                    (SgprOrigin::Unknown, SgprOrigin::Unknown)
                };
                state.set_sgpr_origin(*sdst, lo_orig);
                aux.clear(*sdst);
                if let Some(hi_reg) = checked_tracked_sgpr_reg(*sdst, 1) {
                    state.set_sgpr_origin(hi_reg, hi_orig);
                    aux.clear(hi_reg);
                    clear_pending_xor_if(state, hi_reg);
                }
                clear_pending_xor_if(state, *sdst);
            } else if pair0 && *sdst <= MAX_TRACKED_SGPR_PAIR {
                let (s0_lo, s0_hi) =
                    resolve_src_pair_origins(*ssrc0, *literal, inst_idx, &state.origins);
                let (s1_lo, s1_hi) = if pair1 {
                    resolve_src_pair_origins(*ssrc1, *literal, inst_idx, &state.origins)
                } else {
                    let s1 = resolve_src_origin_u8(*ssrc1, *literal, inst_idx, &state.origins);
                    (s1, SgprOrigin::Unknown)
                };
                let s0_lo_lane = is_lane_derived_sgpr(state, aux, *ssrc0);
                let s0_hi_lane = *ssrc0 <= MAX_TRACKED_SGPR_PAIR
                    && is_lane_derived_sgpr(state, aux, ssrc0.saturating_add(1));
                let s1_lo_lane = is_lane_derived_sgpr(state, aux, *ssrc1);
                let s1_hi_lane = pair1
                    && *ssrc1 <= MAX_TRACKED_SGPR_PAIR
                    && is_lane_derived_sgpr(state, aux, ssrc1.saturating_add(1));
                let mut next_pending_xor_pair = state.pending_xor_pair;
                if let Some((r, _, _)) = next_pending_xor_pair
                    && (*sdst == r
                        || *sdst == r.saturating_add(1)
                        || sdst.saturating_add(1) == r)
                {
                    next_pending_xor_pair = None;
                }
                let mut next_scc_mask_bound: Option<(u8, u8, u8)> = None;
                let (new_lo, new_hi) = match *op {
                    0x0B => {
                        // s_cselect_b64
                        if let Some((idx_sgpr, max_elems, in_bounds_when_scc1)) = prev_scc_bound {
                            let s0_ones = matches!(
                                (s0_lo, s0_hi),
                                (
                                    SgprOrigin::ConstImmediate { value: Some(u32::MAX), .. },
                                    SgprOrigin::ConstImmediate { value: Some(u32::MAX), .. }
                                )
                            );
                            let s0_zero = is_const_zero(s0_lo) && is_const_zero(s0_hi);
                            let s1_ones = matches!(
                                (s1_lo, s1_hi),
                                (
                                    SgprOrigin::ConstImmediate { value: Some(u32::MAX), .. },
                                    SgprOrigin::ConstImmediate { value: Some(u32::MAX), .. }
                                )
                            );
                            let s1_zero = is_const_zero(s1_lo) && is_const_zero(s1_hi);
                            if (in_bounds_when_scc1 && s0_ones && s1_zero)
                                || (!in_bounds_when_scc1 && s0_zero && s1_ones)
                            {
                                next_scc_mask_bound = Some((*sdst, idx_sgpr, max_elems));
                            }
                        }
                        let (da, dda) = match collector.as_deref_mut() {
                            Some(c) => (Some(&mut c.def_aliases), Some(&mut c.divergent_def_aliases)),
                            None => (None, None),
                        };
                        let lo = merge_select_origin(s0_lo, s1_lo, inst_idx, da, dda);
                        let (da, dda) = match collector.as_deref_mut() {
                            Some(c) => (Some(&mut c.def_aliases), Some(&mut c.divergent_def_aliases)),
                            None => (None, None),
                        };
                        let hi = merge_select_origin(s0_hi, s1_hi, inst_idx, da, dda);
                        (lo, hi)
                    }
                    0x0F => {
                        // s_and_b64
                        if *ssrc0 == *ssrc1 && *ssrc0 <= MAX_TRACKED_SGPR_PAIR {
                            (s0_lo, s0_hi)
                        } else {
                            let lo = match (s0_lo, s1_lo) {
                                (SgprOrigin::ConstImmediate { value: Some(m), .. }, other)
                                | (other, SgprOrigin::ConstImmediate { value: Some(m), .. }) => {
                                    apply_and_const(other, m, inst_idx)
                                }
                                (
                                    SgprOrigin::ConstImmediate { .. },
                                    SgprOrigin::ConstImmediate { .. },
                                ) => SgprOrigin::ConstImmediate {
                                    def_inst_idx: inst_idx,
                                    value: None,
                                },
                                _ => SgprOrigin::Unknown,
                            };
                            let hi = match (s0_hi, s1_hi) {
                                (SgprOrigin::ConstImmediate { value: Some(m), .. }, other)
                                | (other, SgprOrigin::ConstImmediate { value: Some(m), .. }) => {
                                    apply_and_const(other, m, inst_idx)
                                }
                                (
                                    SgprOrigin::ConstImmediate { .. },
                                    SgprOrigin::ConstImmediate { .. },
                                ) => SgprOrigin::ConstImmediate {
                                    def_inst_idx: inst_idx,
                                    value: None,
                                },
                                _ => SgprOrigin::Unknown,
                            };
                            (lo, hi)
                        }
                    }
                    0x11 => {
                        // s_or_b64
                        let or_nonconst = |a: SgprOrigin, b: SgprOrigin| -> SgprOrigin {
                            if let Some((def_inst_idx, base)) =
                                patched_desc_word_of(a).or_else(|| patched_desc_word_of(b))
                            {
                                SgprOrigin::PatchedDescWord { def_inst_idx, base }
                            } else if let SgprOrigin::UserTable { user_sgpr, .. }
                            | SgprOrigin::MaskedUserSgpr { user_sgpr, .. }
                            | SgprOrigin::CbvDword {
                                cbv: CbvRefSource::RootConstants { user_sgpr },
                                byte_offset: 0,
                                bit_offset: 0,
                                ..
                            } = a
                            {
                                SgprOrigin::PatchedDescWord {
                                    def_inst_idx: inst_idx,
                                    base: PatchedDescBase::RootDescriptor { user_sgpr },
                                }
                            } else if let SgprOrigin::UserTable { user_sgpr, .. }
                            | SgprOrigin::MaskedUserSgpr { user_sgpr, .. }
                            | SgprOrigin::CbvDword {
                                cbv: CbvRefSource::RootConstants { user_sgpr },
                                byte_offset: 0,
                                bit_offset: 0,
                                ..
                            } = b
                            {
                                SgprOrigin::PatchedDescWord {
                                    def_inst_idx: inst_idx,
                                    base: PatchedDescBase::RootDescriptor { user_sgpr },
                                }
                            } else if let SgprOrigin::CbvDword {
                                cbv,
                                byte_offset,
                                bit_offset: 0,
                                ..
                            } = a
                                && let Some((user_sgpr, table_byte_offset)) =
                                    cbv_table_slot_offset(cbv, byte_offset)
                            {
                                SgprOrigin::PatchedDescWord {
                                    def_inst_idx: inst_idx,
                                    base: PatchedDescBase::Table {
                                        user_sgpr,
                                        table_byte_offset,
                                    },
                                }
                            } else if let SgprOrigin::CbvDword {
                                cbv,
                                byte_offset,
                                bit_offset: 0,
                                ..
                            } = b
                                && let Some((user_sgpr, table_byte_offset)) =
                                    cbv_table_slot_offset(cbv, byte_offset)
                            {
                                SgprOrigin::PatchedDescWord {
                                    def_inst_idx: inst_idx,
                                    base: PatchedDescBase::Table {
                                        user_sgpr,
                                        table_byte_offset,
                                    },
                                }
                            } else {
                                SgprOrigin::Unknown
                            }
                        };
                        if *ssrc0 == *ssrc1 && *ssrc0 <= MAX_TRACKED_SGPR_PAIR {
                            (s0_lo, s0_hi)
                        } else {
                            let lo = match (s0_lo, s1_lo) {
                                (SgprOrigin::ConstImmediate { value: Some(m), .. }, other)
                                | (other, SgprOrigin::ConstImmediate { value: Some(m), .. }) => {
                                    apply_or_const(other, m, inst_idx)
                                }
                                (
                                    SgprOrigin::ConstImmediate { .. },
                                    SgprOrigin::ConstImmediate { .. },
                                ) => SgprOrigin::ConstImmediate {
                                    def_inst_idx: inst_idx,
                                    value: None,
                                },
                                (a, b) => or_nonconst(a, b),
                            };
                            let hi = match (s0_hi, s1_hi) {
                                (SgprOrigin::ConstImmediate { value: Some(m), .. }, other)
                                | (other, SgprOrigin::ConstImmediate { value: Some(m), .. }) => {
                                    apply_or_const(other, m, inst_idx)
                                }
                                (
                                    SgprOrigin::ConstImmediate { .. },
                                    SgprOrigin::ConstImmediate { .. },
                                ) => SgprOrigin::ConstImmediate {
                                    def_inst_idx: inst_idx,
                                    value: None,
                                },
                                (a, b) => or_nonconst(a, b),
                            };
                            (lo, hi)
                        }
                    }
                    0x15 => {
                        // s_andn2_b64: ssrc0 & !ssrc1
                        if *ssrc0 == *ssrc1 && *ssrc0 <= MAX_TRACKED_SGPR_PAIR {
                            let z = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(0),
                            };
                            (z, z)
                        } else {
                            let lo = match s1_lo {
                                SgprOrigin::ConstImmediate { value: Some(m), .. } => {
                                    apply_and_const(s0_lo, !m, inst_idx)
                                }
                                SgprOrigin::ConstImmediate { .. }
                                    if matches!(s0_lo, SgprOrigin::ConstImmediate { .. }) =>
                                {
                                    SgprOrigin::ConstImmediate {
                                        def_inst_idx: inst_idx,
                                        value: None,
                                    }
                                }
                                _ => SgprOrigin::Unknown,
                            };
                            let hi = match s1_hi {
                                SgprOrigin::ConstImmediate { value: Some(m), .. } => {
                                    apply_and_const(s0_hi, !m, inst_idx)
                                }
                                SgprOrigin::ConstImmediate { .. }
                                    if matches!(s0_hi, SgprOrigin::ConstImmediate { .. }) =>
                                {
                                    SgprOrigin::ConstImmediate {
                                        def_inst_idx: inst_idx,
                                        value: None,
                                    }
                                }
                                _ => SgprOrigin::Unknown,
                            };
                            (lo, hi)
                        }
                    }
                    0x1F => {
                        // s_lshl_b64: 64-bit heap-index shift `(u64(idx) << shift)`.
                        if let Some(raw_sh) = resolve_const_u32(*ssrc1, *literal, &state.origins) {
                            let sh = raw_sh & 63;
                            if sh == 0 {
                                (s0_lo, s0_hi)
                            } else if let (
                                SgprOrigin::ConstImmediate { value: lo_v, .. },
                                SgprOrigin::ConstImmediate { value: hi_v, .. },
                            ) = (s0_lo, s0_hi)
                            {
                                let val64 = lo_v.zip(hi_v).map(|(l, h)| {
                                    ((u64::from(h) << 32) | u64::from(l)).wrapping_shl(sh)
                                });
                                (
                                    SgprOrigin::ConstImmediate {
                                        def_inst_idx: inst_idx,
                                        value: val64.map(|v| v as u32),
                                    },
                                    SgprOrigin::ConstImmediate {
                                        def_inst_idx: inst_idx,
                                        value: val64.map(|v| (v >> 32) as u32),
                                    },
                                )
                            } else if let SgprOrigin::RightShiftedPtr {
                                def_inst_idx: ptr_def,
                                user_sgpr,
                                table_byte_offset,
                                shift: packed_sh,
                                is_hi: false,
                            } = s0_lo
                                && (1..=16).contains(&sh)
                                && u32::from(packed_sh) == sh
                                && (is_const_zero(s0_hi)
                                    || matches!(
                                        s0_hi,
                                        SgprOrigin::RightShiftedPtr {
                                            user_sgpr: u_hi,
                                            table_byte_offset: off_hi,
                                            shift: sh_hi,
                                            is_hi: true,
                                            ..
                                        } if u_hi == user_sgpr
                                            && off_hi == table_byte_offset
                                            && sh_hi == packed_sh
                                    ))
                            {
                                match table_byte_offset {
                                    Some(off) => (
                                        SgprOrigin::TableDesc {
                                            def_inst_idx: ptr_def,
                                            user_sgpr,
                                            table_byte_offset: off,
                                            addr_offset: 0,
                                            cbv_dword: None,
                                        },
                                        SgprOrigin::TableDesc {
                                            def_inst_idx: ptr_def,
                                            user_sgpr,
                                            table_byte_offset: off.saturating_add(4),
                                            addr_offset: 0,
                                            cbv_dword: None,
                                        },
                                    ),
                                    None => (
                                        SgprOrigin::UserTable {
                                            user_sgpr,
                                            byte_offset: 0,
                                        },
                                        SgprOrigin::UserTable {
                                            user_sgpr: user_sgpr.saturating_add(1),
                                            byte_offset: 0,
                                        },
                                    ),
                                }
                            } else if sh < 32 {
                                let mut lo = scale_user_sgpr_by_shift(s0_lo, sh);
                                if matches!(lo, SgprOrigin::Unknown)
                                    && let Some(cbv2) = scale_cbv2_by_shift(s0_lo, sh, cbv2_pool)
                                {
                                    lo = cbv2;
                                }
                                if sh == 2
                                    && *ssrc0 <= MAX_TRACKED_SGPR
                                    && let Some(bounded) = try_make_bounded_byte_offset(
                                        *sdst,
                                        *ssrc0,
                                        s0_lo,
                                        lo,
                                        state.sgpr_bound(*ssrc0),
                                        0,
                                    )
                                {
                                    lo = bounded;
                                }
                                lo = promote_sop2_lshl_b64_lane_aux(s0_lo, s0_lo_lane, sh, lo);
                                (lo, SgprOrigin::Unknown)
                            } else {
                                (SgprOrigin::Unknown, SgprOrigin::Unknown)
                            }
                        } else {
                            (SgprOrigin::Unknown, SgprOrigin::Unknown)
                        }
                    }
                    0x13 | 0x17 | 0x19 | 0x1B | 0x1D => {
                        // 64-bit bitwise ops: s_xor_b64, s_orn2_b64, s_nand_b64, s_nor_b64, s_xnor_b64
                        if *op == 0x13 && *ssrc0 == *ssrc1 && *ssrc0 <= MAX_TRACKED_SGPR_PAIR {
                            let z = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(0),
                            };
                            (z, z)
                        } else if let (
                            SgprOrigin::ConstImmediate { value: lo0, .. },
                            SgprOrigin::ConstImmediate { value: hi0, .. },
                            SgprOrigin::ConstImmediate { value: lo1, .. },
                            SgprOrigin::ConstImmediate { value: hi1, .. },
                        ) = (s0_lo, s0_hi, s1_lo, s1_hi)
                        {
                            let fold32 = |a: u32, b: u32| match *op {
                                0x13 => a ^ b,
                                0x17 => a | !b,
                                0x19 => !(a & b),
                                0x1B => !(a | b),
                                _ => !(a ^ b),
                            };
                            (
                                SgprOrigin::ConstImmediate {
                                    def_inst_idx: inst_idx,
                                    value: lo0.zip(lo1).map(|(a, b)| fold32(a, b)),
                                },
                                SgprOrigin::ConstImmediate {
                                    def_inst_idx: inst_idx,
                                    value: hi0.zip(hi1).map(|(a, b)| fold32(a, b)),
                                },
                            )
                        } else if *op == 0x17
                            && (matches!(s1_lo, SgprOrigin::ConstImmediate { value: Some(_), .. })
                                || matches!(s1_hi, SgprOrigin::ConstImmediate { value: Some(_), .. }))
                        {
                            let lo = match s1_lo {
                                SgprOrigin::ConstImmediate { value: Some(m), .. } => {
                                    apply_or_const(s0_lo, !m, inst_idx)
                                }
                                _ => SgprOrigin::Unknown,
                            };
                            let hi = match s1_hi {
                                SgprOrigin::ConstImmediate { value: Some(m), .. } => {
                                    apply_or_const(s0_hi, !m, inst_idx)
                                }
                                _ => SgprOrigin::Unknown,
                            };
                            (lo, hi)
                        } else if *op == 0x13
                            && state.pending_xor_pair.is_none()
                            && is_const_zero(s1_lo)
                            && is_const_zero(s1_hi)
                        {
                            (s0_lo, s0_hi)
                        } else if *op == 0x13
                            && state.pending_xor_pair.is_none()
                            && is_const_zero(s0_lo)
                            && is_const_zero(s0_hi)
                        {
                            (s1_lo, s1_hi)
                        } else if *op == 0x13
                            && *ssrc0 <= MAX_TRACKED_SGPR_PAIR
                            && *ssrc1 <= MAX_TRACKED_SGPR_PAIR
                            && *ssrc0 != *ssrc1
                        {
                            // Recognize 64-bit 3-XOR in-place SGPR pair swap
                            // (`s_xor_b64 a, a, b; s_xor_b64 b, a, b; s_xor_b64 a, a, b`),
                            // used by the console compiler to reorder 8-SGPR T# descriptors in place.
                            if let Some((xr, pa, pb)) = state.pending_xor_pair {
                                let other_pair = if *ssrc0 == xr {
                                    Some((s1_lo, s1_hi))
                                } else if *ssrc1 == xr {
                                    Some((s0_lo, s0_hi))
                                } else {
                                    None
                                };
                                if let Some(op_pair) = other_pair {
                                    if op_pair == pb {
                                        pa
                                    } else if op_pair == pa {
                                        pb
                                    } else {
                                        (SgprOrigin::Unknown, SgprOrigin::Unknown)
                                    }
                                } else {
                                    (SgprOrigin::Unknown, SgprOrigin::Unknown)
                                }
                            } else if (*sdst == *ssrc0 || *sdst == *ssrc1)
                                && (is_swappable_origin(s0_lo)
                                    || is_swappable_origin(s0_hi)
                                    || is_swappable_origin(s1_lo)
                                    || is_swappable_origin(s1_hi))
                            {
                                next_pending_xor_pair =
                                    Some((*sdst, (s0_lo, s0_hi), (s1_lo, s1_hi)));
                                (SgprOrigin::Unknown, SgprOrigin::Unknown)
                            } else {
                                (SgprOrigin::Unknown, SgprOrigin::Unknown)
                            }
                        } else {
                            (SgprOrigin::Unknown, SgprOrigin::Unknown)
                        }
                    }
                    0x21 | 0x23 | 0x29 | 0x2A => {
                        // s_lshr_b64, s_ashr_i64, s_bfe_u64, s_bfe_i64
                        if let (
                            SgprOrigin::ConstImmediate { value: lo0, .. },
                            SgprOrigin::ConstImmediate { value: hi0, .. },
                            SgprOrigin::ConstImmediate { value: s1_v, .. },
                        ) = (s0_lo, s0_hi, s1_lo)
                        {
                            let val64 = lo0.zip(hi0).zip(s1_v).map(|((l, h), s1)| {
                                let x = (u64::from(h) << 32) | u64::from(l);
                                match *op {
                                    0x21 => x.wrapping_shr(s1 & 63),
                                    0x23 => ((x as i64).wrapping_shr(s1 & 63)) as u64,
                                    0x29 => {
                                        let off = s1 & 63;
                                        let width = (s1 >> 16) & 0x7F;
                                        if width == 0 {
                                            0
                                        } else if width >= 64 {
                                            x.wrapping_shr(off)
                                        } else {
                                            x.wrapping_shr(off) & ((1u64 << width) - 1)
                                        }
                                    }
                                    _ => {
                                        // 0x2A: s_bfe_i64
                                        let off = s1 & 63;
                                        let width = (s1 >> 16) & 0x7F;
                                        if width == 0 {
                                            0
                                        } else if width >= 64 {
                                            ((x as i64).wrapping_shr(off)) as u64
                                        } else {
                                            let sh = 64 - width;
                                            let ext = x.wrapping_shr(off);
                                            (((ext.wrapping_shl(sh)) as i64).wrapping_shr(sh)) as u64
                                        }
                                    }
                                }
                            });
                            (
                                SgprOrigin::ConstImmediate {
                                    def_inst_idx: inst_idx,
                                    value: val64.map(|v| v as u32),
                                },
                                SgprOrigin::ConstImmediate {
                                    def_inst_idx: inst_idx,
                                    value: val64.map(|v| (v >> 32) as u32),
                                },
                            )
                        } else if *op == 0x21
                            && let Some(raw_sh) = resolve_const_u32(*ssrc1, *literal, &state.origins)
                        {
                            let sh = raw_sh & 63;
                            if sh == 0 {
                                (s0_lo, s0_hi)
                            } else if sh == 32 {
                                (
                                    s0_hi,
                                    SgprOrigin::ConstImmediate {
                                        def_inst_idx: inst_idx,
                                        value: Some(0),
                                    },
                                )
                            } else if (1..=16).contains(&sh)
                                && matches!(
                                    s0_lo,
                                    SgprOrigin::TableDesc { addr_offset: 0, .. }
                                        | SgprOrigin::UserTable { byte_offset: 0, .. }
                                )
                            {
                                // Pack 48-bit aligned GPU VA into 32-bit SGPR via `s_lshr_b64 ptr, k`
                                // (`k` in 1..=16, e.g. `k = 8` for 256B-aligned CBV VA).
                                let sh8 = sh as u8;
                                match s0_lo {
                                    SgprOrigin::TableDesc {
                                        def_inst_idx: ptr_def,
                                        user_sgpr,
                                        table_byte_offset,
                                        addr_offset: 0,
                                        ..
                                    } => (
                                        SgprOrigin::RightShiftedPtr {
                                            def_inst_idx: ptr_def,
                                            user_sgpr,
                                            table_byte_offset: Some(table_byte_offset),
                                            shift: sh8,
                                            is_hi: false,
                                        },
                                        SgprOrigin::RightShiftedPtr {
                                            def_inst_idx: ptr_def,
                                            user_sgpr,
                                            table_byte_offset: Some(table_byte_offset),
                                            shift: sh8,
                                            is_hi: true,
                                        },
                                    ),
                                    SgprOrigin::UserTable {
                                        user_sgpr,
                                        byte_offset: 0,
                                    } => (
                                        SgprOrigin::RightShiftedPtr {
                                            def_inst_idx: inst_idx,
                                            user_sgpr,
                                            table_byte_offset: None,
                                            shift: sh8,
                                            is_hi: false,
                                        },
                                        SgprOrigin::RightShiftedPtr {
                                            def_inst_idx: inst_idx,
                                            user_sgpr,
                                            table_byte_offset: None,
                                            shift: sh8,
                                            is_hi: true,
                                        },
                                    ),
                                    _ => (SgprOrigin::Unknown, SgprOrigin::Unknown),
                                }
                            } else if sh < 32 && is_const_zero(s0_hi) {
                                let mut lo = apply_lshr_const(s0_lo, sh, inst_idx);
                                if matches!(lo, SgprOrigin::Unknown)
                                    && let Some(cbv2) =
                                        apply_cbv2_lshr_const(s0_lo, sh, inst_idx, cbv2_pool)
                                {
                                    lo = cbv2;
                                }
                                (
                                    lo,
                                    SgprOrigin::ConstImmediate {
                                        def_inst_idx: inst_idx,
                                        value: Some(0),
                                    },
                                )
                            } else {
                                (SgprOrigin::Unknown, SgprOrigin::Unknown)
                            }
                        } else if *op == 0x29
                            && let Some(param) = resolve_const_u32(*ssrc1, *literal, &state.origins)
                        {
                            let off = param & 63;
                            let width = (param >> 16) & 0x7F;
                            let z = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(0),
                            };
                            if width == 0 {
                                (z, z)
                            } else if off == 32 && width == 32 {
                                (s0_hi, z)
                            } else if is_const_zero(s0_hi) && off < 32 && width <= 32 - off {
                                let p32 = (off & 31) | (width << 16);
                                let mut lo = apply_bfe_u32_const(s0_lo, p32, inst_idx);
                                if matches!(lo, SgprOrigin::Unknown)
                                    && let Some(cbv2) =
                                        apply_cbv2_bfe_u32_const(s0_lo, p32, inst_idx, cbv2_pool)
                                {
                                    lo = cbv2;
                                }
                                (lo, z)
                            } else {
                                (SgprOrigin::Unknown, SgprOrigin::Unknown)
                            }
                        } else {
                            (SgprOrigin::Unknown, SgprOrigin::Unknown)
                        }
                    }
                    _ => (SgprOrigin::Unknown, SgprOrigin::Unknown),
                };
                let lo_reason = if *op == 0x0B && matches!(new_lo, SgprOrigin::DivergentDesc { .. })
                {
                    UnresolvedReason::CfgJoinConflict
                } else {
                    salu_unknown_reason(
                        state,
                        *ssrc0,
                        Some(*ssrc1),
                        UnresolvedReason::UnsupportedSaluOp,
                    )
                };
                let hi_reason = if *op == 0x0B && matches!(new_hi, SgprOrigin::DivergentDesc { .. })
                {
                    UnresolvedReason::CfgJoinConflict
                } else {
                    salu_unknown_reason(
                        state,
                        ssrc0.saturating_add(1),
                        if pair1 {
                            Some(ssrc1.saturating_add(1))
                        } else {
                            None
                        },
                        UnresolvedReason::UnsupportedSaluOp,
                    )
                };
                state.set_sgpr_origin_with_reason(*sdst, new_lo, lo_reason);
                cbv_byte_off.clear(*sdst);
                if let Some(hi_reg) = checked_tracked_sgpr_reg(*sdst, 1) {
                    state.set_sgpr_origin_with_reason(hi_reg, new_hi, hi_reason);
                    cbv_byte_off.clear(hi_reg);
                    clear_pending_xor_if(state, hi_reg);
                }
                update_sop2_pair_lane_aux(
                    aux,
                    *op,
                    *sdst,
                    s0_lo,
                    s0_hi,
                    s1_lo,
                    s1_hi,
                    new_lo,
                    new_hi,
                    s0_lo_lane,
                    s0_hi_lane,
                    s1_lo_lane,
                    s1_hi_lane,
                );
                clear_pending_xor_if(state, *sdst);
                if let Some(mask_b) = next_scc_mask_bound {
                    state.last_scc_mask_bound = Some(mask_b);
                }
                state.pending_xor_pair = next_pending_xor_pair;
                if *op != 0x0B {
                    state.last_carry_lo_reg = None;
                }
            } else if *sdst <= MAX_TRACKED_SGPR {
                let src0_origin = state.sgpr_origin(*ssrc0);
                let src1_origin = state.sgpr_origin(*ssrc1);
                let src0_lane = is_lane_derived_sgpr(state, aux, *ssrc0);
                let src1_lane = is_lane_derived_sgpr(state, aux, *ssrc1);
                let src0_cbv_off = cbv_byte_off.get(*ssrc0);
                let src1_cbv_off = cbv_byte_off.get(*ssrc1);
                let c0 = resolve_const_u32_with_m0(*ssrc0, *literal, state);
                let c1 = resolve_const_u32_with_m0(*ssrc1, *literal, state);
                let mut next_origin = SgprOrigin::Unknown;
                let mut next_cbv_off: Option<CbvMaskedByteOffset> = None;
                let mut next_pending_xor = state.pending_xor;
                let mut next_scc_mask_bound: Option<(u8, u8, u8)> = None;
                if let Some((r, _, _)) = next_pending_xor
                    && r == *sdst
                {
                    next_pending_xor = None;
                }
                let prev_carry_lo = state.last_carry_lo_reg;
                let next_carry_lo = match *op {
                    0x00..=0x03 | 0x2E..=0x31 if *sdst <= MAX_TRACKED_SGPR_PAIR => Some(*sdst),
                    0x0A | 0x26 | 0x32..=0x36 => prev_carry_lo,
                    _ => None,
                };
                match *op {
                    // s_add_u32 / s_add_i32: constant fold, table pointer + offset,
                    // heap base + scaled index, index doubling (`idx + idx`), high-word carry
                    // propagation (`s_add_u32 s_hi, s_hi, src_scc`), or dynamic VA base offset
                    // preserving `PatchedDescWord` strictly for V#/T# recovery.
                    0x00 | 0x02 => {
                        if let (Some(v0), Some(v1)) = (c0, c1) {
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(v0.wrapping_add(v1)),
                            };
                        } else if is_const_src(*ssrc0, &state.origins)
                            && is_const_src(*ssrc1, &state.origins)
                        {
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: None,
                            };
                        } else if is_const_plus_scc_carry_hi(
                            *sdst,
                            *ssrc0,
                            *ssrc1,
                            &state.origins,
                            prev_carry_lo,
                        ) {
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: None,
                            };
                        } else if let Some(imm) = c1 {
                            next_origin = apply_const_offset(src0_origin, imm as i32);
                            if matches!(next_origin, SgprOrigin::Unknown)
                                && let Some(cbv2) =
                                    apply_cbv2_const_offset(src0_origin, imm as i32, cbv2_pool)
                            {
                                next_origin = cbv2;
                            }
                            next_cbv_off =
                                src0_cbv_off.and_then(|m| m.add_const_offset(imm as i32));
                        } else if let Some(imm) = c0 {
                            next_origin = apply_const_offset(src1_origin, imm as i32);
                            if matches!(next_origin, SgprOrigin::Unknown)
                                && let Some(cbv2) =
                                    apply_cbv2_const_offset(src1_origin, imm as i32, cbv2_pool)
                            {
                                next_origin = cbv2;
                            }
                            next_cbv_off =
                                src1_cbv_off.and_then(|m| m.add_const_offset(imm as i32));
                        } else if *ssrc1 == 253
                            && is_valid_carry_hi(*sdst, src0_origin, prev_carry_lo)
                        {
                            next_origin = src0_origin;
                        } else if *ssrc0 == 253
                            && is_valid_carry_hi(*sdst, src1_origin, prev_carry_lo)
                        {
                            next_origin = src1_origin;
                        } else if is_distinct_lane_add_sop2(
                            *ssrc0,
                            *ssrc1,
                            src0_origin,
                            src1_origin,
                        ) {
                            next_origin = SgprOrigin::LaneIndex {
                                max_count: None,
                                window_base: None,
                            };
                        } else if let Some(combined) = combine_add_origins(src0_origin, src1_origin)
                        {
                            next_origin = combined;
                        } else if let Some(cbv2) =
                            combine_cbv2_add(src0_origin, src1_origin, cbv2_pool)
                        {
                            next_origin = cbv2;
                        } else if let Some(indexed) = combine_add_masked_cbv_byte_offset(
                            src0_origin,
                            src0_cbv_off,
                            src1_origin,
                            src1_cbv_off,
                        ) {
                            next_origin = indexed;
                        } else if let Some((def_inst_idx, base)) =
                            patched_desc_word_of(src0_origin)
                                .or_else(|| patched_desc_word_of(src1_origin))
                        {
                            next_origin = SgprOrigin::PatchedDescWord { def_inst_idx, base };
                        } else if let SgprOrigin::UserTable { user_sgpr, .. } = src0_origin {
                            next_origin = SgprOrigin::PatchedDescWord {
                                def_inst_idx: inst_idx,
                                base: PatchedDescBase::RootDescriptor { user_sgpr },
                            };
                        } else if let SgprOrigin::UserTable { user_sgpr, .. } = src1_origin {
                            next_origin = SgprOrigin::PatchedDescWord {
                                def_inst_idx: inst_idx,
                                base: PatchedDescBase::RootDescriptor { user_sgpr },
                            };
                        } else if let Some(lane_sum) =
                            eval_unknown_plus_lane_sop2(src0_origin, src1_origin)
                        {
                            next_origin = lane_sum;
                        }
                    }
                    // s_sub_u32 / s_sub_i32: constant fold, self-sub zero, table pointer - offset,
                    // or dynamic VA base offset preserving `PatchedDescWord`.
                    0x01 | 0x03 => {
                        if let (Some(v0), Some(v1)) = (c0, c1) {
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(v0.wrapping_sub(v1)),
                            };
                        } else if is_const_src(*ssrc0, &state.origins)
                            && is_const_src(*ssrc1, &state.origins)
                        {
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: None,
                            };
                        } else if *ssrc0 == *ssrc1 && *ssrc0 <= MAX_TRACKED_SGPR {
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(0),
                            };
                        } else if let Some(imm) = c1 {
                            let neg = (imm as i32).wrapping_neg();
                            next_origin = apply_const_offset(src0_origin, neg);
                            if matches!(next_origin, SgprOrigin::Unknown)
                                && let Some(cbv2) =
                                    apply_cbv2_const_offset(src0_origin, neg, cbv2_pool)
                            {
                                next_origin = cbv2;
                            }
                            next_cbv_off = src0_cbv_off.and_then(|m| m.add_const_offset(neg));
                        } else if *ssrc1 == 253
                            && is_valid_carry_hi(*sdst, src0_origin, prev_carry_lo)
                        {
                            next_origin = src0_origin;
                        } else if let Some(combined) = combine_sub_origins(src0_origin, src1_origin)
                        {
                            next_origin = combined;
                        } else if let Some((def_inst_idx, base)) =
                            patched_desc_word_of(src0_origin)
                        {
                            next_origin = SgprOrigin::PatchedDescWord { def_inst_idx, base };
                        } else if let SgprOrigin::UserTable { user_sgpr, .. } = src0_origin {
                            next_origin = SgprOrigin::PatchedDescWord {
                                def_inst_idx: inst_idx,
                                base: PatchedDescBase::RootDescriptor { user_sgpr },
                            };
                        }
                    }
                    // s_addc_u32: 64-bit pointer high-word carry propagation (`s_hi + 0/-1/hi + SCC`)
                    // or constant-with-carry (value stays `None` because SCC is dynamic).
                    0x04 => {
                        if is_const_src(*ssrc0, &state.origins)
                            && is_const_src(*ssrc1, &state.origins)
                        {
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: None,
                            };
                        } else if matches!(c1, Some(0) | Some(u32::MAX))
                            && is_valid_carry_hi(*sdst, src0_origin, prev_carry_lo)
                        {
                            next_origin = src0_origin;
                        } else if matches!(c0, Some(0) | Some(u32::MAX))
                            && is_valid_carry_hi(*sdst, src1_origin, prev_carry_lo)
                        {
                            next_origin = src1_origin;
                        } else if matches!(src0_origin, SgprOrigin::PcRelative { is_hi: true, .. })
                            && is_valid_carry_hi(*sdst, src0_origin, prev_carry_lo)
                        {
                            next_origin = src0_origin;
                        } else if matches!(src1_origin, SgprOrigin::PcRelative { is_hi: true, .. })
                            && is_valid_carry_hi(*sdst, src1_origin, prev_carry_lo)
                        {
                            next_origin = src1_origin;
                        } else if is_valid_carry_hi(*sdst, src0_origin, prev_carry_lo) {
                            if let Some((def_inst_idx, base)) = patched_desc_word_of(src0_origin) {
                                next_origin = SgprOrigin::PatchedDescWord { def_inst_idx, base };
                            } else if let SgprOrigin::UserTable { user_sgpr, .. } = src0_origin {
                                next_origin = SgprOrigin::PatchedDescWord {
                                    def_inst_idx: inst_idx,
                                    base: PatchedDescBase::RootDescriptor { user_sgpr },
                                };
                            }
                        } else if is_valid_carry_hi(*sdst, src1_origin, prev_carry_lo) {
                            if let Some((def_inst_idx, base)) = patched_desc_word_of(src1_origin) {
                                next_origin = SgprOrigin::PatchedDescWord { def_inst_idx, base };
                            } else if let SgprOrigin::UserTable { user_sgpr, .. } = src1_origin {
                                next_origin = SgprOrigin::PatchedDescWord {
                                    def_inst_idx: inst_idx,
                                    base: PatchedDescBase::RootDescriptor { user_sgpr },
                                };
                            }
                        }
                    }
                    // s_subb_u32: 64-bit pointer high-word borrow propagation (`s_hi - 0/hi - SCC`)
                    // or constant-with-borrow.
                    0x05 => {
                        if is_const_src(*ssrc0, &state.origins)
                            && is_const_src(*ssrc1, &state.origins)
                        {
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: None,
                            };
                        } else if matches!(c1, Some(0) | Some(u32::MAX))
                            && is_valid_carry_hi(*sdst, src0_origin, prev_carry_lo)
                        {
                            next_origin = src0_origin;
                        } else if is_valid_carry_hi(*sdst, src0_origin, prev_carry_lo) {
                            if let Some((def_inst_idx, base)) = patched_desc_word_of(src0_origin) {
                                next_origin = SgprOrigin::PatchedDescWord { def_inst_idx, base };
                            } else if let SgprOrigin::UserTable { user_sgpr, .. } = src0_origin {
                                next_origin = SgprOrigin::PatchedDescWord {
                                    def_inst_idx: inst_idx,
                                    base: PatchedDescBase::RootDescriptor { user_sgpr },
                                };
                            }
                        }
                    }
                    // s_min_i32 / s_min_u32 / s_max_i32 / s_max_u32
                    0x06..=0x09 => {
                        if let (Some(v0), Some(v1)) = (c0, c1) {
                            let folded = match *op {
                                0x06 => (v0 as i32).min(v1 as i32) as u32,
                                0x07 => v0.min(v1),
                                0x08 => (v0 as i32).max(v1 as i32) as u32,
                                _ => v0.max(v1),
                            };
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(folded),
                            };
                        } else if *ssrc0 == *ssrc1 && *ssrc0 <= MAX_TRACKED_SGPR {
                            next_origin = normalize_read_origin(src0_origin);
                            next_cbv_off = src0_cbv_off;
                        } else if matches!(*op, 0x06 | 0x07) {
                            let signed = *op == 0x06;
                            if let Some(lim) = c1 {
                                next_origin = apply_min_const(src0_origin, lim, signed);
                            } else if let Some(lim) = c0 {
                                next_origin = apply_min_const(src1_origin, lim, signed);
                            }
                        } else if matches!(*op, 0x08 | 0x09) {
                            let signed = *op == 0x08;
                            if let Some(floor) = c1 {
                                next_origin = apply_max_const(src0_origin, floor, signed);
                            } else if let Some(floor) = c0 {
                                next_origin = apply_max_const(src1_origin, floor, signed);
                            }
                        }
                    }
                    // s_cselect_b32
                    0x0A => {
                        if let Some((idx_sgpr, max_elems, in_bounds_when_scc1)) = prev_scc_bound {
                            if (in_bounds_when_scc1 && c0 == Some(u32::MAX) && c1 == Some(0))
                                || (!in_bounds_when_scc1 && c0 == Some(0) && c1 == Some(u32::MAX))
                            {
                                next_scc_mask_bound = Some((*sdst, idx_sgpr, max_elems));
                            }
                        }
                        let s0 = resolve_src_origin_u8(*ssrc0, *literal, inst_idx, &state.origins);
                        let s1 = resolve_src_origin_u8(*ssrc1, *literal, inst_idx, &state.origins);
                        let (da, dda) = match collector.as_deref_mut() {
                            Some(c) => (Some(&mut c.def_aliases), Some(&mut c.divergent_def_aliases)),
                            None => (None, None),
                        };
                        next_origin = merge_select_origin(s0, s1, inst_idx, da, dda);
                        if matches!(
                            next_origin,
                            SgprOrigin::Unknown | SgprOrigin::DivergentDesc { .. }
                        ) && let Some(choice) =
                            try_make_cbv_choice_select(s0, s1, inst_idx, cbv2_pool)
                        {
                            next_origin = choice;
                        }
                        if src0_cbv_off == src1_cbv_off {
                            next_cbv_off = src0_cbv_off;
                        }
                    }
                    // s_and_b32
                    0x0E => {
                        if let (Some(v0), Some(v1)) = (c0, c1) {
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(v0 & v1),
                            };
                        } else if *ssrc0 == *ssrc1 && *ssrc0 <= MAX_TRACKED_SGPR {
                            next_origin = normalize_read_origin(src0_origin);
                            next_cbv_off = src0_cbv_off;
                        } else if let Some(m) = c1 {
                            next_origin = apply_and_const(src0_origin, m, inst_idx);
                            if matches!(next_origin, SgprOrigin::Unknown)
                                && let Some(cbv2) =
                                    apply_cbv2_and_const(src0_origin, m, inst_idx, cbv2_pool)
                            {
                                next_origin = cbv2;
                            }
                            if m == 0xFFFF_FFFC {
                                next_cbv_off = mask_dword_aligned_origin(src0_origin, src0_cbv_off);
                            } else if m == u32::MAX {
                                next_cbv_off = src0_cbv_off;
                            }
                        } else if let Some(m) = c0 {
                            next_origin = apply_and_const(src1_origin, m, inst_idx);
                            if matches!(next_origin, SgprOrigin::Unknown)
                                && let Some(cbv2) =
                                    apply_cbv2_and_const(src1_origin, m, inst_idx, cbv2_pool)
                            {
                                next_origin = cbv2;
                            }
                            if m == 0xFFFF_FFFC {
                                next_cbv_off = mask_dword_aligned_origin(src1_origin, src1_cbv_off);
                            } else if m == u32::MAX {
                                next_cbv_off = src1_cbv_off;
                            }
                        } else if is_const_src(*ssrc0, &state.origins)
                            && is_const_src(*ssrc1, &state.origins)
                        {
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: None,
                            };
                        }
                    }
                    // s_andn2_b32: `ssrc0 & !ssrc1` (e.g. `s_andn2_b32 s12, s8, 3` == `s8 & ~3`).
                    0x14 => {
                        if let (Some(v0), Some(v1)) = (c0, c1) {
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(v0 & !v1),
                            };
                        } else if *ssrc0 == *ssrc1 && *ssrc0 <= MAX_TRACKED_SGPR {
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(0),
                            };
                        } else if let Some(m) = c1 {
                            next_origin = apply_and_const(src0_origin, !m, inst_idx);
                            if matches!(next_origin, SgprOrigin::Unknown)
                                && let Some(cbv2) =
                                    apply_cbv2_and_const(src0_origin, !m, inst_idx, cbv2_pool)
                            {
                                next_origin = cbv2;
                            }
                            if m == 3 {
                                next_cbv_off = mask_dword_aligned_origin(src0_origin, src0_cbv_off);
                            } else if m == 0 {
                                next_cbv_off = src0_cbv_off;
                            }
                        } else if is_const_src(*ssrc0, &state.origins)
                            && is_const_src(*ssrc1, &state.origins)
                        {
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: None,
                            };
                        }
                    }
                    // s_or_b32: constant fold, self-OR copy, `or disjoint` table-offset addition,
                    // or dynamic stride/attribute OR into a V#/T# descriptor word.
                    0x10 => {
                        if let (Some(v0), Some(v1)) = (c0, c1) {
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(v0 | v1),
                            };
                        } else if *ssrc0 == *ssrc1 && *ssrc0 <= MAX_TRACKED_SGPR {
                            next_origin = normalize_read_origin(src0_origin);
                            next_cbv_off = src0_cbv_off;
                        } else if let Some(imm) = c1 {
                            next_origin = apply_or_const(src0_origin, imm, inst_idx);
                            if matches!(next_origin, SgprOrigin::Unknown)
                                && let Some(cbv2) =
                                    apply_cbv2_or_const(src0_origin, imm, cbv2_pool)
                            {
                                next_origin = cbv2;
                            }
                            if imm == 0 {
                                next_cbv_off = src0_cbv_off;
                            }
                        } else if let Some(imm) = c0 {
                            next_origin = apply_or_const(src1_origin, imm, inst_idx);
                            if matches!(next_origin, SgprOrigin::Unknown)
                                && let Some(cbv2) =
                                    apply_cbv2_or_const(src1_origin, imm, cbv2_pool)
                            {
                                next_origin = cbv2;
                            }
                            if imm == 0 {
                                next_cbv_off = src1_cbv_off;
                            }
                        } else if is_const_src(*ssrc0, &state.origins)
                            && is_const_src(*ssrc1, &state.origins)
                        {
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: None,
                            };
                        } else if let Some(combined) =
                            try_combine_disjoint_or_heap(src0_origin, src1_origin)
                        {
                            next_origin = combined;
                        } else if let Some((def_inst_idx, base)) =
                            patched_desc_word_of(src0_origin)
                                .or_else(|| patched_desc_word_of(src1_origin))
                        {
                            next_origin = SgprOrigin::PatchedDescWord { def_inst_idx, base };
                        } else if let SgprOrigin::UserTable { user_sgpr, .. }
                        | SgprOrigin::MaskedUserSgpr { user_sgpr, .. }
                        | SgprOrigin::CbvDword {
                            cbv: CbvRefSource::RootConstants { user_sgpr },
                            byte_offset: 0,
                            bit_offset: 0,
                            ..
                        } = src0_origin
                        {
                            next_origin = SgprOrigin::PatchedDescWord {
                                def_inst_idx: inst_idx,
                                base: PatchedDescBase::RootDescriptor { user_sgpr },
                            };
                        } else if let SgprOrigin::UserTable { user_sgpr, .. }
                        | SgprOrigin::MaskedUserSgpr { user_sgpr, .. }
                        | SgprOrigin::CbvDword {
                            cbv: CbvRefSource::RootConstants { user_sgpr },
                            byte_offset: 0,
                            bit_offset: 0,
                            ..
                        } = src1_origin
                        {
                            next_origin = SgprOrigin::PatchedDescWord {
                                def_inst_idx: inst_idx,
                                base: PatchedDescBase::RootDescriptor { user_sgpr },
                            };
                        } else if let SgprOrigin::CbvDword {
                            cbv,
                            byte_offset,
                            bit_offset: 0,
                            ..
                        } = src0_origin
                            && let Some((user_sgpr, table_byte_offset)) =
                                cbv_table_slot_offset(cbv, byte_offset)
                        {
                            next_origin = SgprOrigin::PatchedDescWord {
                                def_inst_idx: inst_idx,
                                base: PatchedDescBase::Table {
                                    user_sgpr,
                                    table_byte_offset,
                                },
                            };
                        } else if let SgprOrigin::CbvDword {
                            cbv,
                            byte_offset,
                            bit_offset: 0,
                            ..
                        } = src1_origin
                            && let Some((user_sgpr, table_byte_offset)) =
                                cbv_table_slot_offset(cbv, byte_offset)
                        {
                            next_origin = SgprOrigin::PatchedDescWord {
                                def_inst_idx: inst_idx,
                                base: PatchedDescBase::Table {
                                    user_sgpr,
                                    table_byte_offset,
                                },
                            };
                        }
                    }
                    // Other bitwise ops on constants (inline static sampler construction).
                    0x12 | 0x16 | 0x18 | 0x1A | 0x1C => {
                        if let (Some(v0), Some(v1)) = (c0, c1) {
                            let folded = match *op {
                                0x12 => v0 ^ v1,
                                0x16 => v0 | !v1,
                                0x18 => !(v0 & v1),
                                0x1A => !(v0 | v1),
                                _ => !(v0 ^ v1),
                            };
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(folded),
                            };
                        } else if *op == 0x12 && *ssrc0 == *ssrc1 && *ssrc0 <= MAX_TRACKED_SGPR {
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(0),
                            };
                        } else if *op == 0x16
                            && let Some(m) = c1
                        {
                            next_origin = apply_or_const(src0_origin, !m, inst_idx);
                        } else if *op == 0x12 && state.pending_xor.is_none() && c1 == Some(0) {
                            next_origin = normalize_read_origin(src0_origin);
                            next_cbv_off = src0_cbv_off;
                            // Preserve 3-XOR in-place register swap (`a ^= b; b ^= a; a ^= b`)
                            // when one operand happens to be `ConstImmediate(0)` (e.g. inline S#
                            // word 0 from `s_bfm_b64`), so step 3 restores `b` instead of `Unknown`.
                            if *ssrc0 <= MAX_TRACKED_SGPR
                                && *ssrc1 <= MAX_TRACKED_SGPR
                                && *ssrc0 != *ssrc1
                                && (*sdst == *ssrc0 || *sdst == *ssrc1)
                                && (is_swappable_origin(src0_origin)
                                    || is_swappable_origin(src1_origin))
                            {
                                next_pending_xor = Some((*sdst, src0_origin, src1_origin));
                            }
                        } else if *op == 0x12 && state.pending_xor.is_none() && c0 == Some(0) {
                            next_origin = normalize_read_origin(src1_origin);
                            next_cbv_off = src1_cbv_off;
                            if *ssrc0 <= MAX_TRACKED_SGPR
                                && *ssrc1 <= MAX_TRACKED_SGPR
                                && *ssrc0 != *ssrc1
                                && (*sdst == *ssrc0 || *sdst == *ssrc1)
                                && (is_swappable_origin(src0_origin)
                                    || is_swappable_origin(src1_origin))
                            {
                                next_pending_xor = Some((*sdst, src0_origin, src1_origin));
                            }
                        } else if *op == 0x12
                            && *ssrc0 <= MAX_TRACKED_SGPR
                            && *ssrc1 <= MAX_TRACKED_SGPR
                            && *ssrc0 != *ssrc1
                        {
                            // Recognize 3-XOR in-place register swap (`a ^= b; b ^= a; a ^= b`),
                            // used by the console shader compiler to reorder 64-bit root descriptor
                            // SGPR pairs (e.g. `s13 = s11; xor s13,s13,s12; xor s12,s13,s12; xor s13,s13,s12`).
                            if let Some((xr, oa, ob)) = state.pending_xor {
                                let other_orig = if *ssrc0 == xr {
                                    Some(src1_origin)
                                } else if *ssrc1 == xr {
                                    Some(src0_origin)
                                } else {
                                    None
                                };
                                if let Some(oo) = other_orig {
                                    if oo == ob {
                                        next_origin = oa;
                                    } else if oo == oa {
                                        next_origin = ob;
                                    }
                                }
                            } else if (*sdst == *ssrc0 || *sdst == *ssrc1)
                                && (is_swappable_origin(src0_origin)
                                    || is_swappable_origin(src1_origin))
                            {
                                next_pending_xor = Some((*sdst, src0_origin, src1_origin));
                            }
                        } else if is_const_src(*ssrc0, &state.origins)
                            && is_const_src(*ssrc1, &state.origins)
                        {
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: None,
                            };
                        }
                    }
                    // s_lshl_b32: constant fold or scale user SGPR index by `1 << shift`.
                    0x1E => {
                        if let (Some(v0), Some(v1)) = (c0, c1) {
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(v0.wrapping_shl(v1 & 31)),
                            };
                        } else if is_const_src(*ssrc0, &state.origins)
                            && is_const_src(*ssrc1, &state.origins)
                        {
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: None,
                            };
                        } else if let Some(raw_shift) = c1 {
                            let sh = raw_shift & 31;
                            next_origin = scale_user_sgpr_by_shift(src0_origin, sh);
                            if matches!(next_origin, SgprOrigin::Unknown)
                                && let Some(cbv2) = scale_cbv2_by_shift(src0_origin, sh, cbv2_pool)
                            {
                                next_origin = cbv2;
                            }
                            if sh == 2
                                && *ssrc0 <= MAX_TRACKED_SGPR
                                && let Some(bounded) = try_make_bounded_byte_offset(
                                    *sdst,
                                    *ssrc0,
                                    src0_origin,
                                    next_origin,
                                    state.sgpr_bound(*ssrc0),
                                    0,
                                )
                            {
                                next_origin = bounded;
                            }
                        }
                    }
                    // s_lshr_b32: constant fold or bit-extract shift on CBV/root-constant index
                    0x20 => {
                        if let (Some(v0), Some(v1)) = (c0, c1) {
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(v0.wrapping_shr(v1 & 31)),
                            };
                        } else if is_const_src(*ssrc0, &state.origins)
                            && is_const_src(*ssrc1, &state.origins)
                        {
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: None,
                            };
                        } else if let Some(raw_sh) = c1 {
                            let sh = raw_sh & 31;
                            next_origin = apply_lshr_const(src0_origin, sh, inst_idx);
                            if matches!(next_origin, SgprOrigin::Unknown)
                                && let Some(cbv2) =
                                    apply_cbv2_lshr_const(src0_origin, sh, inst_idx, cbv2_pool)
                            {
                                next_origin = cbv2;
                            }
                        }
                    }
                    0x22 => {
                        if let (Some(v0), Some(v1)) = (c0, c1) {
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(((v0 as i32).wrapping_shr(v1 & 31)) as u32),
                            };
                        } else if is_const_src(*ssrc0, &state.origins)
                            && is_const_src(*ssrc1, &state.origins)
                        {
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: None,
                            };
                        } else if let Some(raw_sh) = c1 {
                            next_origin = apply_ashr_const(src0_origin, raw_sh & 31, inst_idx);
                        }
                    }
                    // s_bfm_b32 with constant operands (common in inline static sampler S#).
                    0x24 if is_const_src(*ssrc0, &state.origins)
                        && is_const_src(*ssrc1, &state.origins) =>
                    {
                        let folded = c0.zip(c1).map(|(w, o)| {
                            let width = w & 31;
                            let off = o & 31;
                            let mask = if width == 0 {
                                0u32
                            } else {
                                (1u32 << width).wrapping_sub(1)
                            };
                            mask.wrapping_shl(off)
                        });
                        next_origin = SgprOrigin::ConstImmediate {
                            def_inst_idx: inst_idx,
                            value: folded,
                        };
                    }
                    // s_mul_i32: constant fold or scale user SGPR index by constant stride.
                    0x26 => {
                        if let (Some(v0), Some(v1)) = (c0, c1) {
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(v0.wrapping_mul(v1)),
                            };
                        } else if is_const_src(*ssrc0, &state.origins)
                            && is_const_src(*ssrc1, &state.origins)
                        {
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: None,
                            };
                        } else if let Some(imm) = c1 {
                            next_origin = scale_user_sgpr_by_mul(src0_origin, imm as i32);
                            if matches!(next_origin, SgprOrigin::Unknown)
                                && let Some(cbv2) =
                                    scale_cbv2_by_mul(src0_origin, imm as i32, cbv2_pool)
                            {
                                next_origin = cbv2;
                            }
                            if imm == 4
                                && *ssrc0 <= MAX_TRACKED_SGPR
                                && let Some(bounded) = try_make_bounded_byte_offset(
                                    *sdst,
                                    *ssrc0,
                                    src0_origin,
                                    next_origin,
                                    state.sgpr_bound(*ssrc0),
                                    0,
                                )
                            {
                                next_origin = bounded;
                            }
                        } else if let Some(imm) = c0 {
                            next_origin = scale_user_sgpr_by_mul(src1_origin, imm as i32);
                            if matches!(next_origin, SgprOrigin::Unknown)
                                && let Some(cbv2) =
                                    scale_cbv2_by_mul(src1_origin, imm as i32, cbv2_pool)
                            {
                                next_origin = cbv2;
                            }
                            if imm == 4
                                && *ssrc1 <= MAX_TRACKED_SGPR
                                && let Some(bounded) = try_make_bounded_byte_offset(
                                    *sdst,
                                    *ssrc1,
                                    src1_origin,
                                    next_origin,
                                    state.sgpr_bound(*ssrc1),
                                    0,
                                )
                            {
                                next_origin = bounded;
                            }
                        }
                    }
                    // s_lshl{1,2,3,4}_add_u32: `(ssrc0 << k) + ssrc1`.
                    // Covers both SM 6.6 heap addressing (`(idx << k) + base`), shift-add stride
                    // scaling (`(idx << k) + idx`), and compact table-offset adds (`(imm << k) + base`,
                    // e.g. `s_lshl4_add_u32 s12, 6, s8` for `s8 + 96` or `8, s8` for `s8 + 128`).
                    0x2E..=0x31 => {
                        let shift = u32::from(*op - 0x2D);
                        if let (Some(v0), Some(v1)) = (c0, c1) {
                            next_origin = SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(v0.wrapping_shl(shift).wrapping_add(v1)),
                            };
                        } else if let Some(v0) = c0 {
                            let delta = (v0 as i32).wrapping_shl(shift);
                            next_origin = apply_const_offset(src1_origin, delta);
                            if matches!(next_origin, SgprOrigin::Unknown)
                                && let Some(cbv2) =
                                    apply_cbv2_const_offset(src1_origin, delta, cbv2_pool)
                            {
                                next_origin = cbv2;
                            }
                            next_cbv_off = src1_cbv_off.and_then(|m| m.add_const_offset(delta));
                        } else {
                            let scaled = scale_user_sgpr_by_shift(src0_origin, shift);
                            if let SgprOrigin::ScaledLaneIndex(h) = scaled
                                && h.slot_byte_offset == 0
                                && *ssrc0 == *ssrc1
                                && *ssrc0 <= MAX_TRACKED_SGPR
                                && matches!(src0_origin, SgprOrigin::LaneIndex { .. })
                            {
                                let stride = (1u32 << shift).saturating_add(1);
                                next_origin = SgprOrigin::ScaledLaneIndex(HeapOffset::new(
                                    LaneIndexedHeapSource {
                                        shift: 0,
                                        stride,
                                        ..h.origin
                                    },
                                ));
                            } else if let Some(imm) = c1
                                && matches!(
                                    scaled,
                                    SgprOrigin::ScaledUserSgpr { .. }
                                        | SgprOrigin::ScaledCbvDword(_)
                                        | SgprOrigin::ScaledLaneIndex(_)
                                        | SgprOrigin::BoundedScaledCbvDword { .. }
                                )
                                && !matches!(
                                    apply_const_offset(scaled, imm as i32),
                                    SgprOrigin::Unknown
                                )
                            {
                                next_origin = apply_const_offset(scaled, imm as i32);
                            } else if let Some(combined) = combine_add_origins(scaled, src1_origin)
                            {
                                next_origin = combined;
                            } else if let Some(cbv2) = combine_cbv2_shift_add(
                                src0_origin,
                                src1_origin,
                                shift,
                                c1,
                                cbv2_pool,
                            ) {
                                next_origin = cbv2;
                            } else if shift == 2
                                && *ssrc0 <= MAX_TRACKED_SGPR
                                && let Some(base) = c1
                                && let Some(bounded) = try_make_bounded_byte_offset(
                                    *sdst,
                                    *ssrc0,
                                    src0_origin,
                                    SgprOrigin::Unknown,
                                    state.sgpr_bound(*ssrc0),
                                    base,
                                )
                            {
                                next_origin = bounded;
                            } else if let Some((def_inst_idx, base)) =
                                patched_desc_word_of(src1_origin)
                            {
                                next_origin = SgprOrigin::PatchedDescWord { def_inst_idx, base };
                            } else if let SgprOrigin::UserTable { user_sgpr, .. } = src1_origin {
                                next_origin = SgprOrigin::PatchedDescWord {
                                    def_inst_idx: inst_idx,
                                    base: PatchedDescBase::RootDescriptor { user_sgpr },
                                };
                            }
                        }
                    }
                    // s_bfe_u32 / s_bfe_i32 on CBV / root-constant heap index (packed bitfields, #1383).
                    0x27 if !is_const_src(*ssrc0, &state.origins) && c1.is_some() => {
                        if let Some(param) = c1 {
                            next_origin = apply_bfe_u32_const(src0_origin, param, inst_idx);
                            if matches!(next_origin, SgprOrigin::Unknown)
                                && let Some(cbv2) =
                                    apply_cbv2_bfe_u32_const(src0_origin, param, inst_idx, cbv2_pool)
                            {
                                next_origin = cbv2;
                            }
                        }
                    }
                    0x28 if !is_const_src(*ssrc0, &state.origins) && c1.is_some() => {
                        if let Some(param) = c1 {
                            next_origin = apply_bfe_i32_const(src0_origin, param, inst_idx);
                        }
                    }
                    // Bitfield extract / pack / absdiff / mul_hi on constants (inline S# sampler).
                    0x27 | 0x28 | 0x2C | 0x32..=0x36
                        if is_const_src(*ssrc0, &state.origins)
                            && is_const_src(*ssrc1, &state.origins) =>
                    {
                        let folded = c0.zip(c1).map(|(v0, v1)| match *op {
                            0x27 => {
                                // s_bfe_u32: offset = s1[4:0], width = s1[22:16]
                                let off = v1 & 31;
                                let width = (v1 >> 16) & 0x7F;
                                if width == 0 {
                                    0
                                } else if width >= 32 {
                                    v0.wrapping_shr(off)
                                } else {
                                    v0.wrapping_shr(off) & ((1u32 << width) - 1)
                                }
                            }
                            0x28 => {
                                // s_bfe_i32: signed bitfield extract
                                let off = v1 & 31;
                                let width = (v1 >> 16) & 0x7F;
                                if width == 0 {
                                    0
                                } else if width >= 32 {
                                    ((v0 as i32).wrapping_shr(off)) as u32
                                } else {
                                    let sh = 32 - width;
                                    let ext = v0.wrapping_shr(off);
                                    (((ext.wrapping_shl(sh)) as i32).wrapping_shr(sh)) as u32
                                }
                            }
                            0x2C => {
                                // s_absdiff_i32
                                (v0 as i32).wrapping_sub(v1 as i32).wrapping_abs() as u32
                            }
                            0x32 => {
                                // s_pack_ll_b32_b16: (v0[15:0]) | (v1[15:0] << 16)
                                (v0 & 0x0000_FFFF) | ((v1 & 0x0000_FFFF) << 16)
                            }
                            0x33 => {
                                // s_pack_lh_b32_b16: (v0[15:0]) | (v1[31:16] << 16)
                                (v0 & 0x0000_FFFF) | (v1 & 0xFFFF_0000)
                            }
                            0x34 => {
                                // s_pack_hh_b32_b16: (v0[31:16]) | (v1[31:16] << 16)
                                (v0 >> 16) | (v1 & 0xFFFF_0000)
                            }
                            0x35 => {
                                // s_mul_hi_u32
                                ((u64::from(v0) * u64::from(v1)) >> 32) as u32
                            }
                            _ => {
                                // 0x36: s_mul_hi_i32
                                ((i64::from(v0 as i32) * i64::from(v1 as i32)) >> 32) as u32
                            }
                        });
                        next_origin = SgprOrigin::ConstImmediate {
                            def_inst_idx: inst_idx,
                            value: folded,
                        };
                    }
                    // Non-constant `s_pack_ll/lh/hh_b32_b16`:
                    //   - Zero upper half acts as `& 0xFFFF` / `>> 16` (bindless index extraction).
                    //   - Non-zero upper half on `s_pack_ll/lh_b32_b16` is GFX10.3's single-op V#
                    //     word-1 stride/attribute pack `(base_hi[15:0] | (stride << 16))`, which
                    //     preserves `PatchedDescWord` strictly for V# recovery.
                    0x32 => {
                        if c1.is_some_and(|v| (v & 0x0000_FFFF) == 0) {
                            next_origin = apply_and_const(src0_origin, 0x0000_FFFF, inst_idx);
                            if matches!(next_origin, SgprOrigin::Unknown)
                                && let Some(cbv2) = apply_cbv2_and_const(
                                    src0_origin,
                                    0x0000_FFFF,
                                    inst_idx,
                                    cbv2_pool,
                                )
                            {
                                next_origin = cbv2;
                            }
                        } else if matches!(src0_origin, SgprOrigin::PcRelative { is_hi: true, .. })
                        {
                            next_origin = src0_origin;
                        } else if let Some((def_inst_idx, base)) =
                            patched_desc_word_of(src0_origin)
                        {
                            next_origin = SgprOrigin::PatchedDescWord { def_inst_idx, base };
                        } else if let SgprOrigin::UserTable { user_sgpr, .. }
                        | SgprOrigin::MaskedUserSgpr { user_sgpr, .. }
                        | SgprOrigin::CbvDword {
                            cbv: CbvRefSource::RootConstants { user_sgpr },
                            byte_offset: 0,
                            bit_offset: 0,
                            ..
                        } = src0_origin
                        {
                            next_origin = SgprOrigin::PatchedDescWord {
                                def_inst_idx: inst_idx,
                                base: PatchedDescBase::RootDescriptor { user_sgpr },
                            };
                        } else if let SgprOrigin::CbvDword {
                            cbv,
                            byte_offset,
                            bit_offset: 0,
                            ..
                        } = src0_origin
                            && let Some((user_sgpr, table_byte_offset)) =
                                cbv_table_slot_offset(cbv, byte_offset)
                        {
                            next_origin = SgprOrigin::PatchedDescWord {
                                def_inst_idx: inst_idx,
                                base: PatchedDescBase::Table {
                                    user_sgpr,
                                    table_byte_offset,
                                },
                            };
                        }
                    }
                    0x33 => {
                        if c1.is_some_and(|v| (v & 0xFFFF_0000) == 0) {
                            next_origin = apply_and_const(src0_origin, 0x0000_FFFF, inst_idx);
                            if matches!(next_origin, SgprOrigin::Unknown)
                                && let Some(cbv2) = apply_cbv2_and_const(
                                    src0_origin,
                                    0x0000_FFFF,
                                    inst_idx,
                                    cbv2_pool,
                                )
                            {
                                next_origin = cbv2;
                            }
                        } else if matches!(src0_origin, SgprOrigin::PcRelative { is_hi: true, .. })
                        {
                            next_origin = src0_origin;
                        } else if let Some((def_inst_idx, base)) =
                            patched_desc_word_of(src0_origin)
                        {
                            next_origin = SgprOrigin::PatchedDescWord { def_inst_idx, base };
                        } else if let SgprOrigin::UserTable { user_sgpr, .. }
                        | SgprOrigin::MaskedUserSgpr { user_sgpr, .. }
                        | SgprOrigin::CbvDword {
                            cbv: CbvRefSource::RootConstants { user_sgpr },
                            byte_offset: 0,
                            bit_offset: 0,
                            ..
                        } = src0_origin
                        {
                            next_origin = SgprOrigin::PatchedDescWord {
                                def_inst_idx: inst_idx,
                                base: PatchedDescBase::RootDescriptor { user_sgpr },
                            };
                        } else if let SgprOrigin::CbvDword {
                            cbv,
                            byte_offset,
                            bit_offset: 0,
                            ..
                        } = src0_origin
                            && let Some((user_sgpr, table_byte_offset)) =
                                cbv_table_slot_offset(cbv, byte_offset)
                        {
                            next_origin = SgprOrigin::PatchedDescWord {
                                def_inst_idx: inst_idx,
                                base: PatchedDescBase::Table {
                                    user_sgpr,
                                    table_byte_offset,
                                },
                            };
                        }
                    }
                    0x34 => {
                        if c1.is_some_and(|v| (v & 0xFFFF_0000) == 0) {
                            next_origin = apply_lshr_const(src0_origin, 16, inst_idx);
                            if matches!(next_origin, SgprOrigin::Unknown)
                                && let Some(cbv2) =
                                    apply_cbv2_lshr_const(src0_origin, 16, inst_idx, cbv2_pool)
                            {
                                next_origin = cbv2;
                            }
                        } else if let Some((def_inst_idx, base)) =
                            patched_desc_word_of(src0_origin)
                        {
                            next_origin = SgprOrigin::PatchedDescWord { def_inst_idx, base };
                        }
                    }
                    _ => {}
                }
                next_origin = promote_sop2_u32_lane_aux(
                    *op,
                    *ssrc0,
                    *ssrc1,
                    src0_origin,
                    src1_origin,
                    src0_lane,
                    src1_lane,
                    c0,
                    c1,
                    next_origin,
                    inst_idx,
                );
                let max_cap_u32 = u32::from(MAX_BOUNDED_CBV_HEAP_ELEMS);
                let b0 = operand_u32_bound(state, *ssrc0, *literal);
                let b1 = operand_u32_bound(state, *ssrc1, *literal);
                let next_bound: u8 = match *op {
                    // s_min_u32 / s_and_b32: unsigned result is <= both operands.
                    0x07 | 0x0E => tighten_bound(b0, b1),
                    // s_min_i32: preserve on self-min; tighten when one side already has a
                    // non-negative bound and the other is a small non-negative constant.
                    0x06 => {
                        if *ssrc0 == *ssrc1 && *ssrc0 <= MAX_TRACKED_SGPR {
                            state.sgpr_bound(*ssrc0)
                        } else if b0 > 0
                            && let Some(k) = c1
                            && (k as i32) >= 0
                            && k < max_cap_u32
                        {
                            tighten_bound(b0, (k + 1) as u8)
                        } else if b1 > 0
                            && let Some(k) = c0
                            && (k as i32) >= 0
                            && k < max_cap_u32
                        {
                            tighten_bound(b1, (k + 1) as u8)
                        } else {
                            0
                        }
                    }
                    // s_bfe_u32: unsigned bitfield extract of width 1..=3 => < (1 << width).
                    0x27 => {
                        if let Some(param) = c1 {
                            let off = param & 31;
                            let width = (param >> 16) & 0x7F;
                            if (1..=3).contains(&width) {
                                let bfe_b = 1u8 << width;
                                if off == 0 {
                                    tighten_bound(b0, bfe_b)
                                } else {
                                    bfe_b
                                }
                            } else {
                                0
                            }
                        } else {
                            0
                        }
                    }
                    // s_cselect_b32: bounded when both arms have known upper bounds.
                    0x0A => {
                        if b0 > 0 && b1 > 0 {
                            b0.max(b1)
                        } else {
                            0
                        }
                    }
                    // s_max_i32 / s_max_u32 with 0 preserves an existing non-negative upper bound.
                    0x08 | 0x09 => {
                        if *ssrc0 == *ssrc1 && *ssrc0 <= MAX_TRACKED_SGPR {
                            state.sgpr_bound(*ssrc0)
                        } else if c1 == Some(0) {
                            b0
                        } else if c0 == Some(0) {
                            b1
                        } else {
                            0
                        }
                    }
                    // Self-identity preserves an existing bound.
                    0x10 if *ssrc0 == *ssrc1 && *ssrc0 <= MAX_TRACKED_SGPR => {
                        state.sgpr_bound(*ssrc0)
                    }
                    _ => 0,
                };
                let sop2_reason = if *op == 0x0A
                    && matches!(next_origin, SgprOrigin::DivergentDesc { .. })
                {
                    UnresolvedReason::CfgJoinConflict
                } else if matches!(*op, 0x00..=0x03 | 0x2E..=0x31)
                    && matches!(next_origin, SgprOrigin::Unknown)
                    && (is_known_descriptor_or_table(src0_origin)
                        || is_known_descriptor_or_table(src1_origin))
                {
                    salu_unknown_reason(
                        state,
                        *ssrc0,
                        Some(*ssrc1),
                        UnresolvedReason::DynamicOffsetUnbounded,
                    )
                } else {
                    salu_unknown_reason(
                        state,
                        *ssrc0,
                        Some(*ssrc1),
                        UnresolvedReason::UnsupportedSaluOp,
                    )
                };
                if matches!(
                    next_origin,
                    SgprOrigin::BoundedByteOffset {
                        idx_sgpr,
                        base_byte_offset,
                        idx_shifted_by_2: true,
                        ..
                    } if *sdst == idx_sgpr && base_byte_offset != 0
                ) {
                    next_origin = SgprOrigin::Unknown;
                }
                state.set_sgpr_origin_with_reason(*sdst, next_origin, sop2_reason);
                cbv_byte_off.set(*sdst, next_cbv_off);
                update_sop2_u32_lane_aux(
                    aux,
                    *op,
                    *sdst,
                    *ssrc0,
                    *ssrc1,
                    src0_origin,
                    src1_origin,
                    next_origin,
                    src0_lane,
                    src1_lane,
                );
                if next_bound > 0 {
                    state.set_sgpr_bound(*sdst, next_bound);
                }
                if let Some(mask_b) = next_scc_mask_bound {
                    state.last_scc_mask_bound = Some(mask_b);
                }
                clear_pending_xor_if(state, *sdst);
                state.pending_xor = next_pending_xor;
                state.last_carry_lo_reg = next_carry_lo;
            } else {
                if *sdst == 126 && matches!(*op, 0x0E | 0x0F) {
                    if let Some((mask_reg, idx_sgpr, max_elems)) = state.last_scc_mask_bound
                        && (*ssrc0 == mask_reg || *ssrc1 == mask_reg)
                    {
                        state.last_exec_bound = Some((idx_sgpr, max_elems));
                    } else if *ssrc0 != 126 && *ssrc1 != 126 {
                        state.last_exec_bound = None;
                    }
                    state.exec_narrowed = true;
                } else if *sdst == 126 && matches!(*op, 0x10 | 0x11) {
                    // s_or_b32/b64 exec, ssrc0, ssrc1
                    state.last_exec_bound = None;
                    let is_64 = *op == 0x11;
                    let full_restore = (*ssrc0 <= MAX_TRACKED_SGPR && state.is_full_exec_save(*ssrc0))
                        || (*ssrc1 <= MAX_TRACKED_SGPR && state.is_full_exec_save(*ssrc1))
                        || is_all_ones_exec_src(*ssrc0, *literal, is_64, state)
                        || is_all_ones_exec_src(*ssrc1, *literal, is_64, state);
                    state.exec_narrowed = !full_restore;
                } else if *sdst == 126 || *sdst == 127 {
                    state.last_exec_bound = None;
                    state.exec_narrowed = true;
                }
                if !matches!(*op, 0x0A | 0x0B | 0x26 | 0x32..=0x36) {
                    state.last_carry_lo_reg = None;
                }
            }
        }
        Rdna2Detail::Smem {
            op,
            sdata,
            sbase,
            soffset,
            offset,
            ..
        } => {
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
                                _ => soffset_cbv_byte_offset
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
                                    super::origin_analysis_cbv2::Cbv2LaneHeapEntry {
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
        }
        Rdna2Detail::Vop1 {
            op,
            vdst,
            src0,
            literal,
        } => {
            if !matches!(op, 0x00 | 0x1B | 0x41) {
                match *op {
                    0x01 => {
                        // v_mov_b32: preserve uniform SGPR/VGPR origin (joining with prior origin
                        // when `state.exec_narrowed` is set so predicated writes never clobber
                        // per-lane VGPRs with ConstImmediate).
                        apply_v_mov_b32(
                            state,
                            aux,
                            spill_map,
                            *vdst,
                            *src0,
                            *literal,
                            inst_idx,
                            &mut collector,
                        );
                    }
                    0x02 => {
                        // v_readfirstlane_b32 sdst, src0: restore lane 0 / uniform VGPR spill, or
                        // tag a genuine per-lane VGPR as a `LaneIndex` candidate (#482 / #1394).
                        let sd = *vdst & 0x7F;
                        if sd <= MAX_TRACKED_SGPR {
                            let restored = resolve_readfirstlane_origin(state, *src0);
                            let spilled_lane = aux.resolve_v_readfirstlane(spill_map, *src0);
                            state.set_sgpr_origin_with_reason(
                                sd,
                                restored,
                                UnresolvedReason::VgprSpillUntracked,
                            );
                            aux.sync(sd, restored, spilled_lane);
                            cbv_byte_off.clear(sd);
                            clear_pending_xor_if(state, sd);
                        }
                    }
                    0x65 => {
                        // v_swap_b32 vdst, vsrc0: preserve & swap both uniform and per-lane origins.
                        apply_v_swap_b32(state, aux, spill_map, *vdst, *src0, &mut collector);
                    }
                    _ => {
                        taint_sgpr_if_loaded(&mut collector, &state.origins, *src0);
                        clear_vgpr_origins(state, *vdst);
                        aux.clear_vgpr(spill_map, *vdst);
                    }
                }
            }
        }
        Rdna2Detail::Vopc {
            op,
            vsrc1,
            src0,
            literal,
        } => {
            if !is_waterfall_desc_cmp(state, u16::from(*op), *src0, 256 + u16::from(*vsrc1)) {
                taint_sgpr_if_loaded(&mut collector, &state.origins, *src0);
            }
            if (*op & 0x10) != 0 {
                // v_cmpx_* updates EXEC directly, narrowing active lanes.
                state.exec_narrowed = true;
            } else {
                // GFX10.3 `VOP_SDWAB` (`src0 == 0xF9`, `w1[15] == 1`) writes `sdst = w1[14:8]`
                // instead of `vcc`; standard VOPC writes `vcc` (`106` in Wave32, `106..=107` Wave64).
                let dst = vopc_sdwab_sdst(*op, *src0, *literal).unwrap_or(106);
                if dst == 126 || dst == 127 {
                    state.exec_narrowed = true;
                } else if dst <= MAX_TRACKED_SGPR {
                    state.set_sgpr_origin(dst, SgprOrigin::Unknown);
                    aux.clear(dst);
                    cbv_byte_off.clear(dst);
                    clear_pending_xor_if(state, dst);
                    if !is_wave32
                        && dst <= MAX_TRACKED_SGPR_PAIR
                        && dst % 2 == 0
                        && let Some(hi) = checked_tracked_sgpr_reg(dst, 1)
                    {
                        state.set_sgpr_origin(hi, SgprOrigin::Unknown);
                        aux.clear(hi);
                        cbv_byte_off.clear(hi);
                        clear_pending_xor_if(state, hi);
                    }
                }
            }
        }
        Rdna2Detail::Vop2 {
            op,
            vdst,
            vsrc1,
            src0,
            literal,
        } => {
            taint_sgpr_if_loaded(&mut collector, &state.origins, *src0);
            let next_lane_origin = eval_distinct_lane_add_vop2_like(
                state,
                *op,
                *src0,
                256 + u16::from(*vsrc1),
                *literal,
                inst_idx,
            )
            .unwrap_or_else(|| {
                eval_valu_lane_origin_vop2_like(
                    state,
                    *op,
                    *src0,
                    256 + u16::from(*vsrc1),
                    *literal,
                    inst_idx,
                )
            });
            clear_vgpr_origins(state, *vdst);
            aux.clear_vgpr(spill_map, *vdst);
            if let Some(orig) = next_lane_origin {
                state.set_vgpr_origin(*vdst, orig);
            }
            if vop2_is_co_ci(*op) {
                state.set_sgpr_origin(106, SgprOrigin::Unknown);
                aux.clear(106);
                cbv_byte_off.clear(106);
                clear_pending_xor_if(state, 106);
                if !is_wave32 {
                    state.set_sgpr_origin(107, SgprOrigin::Unknown);
                    aux.clear(107);
                    cbv_byte_off.clear(107);
                    clear_pending_xor_if(state, 107);
                }
            }
        }
        Rdna2Detail::Vop3 {
            op,
            vdst,
            sdst,
            src0,
            src1,
            src2,
            literal,
            ..
        } => {
            let is_interp_f16 = vop3_is_interp_f16(*op);
            let is_spill_or_move = matches!(*op, 0x181 | 0x182 | 0x1E5 | 0x360 | 0x361);
            let is_waterfall_cmp = is_waterfall_desc_cmp(state, *op, *src0, *src1);
            if !is_interp_f16 && !is_spill_or_move && !is_waterfall_cmp {
                taint_sgpr_if_loaded(&mut collector, &state.origins, *src0);
            }
            let is_unary = (0x180..=0x1FF).contains(op);
            if !is_unary && !is_spill_or_move && !is_waterfall_cmp {
                taint_sgpr_if_loaded(&mut collector, &state.origins, *src1);
            }
            if matches!(*op, 0x2FF..=0x301) && *src1 <= u16::from(MAX_TRACKED_SGPR_PAIR) {
                taint_sgpr_if_loaded(&mut collector, &state.origins, *src1 + 1);
            }
            if *op == 0x364 {
                if *src0 <= u16::from(MAX_TRACKED_SGPR_PAIR) {
                    taint_sgpr_if_loaded(&mut collector, &state.origins, *src0 + 1);
                }
                if *src1 <= u16::from(MAX_TRACKED_SGPR_PAIR) {
                    taint_sgpr_if_loaded(&mut collector, &state.origins, *src1 + 1);
                }
            }
            let is_ternary = *op != 0x342
                && matches!(
                    *op,
                    0x100
                        | 0x101
                        | 0x128..=0x12A
                        | 0x140..=0x165
                        | 0x16D..=0x171
                        | 0x178
                        | 0x340..=0x35F
                        | 0x36D..=0x372
                        | 0x377
                        | 0x378
                );
            if is_ternary {
                taint_sgpr_if_loaded(&mut collector, &state.origins, *src2);
            }
            if let Some(sd) = sdst {
                let sd7 = *sd & 0x7F;
                if sd7 <= MAX_TRACKED_SGPR {
                    state.set_sgpr_origin(sd7, SgprOrigin::Unknown);
                    aux.clear(sd7);
                    cbv_byte_off.clear(sd7);
                    clear_pending_xor_if(state, sd7);
                    if !is_wave32
                        && sd7 % 2 == 0
                        && let Some(hi) = checked_tracked_sgpr_reg(sd7, 1)
                    {
                        state.set_sgpr_origin(hi, SgprOrigin::Unknown);
                        aux.clear(hi);
                        cbv_byte_off.clear(hi);
                        clear_pending_xor_if(state, hi);
                    }
                }
            }
            if *op <= 0xFF {
                let sd = *vdst & 0x7F;
                if (*op & 0x10) != 0 || sd == 126 || sd == 127 {
                    state.exec_narrowed = true;
                } else if sd <= MAX_TRACKED_SGPR {
                    state.set_sgpr_origin(sd, SgprOrigin::Unknown);
                    aux.clear(sd);
                    cbv_byte_off.clear(sd);
                    clear_pending_xor_if(state, sd);
                    if !is_wave32
                        && sd % 2 == 0
                        && let Some(hi) = checked_tracked_sgpr_reg(sd, 1)
                    {
                        state.set_sgpr_origin(hi, SgprOrigin::Unknown);
                        aux.clear(hi);
                        cbv_byte_off.clear(hi);
                        clear_pending_xor_if(state, hi);
                    }
                }
            } else if *op == 0x181 {
                // v_mov_b32_e64
                apply_v_mov_b32(
                    state,
                    aux,
                    spill_map,
                    *vdst,
                    *src0,
                    *literal,
                    inst_idx,
                    &mut collector,
                );
            } else if *op == 0x182 {
                // v_readfirstlane_b32_e64
                let sd = *vdst & 0x7F;
                if sd <= MAX_TRACKED_SGPR {
                    let restored = resolve_readfirstlane_origin(state, *src0);
                    let spilled_lane = aux.resolve_v_readfirstlane(spill_map, *src0);
                    state.set_sgpr_origin_with_reason(
                        sd,
                        restored,
                        UnresolvedReason::VgprSpillUntracked,
                    );
                    aux.sync(sd, restored, spilled_lane);
                    cbv_byte_off.clear(sd);
                    clear_pending_xor_if(state, sd);
                }
            } else if *op == 0x1E5 {
                // v_swap_b32_e64
                apply_v_swap_b32(state, aux, spill_map, *vdst, *src0, &mut collector);
            } else if *op == 0x361 {
                // v_writelane_b32 vdst, ssrc0, lane: preserve spilled SGPR origin per (vgpr, lane)
                let lane_opt =
                    resolve_const_lane_index(*src1, *literal, &state.origins, state.m0_const);
                aux.record_v_writelane(state, spill_map, *vdst, *src0, lane_opt);
                if let Some(lane) = lane_opt {
                    let val_origin = if *src0 <= u16::from(MAX_TRACKED_SGPR) {
                        state.sgpr_origin(*src0 as u8)
                    } else if let Some(v) = decode_inline_u32_src(*src0, *literal) {
                        SgprOrigin::ConstImmediate {
                            def_inst_idx: inst_idx,
                            value: Some(v as u32),
                        }
                    } else if let Some(bits) = decode_inline_float_u32(*src0) {
                        SgprOrigin::ConstImmediate {
                            def_inst_idx: inst_idx,
                            value: Some(bits),
                        }
                    } else if *src0 >= 128 && *src0 < 256 {
                        SgprOrigin::ConstImmediate {
                            def_inst_idx: inst_idx,
                            value: None,
                        }
                    } else {
                        SgprOrigin::Unknown
                    };
                    if lane != 0 {
                        let prev_uniform = state.vgpr_origin(*vdst);
                        if is_trackable_valu_origin(prev_uniform) {
                            state.lane_origins.entry((*vdst, 0)).or_insert(prev_uniform);
                        }
                    }
                    state.set_vgpr_origin(*vdst, SgprOrigin::Unknown);
                    state.lane_origins.insert((*vdst, lane), val_origin);
                } else {
                    clear_vgpr_origins(state, *vdst);
                }
            } else if *op == 0x360 {
                // v_readlane_b32 sdst, vsrc0, lane: restore spilled SGPR origin from (vsrc0, lane)
                // or from uniform VGPR spill; if reading an unspilled VGPR (WaveReadLaneAt), tag as
                // a `LaneIndex` candidate just like `v_readfirstlane_b32`.
                let sd = *vdst & 0x7F;
                if sd <= MAX_TRACKED_SGPR {
                    let mut spilled_lane = false;
                    let (restored, reason) = if (256..=511).contains(src0) {
                        let vsrc = (*src0 - 256) as u8;
                        let lane_opt = resolve_const_lane_index(
                            *src1,
                            *literal,
                            &state.origins,
                            state.m0_const,
                        );
                        spilled_lane = aux.resolve_v_readlane(spill_map, vsrc, lane_opt);
                        if let Some(lane) = lane_opt
                            && let Some(&spilled) = state.lane_origins.get(&(vsrc, lane))
                        {
                            (
                                normalize_read_origin(spilled),
                                UnresolvedReason::VgprSpillUntracked,
                            )
                        } else {
                            let uniform = normalize_read_origin(state.vgpr_origin(vsrc));
                            if uniform == SgprOrigin::Unknown {
                                if (lane_opt.is_some() || !spill_map.is_writelane_vgpr(vsrc))
                                    && state
                                        .lane_origins
                                        .range((vsrc, 0)..=(vsrc, u8::MAX))
                                        .next()
                                        .is_none()
                                {
                                    (
                                        SgprOrigin::LaneIndex {
                                            max_count: None,
                                            window_base: None,
                                        },
                                        UnresolvedReason::VgprSpillUntracked,
                                    )
                                } else {
                                    (SgprOrigin::Unknown, UnresolvedReason::VgprSpillUntracked)
                                }
                            } else {
                                (uniform, UnresolvedReason::VgprSpillUntracked)
                            }
                        }
                    } else {
                        (SgprOrigin::Unknown, UnresolvedReason::VgprSpillUntracked)
                    };
                    state.set_sgpr_origin_with_reason(sd, restored, reason);
                    aux.sync(sd, restored, spilled_lane);
                    cbv_byte_off.clear(sd);
                    clear_pending_xor_if(state, sd);
                }
            } else {
                let next_lane_origin = eval_distinct_lane_add_vop3(
                    state, *op, *src0, *src1, *src2, *literal, inst_idx,
                )
                .unwrap_or_else(|| {
                    eval_valu_lane_origin_vop3(state, *op, *src0, *src1, *src2, *literal, inst_idx)
                });
                clear_vgpr_origins(state, *vdst);
                aux.clear_vgpr(spill_map, *vdst);
                if let Some(orig) = next_lane_origin {
                    state.set_vgpr_origin(*vdst, orig);
                }
                if (matches!(*op, 0x2FF..=0x301) || *op == 0x364)
                    && let Some(hi_v) = checked_vgpr_reg(*vdst, 1)
                {
                    clear_vgpr_origins(state, hi_v);
                    aux.clear_vgpr(spill_map, hi_v);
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
            taint_sgpr_if_loaded(&mut collector, &state.origins, *src0);
            taint_sgpr_if_loaded(&mut collector, &state.origins, *src1);
            if vop3p_is_ternary(*op) {
                taint_sgpr_if_loaded(&mut collector, &state.origins, *src2);
            }
            clear_vgpr_origins(state, *vdst);
            aux.clear_vgpr(spill_map, *vdst);
        }
        Rdna2Detail::Mimg {
            op,
            r128,
            srsrc,
            ssamp,
            vdata,
            dmask,
            d16,
            ..
        } => {
            if let Some(layout) = mimg_addr_layout(*op) {
                if !layout.is_store {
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
                            } else if !layout.is_get_lod {
                                col.out.inst_tex_keys.insert(inst_idx, key);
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
                            } else if !layout.is_get_lod {
                                col.out.inst_tex_keys.insert(inst_idx, key);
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
                            } else if !layout.is_get_lod {
                                col.out.inst_tex_keys.insert(inst_idx, key);
                            }
                        }
                        SgprOrigin::Cbv2IndexedHeapDesc { def_inst_idx, id } => {
                            col.direct_descriptor_defs.insert(def_inst_idx);
                            if let Some(entry) = cbv2_pool.heap(id) {
                                let key = entry.to_resource_key(false);
                                if layout.is_store {
                                    col.out.inst_storage_tex_keys.insert(inst_idx, key);
                                } else if !layout.is_get_lod {
                                    col.out.inst_tex_keys.insert(inst_idx, key);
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
                        } if (layout.is_store || layout.is_load)
                            && (2..=MAX_BOUNDED_CBV_HEAP_ELEMS).contains(&max_elems)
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
                    if !layout.is_load && !layout.is_store {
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
                                col.raw_descriptor_defs.insert(def_insts[0]);
                                col.raw_descriptor_defs.insert(def_insts[1]);
                                if !layout.is_get_lod {
                                    col.out
                                        .inst_samp_unresolved_reasons
                                        .insert(inst_idx, UnresolvedReason::CfgJoinConflict);
                                }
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
                    } if stage != ShaderStage::Vertex
                        && (mubuf_storage_op(*op).is_some_and(StorageBufOpKind::is_store)
                            || mubuf_is_atomic(*op)) =>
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
                        }
                    }
                    SgprOrigin::TableDescChoice {
                        user_sgpr,
                        offsets,
                        def_insts,
                    } if stage != ShaderStage::Vertex
                        && offsets[0] % 32 == 0
                        && offsets[1] % 32 == 0
                        && (mubuf_storage_op(*op).is_some_and(StorageBufOpKind::is_store)
                            || mubuf_is_atomic(*op)) =>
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
                    } if stage != ShaderStage::Vertex
                        && (mubuf_storage_op(*op).is_some_and(StorageBufOpKind::is_store)
                            || mubuf_is_atomic(*op))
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
                    } if (stage != ShaderStage::Vertex || !*idxen)
                        && rsrc_sgpr_opt.is_some_and(|rsrc_sgpr| {
                            is_synthesized_root_vsharp(&state.origins, rsrc_sgpr)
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
                        if (stage != ShaderStage::Vertex || !*idxen)
                            && rsrc_sgpr_opt.is_some_and(|rsrc_sgpr| {
                                is_synthesized_root_vsharp(&state.origins, rsrc_sgpr)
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
                    } if stage != ShaderStage::Vertex
                        && mtbuf_storage_op(*op).is_some_and(StorageBufOpKind::is_store) =>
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
                        }
                    }
                    SgprOrigin::TableDescChoice {
                        user_sgpr,
                        offsets,
                        def_insts,
                    } if stage != ShaderStage::Vertex
                        && offsets[0] % 32 == 0
                        && offsets[1] % 32 == 0
                        && mtbuf_storage_op(*op).is_some_and(StorageBufOpKind::is_store) =>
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
                    } if stage != ShaderStage::Vertex
                        && mtbuf_storage_op(*op).is_some_and(StorageBufOpKind::is_store)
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
                    } if (stage != ShaderStage::Vertex || !*idxen)
                        && rsrc_sgpr_opt.is_some_and(|rsrc_sgpr| {
                            is_synthesized_root_vsharp(&state.origins, rsrc_sgpr)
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
                        if (stage != ShaderStage::Vertex || !*idxen)
                            && rsrc_sgpr_opt.is_some_and(|rsrc_sgpr| {
                                is_synthesized_root_vsharp(&state.origins, rsrc_sgpr)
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
        Rdna2Detail::Sopp { .. } | Rdna2Detail::Exp { .. } | Rdna2Detail::Unknown { .. } => {}
    }
}

pub(super) fn mark_untainted_def_and_parents(
    start_def: usize,
    force_start: bool,
    def_parents: &BTreeMap<usize, usize>,
    def_aliases: &BTreeMap<usize, BTreeSet<usize>>,
    divergent_def_aliases: Option<&BTreeMap<usize, BTreeSet<usize>>>,
    tainted_defs: &BTreeSet<usize>,
    vsharp_fetch_insts: &mut BTreeSet<usize>,
) {
    // Fast path: when `start_def` has no aliases or parent chain, skip BTreeSet/Vec allocations.
    if !def_aliases.contains_key(&start_def)
        && divergent_def_aliases.is_none_or(|m| !m.contains_key(&start_def))
        && !def_parents.contains_key(&start_def)
    {
        if force_start || !tainted_defs.contains(&start_def) {
            vsharp_fetch_insts.insert(start_def);
        }
        return;
    }
    let mut visited: BTreeSet<usize> = BTreeSet::new();
    let mut stack: Vec<(usize, bool)> = vec![(start_def, force_start)];
    while let Some((cur, forced)) = stack.pop() {
        if visited.len() >= 128 || !visited.insert(cur) {
            continue;
        }
        let suppressed = forced || !tainted_defs.contains(&cur);
        if suppressed {
            vsharp_fetch_insts.insert(cur);
        }
        if let Some(aliases) = def_aliases.get(&cur) {
            for &alias in aliases {
                if !visited.contains(&alias) {
                    stack.push((alias, forced));
                }
            }
        }
        if let Some(div_aliases) = divergent_def_aliases.and_then(|m| m.get(&cur)) {
            for &alias in div_aliases {
                if !visited.contains(&alias) {
                    stack.push((alias, false));
                }
            }
        }
        if suppressed
            && let Some(&parent) = def_parents.get(&cur)
            && !visited.contains(&parent)
        {
            stack.push((parent, false));
        }
    }
}

/// Upper SGPR bound (exclusive) tracked for console initial user-data SGPRs.
/// Mesh stages begin at `s16` (`kMeshUserDataBase = 16`) and can carry up to 32 user-data dwords
/// (`s16..s47`, including SM 6.6 trailing implicit heap SGPRs when root signatures exceed 16 dwords).
pub(super) const MAX_USER_DATA_SGPR_LIMIT: usize = 48;

/// Exclusive upper SGPR index for initial user-data seeding (`s48` for mesh `s16..s47`,
/// `s32` for graphics `s8..s31` and compute `s4..s31`).
#[inline]
pub(super) const fn initial_user_sgpr_limit(is_mesh: bool) -> usize {
    if is_mesh {
        MAX_USER_DATA_SGPR_LIMIT
    } else {
        32
    }
}

/// First SGPR holding console root-argument user data for the given stage.
///
/// Matches `runtime/gpu/stage_reflection.h`:
/// - Mesh stages (lowered to compute): `s16` (`kMeshUserDataBase = 16`, `s8..s15` are NGG/mesh sys).
/// - Regular compute stages: `s4`.
/// - Graphics stages (vertex / fragment): `s8`.
#[inline]
pub(super) const fn initial_user_sgpr_base(stage: ShaderStage, is_mesh: bool) -> usize {
    if is_mesh {
        16
    } else if matches!(stage, ShaderStage::Compute) {
        4
    } else {
        8
    }
}

/// Identify SGPRs in `user_base..user_limit` that are NOT live-on-entry (either never read as
/// scalar/pointer user-data inputs, or unconditionally written before any read along every CFG
/// path from entry). Seeding those registers as `Unwritten` instead of `UserTable` prevents
/// scratch SGPRs (e.g. `s12`/`s14`/`s16`/`s19`/`s32+`) and guarded CFG joins from clobbering
/// proven descriptor origins.
pub(super) fn compute_unreferenced_initial_user_sgprs(
    active: &[Rdna2Instruction],
    cfg: &ControlFlowGraph,
    stage: ShaderStage,
    is_mesh: bool,
    is_wave32: bool,
) -> [bool; MAX_USER_DATA_SGPR_LIMIT] {
    let user_base = initial_user_sgpr_base(stage, is_mesh);
    let user_limit = initial_user_sgpr_limit(is_mesh);
    let Some(entry) = cfg.entry() else {
        return [false; MAX_USER_DATA_SGPR_LIMIT];
    };

    #[inline]
    fn bit_u16(reg: u16, limit: usize) -> u64 {
        if usize::from(reg) < limit {
            1u64 << reg
        } else {
            0
        }
    }
    #[inline]
    fn pair_bits_u16(reg: u16, limit: usize) -> u64 {
        let mut mask = bit_u16(reg, limit);
        if let Some(hi) = reg.checked_add(1) {
            mask |= bit_u16(hi, limit);
        }
        mask
    }
    #[inline]
    fn bit_u8(reg: u8, limit: usize) -> u64 {
        if usize::from(reg) < limit {
            1u64 << reg
        } else {
            0
        }
    }
    #[inline]
    fn range_bits_u8(base: u8, count: u8, limit: usize) -> u64 {
        let mut mask = 0u64;
        for k in 0..count {
            if let Some(r) = base.checked_add(k) {
                mask |= bit_u8(r, limit);
            }
        }
        mask
    }

    // Track non-SMEM scalar writes across the program to recognize in-place synthesized root V#s
    // at `s[r..r+3]` where words 2/3 are filled via SALU while words 0/1 come from initial user SGPRs.
    let mut non_smem_written_mask = 0u64;
    for inst in active {
        if inst.truncated {
            continue;
        }
        match &inst.detail {
            Rdna2Detail::Sop1 { op, sdst, .. } if !matches!(*op, 0x20 | 0x22) => {
                non_smem_written_mask |= if sop1_writes_pair(*op) {
                    range_bits_u8(*sdst, 2, user_limit)
                } else {
                    bit_u8(*sdst, user_limit)
                };
            }
            Rdna2Detail::Sopk { op, sdst, .. }
                if !matches!(*op, 0x01 | 0x03..=0x0E | 0x12 | 0x13 | 0x15 | 0x17..=0x1A) =>
            {
                non_smem_written_mask |= if *op == 0x16 {
                    range_bits_u8(*sdst, 2, user_limit)
                } else {
                    bit_u8(*sdst, user_limit)
                };
            }
            Rdna2Detail::Sop2 { op, sdst, .. } => {
                let (p0, _) = sop2_src_pair_widths(*op);
                non_smem_written_mask |= if p0 || *op == 0x25 {
                    range_bits_u8(*sdst, 2, user_limit)
                } else {
                    bit_u8(*sdst, user_limit)
                };
            }
            Rdna2Detail::Vop1 { op, vdst, .. } if *op == 0x02 => {
                non_smem_written_mask |= bit_u8(*vdst & 0x7F, user_limit);
            }
            Rdna2Detail::Vop3 { op, vdst, .. } if matches!(*op, 0x182 | 0x360) => {
                non_smem_written_mask |= bit_u8(*vdst & 0x7F, user_limit);
            }
            _ => {}
        }
    }

    let inst_reads_writes = |inst: &Rdna2Instruction| -> (u64, u64) {
        if inst.truncated {
            return (0, 0);
        }
        let mut reads = 0u64;
        let mut writes = 0u64;
        match &inst.detail {
            Rdna2Detail::Sopc {
                op, ssrc0, ssrc1, ..
            } => {
                let (p0, p1) = sopc_src_pair_widths(*op);
                reads |= if p0 {
                    pair_bits_u16(u16::from(*ssrc0), user_limit)
                } else {
                    bit_u16(u16::from(*ssrc0), user_limit)
                };
                reads |= if p1 {
                    pair_bits_u16(u16::from(*ssrc1), user_limit)
                } else {
                    bit_u16(u16::from(*ssrc1), user_limit)
                };
            }
            Rdna2Detail::Sop1 {
                op, sdst, ssrc0, ..
            } => {
                if matches!(*op, 0x2E | 0x2F | 0x49) {
                    // s_movrels_b32/b64 and s_movrelsd_2_b32 read `s[ssrc0 + m0]` indirectly; treat
                    // all user SGPRs from `ssrc0..user_limit` as live-on-entry so they stay seeded.
                    for r in usize::from(*ssrc0)..user_limit {
                        reads |= 1u64 << r;
                    }
                } else {
                    reads |= if sop1_reads_pair(*op) {
                        pair_bits_u16(u16::from(*ssrc0), user_limit)
                    } else {
                        bit_u16(u16::from(*ssrc0), user_limit)
                    };
                }
                if matches!(*op, 0x05 | 0x1B | 0x1D) {
                    reads |= bit_u16(u16::from(*sdst), user_limit);
                } else if matches!(*op, 0x06 | 0x1C | 0x1E) {
                    reads |= pair_bits_u16(u16::from(*sdst), user_limit);
                }
                if !matches!(*op, 0x20 | 0x22 | 0x30 | 0x31 | 0x49) {
                    writes |= if sop1_writes_pair(*op) {
                        range_bits_u8(*sdst, 2, user_limit)
                    } else {
                        bit_u8(*sdst, user_limit)
                    };
                }
            }
            Rdna2Detail::Sopk { op, sdst, .. } => {
                if matches!(*op, 0x02..=0x10 | 0x12) {
                    reads |= bit_u16(u16::from(*sdst), user_limit);
                }
                if !matches!(*op, 0x01 | 0x03..=0x0E | 0x12 | 0x13 | 0x15 | 0x17..=0x1A) {
                    writes |= if *op == 0x16 {
                        range_bits_u8(*sdst, 2, user_limit)
                    } else {
                        bit_u8(*sdst, user_limit)
                    };
                }
            }
            Rdna2Detail::Sop2 {
                op,
                sdst,
                ssrc0,
                ssrc1,
                ..
            } => {
                let (p0, p1) = sop2_src_pair_widths(*op);
                reads |= if p0 {
                    pair_bits_u16(u16::from(*ssrc0), user_limit)
                } else {
                    bit_u16(u16::from(*ssrc0), user_limit)
                };
                reads |= if p1 {
                    pair_bits_u16(u16::from(*ssrc1), user_limit)
                } else {
                    bit_u16(u16::from(*ssrc1), user_limit)
                };
                writes |= if p0 || *op == 0x25 {
                    range_bits_u8(*sdst, 2, user_limit)
                } else {
                    bit_u8(*sdst, user_limit)
                };
            }
            Rdna2Detail::Smem {
                op,
                sdata,
                sbase,
                soffset,
                ..
            } => {
                let base_count: u8 = if matches!(*op, 0x08..=0x0C | 0x18..=0x1B) {
                    4
                } else {
                    2
                };
                if let Some(sgpr) = checked_descriptor_sgpr(*sbase, 2) {
                    reads |= range_bits_u8(sgpr, base_count, user_limit);
                }
                if *soffset != 0x7D {
                    reads |= bit_u16(u16::from(*soffset), user_limit);
                }
                if let Some(count) = smem_load_dword_count(*op) {
                    writes |= range_bits_u8(*sdata, count, user_limit);
                } else {
                    let store_count: u8 = match *op {
                        0x10 | 0x18 => 1,
                        0x11 | 0x19 => 2,
                        0x12 | 0x1A => 4,
                        0x13 | 0x1B => 8,
                        _ => 0,
                    };
                    if store_count > 0 {
                        reads |= range_bits_u8(*sdata, store_count, user_limit);
                    }
                }
            }
            Rdna2Detail::Vop1 { op, vdst, src0, .. } => {
                reads |= bit_u16(*src0, user_limit);
                if *op == 0x02 {
                    writes |= bit_u8(*vdst & 0x7F, user_limit);
                }
            }
            Rdna2Detail::Vopc {
                op, src0, literal, ..
            } => {
                reads |= bit_u16(*src0, user_limit);
                if let Some(sd) = vopc_sdwab_sdst(*op, *src0, *literal) {
                    if !is_wave32 && sd % 2 == 0 {
                        writes |= pair_bits_u16(u16::from(sd), user_limit);
                    } else {
                        writes |= bit_u8(sd, user_limit);
                    }
                }
            }
            Rdna2Detail::Vop2 { src0, .. } => {
                reads |= bit_u16(*src0, user_limit);
            }
            Rdna2Detail::Vop3 {
                op,
                vdst,
                sdst,
                src0,
                src1,
                src2,
                ..
            } => {
                if !vop3_is_interp_f16(*op) {
                    reads |= bit_u16(*src0, user_limit);
                }
                if !(0x180..=0x1FF).contains(op) {
                    if matches!(*op, 0x2FF..=0x301) || *op == 0x364 {
                        reads |= pair_bits_u16(*src1, user_limit);
                    } else {
                        reads |= bit_u16(*src1, user_limit);
                    }
                }
                if *op == 0x364 {
                    reads |= pair_bits_u16(*src0, user_limit);
                }
                if *op != 0x342
                    && matches!(
                        *op,
                        0x100
                            | 0x101
                            | 0x128..=0x12A
                            | 0x140..=0x165
                            | 0x16D..=0x171
                            | 0x178
                            | 0x340..=0x35F
                            | 0x36D..=0x372
                            | 0x377
                            | 0x378
                    )
                {
                    reads |= bit_u16(*src2, user_limit);
                }
                if let Some(sd) = sdst {
                    let sd7 = *sd & 0x7F;
                    writes |= if !is_wave32 && sd7 % 2 == 0 {
                        range_bits_u8(sd7, 2, user_limit)
                    } else {
                        bit_u8(sd7, user_limit)
                    };
                }
                if *op <= 0xFF && (*op & 0x10) == 0 {
                    let sd = *vdst & 0x7F;
                    writes |= if !is_wave32 && sd % 2 == 0 {
                        range_bits_u8(sd, 2, user_limit)
                    } else {
                        bit_u8(sd, user_limit)
                    };
                } else if matches!(*op, 0x182 | 0x360) {
                    writes |= bit_u8(*vdst & 0x7F, user_limit);
                }
            }
            Rdna2Detail::Vop3P {
                op,
                src0,
                src1,
                src2,
                ..
            } => {
                reads |= bit_u16(*src0, user_limit) | bit_u16(*src1, user_limit);
                if vop3p_is_ternary(*op) {
                    reads |= bit_u16(*src2, user_limit);
                }
            }
            Rdna2Detail::Flat { saddr, .. } => {
                reads |= pair_bits_u16(u16::from(*saddr), user_limit);
            }
            Rdna2Detail::Mubuf { srsrc, soffset, .. }
            | Rdna2Detail::Mtbuf { srsrc, soffset, .. } => {
                reads |= bit_u16(u16::from(*soffset), user_limit);
                // If a MUBUF/MTBUF consumes an in-place synthesized root V# at s[r..r+3] whose
                // words 2/3 were written by non-SMEM scalar ops, treat `s[r..r+1]` as read here
                // so they stay live-on-entry unless overwritten beforehand.
                if let Some(r) = checked_descriptor_sgpr(*srsrc, 4)
                    && (r as usize) + 3 < user_limit
                    && (non_smem_written_mask & range_bits_u8(r + 2, 2, user_limit)) != 0
                {
                    reads |= range_bits_u8(r, 2, user_limit);
                }
            }
            Rdna2Detail::Mimg { .. }
            | Rdna2Detail::Vintrp { .. }
            | Rdna2Detail::Ds { .. }
            | Rdna2Detail::Sopp { .. }
            | Rdna2Detail::Exp { .. }
            | Rdna2Detail::Unknown { .. } => {}
        }
        (reads, writes)
    };

    let num_blocks = cfg.blocks.len();
    let mut block_gen = vec![0u64; num_blocks];
    let mut block_kill = vec![0u64; num_blocks];
    for (bid, block) in cfg.blocks.iter().enumerate() {
        if block.synthetic_exit {
            continue;
        }
        let mut use_mask = 0u64;
        let mut kill = 0u64;
        for inst_idx in block.instr_range.clone() {
            if let Some(inst) = active.get(inst_idx) {
                let (reads, writes) = inst_reads_writes(inst);
                use_mask |= reads & !kill;
                kill |= writes;
            }
        }
        block_gen[bid] = use_mask;
        block_kill[bid] = kill;
    }

    // Standard backward dataflow fixpoint: `live_in[b] = gen[b] | (union(live_in[succ]) & !kill[b])`.
    // Monotonic on a 48-bit lattice, so guaranteed to converge in at most 48 * num_blocks steps.
    let mut live_in = block_gen.clone();
    loop {
        let mut changed = false;
        for bid in (0..num_blocks).rev() {
            let block = &cfg.blocks[bid];
            if block.synthetic_exit {
                continue;
            }
            let mut live_out = 0u64;
            for succ in block.terminator.successors() {
                if let Some(&succ_in) = live_in.get(succ) {
                    live_out |= succ_in;
                }
            }
            let next_in = block_gen[bid] | (live_out & !block_kill[bid]);
            if next_in != live_in[bid] {
                live_in[bid] = next_in;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let live_at_entry = live_in[entry];
    let mut unreferenced = [false; MAX_USER_DATA_SGPR_LIMIT];
    for (sgpr, slot) in unreferenced
        .iter_mut()
        .enumerate()
        .take(user_limit)
        .skip(user_base)
    {
        *slot = (live_at_entry & (1u64 << sgpr)) == 0;
    }
    unreferenced
}

/// Detect descriptor-table V#/T#/S# indirections (`s_load_dword*`) and track console user-data
/// SGPR provenance (`s8+` graphics, `s4+` compute, `s16+` mesh) across CFG basic blocks, SALU
/// address derivation, 2-level nested table pointers, VGPR lane/uniform spills, hardware VB-table
/// (`s[0:1]`), SM 6.6 dynamic descriptor heaps, and inline static-sampler S# origins
/// for `<pack>.reflect.json` (S31 / #662, S34 / #733, S40 / #890, S41 / #917).
pub(super) fn analyze_vsharp_indirections(
    shader_bytes: &[u8],
    active: &[Rdna2Instruction],
    stage: ShaderStage,
    is_mesh: bool,
) -> DescriptorAnalysis {
    analyze_vsharp_indirections_with_excluded_user_sgprs(shader_bytes, active, stage, is_mesh, 0)
}

pub(super) fn analyze_vsharp_indirections_with_excluded_user_sgprs(
    shader_bytes: &[u8],
    active: &[Rdna2Instruction],
    stage: ShaderStage,
    is_mesh: bool,
    excluded_user_sgpr_mask: u32,
) -> DescriptorAnalysis {
    if active.is_empty() {
        return DescriptorAnalysis::default();
    }

    let is_wave32 = detect_wave32_program(active);
    let spill_map = collect_writelane_spill_map(active);
    let cfg = ControlFlowGraph::from_instructions(active);
    let unreferenced_user_sgprs =
        compute_unreferenced_initial_user_sgprs(active, &cfg, stage, is_mesh, is_wave32);
    let num_blocks = cfg.blocks.len();
    let mut pred_counts: Vec<usize> = vec![0; num_blocks];
    for block in &cfg.blocks {
        if block.synthetic_exit {
            continue;
        }
        for succ in block.terminator.successors() {
            if let Some(c) = pred_counts.get_mut(succ) {
                *c += 1;
            }
        }
    }
    let (block_guards, guard_slot_count) = detect_block_guards(&cfg, active, &pred_counts);

    // Pass 1: Monotonic forward dataflow fixpoint over CFG basic blocks so clobbers on one
    // branch (e.g. before `s_branch` / early `s_endpgm`) never pollute sibling blocks.
    // Use an ordered `BTreeSet` worklist (lowest block ID first = near-RPO, deduplicated) so
    // chained `if/else` diamonds converge linearly without burning the per-block visit budget.
    let mut block_in: Vec<Option<OriginState>> = vec![None; num_blocks];
    let mut block_aux_in: Vec<LaneAuxState> = vec![LaneAuxState::default(); num_blocks];
    let mut block_cbv_byte_off_in: Vec<CbvByteOffsetState> =
        vec![CbvByteOffsetState::default(); num_blocks];
    let mut block_guard_facts_in: Vec<GuardFacts> = vec![GuardFacts::default(); num_blocks];
    let mut guard_ft_in: Vec<Option<(OriginState, LaneAuxState, CbvByteOffsetState, GuardFacts)>> =
        vec![None; guard_slot_count];
    let mut guard_taken_in: Vec<
        Option<(OriginState, LaneAuxState, CbvByteOffsetState, GuardFacts)>,
    > = vec![None; guard_slot_count];
    let mut guard_ft_pruned: Vec<bool> = vec![false; guard_slot_count];
    let mut guard_taken_pruned: Vec<bool> = vec![false; guard_slot_count];
    let mut cbv2_pool = Cbv2Pool::default();
    let mut visits: Vec<u8> = vec![0; num_blocks];
    let mut worklist: BTreeSet<BlockId> = BTreeSet::new();
    let mut pass1_def_aliases: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    let mut pass1_divergent_def_aliases: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    let mut entry_state = OriginState::initial(stage, is_mesh, &unreferenced_user_sgprs);
    let mut excl = excluded_user_sgpr_mask;
    while excl != 0 {
        let reg = excl.trailing_zeros() as u8;
        excl &= excl - 1;
        entry_state.set_sgpr_origin_with_reason(
            reg,
            SgprOrigin::Unknown,
            UnresolvedReason::DynamicOffsetUnbounded,
        );
    }
    let Some(entry) = cfg.entry() else {
        return DescriptorAnalysis::default();
    };
    if let Some(slot) = block_in.get_mut(entry) {
        *slot = Some(entry_state.clone());
        worklist.insert(entry);
    }

    let mut state = entry_state.clone();
    while let Some(bid) = worklist.pop_first() {
        let Some(visit_count) = visits.get_mut(bid) else {
            continue;
        };
        if *visit_count >= 32 {
            continue;
        }
        *visit_count += 1;
        let Some(block) = cfg.blocks.get(bid) else {
            continue;
        };
        if block.synthetic_exit {
            continue;
        }
        let Some(in_state) = block_in.get(bid).and_then(Option::as_ref) else {
            continue;
        };
        state.clone_from(in_state);
        let mut aux = block_aux_in.get(bid).copied().unwrap_or_default();
        let mut cbv_byte_off = block_cbv_byte_off_in.get(bid).copied().unwrap_or_default();
        let mut facts = block_guard_facts_in.get(bid).copied().unwrap_or_default();
        for inst_idx in block.instr_range.clone() {
            let Some(inst) = active.get(inst_idx) else {
                continue;
            };
            step_origin_state(
                shader_bytes,
                &mut state,
                &mut aux,
                &mut cbv_byte_off,
                &mut cbv2_pool,
                &spill_map,
                inst_idx,
                inst,
                stage,
                is_wave32,
                None,
            );
            facts.step_inst(inst);
        }
        let cur_guard = block_guards.get(bid).copied().flatten();
        let cur_ft_pruned = cur_guard.is_some_and(|g| guard_ft_pruned[g.slot]);
        let cur_taken_pruned = cur_guard.is_some_and(|g| guard_taken_pruned[g.slot]);
        let guard_ft_out = if cur_ft_pruned
            && let Some(guard) = cur_guard
            && let Some((ft_in_s, ft_in_a, ft_in_c, ft_in_f)) =
                guard_ft_in.get(guard.slot).and_then(Option::as_ref)
        {
            let mut ft_s = ft_in_s.clone();
            let mut ft_a = *ft_in_a;
            let mut ft_c = *ft_in_c;
            let mut ft_f = *ft_in_f;
            for inst_idx in block.instr_range.clone() {
                let Some(inst) = active.get(inst_idx) else {
                    continue;
                };
                step_origin_state(
                    shader_bytes,
                    &mut ft_s,
                    &mut ft_a,
                    &mut ft_c,
                    &mut cbv2_pool,
                    &spill_map,
                    inst_idx,
                    inst,
                    stage,
                    is_wave32,
                    None,
                );
                ft_f.step_inst(inst);
            }
            Some((ft_s, ft_a, ft_c, ft_f))
        } else {
            None
        };
        let guard_taken_out = if cur_taken_pruned
            && let Some(guard) = cur_guard
            && let Some((tk_in_s, tk_in_a, tk_in_c, tk_in_f)) =
                guard_taken_in.get(guard.slot).and_then(Option::as_ref)
        {
            let mut tk_s = tk_in_s.clone();
            let mut tk_a = *tk_in_a;
            let mut tk_c = *tk_in_c;
            let mut tk_f = *tk_in_f;
            for inst_idx in block.instr_range.clone() {
                let Some(inst) = active.get(inst_idx) else {
                    continue;
                };
                step_origin_state(
                    shader_bytes,
                    &mut tk_s,
                    &mut tk_a,
                    &mut tk_c,
                    &mut cbv2_pool,
                    &spill_map,
                    inst_idx,
                    inst,
                    stage,
                    is_wave32,
                    None,
                );
                tk_f.step_inst(inst);
            }
            Some((tk_s, tk_a, tk_c, tk_f))
        } else {
            None
        };
        let execz_bypass_target = match block.terminator {
            Terminator::CondBranch {
                kind: BranchKind::Execz,
                target,
                ..
            } => Some(target),
            _ => None,
        };
        for succ in block.terminator.successors() {
            if cfg.blocks.get(succ).is_none_or(|b| b.synthetic_exit) {
                continue;
            }
            let (src_state, mut src_aux, src_cbv_off, mut src_facts): (
                &OriginState,
                LaneAuxState,
                CbvByteOffsetState,
                GuardFacts,
            ) = if cur_ft_pruned && cur_guard.is_some_and(|g| g.fallthrough == succ) {
                let Some((ref ft_s, ft_a, ft_c, ft_f)) = guard_ft_out else {
                    continue;
                };
                (ft_s, ft_a, ft_c, ft_f)
            } else if cur_taken_pruned && cur_guard.is_some_and(|g| g.target == succ) {
                let Some((ref tk_s, tk_a, tk_c, tk_f)) = guard_taken_out else {
                    continue;
                };
                (tk_s, tk_a, tk_c, tk_f)
            } else {
                (&state, aux, cbv_byte_off, facts)
            };
            if let Terminator::CondBranch {
                kind: kind @ (BranchKind::Scc0 | BranchKind::Scc1),
                target,
                ..
            } = block.terminator
            {
                src_aux.scc_const = Some(u8::from((succ == target) == (kind == BranchKind::Scc1)));
                src_facts.apply_scc_branch_edge(kind, succ == target);
            }
            let scc_bound_edge = match (
                block.terminator,
                src_state.last_scc_bound,
                src_state.last_exec_bound,
            ) {
                (
                    Terminator::CondBranch {
                        kind: kind @ (BranchKind::Scc0 | BranchKind::Scc1),
                        target,
                        fallthrough,
                    },
                    Some((idx_sgpr, max_elems, in_bounds_when_scc1)),
                    _,
                ) => {
                    let in_bounds_succ = if (kind == BranchKind::Scc1) == in_bounds_when_scc1 {
                        target
                    } else {
                        fallthrough
                    };
                    Some((in_bounds_succ, idx_sgpr, max_elems))
                }
                (
                    Terminator::CondBranch {
                        kind: BranchKind::Execz,
                        fallthrough,
                        ..
                    },
                    _,
                    Some((idx_sgpr, max_elems)),
                ) => Some((fallthrough, idx_sgpr, max_elems)),
                _ => None,
            };
            let is_execz_merge = execz_bypass_target == Some(succ)
                && pred_counts.get(succ).copied().unwrap_or(0) >= 2;
            let bound_override = scc_bound_edge
                .filter(|&(in_succ, _, _)| in_succ == succ)
                .map(|(_, reg, max_e)| (reg, max_e));
            let modified_edge = if is_execz_merge || bound_override.is_some() {
                let mut edge_state = src_state.clone();
                if is_execz_merge {
                    let mut mark_execz = |orig: &mut SgprOrigin| match *orig {
                        SgprOrigin::Unknown => *orig = SgprOrigin::ExeczScratch,
                        SgprOrigin::CbvDword {
                            cbv,
                            byte_offset,
                            bit_offset,
                            mask,
                            index_offset,
                        } => {
                            let d = CbvDwordSource {
                                cbv,
                                byte_offset,
                                bit_offset,
                                mask,
                                index_offset,
                            };
                            *orig = cbv2_pool
                                .intern_cbv1_dword(d)
                                .map_or(SgprOrigin::ExeczScratch, |id| {
                                    SgprOrigin::ExeczCbvDword { id }
                                });
                        }
                        SgprOrigin::Cbv2Dword { id } => {
                            *orig = SgprOrigin::ExeczCbv2Dword { id };
                        }
                        _ => {}
                    };
                    for orig in &mut edge_state.origins {
                        mark_execz(orig);
                    }
                    for w in 0..4 {
                        let mut active_bits = edge_state.vgpr_present_mask[w];
                        while active_bits != 0 {
                            let bit_idx = active_bits.trailing_zeros() as usize;
                            active_bits &= active_bits - 1;
                            let idx = (w << 6) | bit_idx;
                            mark_execz(&mut edge_state.vgpr_uniform_origins[idx]);
                        }
                    }
                    for orig in edge_state.lane_origins.values_mut() {
                        mark_execz(orig);
                    }
                    src_aux.mark_execz_scratch(&edge_state, &spill_map);
                }
                if let Some((reg, max_e)) = bound_override {
                    let prev = edge_state.sgpr_bound(reg);
                    let tight = if prev == 0 { max_e } else { prev.min(max_e) };
                    edge_state.set_sgpr_bound(reg, tight);
                }
                Some(edge_state)
            } else {
                None
            };
            let edge_state_ref = modified_edge.as_ref().unwrap_or(src_state);

            let succ_guard = block_guards.get(succ).copied().flatten();
            let branch_taken =
                succ_guard.and_then(|g| g.eval_branch_taken(edge_state_ref, &src_facts));
            let mut guard_newly_pruned = false;
            if let Some(sg) = succ_guard {
                if branch_taken == Some(true) && !guard_ft_pruned[sg.slot] {
                    guard_ft_pruned[sg.slot] = true;
                    if let Some(prev_s) = block_in.get(succ).and_then(Option::as_ref) {
                        guard_ft_in[sg.slot] = Some((
                            prev_s.clone(),
                            block_aux_in[succ],
                            block_cbv_byte_off_in[succ],
                            block_guard_facts_in[succ],
                        ));
                    }
                    guard_newly_pruned = true;
                }
                if branch_taken == Some(false) && !guard_taken_pruned[sg.slot] {
                    guard_taken_pruned[sg.slot] = true;
                    if let Some(prev_s) = block_in.get(succ).and_then(Option::as_ref) {
                        guard_taken_in[sg.slot] = Some((
                            prev_s.clone(),
                            block_aux_in[succ],
                            block_cbv_byte_off_in[succ],
                            block_guard_facts_in[succ],
                        ));
                    }
                    guard_newly_pruned = true;
                }
            }

            let Some(succ_in) = block_in.get_mut(succ) else {
                continue;
            };
            let mut succ_changed = match succ_in {
                None => {
                    *succ_in = Some(edge_state_ref.clone());
                    if let Some(succ_aux) = block_aux_in.get_mut(succ) {
                        *succ_aux = src_aux;
                    }
                    if let Some(succ_cbv_off) = block_cbv_byte_off_in.get_mut(succ) {
                        *succ_cbv_off = src_cbv_off;
                    }
                    if let Some(succ_facts) = block_guard_facts_in.get_mut(succ) {
                        *succ_facts = src_facts;
                    }
                    true
                }
                Some(existing) => {
                    let aux_changed = block_aux_in.get_mut(succ).is_some_and(|succ_aux| {
                        succ_aux.join_from(&existing.origins, &src_aux, &edge_state_ref.origins)
                    });
                    let cbv_off_changed = block_cbv_byte_off_in
                        .get_mut(succ)
                        .is_some_and(|succ_cbv_off| {
                            succ_cbv_off.join_from(
                                &existing.origins,
                                &src_cbv_off,
                                &edge_state_ref.origins,
                            )
                        });
                    let facts_changed = block_guard_facts_in
                        .get_mut(succ)
                        .is_some_and(|succ_facts| succ_facts.join_from(&src_facts));
                    let state_changed = existing.join_from_with_pool(
                        edge_state_ref,
                        &mut pass1_def_aliases,
                        &mut pass1_divergent_def_aliases,
                        Some(&mut cbv2_pool),
                    );
                    aux_changed || cbv_off_changed || facts_changed || state_changed
                }
            };
            if guard_newly_pruned {
                succ_changed = true;
            }
            if let Some(sg) = succ_guard {
                if guard_ft_pruned[sg.slot]
                    && branch_taken != Some(true)
                    && let Some(ft_slot) = guard_ft_in.get_mut(sg.slot)
                {
                    let ft_changed = match ft_slot {
                        None => {
                            *ft_slot =
                                Some((edge_state_ref.clone(), src_aux, src_cbv_off, src_facts));
                            true
                        }
                        Some((
                            ft_existing,
                            ft_aux_existing,
                            ft_cbv_off_existing,
                            ft_facts_existing,
                        )) => {
                            let a_chg = ft_aux_existing.join_from(
                                &ft_existing.origins,
                                &src_aux,
                                &edge_state_ref.origins,
                            );
                            let c_chg = ft_cbv_off_existing.join_from(
                                &ft_existing.origins,
                                &src_cbv_off,
                                &edge_state_ref.origins,
                            );
                            let f_chg = ft_facts_existing.join_from(&src_facts);
                            let s_chg = ft_existing.join_from_with_pool(
                                edge_state_ref,
                                &mut pass1_def_aliases,
                                &mut pass1_divergent_def_aliases,
                                Some(&mut cbv2_pool),
                            );
                            a_chg || c_chg || f_chg || s_chg
                        }
                    };
                    if ft_changed {
                        succ_changed = true;
                    }
                }
                if guard_taken_pruned[sg.slot]
                    && branch_taken != Some(false)
                    && let Some(tk_slot) = guard_taken_in.get_mut(sg.slot)
                {
                    let tk_changed = match tk_slot {
                        None => {
                            *tk_slot =
                                Some((edge_state_ref.clone(), src_aux, src_cbv_off, src_facts));
                            true
                        }
                        Some((
                            tk_existing,
                            tk_aux_existing,
                            tk_cbv_off_existing,
                            tk_facts_existing,
                        )) => {
                            let a_chg = tk_aux_existing.join_from(
                                &tk_existing.origins,
                                &src_aux,
                                &edge_state_ref.origins,
                            );
                            let c_chg = tk_cbv_off_existing.join_from(
                                &tk_existing.origins,
                                &src_cbv_off,
                                &edge_state_ref.origins,
                            );
                            let f_chg = tk_facts_existing.join_from(&src_facts);
                            let s_chg = tk_existing.join_from_with_pool(
                                edge_state_ref,
                                &mut pass1_def_aliases,
                                &mut pass1_divergent_def_aliases,
                                Some(&mut cbv2_pool),
                            );
                            a_chg || c_chg || f_chg || s_chg
                        }
                    };
                    if tk_changed {
                        succ_changed = true;
                    }
                }
            }
            if succ_changed {
                worklist.insert(succ);
            }
        }
    }

    // Pass 2: Single pass over every non-synthetic block using converged incoming origins to
    // record descriptor uses, tainting, nested pointer chains, and CBV sources.
    let mut collector = AnalysisCollector {
        def_aliases: pass1_def_aliases,
        divergent_def_aliases: pass1_divergent_def_aliases,
        ..AnalysisCollector::default()
    };
    for (bid, block) in cfg.blocks.iter().enumerate() {
        if block.synthetic_exit || block.instr_range.is_empty() {
            continue;
        }
        let mut state = block_in
            .get_mut(bid)
            .and_then(Option::take)
            .unwrap_or_else(|| entry_state.clone());
        let mut aux = block_aux_in.get(bid).copied().unwrap_or_default();
        let mut cbv_byte_off = block_cbv_byte_off_in.get(bid).copied().unwrap_or_default();
        for inst_idx in block.instr_range.clone() {
            let Some(inst) = active.get(inst_idx) else {
                continue;
            };
            step_origin_state(
                shader_bytes,
                &mut state,
                &mut aux,
                &mut cbv_byte_off,
                &mut cbv2_pool,
                &spill_map,
                inst_idx,
                inst,
                stage,
                is_wave32,
                Some(&mut collector),
            );
        }
    }

    // Finalize descriptor fetch suppression & CBV source attribution.
    let AnalysisCollector {
        mut out,
        tainted_defs,
        def_parents,
        def_aliases,
        divergent_def_aliases,
        direct_descriptor_defs,
        raw_descriptor_defs,
        divergent_descriptor_defs,
        buffer_load_uses,
        cbv_ptr_loads,
        direct_root_cbvs,
        ..
    } = collector;

    for def_idx in direct_descriptor_defs {
        mark_untainted_def_and_parents(
            def_idx,
            true,
            &def_parents,
            &def_aliases,
            None,
            &tainted_defs,
            &mut out.vsharp_fetch_insts,
        );
    }

    for def_idx in raw_descriptor_defs {
        mark_untainted_def_and_parents(
            def_idx,
            false,
            &def_parents,
            &def_aliases,
            None,
            &tainted_defs,
            &mut out.vsharp_fetch_insts,
        );
    }

    for def_idx in divergent_descriptor_defs {
        mark_untainted_def_and_parents(
            def_idx,
            false,
            &def_parents,
            &def_aliases,
            Some(&divergent_def_aliases),
            &tainted_defs,
            &mut out.vsharp_fetch_insts,
        );
    }

    for buf_use in buffer_load_uses {
        if buf_use.source.is_some() {
            // `s_buffer_load_*` consumes a 128-bit hardware V# descriptor from a known
            // descriptor table or dynamic heap. Always suppress its V# load(s) and attribute
            // the CBV read even if a V# word (e.g. `num_records` / stride) or a copied SGPR
            // pair was also inspected by scalar/vector ALU or comparisons (S41 / #917).
            mark_untainted_def_and_parents(
                buf_use.def_inst_idx,
                true,
                &def_parents,
                &def_aliases,
                None,
                &tainted_defs,
                &mut out.vsharp_fetch_insts,
            );
            if let Some(key) = buf_use.cbv_key {
                out.indirect_smem_cbv_keys.insert(buf_use.inst_idx, key);
                if let Some(src) = buf_use.source {
                    out.cbv_sources.entry(key).or_insert(src);
                }
            }
        } else if !tainted_defs.contains(&buf_use.def_inst_idx)
            || out.vsharp_fetch_insts.contains(&buf_use.def_inst_idx)
        {
            mark_untainted_def_and_parents(
                buf_use.def_inst_idx,
                false,
                &def_parents,
                &def_aliases,
                None,
                &tainted_defs,
                &mut out.vsharp_fetch_insts,
            );
            if let Some(key) = buf_use.cbv_key {
                out.indirect_smem_cbv_keys.insert(buf_use.inst_idx, key);
            }
        }
    }

    // 2-level CBV pointer loads (`s_load_dwordx2` from table -> `s_load_dword*` reading CBV data):
    // any inner load that was NOT itself a descriptor fetch reads CBV data from its pointer's table slot.
    for ptr_load in cbv_ptr_loads {
        if !out.vsharp_fetch_insts.contains(&ptr_load.inst_idx) {
            if !tainted_defs.contains(&ptr_load.ptr_def) {
                mark_untainted_def_and_parents(
                    ptr_load.ptr_def,
                    false,
                    &def_parents,
                    &def_aliases,
                    None,
                    &tainted_defs,
                    &mut out.vsharp_fetch_insts,
                );
            }
            out.indirect_smem_cbv_keys
                .insert(ptr_load.inst_idx, ptr_load.cbv_key);
            out.cbv_sources
                .entry(ptr_load.cbv_key)
                .or_insert(ptr_load.source);
        }
    }

    // Direct root-descriptor CBV loads (`s_load_dword*` / `s_buffer_load_*` on a `UserTable` SGPR)
    // that were not suppressed as descriptor/pointer fetches.
    // When every remaining load on a `user_sgpr` uses a 32-bit table pointer (`sbase_hi` is a
    // constant) at 32-byte-aligned descriptor-slot boundaries (descriptor-width `s_load_dwordx4/x8`
    // or explicit multiple-of-32 SALU table pointer offset), emit v2 `table_byte_offset` (#1471)
    // for non-zero slots so the runtime joins the exact descriptor slot instead of falling back to 0.
    let mut direct_by_sgpr: BTreeMap<u32, Vec<DirectRootCbvLoad>> = BTreeMap::new();
    for load in direct_root_cbvs {
        if !out.vsharp_fetch_insts.contains(&load.inst_idx)
            && !out.indirect_smem_cbv_keys.contains_key(&load.inst_idx)
        {
            direct_by_sgpr.entry(load.user_sgpr).or_default().push(load);
        }
    }
    for (user_sgpr, loads) in direct_by_sgpr {
        let all_table_slot_loads = loads.iter().all(|l| {
            l.is_32bit_table_ptr
                && l.const_byte_offset.is_some_and(|off| off >= 0 && off % 32 == 0)
                && (l.load_dwords >= 4 || (l.ptr_byte_offset > 0 && l.ptr_byte_offset % 32 == 0))
        });
        if all_table_slot_loads {
            for load in loads {
                let off = load.const_byte_offset.unwrap_or(0) as u32;
                let tbo = if off > 0 { Some(off) } else { None };
                let key = CbvKey {
                    base_sbase: 0,
                    user_sgpr: Some(user_sgpr),
                    table_offset: tbo.map(|v| v as i32),
                    dynamic_heap: None,
                    cbv_indexed_heap: None,
                    lane_indexed_heap: None,
                    cbv2_outer: None,
                };
                out.indirect_smem_cbv_keys.insert(load.inst_idx, key);
                out.cbv_sources
                    .entry(key)
                    .or_insert(WgslBindingSource::RootDescriptor {
                        user_sgpr,
                        table_byte_offset: tbo,
                    });
            }
        } else {
            let key = CbvKey {
                base_sbase: 0,
                user_sgpr: Some(user_sgpr),
                table_offset: None,
                dynamic_heap: None,
                cbv_indexed_heap: None,
                lane_indexed_heap: None,
                cbv2_outer: None,
            };
            for load in loads {
                out.indirect_smem_cbv_keys.insert(load.inst_idx, key);
            }
            out.cbv_sources
                .entry(key)
                .or_insert(WgslBindingSource::RootDescriptor {
                    user_sgpr,
                    table_byte_offset: None,
                });
        }
    }

    out
}

#[cfg(test)]
mod cbv_byte_stride_tests {
    use super::*;
    use crate::convert::ShaderStage;
    use crate::rdna2_to_wgsl::{
        Rdna2StageOverride, Rdna2TranslateOptions, translate_rdna2_to_wgsl,
    };
    use crate::reflect::{
        SidecarBuildOptions, SidecarStageInput, StageReflectionSidecar,
        validate_bindless_binding_strides,
    };

    fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
        (0b1011_1110_1u32 << 23)
            | (u32::from(sdst & 0x7F) << 16)
            | (u32::from(op) << 8)
            | u32::from(ssrc0)
    }

    fn enc_sopk(op: u8, sdst: u8, simm16: i16) -> u32 {
        (0b1011u32 << 28)
            | (u32::from(op & 0x1F) << 23)
            | (u32::from(sdst & 0x7F) << 16)
            | u32::from(simm16 as u16)
    }

    fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
        (0b10u32 << 30)
            | (u32::from(op & 0x7F) << 23)
            | (u32::from(sdst & 0x7F) << 16)
            | (u32::from(ssrc1) << 8)
            | u32::from(ssrc0)
    }

    fn enc_sopp(op: u8, simm16: u16) -> u32 {
        (0b1011_1111_1u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
    }

    fn enc_smem(op: u8, sdata: u8, sbase: u8, soffset: u8, offset: i32) -> [u32; 2] {
        let w0 = (0b1111_01u32 << 26)
            | (u32::from(op) << 18)
            | (u32::from(sdata & 0x7F) << 6)
            | u32::from(sbase & 0x3F);
        let w1 = (u32::from(soffset & 0x7F) << 25) | ((offset as u32) & 0x001F_FFFF);
        [w0, w1]
    }

    fn enc_mimg_load(vaddr: u8, vdata: u8, srsrc: u8) -> [u32; 2] {
        let w0 = (0b1111_00u32 << 26) | (0xFu32 << 8) | (1u32 << 3);
        let w1 = (u32::from(srsrc & 0x1F) << 16) | (u32::from(vdata) << 8) | u32::from(vaddr);
        [w0, w1]
    }

    fn enc_mimg_sample_lz(vaddr: u8, vdata: u8, srsrc: u8, ssamp: u8) -> [u32; 2] {
        let w0 = (0b1111_00u32 << 26) | (0x27u32 << 18) | (0xFu32 << 8) | (1u32 << 3);
        let w1 = (u32::from(ssamp & 0x1F) << 21)
            | (u32::from(srsrc & 0x1F) << 16)
            | (u32::from(vdata) << 8)
            | u32::from(vaddr);
        [w0, w1]
    }

    fn enc_exp_mrt0(v0: u8, v1: u8, v2: u8, v3: u8) -> [u32; 2] {
        // EXP: target=0 (mrt0), en=0xF, done=1
        let w0 = (0b1111_10u32 << 26) | (1u32 << 11) | 0xFu32;
        let w1 = u32::from(v0)
            | (u32::from(v1) << 8)
            | (u32::from(v2) << 16)
            | (u32::from(v3) << 24);
        [w0, w1]
    }

    fn translate_stage(
        words: &[u32],
        stage: Rdna2StageOverride,
    ) -> crate::rdna2_to_wgsl::Rdna2WgslOutput {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        translate_rdna2_to_wgsl(
            &bytes,
            &Rdna2TranslateOptions {
                stage,
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("RDNA2 translation should succeed")
    }

    fn assert_naga_and_sidecar_valid(
        out: &crate::rdna2_to_wgsl::Rdna2WgslOutput,
        stage: ShaderStage,
    ) {
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        let module = naga::front::wgsl::parse_str(&out.wgsl).expect("WGSL must parse in Naga");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .expect("WGSL must pass Naga round-trip validation");

        let stride_violations = validate_bindless_binding_strides(&out.bindings);
        assert!(
            stride_violations.is_empty(),
            "expected 0 bindless stride violations, got: {stride_violations:?}"
        );

        let sidecar = StageReflectionSidecar::build(
            &[SidecarStageInput {
                hash: 0x0000_0000_0000_c001,
                stage,
                bindings: &out.bindings,
                vertex_input_mode: &out.binding_summary.vertex_input_mode,
                vertex_inputs: &out.vertex_inputs,
                mesh_output: out.mesh_output,
                rt_arena: out.rt_arena,
                ro_pack: out.ro_pack.as_ref(),
                st_spill: out.st_spill.as_ref(),
                rect_list_expanded: out.rect_list_expanded,
                vs_outputs: &out.vs_outputs,
                ps_inputs: &out.ps_inputs,
            }],
            &SidecarBuildOptions::default(),
        );
        let sidecar_errors = sidecar.validate();
        assert!(
            sidecar_errors.is_empty(),
            "expected 0 sidecar validation errors, got: {sidecar_errors:?}"
        );
    }

    #[test]
    fn pixel_and_neg4_cbv_indexed_texture_and_sampler_emit_stride_1() {
        // Pixel stage (user data starts at s8):
        //   s[12:13] = resource heap base from s9
        //   s[14:15] = sampler heap base from s10
        //   s[16:19] = CBV V# from Table(s8, 0)
        //   s_and_b32 s20, s11, -4                         ; root-constant byte offset (stride = 1)
        //   s_buffer_load_dwordx2 s[24:25], s[16:19], s20  ; s24 @ +0, s25 @ +4
        //   s_lshl_b32 s24, s24, 5                         ; T# stride 32
        //   s_lshl_b32 s25, s25, 4                         ; S# stride 16
        //   s_load_dwordx8 s[32:39], s[12:13], s24
        //   s_load_dwordx4 s[40:43], s[14:15], s25
        //   image_sample_lz v[4:7], v0, s[32:39], s[40:43]
        //   exp mrt0, v4, v5, v6, v7 done
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 12, 9));
        w.push(enc_sop1(0x03, 13, 0x80));
        w.push(enc_sop1(0x03, 14, 10));
        w.push(enc_sop1(0x03, 15, 0x80));
        w.extend_from_slice(&enc_smem(0x02, 16, 4, 0x7D, 0)); // sbase=4 -> s[8:9]
        w.push(enc_sop2(0x0E, 20, 11, 196)); // s_and_b32 s20, s11, -4 (inline -4 = 196)
        w.extend_from_slice(&enc_smem(0x09, 24, 8, 20, 0)); // s_buffer_load_dwordx2 s[24:25], s[16:19], s20
        w.push(enc_sop2(0x1E, 24, 24, 128 + 5));
        w.push(enc_sop2(0x1E, 25, 25, 128 + 4));
        w.extend_from_slice(&enc_smem(0x03, 32, 6, 24, 0)); // T# from s[12:13]
        w.extend_from_slice(&enc_smem(0x02, 40, 7, 25, 0)); // S# from s[14:15]
        w.extend_from_slice(&enc_mimg_sample_lz(0, 4, 8, 10));
        w.extend_from_slice(&enc_exp_mrt0(4, 5, 6, 7));
        w.push(enc_sopp(0x01, 0));

        let out = translate_stage(&w, Rdna2StageOverride::Pixel);
        assert_naga_and_sidecar_valid(&out, ShaderStage::Fragment);

        let tex = out
            .bindings
            .iter()
            .find(|b| b.kind == "texture_2d")
            .expect("expected texture_2d binding");
        assert_eq!(
            tex.source,
            Some(WgslBindingSource::CbvIndexedResourceHeap(
                CbvIndexedHeapSource {
                    cbv: CbvRefSource::Table {
                        user_sgpr: 8,
                        table_byte_offset: 0,
                    },
                    byte_offset: 0,
                    shift: 5,
                    bit_offset: 0,
                    mask: u32::MAX,
                    stride: 32,
                    index_offset: Some(CbvRootIndexOffset {
                        user_sgpr: 11,
                        stride: 1,
                    }),
                }
            ))
        );
        assert_eq!(tex.unresolved_reason, None);

        let samp = out
            .bindings
            .iter()
            .find(|b| b.kind == "sampler")
            .expect("expected sampler binding");
        assert_eq!(
            samp.source,
            Some(WgslBindingSource::CbvIndexedSamplerHeap(
                CbvIndexedHeapSource {
                    cbv: CbvRefSource::Table {
                        user_sgpr: 8,
                        table_byte_offset: 0,
                    },
                    byte_offset: 4,
                    shift: 4,
                    bit_offset: 0,
                    mask: u32::MAX,
                    stride: 16,
                    index_offset: Some(CbvRootIndexOffset {
                        user_sgpr: 11,
                        stride: 1,
                    }),
                }
            ))
        );
        assert_eq!(samp.unresolved_reason, None);
    }

    #[test]
    fn commuted_literal_mask_and_const_adds_accumulate_cb_byte_offset() {
        // Tests commuted literal `0xFFFF_FFFC` + `s_add_u32` + `s_addk_i32` + `s_mov_b32` +
        // `s_buffer_load_dword offset:8`: total cb_byte_offset = 16 + 12 + 8 = 36, stride = 1.
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 12, 9));
        w.push(enc_sop1(0x03, 13, 0x80));
        w.extend_from_slice(&enc_smem(0x02, 16, 4, 0x7D, 0)); // CBV V# from Table(s8, 0)
        w.push(enc_sop2(0x0E, 20, 0xFF, 11)); // s_and_b32 s20, 0xFFFFFFFC, s11 (commuted!)
        w.push(0xFFFF_FFFC);
        w.push(enc_sop2(0x00, 20, 20, 128 + 16)); // s_add_u32 s20, s20, 16
        w.push(enc_sopk(0x0F, 20, 12)); // s_addk_i32 s20, 12
        w.push(enc_sop1(0x03, 21, 20)); // s_mov_b32 s21, s20
        w.extend_from_slice(&enc_smem(0x08, 24, 8, 21, 8)); // s_buffer_load_dword s24, s[16:19], s21 offset:8
        w.push(enc_sop2(0x1E, 24, 24, 128 + 5));
        w.extend_from_slice(&enc_smem(0x03, 32, 6, 24, 0));
        w.extend_from_slice(&enc_mimg_load(0, 4, 8));
        w.extend_from_slice(&enc_exp_mrt0(4, 5, 6, 7));
        w.push(enc_sopp(0x01, 0));

        let out = translate_stage(&w, Rdna2StageOverride::Pixel);
        assert_naga_and_sidecar_valid(&out, ShaderStage::Fragment);

        let tex = out
            .bindings
            .iter()
            .find(|b| b.kind == "texture_2d")
            .expect("expected texture_2d binding");
        assert_eq!(
            tex.source,
            Some(WgslBindingSource::CbvIndexedResourceHeap(
                CbvIndexedHeapSource {
                    cbv: CbvRefSource::Table {
                        user_sgpr: 8,
                        table_byte_offset: 0,
                    },
                    byte_offset: 36,
                    shift: 5,
                    bit_offset: 0,
                    mask: u32::MAX,
                    stride: 32,
                    index_offset: Some(CbvRootIndexOffset {
                        user_sgpr: 11,
                        stride: 1,
                    }),
                }
            ))
        );
    }

    #[test]
    fn andn2_3_and_indexed_cbv_ptr_add_emit_stride_1() {
        // `s_andn2_b32 s20, s11, 3` (`s11 & ~3`) added into a 2-level CBV base VA (`TableDesc`)
        // via `s_add_u32` + `s_addc_u32` -> `IndexedCbvPtr` with `stride: 1` -> `s_load_dword`.
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 12, 9));
        w.push(enc_sop1(0x03, 13, 0x80));
        w.extend_from_slice(&enc_smem(0x01, 16, 4, 0x7D, 0)); // s_load_dwordx2 s[16:17], s[8:9], 0 (CBV ptr)
        w.push(enc_sop2(0x14, 20, 11, 128 + 3)); // s_andn2_b32 s20, s11, 3
        w.push(enc_sop2(0x00, 16, 16, 20)); // s_add_u32 s16, s16, s20 -> IndexedCbvPtr(stride=1)
        w.push(enc_sop2(0x04, 17, 17, 128)); // s_addc_u32 s17, s17, 0
        w.extend_from_slice(&enc_smem(0x00, 24, 8, 0x7D, 16)); // s_load_dword s24, s[16:17], 16
        w.push(enc_sop2(0x1E, 24, 24, 128 + 5));
        w.extend_from_slice(&enc_smem(0x03, 32, 6, 24, 0));
        w.extend_from_slice(&enc_mimg_load(0, 4, 8));
        w.extend_from_slice(&enc_exp_mrt0(4, 5, 6, 7));
        w.push(enc_sopp(0x01, 0));

        let out = translate_stage(&w, Rdna2StageOverride::Pixel);
        assert_naga_and_sidecar_valid(&out, ShaderStage::Fragment);

        let tex = out
            .bindings
            .iter()
            .find(|b| b.kind == "texture_2d")
            .expect("expected texture_2d binding");
        assert_eq!(
            tex.source,
            Some(WgslBindingSource::CbvIndexedResourceHeap(
                CbvIndexedHeapSource {
                    cbv: CbvRefSource::Table {
                        user_sgpr: 8,
                        table_byte_offset: 0,
                    },
                    byte_offset: 16,
                    shift: 5,
                    bit_offset: 0,
                    mask: u32::MAX,
                    stride: 32,
                    index_offset: Some(CbvRootIndexOffset {
                        user_sgpr: 11,
                        stride: 1,
                    }),
                }
            ))
        );
    }

    #[test]
    fn negative_invalid_masks_unmasked_unaligned_and_system_sgpr_do_not_emit_stride_1() {
        // 1. Invalid masks: -3 (0xFFFFFFFD), -2 (0xFFFFFFFE), -8 (0xFFFFFFF8) must NOT match stride=1.
        for bad_mask in [0xFFFF_FFFDu32, 0xFFFF_FFFEu32, 0xFFFF_FFF8u32] {
            let mut w = Vec::new();
            w.push(enc_sop1(0x03, 12, 9));
            w.push(enc_sop1(0x03, 13, 0x80));
            w.extend_from_slice(&enc_smem(0x02, 16, 4, 0x7D, 0));
            w.push(enc_sop2(0x0E, 20, 11, 0xFF));
            w.push(bad_mask);
            w.extend_from_slice(&enc_smem(0x08, 24, 8, 20, 0));
            w.push(enc_sop2(0x1E, 24, 24, 128 + 5));
            w.extend_from_slice(&enc_smem(0x03, 32, 6, 24, 0));
            w.extend_from_slice(&enc_mimg_load(0, 4, 8));
            w.extend_from_slice(&enc_exp_mrt0(4, 5, 6, 7));
            w.push(enc_sopp(0x01, 0));

            let out = translate_stage(&w, Rdna2StageOverride::Pixel);
            assert_naga_and_sidecar_valid(&out, ShaderStage::Fragment);
            let tex = out
                .bindings
                .iter()
                .find(|b| b.kind == "texture_2d")
                .expect("expected texture_2d binding");
            assert_eq!(
                tex.source, None,
                "mask {bad_mask:#010x} must NOT falsely emit stride=1"
            );
            assert_eq!(tex.unresolved_reason, Some("dynamic_offset_unbounded"));
        }

        // 2. Unaligned constant add (+2) after `s_and_b32 s11, -4` must NOT emit stride=1.
        {
            let mut w = Vec::new();
            w.push(enc_sop1(0x03, 12, 9));
            w.push(enc_sop1(0x03, 13, 0x80));
            w.extend_from_slice(&enc_smem(0x02, 16, 4, 0x7D, 0));
            w.push(enc_sop2(0x0E, 20, 11, 196)); // s_and_b32 s20, s11, -4
            w.push(enc_sop2(0x00, 20, 20, 128 + 2)); // s_add_u32 s20, s20, 2 (misaligned!)
            w.extend_from_slice(&enc_smem(0x08, 24, 8, 20, 0));
            w.push(enc_sop2(0x1E, 24, 24, 128 + 5));
            w.extend_from_slice(&enc_smem(0x03, 32, 6, 24, 0));
            w.extend_from_slice(&enc_mimg_load(0, 4, 8));
            w.extend_from_slice(&enc_exp_mrt0(4, 5, 6, 7));
            w.push(enc_sopp(0x01, 0));

            let out = translate_stage(&w, Rdna2StageOverride::Pixel);
            assert_naga_and_sidecar_valid(&out, ShaderStage::Fragment);
            let tex = out
                .bindings
                .iter()
                .find(|b| b.kind == "texture_2d")
                .expect("expected texture_2d binding");
            assert_eq!(tex.source, None);
            assert_eq!(tex.unresolved_reason, Some("dynamic_offset_unbounded"));
        }

        // 3. System SGPR (`s2`, below pixel user-data base s8) masked with -4 must NOT emit stride=1.
        {
            let mut w = Vec::new();
            w.push(enc_sop1(0x03, 12, 9));
            w.push(enc_sop1(0x03, 13, 0x80));
            w.extend_from_slice(&enc_smem(0x02, 16, 4, 0x7D, 0));
            w.push(enc_sop2(0x0E, 20, 2, 196)); // s_and_b32 s20, s2 (system SGPR!), -4
            w.extend_from_slice(&enc_smem(0x08, 24, 8, 20, 0));
            w.push(enc_sop2(0x1E, 24, 24, 128 + 5));
            w.extend_from_slice(&enc_smem(0x03, 32, 6, 24, 0));
            w.extend_from_slice(&enc_mimg_load(0, 4, 8));
            w.extend_from_slice(&enc_exp_mrt0(4, 5, 6, 7));
            w.push(enc_sopp(0x01, 0));

            let out = translate_stage(&w, Rdna2StageOverride::Pixel);
            assert_naga_and_sidecar_valid(&out, ShaderStage::Fragment);
            let tex = out
                .bindings
                .iter()
                .find(|b| b.kind == "texture_2d")
                .expect("expected texture_2d binding");
            assert_eq!(tex.source, None);
            assert_eq!(tex.unresolved_reason, Some("dynamic_offset_unbounded"));
        }
    }

    #[test]
    fn cbv_byte_offset_state_join_is_monotonic() {
        let m1 = CbvMaskedByteOffset {
            user_sgpr: 11,
            byte_offset: 16,
        };
        let m2 = CbvMaskedByteOffset {
            user_sgpr: 11,
            byte_offset: 32,
        };
        let mut dst = CbvByteOffsetState::default();
        let mut src = CbvByteOffsetState::default();
        src.set(20, Some(m1));

        let mut dst_origins = [SgprOrigin::Unwritten; TRACKED_SGPR_COUNT];
        let mut src_origins = [SgprOrigin::Unwritten; TRACKED_SGPR_COUNT];
        src_origins[20] = SgprOrigin::UserTable {
            user_sgpr: 11,
            byte_offset: 16,
        };

        // Unwritten + Some(m1) -> Some(m1)
        assert!(dst.join_from(&dst_origins, &src, &src_origins));
        assert_eq!(dst.get(20), Some(m1));

        // Same value on both non-Unwritten arms -> stable (no change)
        dst_origins[20] = src_origins[20];
        assert!(!dst.join_from(&dst_origins, &src, &src_origins));
        assert_eq!(dst.get(20), Some(m1));

        // Conflicting offset on another arm -> drops monotonically to None
        src.set(20, Some(m2));
        assert!(dst.join_from(&dst_origins, &src, &src_origins));
        assert_eq!(dst.get(20), None);
        // Joining again stays None (fixed point)
        assert!(!dst.join_from(&dst_origins, &src, &src_origins));
    }

}
