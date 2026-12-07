//! Shared helper routines and masked CBV byte-offset side-state for `origin_analysis`.

use std::collections::BTreeSet;

use super::super::origin_lattice::*;
use super::super::types::{CbvRefSource, CbvRootIndexOffset};
use super::super::unresolved_reason::{UnresolvedReason, join_unresolved_reason};
use super::origin_analysis_lane::{LaneAuxState, WritelaneSpillMap};

#[inline]
pub(super) fn operand_reason(state: &OriginState, src: u8) -> UnresolvedReason {
    if src <= MAX_TRACKED_SGPR {
        state.sgpr_reason(src)
    } else {
        UnresolvedReason::UnwrittenSgpr
    }
}

#[inline]
pub(super) fn salu_unknown_reason(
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
pub(super) const fn tighten_bound(a: u8, b: u8) -> u8 {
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
pub(super) fn operand_u32_bound(state: &OriginState, src: u8, literal: Option<u32>) -> u8 {
    let from_reg = if src <= MAX_TRACKED_SGPR {
        state.sgpr_bound(src)
    } else {
        0
    };
    let from_const = resolve_const_u32_with_m0(src, literal, state)
        .filter(|&v| v < u32::from(MAX_BOUNDED_CBV_HEAP_ELEMS))
        .map_or(0, |v| (v + 1) as u8);
    tighten_bound(from_reg, from_const)
}

/// Form a `BoundedByteOffset` (`idx * 4 + base_byte_offset`) when `idx_src` has a proven upper
/// bound `1..=MAX_BOUNDED_CBV_HEAP_ELEMS`, supporting `Unknown`, `CbvDword`, 1/2-level CBV
/// `TableDesc`, and in-place `s_lshl_b32 sR, sR, 2` (`idx_shifted_by_2: true` when `sdst == idx_src`).
pub(super) fn try_make_bounded_byte_offset(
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
pub(super) fn is_all_ones_exec_src(src: u8, literal: Option<u32>, is_64: bool, state: &OriginState) -> bool {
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
pub(super) fn apply_v_mov_b32(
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
        } else if src0 == 124 {
            clear_vgpr_origins(state, vdst);
            aux.clear_vgpr(spill_map, vdst);
            if let Some(v) = state.m0_const {
                state.set_vgpr_origin(
                    vdst,
                    SgprOrigin::ConstImmediate {
                        def_inst_idx: inst_idx,
                        value: Some(v),
                    },
                );
            }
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
    } else if src0 == 124 {
        state.m0_const.map_or(SgprOrigin::Unknown, |v| {
            SgprOrigin::ConstImmediate {
                def_inst_idx: inst_idx,
                value: Some(v),
            }
        })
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
pub(super) fn apply_v_swap_b32(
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

pub(super) fn record_matching_desc_word_defs(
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
pub(super) fn resolve_const_u32_with_m0(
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
pub(super) fn resolve_src_origin_with_m0(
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
pub(super) struct CbvMaskedByteOffset {
    pub(super) user_sgpr: u32,
    pub(super) byte_offset: u32,
}

impl CbvMaskedByteOffset {
    #[inline]
    pub(super) fn add_const_offset(self, delta: i32) -> Option<Self> {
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
///
/// Separately tracks SGPRs proven to hold exactly `root_const(user_sgpr) + byte_offset`
/// (unmasked, `byte_offset % 4 == 0`): seeded for live-on-entry user SGPRs and carried by
/// `s_mov_b32` / constant `s_add` / `s_addk_i32` (also in place). Any other write clears it. Only an
/// SMEM `soffset` consumes it, where the ignored address LSBs make it equal to the masked form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CbvByteOffsetState {
    present: u128,
    slots: [Option<CbvMaskedByteOffset>; TRACKED_SGPR_COUNT],
    exact_present: u128,
    exact_slots: [Option<CbvMaskedByteOffset>; TRACKED_SGPR_COUNT],
}

impl Default for CbvByteOffsetState {
    fn default() -> Self {
        Self {
            present: 0,
            slots: [None; TRACKED_SGPR_COUNT],
            exact_present: 0,
            exact_slots: [None; TRACKED_SGPR_COUNT],
        }
    }
}

impl CbvByteOffsetState {
    #[inline]
    pub(super) fn get(&self, reg: u8) -> Option<CbvMaskedByteOffset> {
        if reg <= MAX_TRACKED_SGPR && ((self.present >> reg) & 1) != 0 {
            self.slots[usize::from(reg)]
        } else {
            None
        }
    }

    /// Sets the masked offset of `reg` and drops its exact offset (every SGPR write lands here or
    /// in [`Self::clear`]; exact copies re-add theirs with [`Self::set_exact`] afterwards).
    #[inline]
    pub(super) fn set(&mut self, reg: u8, val: Option<CbvMaskedByteOffset>) {
        if reg <= MAX_TRACKED_SGPR {
            self.slots[usize::from(reg)] = val;
            if val.is_some() {
                self.present |= 1u128 << reg;
            } else {
                self.present &= !(1u128 << reg);
            }
            self.exact_slots[usize::from(reg)] = None;
            self.exact_present &= !(1u128 << reg);
        }
    }

    #[inline]
    pub(super) fn clear(&mut self, reg: u8) {
        self.set(reg, None);
    }

    #[inline]
    pub(super) fn get_exact(&self, reg: u8) -> Option<CbvMaskedByteOffset> {
        if reg <= MAX_TRACKED_SGPR && ((self.exact_present >> reg) & 1) != 0 {
            self.exact_slots[usize::from(reg)]
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn set_exact(&mut self, reg: u8, val: Option<CbvMaskedByteOffset>) {
        if reg <= MAX_TRACKED_SGPR {
            self.exact_slots[usize::from(reg)] = val;
            if val.is_some() {
                self.exact_present |= 1u128 << reg;
            } else {
                self.exact_present &= !(1u128 << reg);
            }
        }
    }

    /// Strictly monotonic CFG join paired with `OriginState::origins` (must run BEFORE
    /// `OriginState::join_from` so `SgprOrigin::Unwritten` bottom status is visible).
    pub(super) fn join_from(
        &mut self,
        dst_origins: &[SgprOrigin; TRACKED_SGPR_COUNT],
        other: &Self,
        src_origins: &[SgprOrigin; TRACKED_SGPR_COUNT],
    ) -> bool {
        let mut changed = false;
        let join = |r: usize, cur: Option<CbvMaskedByteOffset>, src| {
            if matches!(dst_origins[r], SgprOrigin::Unwritten) {
                src
            } else if matches!(src_origins[r], SgprOrigin::Unwritten) || cur == src {
                cur
            } else {
                None
            }
        };
        let mut mask = self.present | other.present;
        while mask != 0 {
            let r = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if r >= TRACKED_SGPR_COUNT {
                break;
            }
            let cur = self.slots[r];
            let joined = join(r, cur, other.slots[r]);
            if joined != cur {
                let exact = self.get_exact(r as u8);
                self.set(r as u8, joined);
                self.set_exact(r as u8, exact);
                changed = true;
            }
        }
        let mut mask = self.exact_present | other.exact_present;
        while mask != 0 {
            let r = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if r >= TRACKED_SGPR_COUNT {
                break;
            }
            let cur = self.exact_slots[r];
            let joined = join(r, cur, other.exact_slots[r]);
            if joined != cur {
                self.set_exact(r as u8, joined);
                changed = true;
            }
        }
        changed
    }
}

#[inline]
pub(super) fn mask_dword_aligned_origin(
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
pub(super) fn combine_add_masked_cbv_byte_offset(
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
