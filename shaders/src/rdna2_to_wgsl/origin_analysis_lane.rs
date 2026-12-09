//! Per-lane VGPR/SGPR provenance helpers for `origin_analysis.rs` (#663, #2419).
//!
//! Keeps lane-derived SGPR tracking (`LaneAuxState`), dynamic-lane `v_readlane_b32`
//! spill disambiguation (`writelane_vgpr_mask`), distinct-operand lane addition fixes,
//! wave-ballot bit-scan propagation (`s_ff1_i32_b32` / `s_flbit_*` / `s_bcnt*`), and
//! per-lane struct-array CBV read provenance cohesive and zero-alloc without growing
//! `origin_analysis.rs` or modifying shared lattice/ABI modules.

use crate::rdna2::{Rdna2Detail, Rdna2Instruction};

use super::super::origin_lattice::*;
use super::super::types::{
    DEFAULT_LANE_INDEXED_WINDOW, LaneIndexedHeapSource, MAX_LANE_INDEXED_WINDOW,
};

/// Maximum number of `v_writelane_b32`-targeted VGPRs tracked for per-lane SGPR spill
/// restoration in `LaneAuxState` (fixed inline array so `LaneAuxState` stays `Copy` + zero-alloc).
pub(super) const MAX_LANE_SPILL_VGPRS: usize = 8;

/// Pre-scanned table of VGPRs ever targeted by `v_writelane_b32` (`Vop3` op `0x361`).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct WritelaneSpillMap {
    /// 256-bit mask of VGPRs ever targeted by `v_writelane_b32`.
    pub(super) vgpr_mask: [u64; 4],
    /// Compact mapping of up to `MAX_LANE_SPILL_VGPRS` writelane VGPR indices to slot `0..slot_count`.
    pub(super) slots: [u8; MAX_LANE_SPILL_VGPRS],
    pub(super) slot_count: u8,
}

impl WritelaneSpillMap {
    #[inline]
    pub(super) const fn is_writelane_vgpr(&self, vgpr: u8) -> bool {
        let v = vgpr as usize;
        ((self.vgpr_mask[v >> 6] >> (v & 63)) & 1) != 0
    }

    #[inline]
    pub(super) fn slot_of(&self, vgpr: u8) -> Option<usize> {
        let count = usize::from(self.slot_count);
        for idx in 0..count {
            if self.slots[idx] == vgpr {
                return Some(idx);
            }
        }
        None
    }
}

/// Tracks an in-progress 3-XOR in-place SGPR swap (`a ^= b; b ^= a; a ^= b`) for `LaneAuxState`
/// so swapping a lane-derived SGPR with a non-lane SGPR preserves exact lane-ness without
/// cross-tainting the non-lane partner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PendingXorLane {
    /// After step 1: `xr = a ^ b`, `other` still holds `b`.
    Step1 {
        xr: u8,
        other: u8,
        a_lane: bool,
        b_lane: bool,
    },
    /// After step 2: `xr` still holds `a ^ b`, `other` now holds `a`.
    Step2 { xr: u8, other: u8, b_lane: bool },
}

/// Compact zero-alloc per-block auxiliary state paired with `OriginState`.
///
/// Tracks which SGPRs (`0..=MAX_TRACKED_SGPR`, max `107 < 128`) are provably derived
/// from a per-lane VGPR value (`LaneIndex` / `ScaledLaneIndex` / scalar integer or
/// bitwise arithmetic on a lane-derived SGPR) even after `OriginState::origins[reg]`
/// conservatively drops to `SgprOrigin::Unknown` (for instance, `ScaledLaneIndex +
/// struct_field_offset >= 32` for CBV struct-array indexing or loop-carried bitmask
/// updates like `s_xor_b32 mask, (1 << bit), mask`), plus zero-alloc VGPR spill/restore
/// (`v_writelane_b32`/`v_readlane_b32`/`v_mov_b32`) and 3-XOR swap tracking.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct LaneAuxState {
    pub(super) lane_derived_sgprs: u128,
    /// Per `(spill_slot, lane)` bitmask (lanes `0..64`): bit `lane` is 1 iff the SGPR spilled
    /// into `(slot, lane)` via `v_writelane_b32` is lane-derived. Invariant: `bits & !written == 0`.
    pub(super) spilled_lane_bits: [u64; MAX_LANE_SPILL_VGPRS],
    /// Per `(spill_slot, lane)` written-mask for strictly monotonic 3-state CFG join.
    pub(super) spilled_lane_written: [u64; MAX_LANE_SPILL_VGPRS],
    /// 256-bit mask of VGPRs holding a uniform copy of a lane-derived SGPR (`v_mov_b32 v, s`).
    pub(super) uniform_vgpr_lane: [u64; 4],
    /// 256-bit written-mask for strictly monotonic 3-state CFG join of `uniform_vgpr_lane`.
    pub(super) uniform_vgpr_written: [u64; 4],
    pub(super) pending_xor_lane: Option<PendingXorLane>,
    /// Proven constant value of hardware `scc` (`Some(0)` or `Some(1)`) on the outgoing edge of
    /// `s_cbranch_scc0` / `s_cbranch_scc1`, cleared on any SCC-modifying instruction.
    /// Enables `s_mov_b32 sFlag, src_scc` on a branch target to materialize `ConstImmediate(0/1)`.
    pub(super) scc_const: Option<u8>,
}

impl LaneAuxState {
    #[inline]
    pub(super) const fn is_set(&self, reg: u8) -> bool {
        reg <= MAX_TRACKED_SGPR && ((self.lane_derived_sgprs >> reg) & 1) != 0
    }

    #[inline]
    fn clear_pending_xor_for(&mut self, reg: u8) {
        let touches = match self.pending_xor_lane {
            Some(PendingXorLane::Step1 { xr, other, .. })
            | Some(PendingXorLane::Step2 { xr, other, .. }) => reg == xr || reg == other,
            None => false,
        };
        if touches {
            self.pending_xor_lane = None;
        }
    }

    #[inline]
    pub(super) fn set(&mut self, reg: u8, val: bool) {
        if reg <= MAX_TRACKED_SGPR {
            if val {
                self.lane_derived_sgprs |= 1u128 << reg;
            } else {
                self.lane_derived_sgprs &= !(1u128 << reg);
            }
            self.clear_pending_xor_for(reg);
        }
    }

    #[inline]
    pub(super) fn clear(&mut self, reg: u8) {
        if reg <= MAX_TRACKED_SGPR {
            self.lane_derived_sgprs &= !(1u128 << reg);
            self.clear_pending_xor_for(reg);
        }
    }

    /// Synchronize bit `reg` with the new `OriginState` origin and an explicit
    /// `derived_from_lane` flag. Concrete non-lane origins (`ConstImmediate`, `UserTable`,
    /// `TableDesc`, `PcRelative`, `DynamicHeap*`, `CbvIndexed*`, `Bounded*`, etc.) always
    /// clear the bit so lane-ness never leaks across unrelated overwrites.
    #[inline]
    pub(super) fn sync(&mut self, reg: u8, next_origin: SgprOrigin, derived_from_lane: bool) {
        let keep = if is_lane_origin(next_origin) {
            true
        } else if matches!(next_origin, SgprOrigin::Unknown) {
            derived_from_lane
        } else {
            false
        };
        self.set(reg, keep);
    }

    #[inline]
    fn set_uniform_vgpr(&mut self, vgpr: u8, is_lane: bool) {
        let w = (vgpr as usize) >> 6;
        let bit = 1u64 << (vgpr & 63);
        self.uniform_vgpr_written[w] |= bit;
        if is_lane {
            self.uniform_vgpr_lane[w] |= bit;
        } else {
            self.uniform_vgpr_lane[w] &= !bit;
        }
    }

    #[inline]
    fn is_uniform_vgpr_lane(&self, vgpr: u8) -> bool {
        let w = (vgpr as usize) >> 6;
        ((self.uniform_vgpr_lane[w] >> (vgpr & 63)) & 1) != 0
    }

    #[inline]
    pub(super) fn clear_vgpr(&mut self, spill_map: &WritelaneSpillMap, vgpr: u8) {
        self.set_uniform_vgpr(vgpr, false);
        if let Some(slot) = spill_map.slot_of(vgpr) {
            self.spilled_lane_bits[slot] = 0;
            self.spilled_lane_written[slot] = u64::MAX;
        }
    }

    #[inline]
    pub(super) fn copy_vgpr(&mut self, spill_map: &WritelaneSpillMap, dst: u8, src: u8) {
        let src_w = (src as usize) >> 6;
        let src_bit = 1u64 << (src & 63);
        let dst_w = (dst as usize) >> 6;
        let dst_bit = 1u64 << (dst & 63);
        if (self.uniform_vgpr_written[src_w] & src_bit) != 0 {
            self.uniform_vgpr_written[dst_w] |= dst_bit;
            if (self.uniform_vgpr_lane[src_w] & src_bit) != 0 {
                self.uniform_vgpr_lane[dst_w] |= dst_bit;
            } else {
                self.uniform_vgpr_lane[dst_w] &= !dst_bit;
            }
        } else {
            self.set_uniform_vgpr(dst, false);
        }
        if let Some(dst_slot) = spill_map.slot_of(dst) {
            if let Some(src_slot) = spill_map.slot_of(src) {
                self.spilled_lane_bits[dst_slot] = self.spilled_lane_bits[src_slot];
                self.spilled_lane_written[dst_slot] = self.spilled_lane_written[src_slot];
            } else {
                self.spilled_lane_bits[dst_slot] = 0;
                self.spilled_lane_written[dst_slot] = u64::MAX;
            }
        }
    }

    #[inline]
    pub(super) fn swap_vgpr(&mut self, spill_map: &WritelaneSpillMap, a: u8, b: u8) {
        if a == b {
            return;
        }
        let aw = (a as usize) >> 6;
        let abit = 1u64 << (a & 63);
        let bw = (b as usize) >> 6;
        let bbit = 1u64 << (b & 63);
        let a_lane = (self.uniform_vgpr_lane[aw] & abit) != 0;
        let a_wr = (self.uniform_vgpr_written[aw] & abit) != 0;
        let b_lane = (self.uniform_vgpr_lane[bw] & bbit) != 0;
        let b_wr = (self.uniform_vgpr_written[bw] & bbit) != 0;
        if b_wr {
            self.set_uniform_vgpr(a, b_lane);
        } else {
            self.uniform_vgpr_written[aw] &= !abit;
            self.uniform_vgpr_lane[aw] &= !abit;
        }
        if a_wr {
            self.set_uniform_vgpr(b, a_lane);
        } else {
            self.uniform_vgpr_written[bw] &= !bbit;
            self.uniform_vgpr_lane[bw] &= !bbit;
        }
        match (spill_map.slot_of(a), spill_map.slot_of(b)) {
            (Some(sa), Some(sb)) => {
                self.spilled_lane_bits.swap(sa, sb);
                self.spilled_lane_written.swap(sa, sb);
            }
            (Some(sa), None) => {
                self.spilled_lane_bits[sa] = 0;
                self.spilled_lane_written[sa] = u64::MAX;
            }
            (None, Some(sb)) => {
                self.spilled_lane_bits[sb] = 0;
                self.spilled_lane_written[sb] = u64::MAX;
            }
            (None, None) => {}
        }
    }

    /// Record `v_mov_b32 vdst, ssrc0` (uniform SGPR copy into VGPR).
    #[inline]
    pub(super) fn record_v_mov_sgpr(
        &mut self,
        state: &OriginState,
        spill_map: &WritelaneSpillMap,
        vdst: u8,
        ssrc0: u8,
    ) {
        let is_lane = is_lane_derived_sgpr(state, self, ssrc0);
        self.clear_vgpr(spill_map, vdst);
        self.set_uniform_vgpr(vdst, is_lane);
    }

    /// Record `v_writelane_b32 vdst, src0, lane` into the per-lane spill table.
    #[inline]
    pub(super) fn record_v_writelane(
        &mut self,
        state: &OriginState,
        spill_map: &WritelaneSpillMap,
        vdst: u8,
        src0: u16,
        lane_opt: Option<u8>,
    ) {
        let Some(lane) = lane_opt else {
            self.clear_vgpr(spill_map, vdst);
            return;
        };
        let val_is_lane =
            src0 <= u16::from(MAX_TRACKED_SGPR) && is_lane_derived_sgpr(state, self, src0 as u8);
        if let Some(slot) = spill_map.slot_of(vdst) {
            if lane != 0 && (self.spilled_lane_written[slot] & 1) == 0 && self.is_uniform_vgpr_lane(vdst)
            {
                self.spilled_lane_written[slot] |= 1;
                self.spilled_lane_bits[slot] |= 1;
            }
            if lane < 64 {
                let lbit = 1u64 << lane;
                self.spilled_lane_written[slot] |= lbit;
                if val_is_lane {
                    self.spilled_lane_bits[slot] |= lbit;
                } else {
                    self.spilled_lane_bits[slot] &= !lbit;
                }
            }
        }
        self.set_uniform_vgpr(vdst, false);
    }

    /// Resolve whether `v_readlane_b32 sdst, vsrc0, lane_opt` restores a lane-derived SGPR.
    #[inline]
    pub(super) fn resolve_v_readlane(
        &self,
        spill_map: &WritelaneSpillMap,
        vsrc0: u8,
        lane_opt: Option<u8>,
    ) -> bool {
        if let Some(lane) = lane_opt
            && lane < 64
            && let Some(slot) = spill_map.slot_of(vsrc0)
            && ((self.spilled_lane_written[slot] >> lane) & 1) != 0
        {
            return ((self.spilled_lane_bits[slot] >> lane) & 1) != 0;
        }
        self.is_uniform_vgpr_lane(vsrc0)
    }

    /// Resolve whether `v_readfirstlane_b32 sdst, src0` restores a lane-derived SGPR from lane 0
    /// or uniform VGPR copy.
    #[inline]
    pub(super) fn resolve_v_readfirstlane(&self, spill_map: &WritelaneSpillMap, src0: u16) -> bool {
        if (256..=511).contains(&src0) {
            self.resolve_v_readlane(spill_map, (src0 - 256) as u8, Some(0))
        } else {
            false
        }
    }

    /// Monotonic CFG join paired with `OriginState::join_from`.
    ///
    /// MUST be called BEFORE `existing.join_from(other, ...)` so `prev_origins` still
    /// reflects pre-join `Unwritten` / `ExeczScratch` arms. Returns `true` iff any bit
    /// changed.
    pub(super) fn join_from(
        &mut self,
        prev_origins: &[SgprOrigin; TRACKED_SGPR_COUNT],
        other: &Self,
        other_origins: &[SgprOrigin; TRACKED_SGPR_COUNT],
    ) -> bool {
        let mut changed = false;

        let mut diff = self.lane_derived_sgprs ^ other.lane_derived_sgprs;
        if diff != 0 {
            let prev_bits = self.lane_derived_sgprs;
            while diff != 0 {
                let reg = diff.trailing_zeros() as usize;
                diff &= diff - 1;
                if reg >= TRACKED_SGPR_COUNT {
                    break;
                }
                let bit = 1u128 << reg;
                let self_has = (self.lane_derived_sgprs & bit) != 0;
                let other_has = (other.lane_derived_sgprs & bit) != 0;
                let next_has = if matches!(
                    prev_origins[reg],
                    SgprOrigin::Unwritten | SgprOrigin::ExeczScratch
                ) {
                    other_has
                } else if matches!(
                    other_origins[reg],
                    SgprOrigin::Unwritten | SgprOrigin::ExeczScratch
                ) {
                    self_has
                } else {
                    // Conservative intersection on differing live arms (strictly 1 -> 0).
                    false
                };
                if next_has {
                    self.lane_derived_sgprs |= bit;
                } else {
                    self.lane_derived_sgprs &= !bit;
                }
            }
            if self.lane_derived_sgprs != prev_bits {
                changed = true;
            }
        }

        // Branchless strictly-monotonic 3-state join for `(written, bits)`:
        // Bottom(0,0) ⊔ x = x; Written(1,1) ⊔ Written(1,0) = Written(1,0).
        for s in 0..MAX_LANE_SPILL_VGPRS {
            let ws = self.spilled_lane_written[s];
            let wo = other.spilled_lane_written[s];
            if ws == 0 && wo == 0 {
                continue;
            }
            let bs = self.spilled_lane_bits[s];
            let bo = other.spilled_lane_bits[s];
            let next_w = ws | wo;
            let next_b = (bs & bo) | (bs & !wo) | (bo & !ws);
            if next_w != ws || next_b != bs {
                self.spilled_lane_written[s] = next_w;
                self.spilled_lane_bits[s] = next_b;
                changed = true;
            }
        }

        for w in 0..4 {
            let ws = self.uniform_vgpr_written[w];
            let wo = other.uniform_vgpr_written[w];
            if ws == 0 && wo == 0 {
                continue;
            }
            let bs = self.uniform_vgpr_lane[w];
            let bo = other.uniform_vgpr_lane[w];
            let next_w = ws | wo;
            let next_b = (bs & bo) | (bs & !wo) | (bo & !ws);
            if next_w != ws || next_b != bs {
                self.uniform_vgpr_written[w] = next_w;
                self.uniform_vgpr_lane[w] = next_b;
                changed = true;
            }
        }

        if self.pending_xor_lane != other.pending_xor_lane && self.pending_xor_lane.is_some() {
            self.pending_xor_lane = None;
            changed = true;
        }

        if self.scc_const != other.scc_const && self.scc_const.is_some() {
            self.scc_const = None;
            changed = true;
        }

        changed
    }

    /// Mirror `OriginState`'s `ExeczScratch` masking on a bypassed `s_cbranch_execz` merge edge:
    /// clear `written` bits for non-lane spill slots whose `edge_state` origin became
    /// `ExeczScratch`, so an inactive (`exec == 0`) bypass edge never clobbers a lane-derived
    /// spill written on the active arm.
    pub(super) fn mark_execz_scratch(
        &mut self,
        edge_state: &OriginState,
        spill_map: &WritelaneSpillMap,
    ) {
        let count = usize::from(spill_map.slot_count);
        for slot in 0..count {
            let mut non_lane_written =
                self.spilled_lane_written[slot] & !self.spilled_lane_bits[slot];
            if non_lane_written == 0 {
                continue;
            }
            let vgpr = spill_map.slots[slot];
            while non_lane_written != 0 {
                let lane = non_lane_written.trailing_zeros() as u8;
                non_lane_written &= non_lane_written - 1;
                if matches!(
                    edge_state.lane_origins.get(&(vgpr, lane)),
                    Some(SgprOrigin::ExeczScratch) | None
                ) {
                    self.spilled_lane_written[slot] &= !(1u64 << lane);
                }
            }
        }
        for w in 0..4 {
            let mut non_lane_written = self.uniform_vgpr_written[w] & !self.uniform_vgpr_lane[w];
            while non_lane_written != 0 {
                let bit_idx = non_lane_written.trailing_zeros() as usize;
                non_lane_written &= non_lane_written - 1;
                let idx = (w << 6) | bit_idx;
                if matches!(
                    edge_state.vgpr_uniform_origins[idx],
                    SgprOrigin::ExeczScratch | SgprOrigin::Unwritten
                ) {
                    self.uniform_vgpr_written[w] &= !(1u64 << bit_idx);
                }
            }
        }
    }
}

/// Returns `true` for origins that directly represent a per-lane index or scaled index.
#[inline]
pub(super) const fn is_lane_origin(origin: SgprOrigin) -> bool {
    matches!(
        origin,
        SgprOrigin::LaneIndex { .. }
            | SgprOrigin::ScaledLaneIndex(_)
            | SgprOrigin::LaneIndexWithCbv2 { .. }
            | SgprOrigin::ScaledLaneIndexWithCbv2 { .. }
    )
}

/// Returns `true` when scalar operand `ssrc` is a tracked SGPR whose value is provably
/// derived from a per-lane VGPR read.
#[inline]
pub(super) fn is_lane_derived_sgpr(state: &OriginState, aux: &LaneAuxState, ssrc: u8) -> bool {
    ssrc <= MAX_TRACKED_SGPR && (is_lane_origin(state.sgpr_origin(ssrc)) || aux.is_set(ssrc))
}

/// Returns `true` for concrete buffer/descriptor origins from which an `s_buffer_load_*`
/// indexed by a lane-derived `soffset` yields per-lane scalar dwords (`LaneIndex`).
#[inline]
pub(super) const fn is_lane_cbv_base_origin(base_origin: SgprOrigin) -> bool {
    matches!(
        base_origin,
        SgprOrigin::TableDesc { .. }
            | SgprOrigin::UserTable { .. }
            | SgprOrigin::DynamicHeapDesc { .. }
            | SgprOrigin::CbvIndexedHeapDesc { .. }
            | SgprOrigin::Cbv2IndexedHeapDesc { .. }
            | SgprOrigin::LaneIndexedHeapDesc { .. }
            | SgprOrigin::LaneIndexedHeapDescWithCbv2 { .. }
            | SgprOrigin::BoundedCbvIndexedHeapDesc { .. }
            | SgprOrigin::CbvIndexedHeapDescChoice { .. }
    )
}

/// Validates that a `LaneIndexedHeapSource` `(stride, shift)` for an `s_load_dwordx{4,8,16}`
/// descriptor fetch stays within valid GFX10.3 descriptor stride bounds (`16..=64` bytes,
/// dword-aligned, `shift < 32`, or prescaled `0/0`). Rejects struct-array strides like `116`
/// or `1024` (`<< 10`) that exceed `GFX10_MAX_DESCRIPTOR_STRIDE_BYTES` (`64`) while preserving
/// S63/S67 non-power-of-two sub-64B strides (e.g. `24`).
#[inline]
pub(super) const fn is_valid_lane_heap_stride(stride: u32, shift: u32) -> bool {
    if shift == 0 && stride == 0 {
        return true;
    }
    if shift >= 32 {
        return false;
    }
    let eff = if stride != 0 { stride } else { 1u32 << shift };
    (shift == 0 || (1u32 << shift) == eff) && (eff % 4) == 0 && eff >= 16 && eff <= 64
}

/// Pre-scan `active` once to build `WritelaneSpillMap`: both the 256-bit mask of VGPRs ever
/// targeted by `v_writelane_b32` (`Vop3` op `0x361`) and a compact slot table for up to
/// `MAX_LANE_SPILL_VGPRS` spill VGPRs.
pub(super) fn collect_writelane_spill_map(active: &[Rdna2Instruction]) -> WritelaneSpillMap {
    let mut map = WritelaneSpillMap::default();
    for inst in active {
        if inst.truncated {
            continue;
        }
        if let Rdna2Detail::Vop3 {
            op: 0x361, vdst, ..
        } = &inst.detail
        {
            let v = usize::from(*vdst);
            let word = v >> 6;
            let bit = 1u64 << (v & 63);
            if (map.vgpr_mask[word] & bit) == 0 {
                map.vgpr_mask[word] |= bit;
                let cnt = usize::from(map.slot_count);
                if cnt < MAX_LANE_SPILL_VGPRS {
                    map.slots[cnt] = *vdst;
                    map.slot_count += 1;
                }
            }
        }
    }
    map
}

#[inline]
const fn is_const_or_unwritten(origin: SgprOrigin) -> bool {
    matches!(
        origin,
        SgprOrigin::ConstImmediate { .. } | SgprOrigin::Unwritten | SgprOrigin::ExeczScratch
    )
}

/// Returns `true` for 32-bit/64-bit SOP1 bit-scan / bitcount ops whose output is a
/// per-lane bit index or count when applied to a lane-derived wave bitmask (e.g.,
/// `v_readlane_b32 s42, v158, 31; s_ff1_i32_b32 s40, s42` in light-cluster loops).
pub(super) fn eval_sop1_lane_bitscan(
    op: u8,
    ssrc0: u8,
    state: &OriginState,
    aux: &LaneAuxState,
) -> Option<SgprOrigin> {
    if !matches!(op, 0x0D..=0x18) {
        return None;
    }
    let is_64 = (op & 1) == 0;
    let src_lane = is_lane_derived_sgpr(state, aux, ssrc0)
        || (is_64
            && ssrc0 <= MAX_TRACKED_SGPR_PAIR
            && is_lane_derived_sgpr(state, aux, ssrc0 + 1));
    src_lane.then_some(SgprOrigin::LaneIndex {
        max_count: None,
        window_base: None,
    })
}

/// Propagate `LaneAuxState` for a single-SGPR `Sop1` instruction.
#[allow(clippy::too_many_arguments)]
pub(super) fn update_sop1_u32_lane_aux(
    aux: &mut LaneAuxState,
    op: u8,
    sdst: u8,
    prev_origin: SgprOrigin,
    src_origin: SgprOrigin,
    next_origin: SgprOrigin,
    prev_lane: bool,
    src_lane: bool,
    src_hi_lane: bool,
) {
    let derived = match op {
        0x03 | 0x07 | 0x0B | 0x19 | 0x1A | 0x34 => src_lane,
        0x0D..=0x18 => {
            if (op & 1) == 0 {
                src_lane || src_hi_lane
            } else {
                src_lane
            }
        }
        0x1B | 0x1D => prev_lane || src_lane,
        0x05 => {
            (prev_lane && src_lane)
                || (prev_lane && is_const_or_unwritten(src_origin))
                || (src_lane && is_const_or_unwritten(prev_origin))
        }
        0x2E => src_lane,
        _ => false,
    };
    aux.sync(sdst, next_origin, derived);
}

/// Propagate `LaneAuxState` for a 64-bit pair `Sop1` instruction.
#[allow(clippy::too_many_arguments)]
pub(super) fn update_sop1_pair_lane_aux(
    aux: &mut LaneAuxState,
    op: u8,
    sdst: u8,
    prev_lo: SgprOrigin,
    prev_hi: SgprOrigin,
    src_lo: SgprOrigin,
    src_hi: SgprOrigin,
    new_lo: SgprOrigin,
    new_hi: SgprOrigin,
    prev_lo_lane: bool,
    prev_hi_lane: bool,
    src_lo_lane: bool,
    src_hi_lane: bool,
) {
    let (lo_derived, hi_derived) = match op {
        0x04 | 0x08 | 0x0C | 0x2F => (src_lo_lane, src_hi_lane),
        0x1C | 0x1E => (prev_lo_lane || src_lo_lane, prev_hi_lane || src_lo_lane),
        0x06 => (
            (prev_lo_lane && src_lo_lane)
                || (prev_lo_lane && is_const_or_unwritten(src_lo))
                || (src_lo_lane && is_const_or_unwritten(prev_lo)),
            (prev_hi_lane && src_hi_lane)
                || (prev_hi_lane && is_const_or_unwritten(src_hi))
                || (src_hi_lane && is_const_or_unwritten(prev_hi)),
        ),
        _ => (false, false),
    };
    aux.sync(sdst, new_lo, lo_derived);
    if sdst < MAX_TRACKED_SGPR {
        aux.sync(sdst + 1, new_hi, hi_derived);
    }
}

/// Propagate `LaneAuxState` for a `Sopk` instruction writing `sdst`.
pub(super) fn update_sopk_lane_aux(
    aux: &mut LaneAuxState,
    op: u8,
    sdst: u8,
    next_origin: SgprOrigin,
    prev_lane: bool,
) {
    let derived = matches!(op, 0x02 | 0x0F | 0x10) && prev_lane;
    aux.sync(sdst, next_origin, derived);
}

/// Propagate `LaneAuxState` for a 64-bit pair `Sop2` instruction.
#[allow(clippy::too_many_arguments)]
pub(super) fn update_sop2_pair_lane_aux(
    aux: &mut LaneAuxState,
    op: u8,
    sdst: u8,
    s0_lo: SgprOrigin,
    s0_hi: SgprOrigin,
    s1_lo: SgprOrigin,
    s1_hi: SgprOrigin,
    new_lo: SgprOrigin,
    new_hi: SgprOrigin,
    s0_lo_lane: bool,
    s0_hi_lane: bool,
    s1_lo_lane: bool,
    s1_hi_lane: bool,
) {
    let (lo_derived, hi_derived) = match op {
        0x0B => (
            (s0_lo_lane && s1_lo_lane)
                || (s0_lo_lane && is_const_or_unwritten(s1_lo))
                || (s1_lo_lane && is_const_or_unwritten(s0_lo)),
            (s0_hi_lane && s1_hi_lane)
                || (s0_hi_lane && is_const_or_unwritten(s1_hi))
                || (s1_hi_lane && is_const_or_unwritten(s0_hi)),
        ),
        0x0F | 0x11 | 0x13 | 0x15 | 0x17 | 0x19 | 0x1B | 0x1D => {
            (s0_lo_lane || s1_lo_lane, s0_hi_lane || s1_hi_lane)
        }
        0x1F | 0x21 | 0x23 | 0x29 | 0x2A => {
            let any = s0_lo_lane || s0_hi_lane || s1_lo_lane;
            (any, any)
        }
        _ => (false, false),
    };
    aux.sync(sdst, new_lo, lo_derived);
    if sdst < MAX_TRACKED_SGPR {
        aux.sync(sdst + 1, new_hi, hi_derived);
    }
}

/// Propagate `LaneAuxState` for a 32-bit `Sop2` instruction, including 3-XOR in-place SGPR
/// swaps (`a ^= b; b ^= a; a ^= b`) so swapping a lane-derived SGPR with a non-lane SGPR
/// preserves exact lane-ness without cross-tainting the non-lane partner.
#[allow(clippy::too_many_arguments)]
pub(super) fn update_sop2_u32_lane_aux(
    aux: &mut LaneAuxState,
    op: u8,
    sdst: u8,
    ssrc0: u8,
    ssrc1: u8,
    src0_origin: SgprOrigin,
    src1_origin: SgprOrigin,
    next_origin: SgprOrigin,
    src0_lane: bool,
    src1_lane: bool,
) {
    if op == 0x12
        && ssrc0 <= MAX_TRACKED_SGPR
        && ssrc1 <= MAX_TRACKED_SGPR
        && ssrc0 != ssrc1
    {
        match aux.pending_xor_lane {
            Some(PendingXorLane::Step2 { xr, other, b_lane })
                if sdst == xr
                    && ((ssrc0 == xr && ssrc1 == other) || (ssrc0 == other && ssrc1 == xr)) =>
            {
                aux.sync(sdst, next_origin, b_lane);
                return;
            }
            Some(PendingXorLane::Step1 {
                xr,
                other,
                a_lane,
                b_lane,
            }) if sdst == other
                && ((ssrc0 == xr && ssrc1 == other) || (ssrc0 == other && ssrc1 == xr)) =>
            {
                aux.sync(sdst, next_origin, a_lane);
                aux.pending_xor_lane = Some(PendingXorLane::Step2 { xr, other, b_lane });
                return;
            }
            None if (sdst == ssrc0 || sdst == ssrc1) && (src0_lane || src1_lane) => {
                let (xr, other, a_lane, b_lane) = if sdst == ssrc0 {
                    (ssrc0, ssrc1, src0_lane, src1_lane)
                } else {
                    (ssrc1, ssrc0, src1_lane, src0_lane)
                };
                aux.sync(sdst, next_origin, true);
                aux.pending_xor_lane = Some(PendingXorLane::Step1 {
                    xr,
                    other,
                    a_lane,
                    b_lane,
                });
                return;
            }
            _ => {}
        }
    }

    let derived = match op {
        0x0A => {
            (src0_lane && src1_lane)
                || (src0_lane && is_const_or_unwritten(src1_origin))
                || (src1_lane && is_const_or_unwritten(src0_origin))
        }
        0x00..=0x09 | 0x0E..=0x24 | 0x26..=0x36 => src0_lane || src1_lane,
        _ => false,
    };
    aux.sync(sdst, next_origin, derived);
}

#[inline]
const fn is_pow2_low_bitmask(mask: u32) -> bool {
    mask > 0 && mask < u32::MAX && (mask & mask.wrapping_add(1)) == 0
}

/// Soundly promote `SgprOrigin::Unknown` back into a `LaneIndex` / `ScaledLaneIndex` on 32-bit
/// `Sop2` scaling, low-bitmask, bitfield-extract, and clamping ops when the input SGPR is
/// provably lane-derived (`LaneAuxState::is_set`), or preserve `LaneIndex` across `s_max_*`
/// with a non-negative floor constant.
///
/// Strictly avoids promoting unscaled shifts (`sh == 0`) or pointer-alignment masks (`-4`) so
/// out-of-slot byte offsets (`ScaledLaneIndex + 44`) and dword-alignment masks stay sound.
#[allow(clippy::too_many_arguments)]
pub(super) fn promote_sop2_u32_lane_aux(
    op: u8,
    ssrc0: u8,
    ssrc1: u8,
    src0_origin: SgprOrigin,
    src1_origin: SgprOrigin,
    src0_lane: bool,
    src1_lane: bool,
    c0: Option<u32>,
    c1: Option<u32>,
    next_origin: SgprOrigin,
    inst_idx: usize,
) -> SgprOrigin {
    if !matches!(next_origin, SgprOrigin::Unknown) {
        return next_origin;
    }
    let unwindowed_lane = SgprOrigin::LaneIndex {
        max_count: None,
        window_base: None,
    };
    match op {
        // s_lshl_b32: `lane_derived << sh` (`1 <= sh <= 31`) -> `ScaledLaneIndex(shift=sh)`
        0x1E if matches!(src0_origin, SgprOrigin::Unknown) && src0_lane => {
            if let Some(raw_sh) = c1 {
                let sh = raw_sh & 31;
                if sh > 0 {
                    return scale_user_sgpr_by_shift(unwindowed_lane, sh);
                }
            }
            next_origin
        }
        // s_mul_i32: `lane_derived * imm` (`imm >= 2`) -> `ScaledLaneIndex(stride=imm)`
        0x26 => {
            if let Some(imm) = c1
                && (imm as i32) >= 2
                && matches!(src0_origin, SgprOrigin::Unknown)
                && src0_lane
            {
                scale_user_sgpr_by_mul(unwindowed_lane, imm as i32)
            } else if let Some(imm) = c0
                && (imm as i32) >= 2
                && matches!(src1_origin, SgprOrigin::Unknown)
                && src1_lane
            {
                scale_user_sgpr_by_mul(unwindowed_lane, imm as i32)
            } else {
                next_origin
            }
        }
        // s_lshl{1..4}_add_u32: `(lane_derived << shift) + ssrc1`
        0x2E..=0x31 if c0.is_none() && matches!(src0_origin, SgprOrigin::Unknown) && src0_lane => {
            let shift = u32::from(op - 0x2D);
            let scaled = scale_user_sgpr_by_shift(unwindowed_lane, shift);
            if ssrc0 == ssrc1 && ssrc0 <= MAX_TRACKED_SGPR {
                let stride = (1u32 << shift).saturating_add(1);
                SgprOrigin::ScaledLaneIndex(HeapOffset::new(LaneIndexedHeapSource {
                    max_count: DEFAULT_LANE_INDEXED_WINDOW,
                    shift: 0,
                    stride,
                    window_base: None,
                }))
            } else if let Some(imm) = c1 {
                apply_const_offset(scaled, imm as i32)
            } else if let Some(combined) = combine_add_origins(scaled, src1_origin) {
                combined
            } else {
                next_origin
            }
        }
        // s_and_b32 with a power-of-2 low-bitmask `(1 << k) - 1` (excludes `-4`!).
        0x0E => {
            if let Some(m) = c1
                && is_pow2_low_bitmask(m)
                && matches!(src0_origin, SgprOrigin::Unknown)
                && src0_lane
            {
                apply_and_const(unwindowed_lane, m, inst_idx)
            } else if let Some(m) = c0
                && is_pow2_low_bitmask(m)
                && matches!(src1_origin, SgprOrigin::Unknown)
                && src1_lane
            {
                apply_and_const(unwindowed_lane, m, inst_idx)
            } else {
                next_origin
            }
        }
        // s_bfe_u32 with non-zero width on a lane-derived SGPR.
        0x27 if matches!(src0_origin, SgprOrigin::Unknown) && src0_lane => {
            if let Some(param) = c1
                && ((param >> 16) & 0x7F) > 0
            {
                apply_bfe_u32_const(unwindowed_lane, param, inst_idx)
            } else {
                next_origin
            }
        }
        // s_min_i32 / s_min_u32 clamping a lane-derived SGPR against a non-negative constant.
        0x06 | 0x07 => {
            let signed = op == 0x06;
            if let Some(lim) = c1
                && (!signed || (lim as i32) >= 0)
                && matches!(src0_origin, SgprOrigin::Unknown)
                && src0_lane
            {
                apply_min_const(unwindowed_lane, lim, signed)
            } else if let Some(lim) = c0
                && (!signed || (lim as i32) >= 0)
                && matches!(src1_origin, SgprOrigin::Unknown)
                && src1_lane
            {
                apply_min_const(unwindowed_lane, lim, signed)
            } else {
                next_origin
            }
        }
        // s_max_i32 / s_max_u32 clamping an unwindowed `LaneIndex` against a non-negative floor
        // (e.g. `s_max_u32 s11, s11, 1` after `s_bfe_u32`): preserves lane index and keeps or
        // widens the upper bound only when `floor >= max_count`.
        0x08 | 0x09 => {
            let signed = op == 0x08;
            let clamp_lane = |orig: SgprOrigin, floor: u32| -> SgprOrigin {
                if signed && (floor as i32) < 0 {
                    return SgprOrigin::Unknown;
                }
                if let SgprOrigin::LaneIndex {
                    max_count,
                    window_base: None,
                } = orig
                {
                    let next_max = if floor < MAX_LANE_INDEXED_WINDOW {
                        max_count.map(|m| m.max(floor + 1))
                    } else {
                        None
                    };
                    SgprOrigin::LaneIndex {
                        max_count: next_max,
                        window_base: None,
                    }
                } else {
                    SgprOrigin::Unknown
                }
            };
            if let Some(floor) = c1 {
                clamp_lane(src0_origin, floor)
            } else if let Some(floor) = c0 {
                clamp_lane(src1_origin, floor)
            } else {
                next_origin
            }
        }
        _ => next_origin,
    }
}

/// Soundly promote `s_mulk_i32` (`op == 0x10`) when multiplying a lane-derived `Unknown` SGPR
/// by `imm >= 2`.
#[inline]
pub(super) fn promote_sopk_lane_aux(
    op: u8,
    prev_origin: SgprOrigin,
    prev_lane: bool,
    imm: i32,
    next_origin: SgprOrigin,
) -> SgprOrigin {
    if op == 0x10
        && imm >= 2
        && matches!(next_origin, SgprOrigin::Unknown)
        && matches!(prev_origin, SgprOrigin::Unknown)
        && prev_lane
    {
        scale_user_sgpr_by_mul(
            SgprOrigin::LaneIndex {
                max_count: None,
                window_base: None,
            },
            imm,
        )
    } else {
        next_origin
    }
}

/// Soundly promote 64-bit `s_lshl_b64` low word when shifting a lane-derived `Unknown` SGPR
/// by `1 <= sh < 32`.
#[inline]
pub(super) fn promote_sop2_lshl_b64_lane_aux(
    s0_lo: SgprOrigin,
    s0_lo_lane: bool,
    sh: u32,
    new_lo: SgprOrigin,
) -> SgprOrigin {
    if sh > 0
        && sh < 32
        && matches!(new_lo, SgprOrigin::Unknown)
        && matches!(s0_lo, SgprOrigin::Unknown)
        && s0_lo_lane
    {
        scale_user_sgpr_by_shift(
            SgprOrigin::LaneIndex {
                max_count: None,
                window_base: None,
            },
            sh,
        )
    } else {
        new_lo
    }
}

/// Returns `true` for `s_add_u32 s_hi, const, src_scc` (or `src_scc, const`) immediately
/// following a 32-bit carry-producing add into `sdst - 1`. Matches `s_addc_u32` high-word
/// propagation so `base_hi_is_const` holds for 32-bit address carry chains.
#[inline]
pub(super) fn is_const_plus_scc_carry_hi(
    sdst: u8,
    ssrc0: u8,
    ssrc1: u8,
    origins: &[SgprOrigin; TRACKED_SGPR_COUNT],
    prev_carry_lo: Option<u8>,
) -> bool {
    let is_hi = prev_carry_lo.is_some_and(|lo| sdst == lo.saturating_add(1));
    is_hi
        && ((ssrc1 == 253 && is_const_src(ssrc0, origins))
            || (ssrc0 == 253 && is_const_src(ssrc1, origins)))
}

/// Returns `true` when `s_add_u32`/`s_add_i32` adds two DISTINCT SGPRs that both hold
/// unwindowed `LaneIndex`. Unlike `x + x == 2 * x`, `a + b` for distinct `a != b` is an
/// unscaled `LaneIndex { max_count: None, window_base: None }`, NOT `ScaledLaneIndex(2)`.
#[inline]
pub(super) fn is_distinct_lane_add_sop2(
    ssrc0: u8,
    ssrc1: u8,
    src0_origin: SgprOrigin,
    src1_origin: SgprOrigin,
) -> bool {
    ssrc0 != ssrc1
        && matches!(
            (src0_origin, src1_origin),
            (
                SgprOrigin::LaneIndex {
                    window_base: None,
                    ..
                },
                SgprOrigin::LaneIndex {
                    window_base: None,
                    ..
                }
            )
        )
}

/// Fallback for `s_add_u32`/`s_add_i32` adding an `Unknown` scalar (e.g., loop word-base
/// counter or merged/spilled heap base) to a `LaneIndex`. Drops any static `max_count` /
/// `window_base` because the unknown addend can shift the value arbitrarily.
///
/// Only matches when the non-lane operand is strictly `SgprOrigin::Unknown` so it never
/// shadows `UserTable`, `TableDesc`, `PatchedDescWord`, `PcRelative`, or `CbvDword`.
#[inline]
pub(super) fn eval_unknown_plus_lane_sop2(
    src0_origin: SgprOrigin,
    src1_origin: SgprOrigin,
) -> Option<SgprOrigin> {
    match (src0_origin, src1_origin) {
        (SgprOrigin::LaneIndex { .. }, SgprOrigin::Unknown)
        | (SgprOrigin::Unknown, SgprOrigin::LaneIndex { .. }) => Some(SgprOrigin::LaneIndex {
            max_count: None,
            window_base: None,
        }),
        _ => None,
    }
}

/// Guard against false `a + b -> 2 * a` doubling in `Vop2` `v_add_nc_u32` (`op == 0x25`).
/// Returns `Some(override_origin)` when `src0 != src1` and both operands resolve to
/// unwindowed `LaneIndex`, otherwise `None` to fall back to `eval_valu_lane_origin_vop2_like`.
pub(super) fn eval_distinct_lane_add_vop2_like(
    state: &OriginState,
    vop2_op: u8,
    src0: u16,
    src1: u16,
    literal: Option<u32>,
    inst_idx: usize,
) -> Option<Option<SgprOrigin>> {
    if vop2_op != 0x25 || src0 == src1 {
        return None;
    }
    let c0 = resolve_valu_const_u32(src0, literal, state);
    let c1 = resolve_valu_const_u32(src1, literal, state);
    if c0.is_some() || c1.is_some() {
        return None;
    }
    let o0 = resolve_valu_lane_operand(src0, literal, inst_idx, state);
    let o1 = resolve_valu_lane_operand(src1, literal, inst_idx, state);
    if matches!(
        (o0, o1),
        (
            SgprOrigin::LaneIndex {
                window_base: None,
                ..
            },
            SgprOrigin::LaneIndex {
                window_base: None,
                ..
            }
        )
    ) {
        Some(Some(SgprOrigin::LaneIndex {
            max_count: None,
            window_base: None,
        }))
    } else {
        None
    }
}

/// Guard against false `a + b -> 2 * a` doubling in `Vop3` add instructions
/// (`v_add_nc_u32_e64` `0x125`, `v_add_co_u32` `0x30F`, `v_add_lshl_u32` `0x347`,
/// `v_add3_u32` `0x36D`).
pub(super) fn eval_distinct_lane_add_vop3(
    state: &OriginState,
    op: u16,
    src0: u16,
    src1: u16,
    src2: u16,
    literal: Option<u32>,
    inst_idx: usize,
) -> Option<Option<SgprOrigin>> {
    match op {
        0x125 | 0x30F => eval_distinct_lane_add_vop2_like(state, 0x25, src0, src1, literal, inst_idx),
        0x347 => {
            // v_add_lshl_u32: (src0 + src1) << shift(src2)
            let sh = resolve_valu_const_u32(src2, literal, state)? & 31;
            let sum = eval_distinct_lane_add_vop2_like(state, 0x25, src0, src1, literal, inst_idx)??;
            let scaled = scale_user_sgpr_by_shift(sum, sh);
            Some(is_trackable_valu_origin(scaled).then_some(scaled))
        }
        0x36D => {
            // v_add3_u32: src0 + src1 + src2
            let sum01 =
                eval_distinct_lane_add_vop2_like(state, 0x25, src0, src1, literal, inst_idx)??;
            let c2 = resolve_valu_const_u32(src2, literal, state);
            let o2 = resolve_valu_lane_operand(src2, literal, inst_idx, state);
            let res = if let Some(imm) = c2 {
                apply_const_offset(sum01, imm as i32)
            } else if matches!(
                o2,
                SgprOrigin::LaneIndex {
                    window_base: None,
                    ..
                }
            ) {
                SgprOrigin::LaneIndex {
                    max_count: None,
                    window_base: None,
                }
            } else {
                eval_valu_add_origins(sum01, o2, None, None, inst_idx)
            };
            Some(is_trackable_valu_origin(res).then_some(res))
        }
        _ => None,
    }
}

/// Check whether a descriptor-width (`count >= 4`) constant-offset `s_load_dwordx4/x8/x16`
/// through a 32-bit waterfall pointer (`base_origin = LaneIndex`, `base_hi_is_const`) inside
/// a single 32-byte descriptor slot resolves to `LaneIndexedHeapSource`.
#[inline]
pub(super) fn resolve_waterfall_lane_base_sload(
    base_origin: SgprOrigin,
    count: u8,
    base_hi_is_const: bool,
    raw_in_single_desc_slot: bool,
) -> Option<LaneIndexedHeapSource> {
    if count >= 4
        && base_hi_is_const
        && raw_in_single_desc_slot
        && let SgprOrigin::LaneIndex {
            max_count,
            window_base: None,
        } = base_origin
    {
        Some(LaneIndexedHeapSource {
            max_count: finalize_lane_max_count(max_count),
            shift: 0,
            stride: 0,
            window_base: None,
        })
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rdna2_to_wgsl::types::{
        DEFAULT_LANE_INDEXED_WINDOW, MAX_LANE_INDEXED_WINDOW, WgslBindingSource,
    };
    use crate::rdna2_to_wgsl::{
        Rdna2StageOverride, Rdna2TranslateOptions, translate_rdna2_to_wgsl,
    };

    fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
        (0b1011_1110_1u32 << 23)
            | (u32::from(sdst & 0x7F) << 16)
            | (u32::from(op) << 8)
            | u32::from(ssrc0)
    }

    fn enc_sopk(op: u8, sdst: u8, simm16: u16) -> u32 {
        (0b1011u32 << 28)
            | (u32::from(op & 0x1F) << 23)
            | (u32::from(sdst & 0x7F) << 16)
            | u32::from(simm16)
    }

    fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
        (0b10u32 << 30)
            | (u32::from(op & 0x7F) << 23)
            | (u32::from(sdst & 0x7F) << 16)
            | (u32::from(ssrc1) << 8)
            | u32::from(ssrc0)
    }

    fn enc_sopc(op: u8, ssrc0: u8, ssrc1: u8) -> u32 {
        (0b1011_1111_0u32 << 23)
            | (u32::from(op & 0x7F) << 16)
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

    fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
        (0b0111_111u32 << 25)
            | (u32::from(vdst) << 17)
            | (u32::from(op) << 9)
            | u32::from(src0 & 0x1FF)
    }

    fn enc_vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
        (u32::from(op & 0x3F) << 25)
            | (u32::from(vdst) << 17)
            | (u32::from(vsrc1) << 9)
            | u32::from(src0 & 0x1FF)
    }

    fn enc_vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
        let w0 = (0b1101_01u32 << 26) | (u32::from(op & 0x3FF) << 16) | u32::from(vdst);
        let w1 = (u32::from(src2 & 0x1FF) << 18)
            | (u32::from(src1 & 0x1FF) << 9)
            | u32::from(src0 & 0x1FF);
        [w0, w1]
    }

    fn enc_mubuf(op: u8, offen: bool, vaddr: u8, vdata: u8, srsrc: u8, soffset: u8) -> [u32; 2] {
        let w0 = (0b1110_00u32 << 26) | (u32::from(op) << 18) | (u32::from(offen) << 12);
        let w1 = (u32::from(soffset) << 24)
            | (u32::from(srsrc & 0x1F) << 16)
            | (u32::from(vdata) << 8)
            | u32::from(vaddr);
        [w0, w1]
    }

    fn enc_mimg_load(vaddr: u8, vdata: u8, srsrc: u8) -> [u32; 2] {
        // image_load (op=0x00), dmask=0xF, dim=1 (2D)
        let w0 = (0b1111_00u32 << 26) | (0xFu32 << 8) | (1u32 << 3);
        let w1 = (u32::from(srsrc & 0x1F) << 16) | (u32::from(vdata) << 8) | u32::from(vaddr);
        [w0, w1]
    }

    fn enc_mimg_sample_lz(vaddr: u8, vdata: u8, srsrc: u8, ssamp: u8) -> [u32; 2] {
        // image_sample_lz (op=0x27), dmask=0xF, dim=1 (2D)
        let w0 = (0b1111_00u32 << 26) | (0x27u32 << 18) | (0xFu32 << 8) | (1u32 << 3);
        let w1 = (u32::from(ssamp & 0x1F) << 21)
            | (u32::from(srsrc & 0x1F) << 16)
            | (u32::from(vdata) << 8)
            | u32::from(vaddr);
        [w0, w1]
    }

    fn translate_compute(words: &[u32]) -> crate::rdna2_to_wgsl::Rdna2WgslOutput {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        translate_rdna2_to_wgsl(
            &bytes,
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Compute,
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("RDNA2 translation should succeed")
    }

    fn assert_naga_roundtrip(wgsl: &str) {
        let module = naga::front::wgsl::parse_str(wgsl).expect("WGSL must parse in Naga");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .expect("WGSL must pass Naga validation");
    }

    #[test]
    fn distinct_vgpr_add_masked_struct_array_cbv_resolves_to_lane_indexed_heap() {
        // Models the dominant compute geometry/instance table pattern:
        //   v_add_nc_u32 v2, v1, v0                ; two distinct VGPRs (must NOT double to 2*idx!)
        //   v_readfirstlane_b32 s2, v2
        //   s_and_b32 s2, s2, 0x3fff               ; mask survives because s2 is LaneIndex
        //   s_mul_i32 s20, s2, 116                 ; struct stride 116
        //   s_add_i32 s20, s20, 44                 ; field offset 44 >= 32 (kept in LaneAuxState)
        //   s_buffer_load_dwordx4 s[24:27], s[16:19], s20  ; loads bindless indices -> LaneIndex
        //   s_lshl_b32 s24, s24, 5                 ; ScaledLaneIndex(shift=5, stride=32)
        //   s_load_dwordx4 s[32:35], s[12:13], s24 ; V# from resource heap
        //   buffer_load_dword v4, v0, s[32:35], 0 offen
        let mut w = Vec::new();
        // Heap base in s[12:13] from user s5, CBV V# in s[16:19] from Table(s4, 0)
        w.push(enc_sop1(0x03, 12, 5));
        w.push(enc_sop1(0x03, 13, 0x80));
        w.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 0)); // s_load_dwordx4 s[16:19], s[4:5], 0
        // Distinct VGPR add + readfirstlane + mask + struct-array offset
        w.push(enc_vop2(0x25, 2, 256 + 1, 0)); // v_add_nc_u32 v2, v1, v0
        w.push(enc_vop1(0x02, 2, 256 + 2)); // v_readfirstlane_b32 s2, v2
        w.push(enc_sop2(0x0E, 2, 2, 0xFF));
        w.push(0x3FFF);
        w.push(enc_sop2(0x26, 20, 2, 0xFF));
        w.push(116);
        w.push(enc_sop2(0x02, 20, 20, 128 + 44)); // s_add_i32 s20, s20, 44
        w.extend_from_slice(&enc_smem(0x0A, 24, 8, 20, 0)); // s_buffer_load_dwordx4 s[24:27], s[16:19], s20
        w.push(enc_sop2(0x1E, 24, 24, 128 + 5)); // s_lshl_b32 s24, s24, 5
        w.extend_from_slice(&enc_smem(0x02, 32, 6, 24, 0)); // s_load_dwordx4 s[32:35], s[12:13], s24
        w.extend_from_slice(&enc_mubuf(0x0C, true, 0, 4, 8, 0x80)); // buffer_load_dword v4, v0, s[32:35], 0
        w.push(enc_sopp(0x01, 0));

        let out = translate_compute(&w);
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert!(
            out.bindings
                .iter()
                .all(|b| b.unresolved_reason != Some("dynamic_offset_unbounded")),
            "expected 0 dynamic_offset_unbounded bindings: {:?}",
            out.bindings
        );
        assert!(
            out.bindings.iter().any(|b| {
                b.kind == "read-only-storage"
                    && b.source
                        == Some(WgslBindingSource::LaneIndexedResourceHeap(
                            LaneIndexedHeapSource {
                                max_count: DEFAULT_LANE_INDEXED_WINDOW,
                                shift: 5,
                                stride: 32,
                                window_base: None,
                            }
                        ))
            }),
            "expected LaneIndexedResourceHeap read-only-storage binding: {:?}",
            out.bindings
        );
        assert_naga_roundtrip(&out.wgsl);
    }

    #[test]
    fn manual_readfirstlane_dynamic_v_readlane_without_writelane_resolves() {
        // Manual WaveReadFirstLane (`s_ff1_i32_b32` + dynamic-lane `v_readlane_b32` on a VGPR
        // never targeted by `v_writelane_b32`) feeding a per-lane CBV struct read + T# heap fetch.
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 12, 5));
        w.push(enc_sop1(0x03, 13, 0x80));
        w.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 0)); // CBV V# in s[16:19]
        w.push(enc_sop2(0x0E, 10, 6, 126)); // s_and_b32 s10, s6, exec_lo
        w.push(enc_sop1(0x13, 10, 10)); // s_ff1_i32_b32 s10, s10
        w.extend_from_slice(&enc_vop3(0x360, 11, 256 + 2, 10, 0)); // v_readlane_b32 s11, v2, s10
        w.push(enc_sop2(0x0E, 11, 11, 0xFF));
        w.push(0x3FFF);
        w.push(enc_sop2(0x26, 11, 11, 0xFF));
        w.push(116);
        w.extend_from_slice(&enc_smem(0x08, 24, 8, 11, 0x2C)); // s_buffer_load_dword s24, s[16:19], s11, 0x2c
        w.push(enc_sop2(0x1E, 24, 24, 128 + 5)); // s_lshl_b32 s24, s24, 5
        w.extend_from_slice(&enc_smem(0x03, 32, 6, 24, 0)); // s_load_dwordx8 s[32:39], s[12:13], s24
        w.extend_from_slice(&enc_mimg_load(0, 4, 8)); // image_load v[4:7], v[0:1], s[32:39]
        w.push(enc_sopp(0x01, 0));

        let out = translate_compute(&w);
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        let tex = out
            .bindings
            .iter()
            .find(|b| b.kind == "texture_2d")
            .expect("expected texture_2d binding");
        assert_eq!(
            tex.source,
            Some(WgslBindingSource::LaneIndexedResourceHeap(
                LaneIndexedHeapSource {
                    max_count: DEFAULT_LANE_INDEXED_WINDOW,
                    shift: 5,
                    stride: 32,
                    window_base: None,
                }
            ))
        );
        assert_naga_roundtrip(&out.wgsl);
    }

    #[test]
    fn wave_ballot_light_cluster_bitscan_loop_resolves_to_lane_indexed_heap() {
        // Wave-OR light-cluster bitmask loop:
        //   v_readlane_b32 s42, v3, 31
        // loop:
        //   s_ff1_i32_b32 s40, s42
        //   s_add_u32 s43, s40, s34          ; s34 = unknown word base
        //   s_lshl_b32 s41, s43, 9           ; * 512 light struct
        //   s_buffer_load_dwordx4 s[48:51], s[16:19], s41, 0x30
        //   s_and_b32 s48, s48, 0x00ffffff
        //   s_lshl_b32 s48, s48, 5
        //   s_load_dwordx8 s[56:63], s[12:13], s48
        //   image_load v[4:7], v[0:1], s[56:63]
        //   s_lshl_b32 s44, 1, s40
        //   s_xor_b32 s42, s44, s42          ; backedge clears lowest set bit (stays lane-derived!)
        //   s_cmp_lg_u32 s42, 0
        //   s_cbranch_scc1 loop
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 12, 5));
        w.push(enc_sop1(0x03, 13, 0x80));
        w.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 0)); // CBV V# in s[16:19]
        w.extend_from_slice(&enc_vop3(0x360, 42, 256 + 3, 128 + 31, 0)); // v_readlane_b32 s42, v3, 31
        let loop_word = w.len();
        w.push(enc_sop1(0x13, 40, 42)); // s_ff1_i32_b32 s40, s42
        w.push(enc_sop2(0x00, 43, 40, 34)); // s_add_u32 s43, s40, s34 (s34 unwritten/unknown)
        w.push(enc_sop2(0x1E, 41, 43, 128 + 9)); // s_lshl_b32 s41, s43, 9
        w.extend_from_slice(&enc_smem(0x0A, 48, 8, 41, 0x30)); // s_buffer_load_dwordx4 s[48:51], s[16:19], s41, 0x30
        w.push(enc_sop2(0x0E, 48, 48, 0xFF));
        w.push(0x00FF_FFFF);
        w.push(enc_sop2(0x1E, 48, 48, 128 + 5)); // s_lshl_b32 s48, s48, 5
        w.extend_from_slice(&enc_smem(0x03, 56, 6, 48, 0)); // s_load_dwordx8 s[56:63], s[12:13], s48
        w.extend_from_slice(&enc_mimg_load(0, 4, 14)); // image_load v[4:7], v[0:1], s[56:63]
        w.push(enc_sop2(0x1E, 44, 128 + 1, 40)); // s_lshl_b32 s44, 1, s40
        w.push(enc_sop2(0x12, 42, 44, 42)); // s_xor_b32 s42, s44, s42
        w.push(enc_sopc(0x07, 42, 128)); // s_cmp_lg_u32 s42, 0
        let branch_word = w.len();
        let rel = (loop_word as i32) - ((branch_word + 1) as i32);
        w.push(enc_sopp(0x05, (rel as i16) as u16)); // s_cbranch_scc1 loop
        w.push(enc_sopp(0x01, 0));

        let out = translate_compute(&w);
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        let tex = out
            .bindings
            .iter()
            .find(|b| b.kind == "texture_2d")
            .expect("expected texture_2d binding");
        assert_eq!(
            tex.source,
            Some(WgslBindingSource::LaneIndexedResourceHeap(
                LaneIndexedHeapSource {
                    max_count: MAX_LANE_INDEXED_WINDOW,
                    shift: 5,
                    stride: 32,
                    window_base: None,
                }
            ))
        );
        assert_naga_roundtrip(&out.wgsl);
    }

    #[test]
    fn waterfall_unknown_plus_lane_and_scc_carry_hi_sload_resolves() {
        // Waterfall descriptor pointer formed by `s_add_u32 s26, s31(unknown), s21(LaneIndex)`
        // + `s_add_u32 s27, 0, src_scc` -> `s_load_dwordx4 s[32:35], s[26:27], 0`.
        let mut w = Vec::new();
        w.push(enc_vop1(0x02, 21, 256 + 0)); // v_readfirstlane_b32 s21, v0
        w.push(enc_sop2(0x00, 26, 31, 21)); // s_add_u32 s26, s31, s21
        w.push(enc_sop2(0x00, 27, 0x80, 253)); // s_add_u32 s27, 0, src_scc
        w.extend_from_slice(&enc_smem(0x02, 32, 13, 0x7D, 0)); // s_load_dwordx4 s[32:35], s[26:27], 0
        w.extend_from_slice(&enc_mubuf(0x0C, true, 0, 4, 8, 0x80)); // buffer_load_dword v4, v0, s[32:35], 0
        w.push(enc_sopp(0x01, 0));

        let out = translate_compute(&w);
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        let ro = out
            .bindings
            .iter()
            .find(|b| b.kind == "read-only-storage")
            .expect("expected read-only-storage binding");
        assert_eq!(
            ro.source,
            Some(WgslBindingSource::LaneIndexedResourceHeap(
                LaneIndexedHeapSource {
                    max_count: DEFAULT_LANE_INDEXED_WINDOW,
                    shift: 0,
                    stride: 0,
                    window_base: None,
                }
            ))
        );
        assert_naga_roundtrip(&out.wgsl);
    }

    #[test]
    fn negative_dynamic_v_readlane_on_writelane_spilled_vgpr_stays_unresolved() {
        // Soundness guard: if `v2` IS targeted by `v_writelane_b32`, a dynamic-lane
        // `v_readlane_b32` from `v2` is an untracked SGPR spill restore and MUST NOT
        // be falsely promoted to `LaneIndex`.
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 12, 5));
        w.push(enc_sop1(0x03, 13, 0x80));
        w.extend_from_slice(&enc_vop3(0x361, 2, 6, 128 + 0, 0)); // v_writelane_b32 v2, s6, 0
        w.extend_from_slice(&enc_vop3(0x360, 11, 256 + 2, 7, 0)); // v_readlane_b32 s11, v2, s7 (dynamic lane!)
        w.push(enc_sop2(0x1E, 11, 11, 128 + 5)); // s_lshl_b32 s11, s11, 5
        w.extend_from_slice(&enc_smem(0x02, 32, 6, 11, 0)); // s_load_dwordx4 s[32:35], s[12:13], s11
        w.extend_from_slice(&enc_mubuf(0x0C, true, 0, 4, 8, 0x80));
        w.push(enc_sopp(0x01, 0));

        let out = translate_compute(&w);
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        let ro = out
            .bindings
            .iter()
            .find(|b| b.kind == "read-only-storage")
            .expect("expected read-only-storage binding");
        assert_eq!(
            ro.source, None,
            "v_writelane_b32 spill VGPR with dynamic v_readlane_b32 must stay unresolved"
        );
        assert_naga_roundtrip(&out.wgsl);
    }

    #[test]
    fn negative_non_lane_dynamic_cbv_byte_offset_never_promotes_to_lane_heap() {
        // Soundness guard (#663 / #2419):
        // 1. Uniform root-constant dword-masked byte-offset CBV indexing (`s_and_b32 s14, s14, -4`)
        //    resolves to `CbvIndexedResourceHeap` with `stride: 1` (and NEVER `LaneIndexedResourceHeap`).
        {
            let mut w = Vec::new();
            w.push(enc_sop1(0x03, 12, 5));
            w.push(enc_sop1(0x03, 13, 0x80));
            w.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 0)); // CBV V# in s[16:19]
            w.push(enc_sop2(0x0E, 14, 14, 196)); // s_and_b32 s14, s14, -4 (inline -4 = 196)
            w.extend_from_slice(&enc_smem(0x08, 24, 8, 14, 0)); // s_buffer_load_dword s24, s[16:19], s14
            w.push(enc_sop2(0x1E, 24, 24, 128 + 5)); // s_lshl_b32 s24, s24, 5
            w.extend_from_slice(&enc_smem(0x03, 32, 6, 24, 0)); // s_load_dwordx8 s[32:39], s[12:13], s24
            w.extend_from_slice(&enc_mimg_load(0, 4, 8));
            w.push(enc_sopp(0x01, 0));

            let out = translate_compute(&w);
            assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
            let tex = out
                .bindings
                .iter()
                .find(|b| b.kind == "texture_2d")
                .expect("expected texture_2d binding");
            assert_eq!(
                tex.source,
                Some(WgslBindingSource::CbvIndexedResourceHeap(
                    crate::rdna2_to_wgsl::types::CbvIndexedHeapSource {
                        cbv: crate::rdna2_to_wgsl::types::CbvRefSource::Table {
                            user_sgpr: 4,
                            table_byte_offset: 0,
                        },
                        byte_offset: 0,
                        shift: 5,
                        bit_offset: 0,
                        mask: u32::MAX,
                        stride: 32,
                        index_offset: Some(crate::rdna2_to_wgsl::types::CbvRootIndexOffset {
                            user_sgpr: 14,
                            stride: 1,
                        }),
                    }
                ))
            );
            assert_eq!(tex.unresolved_reason, None);
            assert_naga_roundtrip(&out.wgsl);
        }

        // 2. Non-lane root-constant CBV offset with an invalid mask (`s_and_b32 s14, s14, -3`)
        //    is neither `stride: 1` nor per-lane and MUST remain conservatively unresolved.
        {
            let mut w = Vec::new();
            w.push(enc_sop1(0x03, 12, 5));
            w.push(enc_sop1(0x03, 13, 0x80));
            w.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 0)); // CBV V# in s[16:19]
            w.push(enc_sop2(0x0E, 14, 14, 195)); // s_and_b32 s14, s14, -3 (inline -3 = 195)
            w.extend_from_slice(&enc_smem(0x08, 24, 8, 14, 0)); // s_buffer_load_dword s24, s[16:19], s14
            w.push(enc_sop2(0x1E, 24, 24, 128 + 5)); // s_lshl_b32 s24, s24, 5
            w.extend_from_slice(&enc_smem(0x03, 32, 6, 24, 0)); // s_load_dwordx8 s[32:39], s[12:13], s24
            w.extend_from_slice(&enc_mimg_load(0, 4, 8));
            w.push(enc_sopp(0x01, 0));

            let out = translate_compute(&w);
            assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
            let tex = out
                .bindings
                .iter()
                .find(|b| b.kind == "texture_2d")
                .expect("expected texture_2d binding");
            // The lattice keeps no shape for it; the per-draw index chain carries it (#2419 N4).
            assert!(matches!(tex.source, Some(crate::rdna2_to_wgsl::WgslBindingSource::IndexChain(_))), "{tex:?}");
            assert_naga_roundtrip(&out.wgsl);
        }
    }

    #[test]
    fn negative_scaled_lane_plus_out_of_slot_offset_direct_sload_stays_unresolved() {
        // Soundness guard: `ScaledLaneIndex + 44` (>= 32) passed DIRECTLY to `s_load_dwordx4`
        // on a descriptor heap (without an intervening CBV `s_buffer_load_*`) must NOT bypass
        // the single-descriptor-slot bound and MUST stay `dynamic_offset_unbounded`.
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 12, 5));
        w.push(enc_sop1(0x03, 13, 0x80));
        w.push(enc_vop1(0x02, 2, 256 + 0)); // v_readfirstlane_b32 s2, v0
        w.push(enc_sop2(0x1E, 20, 2, 128 + 5)); // s_lshl_b32 s20, s2, 5
        w.push(enc_sop2(0x00, 20, 20, 128 + 44)); // s_add_u32 s20, s20, 44 (>= 32!)
        w.extend_from_slice(&enc_smem(0x02, 32, 6, 20, 0)); // direct s_load_dwordx4
        w.extend_from_slice(&enc_mubuf(0x0C, true, 0, 4, 8, 0x80));
        w.push(enc_sopp(0x01, 0));

        let out = translate_compute(&w);
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        let ro = out
            .bindings
            .iter()
            .find(|b| b.kind == "read-only-storage")
            .expect("expected read-only-storage binding");
        assert_eq!(ro.source, None);
        assert_eq!(ro.unresolved_reason, Some("dynamic_offset_unbounded"));
        assert_naga_roundtrip(&out.wgsl);
    }

    #[test]
    fn negative_lane_cbv_read_consumed_by_valu_keeps_cbv_not_lane_heap() {
        // Soundness guard: a per-lane CBV `s_buffer_load_dword` whose loaded value is used
        // in VALU arithmetic (not as a descriptor heap index) must preserve the CBV as
        // `Table { user_sgpr: 4, table_byte_offset: 0 }` and never fabricate a lane heap.
        let mut w = Vec::new();
        w.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 0)); // CBV V# from Table(s4, 0)
        w.extend_from_slice(&enc_smem(0x02, 28, 2, 0x7D, 0x20)); // UAV V# from Table(s4, 0x20)
        w.push(enc_vop1(0x02, 2, 256 + 0)); // v_readfirstlane_b32 s2, v0
        w.push(enc_sop2(0x26, 20, 2, 0xFF));
        w.push(116);
        w.push(enc_sop2(0x02, 20, 20, 128 + 44));
        w.extend_from_slice(&enc_smem(0x08, 24, 8, 20, 0)); // s_buffer_load_dword s24, s[16:19], s20
        w.push(enc_vop2(0x25, 4, 24, 0)); // v_add_nc_u32 v4, s24, v0 (VALU consumer!)
        w.extend_from_slice(&enc_mubuf(0x1C, true, 0, 4, 7, 0x80)); // buffer_store_dword v4, v0, s[28:31], 0
        w.push(enc_sopp(0x01, 0));

        let out = translate_compute(&w);
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        assert!(
            out.bindings.iter().all(|b| !matches!(
                b.source,
                Some(
                    WgslBindingSource::LaneIndexedResourceHeap(_)
                        | WgslBindingSource::LaneIndexedSamplerHeap(_)
                )
            )),
            "VALU-consumed per-lane CBV load must NOT fabricate a lane heap: {:?}",
            out.bindings
        );
        assert!(
            out.bindings.iter().any(|b| {
                b.source
                    == Some(WgslBindingSource::Table {
                        user_sgpr: 4,
                        table_byte_offset: 0,
                    })
            }),
            "expected CBV Table(s4, 0) to stay preserved: {:?}",
            out.bindings
        );
        assert_naga_roundtrip(&out.wgsl);
    }

    #[test]
    fn lane_aux_state_join_is_monotonic_and_respects_unwritten_arms() {
        let mut dst = LaneAuxState::default();
        let mut dst_origins = [SgprOrigin::Unwritten; TRACKED_SGPR_COUNT];
        let mut arm_a = LaneAuxState::default();
        let mut arm_a_origins = [SgprOrigin::Unwritten; TRACKED_SGPR_COUNT];
        arm_a.set(10, true);
        arm_a_origins[10] = SgprOrigin::Unknown;
        arm_a.set(11, true);
        arm_a_origins[11] = SgprOrigin::Unknown;

        // Joining written arm_a into Unwritten dst inherits both bits.
        assert!(dst.join_from(&dst_origins, &arm_a, &arm_a_origins));
        assert!(dst.is_set(10) && dst.is_set(11));
        dst_origins[10] = SgprOrigin::Unknown;
        dst_origins[11] = SgprOrigin::Unknown;

        // Joining an ExeczScratch bypass arm keeps dst's bits unchanged.
        let bypass = LaneAuxState::default();
        let mut bypass_origins = [SgprOrigin::Unwritten; TRACKED_SGPR_COUNT];
        bypass_origins[10] = SgprOrigin::ExeczScratch;
        bypass_origins[11] = SgprOrigin::ExeczScratch;
        assert!(!dst.join_from(&dst_origins, &bypass, &bypass_origins));
        assert!(dst.is_set(10) && dst.is_set(11));

        // Joining a conflicting live arm where s11 is NOT lane-derived clears bit 11 (1 -> 0).
        let mut arm_b = LaneAuxState::default();
        let mut arm_b_origins = [SgprOrigin::Unwritten; TRACKED_SGPR_COUNT];
        arm_b.set(10, true);
        arm_b_origins[10] = SgprOrigin::Unknown;
        arm_b_origins[11] = SgprOrigin::Unknown;
        assert!(dst.join_from(&dst_origins, &arm_b, &arm_b_origins));
        assert!(dst.is_set(10));
        assert!(!dst.is_set(11));
        // Second join with same arm is a fixpoint no-op.
        assert!(!dst.join_from(&dst_origins, &arm_b, &arm_b_origins));
    }

    #[test]
    fn lane_aux_promotion_and_clamp_ops_resolve_texture_and_sampler() {
        // Exercises Gap A promotion from lane-derived `Unknown` SGPRs across:
        // - `s_bfe_u32` + `s_max_u32` (floor 1) + `s_min_u32` (cap 63) -> `s_lshl_b32 << 5` (T# stride 32)
        // - `s_and_b32` power-of-2 low bitmask (`0x3FFF`) -> `s_lshl4_add_u32` (S# stride 16)
        // - `s_mulk_i32` (`* 32`) -> `s_load_dwordx4` (V# stride 32)
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 12, 5)); // resource heap base in s[12:13]
        w.push(enc_sop1(0x03, 13, 0x80));
        w.push(enc_sop1(0x03, 14, 6)); // sampler heap base in s[14:15]
        w.push(enc_sop1(0x03, 15, 0x80));
        w.push(enc_vop1(0x02, 20, 256 + 0)); // v_readfirstlane_b32 s20, v0 (LaneIndex)
        // Drop `origins[20]` to Unknown while keeping `aux[20] = true` via `s_xor_b32` with non-const s7.
        w.push(enc_sop2(0x12, 20, 20, 7)); // s_xor_b32 s20, s20, s7
        // Path 1 (T#): s_bfe_u32 (offset=0, width=10 -> 0x000A_0000) -> s_max_u32 1 -> s_min_u32 63 -> << 5
        w.push(enc_sop2(0x27, 21, 20, 0xFF));
        w.push(10u32 << 16);
        w.push(enc_sop2(0x09, 21, 21, 128 + 1)); // s_max_u32 s21, s21, 1
        w.push(enc_sop2(0x07, 21, 21, 128 + 63)); // s_min_u32 s21, s21, 63 -> max_count = 64
        w.push(enc_sop2(0x1E, 21, 21, 128 + 5)); // s_lshl_b32 s21, s21, 5
        w.extend_from_slice(&enc_smem(0x03, 32, 6, 21, 0)); // s_load_dwordx8 s[32:39], s[12:13], s21
        // Path 2 (S#): s_and_b32 0x3F -> s_lshl4_add_u32 + 0 (stride 16, shift 4)
        w.push(enc_sop2(0x0E, 22, 20, 128 + 63)); // s_and_b32 s22, s20, 63 -> max_count = 64
        w.push(enc_sop2(0x31, 22, 22, 128)); // s_lshl4_add_u32 s22, s22, 0
        w.extend_from_slice(&enc_smem(0x02, 40, 7, 22, 0)); // s_load_dwordx4 s[40:43], s[14:15], s22
        w.extend_from_slice(&enc_mimg_sample_lz(0, 4, 8, 10)); // image_sample_lz v[4:7], v0, s[32:39], s[40:43]
        // Path 3 (V#): s_mulk_i32 * 32 on lane-derived Unknown s20
        w.push(enc_sop1(0x03, 23, 20)); // s_mov_b32 s23, s20
        w.push(enc_sopk(0x10, 23, 32)); // s_mulk_i32 s23, 32
        w.extend_from_slice(&enc_smem(0x02, 44, 6, 23, 0)); // s_load_dwordx4 s[44:47], s[12:13], s23
        w.extend_from_slice(&enc_mubuf(0x0C, true, 0, 8, 11, 0x80)); // buffer_load_dword v8, v0, s[44:47], 0
        w.push(enc_sopp(0x01, 0));

        let out = translate_compute(&w);
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        assert!(
            out.bindings
                .iter()
                .all(|b| b.unresolved_reason != Some("dynamic_offset_unbounded")),
            "expected 0 dynamic_offset_unbounded bindings: {:?}",
            out.bindings
        );
        let tex = out
            .bindings
            .iter()
            .find(|b| b.kind == "texture_2d")
            .expect("expected texture_2d");
        assert_eq!(
            tex.source,
            Some(WgslBindingSource::LaneIndexedResourceHeap(
                LaneIndexedHeapSource {
                    max_count: 64,
                    shift: 5,
                    stride: 32,
                    window_base: None,
                }
            ))
        );
        let samp = out
            .bindings
            .iter()
            .find(|b| b.kind == "sampler")
            .expect("expected sampler");
        assert_eq!(
            samp.source,
            Some(WgslBindingSource::LaneIndexedSamplerHeap(
                LaneIndexedHeapSource {
                    max_count: 64,
                    shift: 4,
                    stride: 16,
                    window_base: None,
                }
            ))
        );
        let ro = out
            .bindings
            .iter()
            .find(|b| b.kind == "read-only-storage")
            .expect("expected read-only-storage");
        assert_eq!(
            ro.source,
            Some(WgslBindingSource::LaneIndexedResourceHeap(
                LaneIndexedHeapSource {
                    max_count: DEFAULT_LANE_INDEXED_WINDOW,
                    shift: 5,
                    stride: 32,
                    window_base: None,
                }
            ))
        );
        assert_naga_roundtrip(&out.wgsl);
    }

    #[test]
    fn writelane_spill_restore_across_execz_and_uniform_vgpr_swap_resolves() {
        // Exercises Gap B:
        // - Spilling a lane-derived Unknown SGPR (`ScaledLaneIndex + 44`) into `(v10, lane 3)`
        //   via `v_writelane_b32` and copying into `v11` via `v_mov_b32` + `v_swap_b32 v11, v12`.
        // - Surviving an `s_cbranch_execz` merge edge (`mark_execz_scratch`) and restoring via
        //   `v_readlane_b32 s21, v10, 3` and `v_readfirstlane_b32 s22, v12`.
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 12, 5));
        w.push(enc_sop1(0x03, 13, 0x80));
        w.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 0)); // CBV V# in s[16:19]
        // Compute lane-derived Unknown s20 = v0 * 116 + 44
        w.push(enc_vop1(0x02, 20, 256 + 0));
        w.push(enc_sop2(0x26, 20, 20, 0xFF));
        w.push(116);
        w.push(enc_sop2(0x02, 20, 20, 128 + 44));
        // Spill s20 to (v10, lane 3) AND uniform-copy to v11 then swap with v12.
        w.extend_from_slice(&enc_vop3(0x361, 10, 20, 128 + 3, 0)); // v_writelane_b32 v10, s20, 3
        w.push(enc_vop1(0x01, 11, 20)); // v_mov_b32 v11, s20
        w.push(enc_vop1(0x65, 11, 256 + 12)); // v_swap_b32 v11, v12
        // Clobber s20 before an execz-guarded side branch.
        w.push(enc_sop1(0x03, 20, 128));
        w.push(enc_sop1(0x3C, 29, 6)); // s_and_saveexec_b32 s29, s6
        let br_skip_idx = w.len();
        w.push(enc_sopp(0x08, 0)); // s_cbranch_execz MERGE (patched below)
        // Active-only block: writes unrelated lane 4 of v10 (does not touch lane 3 or v12).
        w.extend_from_slice(&enc_vop3(0x361, 10, 128, 128 + 4, 0));
        // MERGE
        let merge_word = w.len();
        w.push(enc_sop1(0x03, 126, 29)); // restore exec_lo
        // Restore from (v10, lane 3) and uniform v12, index CBV, load a T# and a V#.
        w.extend_from_slice(&enc_vop3(0x360, 21, 256 + 10, 128 + 3, 0)); // v_readlane_b32 s21, v10, 3
        w.push(enc_vop1(0x02, 22, 256 + 12)); // v_readfirstlane_b32 s22, v12
        w.extend_from_slice(&enc_smem(0x08, 24, 8, 21, 0)); // s_buffer_load_dword s24, s[16:19], s21
        w.extend_from_slice(&enc_smem(0x08, 25, 8, 22, 4)); // s_buffer_load_dword s25, s[16:19], s22, 4
        w.push(enc_sop2(0x1E, 24, 24, 128 + 5));
        w.push(enc_sop2(0x1E, 25, 25, 128 + 5));
        w.extend_from_slice(&enc_smem(0x03, 32, 6, 24, 0)); // T# from v_readlane restore
        w.extend_from_slice(&enc_smem(0x02, 40, 6, 25, 0)); // V# from v_mov + v_swap + v_readfirstlane restore
        w.extend_from_slice(&enc_mimg_load(0, 4, 8));
        w.extend_from_slice(&enc_mubuf(0x0C, true, 0, 8, 10, 0x80));
        w.push(enc_sopp(0x01, 0));

        w[br_skip_idx] = enc_sopp(0x08, ((merge_word as i32 - br_skip_idx as i32 - 1) as i16) as u16);

        let out = translate_compute(&w);
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        assert!(
            out.bindings
                .iter()
                .all(|b| b.unresolved_reason != Some("dynamic_offset_unbounded")),
            "expected 0 dynamic_offset_unbounded bindings: {:?}",
            out.bindings
        );
        let expected_src = Some(WgslBindingSource::LaneIndexedResourceHeap(
            LaneIndexedHeapSource {
                max_count: DEFAULT_LANE_INDEXED_WINDOW,
                shift: 5,
                stride: 32,
                window_base: None,
            },
        ));
        assert!(
            out.bindings
                .iter()
                .any(|b| b.kind == "texture_2d" && b.source == expected_src),
            "expected v_readlane-restored texture_2d to resolve: {:?}",
            out.bindings
        );
        assert!(
            out.bindings
                .iter()
                .any(|b| b.kind == "read-only-storage" && b.source == expected_src),
            "expected v_swap-restored read-only-storage to resolve: {:?}",
            out.bindings
        );
        assert_naga_roundtrip(&out.wgsl);
    }

    #[test]
    fn three_xor_inplace_sgpr_swap_preserves_lane_without_crosstaint() {
        // Soundness + precision test for `PendingXorLane`:
        //   s20 = lane-derived Unknown (`v0 * 116 + 44`)
        //   s21 = non-lane uniform (`s14 & -4`)
        //   3-XOR swap: s20 ^= s21; s21 ^= s20; s20 ^= s21
        // After swap:
        //   s21 (now lane-derived!) -> CBV -> << 5 -> T# MUST resolve to LaneIndexedResourceHeap.
        //   s20 (now non-lane!)     -> CBV -> << 4 -> S# MUST remain dynamic_offset_unbounded!
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 12, 5));
        w.push(enc_sop1(0x03, 13, 0x80));
        w.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 0)); // CBV V# in s[16:19]
        // s20 = lane-derived Unknown
        w.push(enc_vop1(0x02, 20, 256 + 0));
        w.push(enc_sop2(0x26, 20, 20, 0xFF));
        w.push(116);
        w.push(enc_sop2(0x02, 20, 20, 128 + 44));
        // s21 = non-lane uniform dword-aligned root constant (`s14 & -4`)
        w.push(enc_sop2(0x0E, 21, 14, 196));
        // 3-XOR in-place swap of s20 and s21
        w.push(enc_sop2(0x12, 20, 20, 21));
        w.push(enc_sop2(0x12, 21, 20, 21));
        w.push(enc_sop2(0x12, 20, 20, 21));
        // Use s21 (lane-derived) for T# and s20 (non-lane) for S#
        w.extend_from_slice(&enc_smem(0x08, 24, 8, 21, 0));
        w.extend_from_slice(&enc_smem(0x08, 25, 8, 20, 0));
        w.push(enc_sop2(0x1E, 24, 24, 128 + 5));
        w.push(enc_sop2(0x1E, 25, 25, 128 + 4));
        w.extend_from_slice(&enc_smem(0x03, 32, 6, 24, 0)); // T# from s21
        w.extend_from_slice(&enc_smem(0x02, 40, 6, 25, 0)); // S# from s20
        w.extend_from_slice(&enc_mimg_sample_lz(0, 4, 8, 10));
        w.push(enc_sopp(0x01, 0));

        let out = translate_compute(&w);
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        let tex = out
            .bindings
            .iter()
            .find(|b| b.kind == "texture_2d")
            .expect("expected texture_2d");
        assert_eq!(
            tex.source,
            Some(WgslBindingSource::LaneIndexedResourceHeap(
                LaneIndexedHeapSource {
                    max_count: DEFAULT_LANE_INDEXED_WINDOW,
                    shift: 5,
                    stride: 32,
                    window_base: None,
                }
            )),
            "swapped lane-derived s21 must resolve: {:?}",
            out.bindings
        );
        let samp = out
            .bindings
            .iter()
            .find(|b| b.kind == "sampler")
            .expect("expected sampler");
        assert_eq!(
            samp.source, None,
            "swapped non-lane s20 must NOT be cross-tainted: {:?}",
            out.bindings
        );
        assert_eq!(samp.unresolved_reason, Some("dynamic_offset_unbounded"));
        assert_naga_roundtrip(&out.wgsl);
    }

    #[test]
    fn lane_cbv_load_from_lane_indexed_heap_desc_base_resolves() {
        // Exercises Gap D (`is_lane_cbv_base_origin`):
        // CBV V# itself loaded from a `LaneIndexedHeapDesc` (`s_load_dwordx4` at lane index),
        // then `s_buffer_load_dword` from that CBV with a lane-derived `soffset`, feeding a T#.
        let mut w = Vec::new();
        w.push(enc_sop1(0x03, 12, 5));
        w.push(enc_sop1(0x03, 13, 0x80));
        // Load CBV V# s[16:19] from resource heap s[12:13] via LaneIndex `v0 << 5`
        w.push(enc_vop1(0x02, 10, 256 + 0));
        w.push(enc_sop2(0x1E, 10, 10, 128 + 5));
        w.extend_from_slice(&enc_smem(0x02, 16, 6, 10, 0)); // s[16:19] = LaneIndexedHeapDesc!
        // Index that CBV with a lane-derived struct offset `v1 * 116 + 44`
        w.push(enc_vop1(0x02, 20, 256 + 1));
        w.push(enc_sop2(0x26, 20, 20, 0xFF));
        w.push(116);
        w.push(enc_sop2(0x02, 20, 20, 128 + 44));
        w.extend_from_slice(&enc_smem(0x08, 24, 8, 20, 0)); // s_buffer_load_dword s24, s[16:19], s20
        w.push(enc_sop2(0x1E, 24, 24, 128 + 5));
        w.extend_from_slice(&enc_smem(0x03, 32, 6, 24, 0));
        w.extend_from_slice(&enc_mimg_load(0, 4, 8));
        w.push(enc_sopp(0x01, 0));

        let out = translate_compute(&w);
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        assert!(
            out.bindings
                .iter()
                .all(|b| b.unresolved_reason != Some("dynamic_offset_unbounded")),
            "expected 0 dynamic_offset_unbounded bindings: {:?}",
            out.bindings
        );
        let tex = out
            .bindings
            .iter()
            .find(|b| b.kind == "texture_2d")
            .expect("expected texture_2d");
        assert_eq!(
            tex.source,
            Some(WgslBindingSource::LaneIndexedResourceHeap(
                LaneIndexedHeapSource {
                    max_count: DEFAULT_LANE_INDEXED_WINDOW,
                    shift: 5,
                    stride: 32,
                    window_base: None,
                }
            ))
        );
        assert_naga_roundtrip(&out.wgsl);
    }

    #[test]
    fn negative_shift_zero_and_non_lane_writelane_stay_unresolved() {
        // Soundness guard 1: `s_lshl_b32 s20, s20, 0` (shift == 0) MUST NOT promote an
        // out-of-slot `ScaledLaneIndex + 44` back into a direct `s_load_dwordx4`.
        {
            let mut w = Vec::new();
            w.push(enc_sop1(0x03, 12, 5));
            w.push(enc_sop1(0x03, 13, 0x80));
            w.push(enc_vop1(0x02, 2, 256 + 0));
            w.push(enc_sop2(0x1E, 20, 2, 128 + 5));
            w.push(enc_sop2(0x00, 20, 20, 128 + 44));
            w.push(enc_sop2(0x1E, 20, 20, 128 + 0)); // shift by 0 must NOT promote!
            w.extend_from_slice(&enc_smem(0x02, 32, 6, 20, 0));
            w.extend_from_slice(&enc_mubuf(0x0C, true, 0, 4, 8, 0x80));
            w.push(enc_sopp(0x01, 0));

            let out = translate_compute(&w);
            assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
            let ro = out
                .bindings
                .iter()
                .find(|b| b.kind == "read-only-storage")
                .expect("expected read-only-storage");
            assert_eq!(ro.source, None);
            assert_eq!(ro.unresolved_reason, Some("dynamic_offset_unbounded"));
            assert_naga_roundtrip(&out.wgsl);
        }

        // Soundness guard 2: spilling & restoring a NON-lane SGPR (`s14 & -4`) via
        // `v_writelane_b32` / `v_readlane_b32` MUST stay unresolved (`dynamic_offset_unbounded`).
        {
            let mut w = Vec::new();
            w.push(enc_sop1(0x03, 12, 5));
            w.push(enc_sop1(0x03, 13, 0x80));
            w.extend_from_slice(&enc_smem(0x02, 16, 2, 0x7D, 0));
            w.push(enc_sop2(0x0E, 14, 14, 196)); // non-lane `s14 & -4`
            w.extend_from_slice(&enc_vop3(0x361, 10, 14, 128 + 2, 0));
            w.extend_from_slice(&enc_vop3(0x360, 21, 256 + 10, 128 + 2, 0));
            w.extend_from_slice(&enc_smem(0x08, 24, 8, 21, 0));
            w.push(enc_sop2(0x1E, 24, 24, 128 + 5));
            w.extend_from_slice(&enc_smem(0x03, 32, 6, 24, 0));
            w.extend_from_slice(&enc_mimg_load(0, 4, 8));
            w.push(enc_sopp(0x01, 0));

            let out = translate_compute(&w);
            assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
            let tex = out
                .bindings
                .iter()
                .find(|b| b.kind == "texture_2d")
                .expect("expected texture_2d");
            assert_eq!(tex.source, None, "{tex:?}");
            assert_eq!(tex.unresolved_reason, Some("dynamic_offset_unbounded"));
            assert_naga_roundtrip(&out.wgsl);
        }

        // Soundness guard 3: non-descriptor-heap stride (`<< 10`, 1024B struct stride) on a
        // direct `s_load_dwordx4` MUST NOT emit a `LaneIndexedResourceHeap` violating
        // `validate_bindless_binding_strides` (`GFX10_MAX_DESCRIPTOR_STRIDE_BYTES = 64`).
        {
            let mut w = Vec::new();
            w.push(enc_sop1(0x03, 12, 5));
            w.push(enc_sop1(0x03, 13, 0x80));
            w.push(enc_vop1(0x02, 2, 256 + 0)); // v_readfirstlane_b32 s2, v0
            w.push(enc_sop2(0x1E, 20, 2, 128 + 10)); // s_lshl_b32 s20, s2, 10 (stride 1024 > 64!)
            w.extend_from_slice(&enc_smem(0x02, 32, 6, 20, 0)); // s_load_dwordx4 s[32:35], s[12:13], s20
            w.extend_from_slice(&enc_mubuf(0x0C, true, 0, 4, 8, 0x80));
            w.push(enc_sopp(0x01, 0));

            let out = translate_compute(&w);
            assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
            let violations = crate::reflect::validate_bindless_binding_strides(&out.bindings);
            assert!(
                violations.is_empty(),
                "must have 0 bindless stride violations: {violations:?}"
            );
            let ro = out
                .bindings
                .iter()
                .find(|b| b.kind == "read-only-storage")
                .expect("expected read-only-storage");
            assert_eq!(ro.source, None);
            assert_eq!(ro.unresolved_reason, Some("dynamic_offset_unbounded"));
            assert_naga_roundtrip(&out.wgsl);
        }
    }
}
