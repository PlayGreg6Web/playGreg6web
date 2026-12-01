//! Per-lane VGPR/SGPR provenance helpers for `origin_analysis.rs` (#663, #2419).
//!
//! Keeps lane-derived SGPR tracking (`LaneAuxState`), dynamic-lane `v_readlane_b32`
//! spill disambiguation (`writelane_vgpr_mask`), distinct-operand lane addition fixes,
//! wave-ballot bit-scan propagation (`s_ff1_i32_b32` / `s_flbit_*` / `s_bcnt*`), and
//! per-lane struct-array CBV read provenance cohesive and zero-alloc without growing
//! `origin_analysis.rs` or modifying shared lattice/ABI modules.

use crate::rdna2::{Rdna2Detail, Rdna2Instruction};

use super::super::origin_lattice::*;
use super::super::types::LaneIndexedHeapSource;

/// Compact zero-alloc per-block auxiliary state paired with `OriginState`.
///
/// Tracks which SGPRs (`0..=MAX_TRACKED_SGPR`, max `107 < 128`) are provably derived
/// from a per-lane VGPR value (`LaneIndex` / `ScaledLaneIndex` / scalar integer or
/// bitwise arithmetic on a lane-derived SGPR) even after `OriginState::origins[reg]`
/// conservatively drops to `SgprOrigin::Unknown` (for instance, `ScaledLaneIndex +
/// struct_field_offset >= 32` for CBV struct-array indexing or loop-carried bitmask
/// updates like `s_xor_b32 mask, (1 << bit), mask`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct LaneAuxState {
    pub(super) lane_derived_sgprs: u128,
}

impl LaneAuxState {
    #[inline]
    pub(super) const fn is_set(&self, reg: u8) -> bool {
        reg <= MAX_TRACKED_SGPR && ((self.lane_derived_sgprs >> reg) & 1) != 0
    }

    #[inline]
    pub(super) fn set(&mut self, reg: u8, val: bool) {
        if reg <= MAX_TRACKED_SGPR {
            if val {
                self.lane_derived_sgprs |= 1u128 << reg;
            } else {
                self.lane_derived_sgprs &= !(1u128 << reg);
            }
        }
    }

    #[inline]
    pub(super) fn clear(&mut self, reg: u8) {
        if reg <= MAX_TRACKED_SGPR {
            self.lane_derived_sgprs &= !(1u128 << reg);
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
        let mut diff = self.lane_derived_sgprs ^ other.lane_derived_sgprs;
        if diff == 0 {
            return false;
        }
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
        self.lane_derived_sgprs != prev_bits
    }
}

/// Returns `true` for origins that directly represent a per-lane index or scaled index.
#[inline]
pub(super) const fn is_lane_origin(origin: SgprOrigin) -> bool {
    matches!(
        origin,
        SgprOrigin::LaneIndex { .. } | SgprOrigin::ScaledLaneIndex(_)
    )
}

/// Returns `true` when scalar operand `ssrc` is a tracked SGPR whose value is provably
/// derived from a per-lane VGPR read.
#[inline]
pub(super) fn is_lane_derived_sgpr(state: &OriginState, aux: &LaneAuxState, ssrc: u8) -> bool {
    ssrc <= MAX_TRACKED_SGPR && (is_lane_origin(state.sgpr_origin(ssrc)) || aux.is_set(ssrc))
}

/// Pre-scan `active` once to build a 256-bit mask of VGPRs ever targeted by
/// `v_writelane_b32` (`Vop3` op `0x361`). A VGPR never written by `v_writelane_b32`
/// cannot be a dynamic-lane SGPR spill slot, so a dynamic-lane `v_readlane_b32`
/// (e.g., manual `WaveReadFirstLane` via `s_ff1_i32_b32(exec_lo & mask)`) safely
/// produces `LaneIndex`.
pub(super) fn collect_writelane_vgpr_mask(active: &[Rdna2Instruction]) -> [u64; 4] {
    let mut mask = [0u64; 4];
    for inst in active {
        if inst.truncated {
            continue;
        }
        if let Rdna2Detail::Vop3 {
            op: 0x361, vdst, ..
        } = &inst.detail
        {
            let v = usize::from(*vdst);
            mask[v >> 6] |= 1u64 << (v & 63);
        }
    }
    mask
}

#[inline]
pub(super) const fn is_writelane_vgpr(mask: &[u64; 4], vgpr: u8) -> bool {
    let v = vgpr as usize;
    ((mask[v >> 6] >> (v & 63)) & 1) != 0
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

/// Propagate `LaneAuxState` for a 32-bit `Sop2` instruction.
#[allow(clippy::too_many_arguments)]
pub(super) fn update_sop2_u32_lane_aux(
    aux: &mut LaneAuxState,
    op: u8,
    sdst: u8,
    src0_origin: SgprOrigin,
    src1_origin: SgprOrigin,
    next_origin: SgprOrigin,
    src0_lane: bool,
    src1_lane: bool,
) {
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
    fn negative_non_lane_dynamic_cbv_byte_offset_stays_dynamic_offset_unbounded() {
        // Soundness guard: uniform root-constant byte-offset CBV indexing (`s_and_b32 s14, s14, -4`)
        // is NOT per-lane and MUST remain conservatively unresolved (`dynamic_offset_unbounded`).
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
        assert_eq!(tex.source, None);
        assert_eq!(tex.unresolved_reason, Some("dynamic_offset_unbounded"));
        assert_naga_roundtrip(&out.wgsl);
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
}
