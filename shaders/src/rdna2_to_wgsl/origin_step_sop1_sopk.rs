//! `SOPC`, `SOP1`, and `SOPK` transfer functions for `origin_analysis`.

use crate::convert::ShaderStage;
use crate::rdna2::{Rdna2Detail, Rdna2Instruction, sopc_src_pair_widths};

use super::super::isa_helpers::checked_tracked_sgpr_reg;
use super::super::origin_analysis_cbv2::{Cbv2Pool, apply_cbv2_const_offset, scale_cbv2_by_mul};
use super::super::origin_lattice::*;
use super::super::unresolved_reason::{UnresolvedReason, join_unresolved_reason};
use super::origin_analysis_lane::{
    LaneAuxState, eval_sop1_lane_bitscan, is_lane_derived_sgpr, promote_sopk_lane_aux,
    update_sop1_pair_lane_aux, update_sop1_u32_lane_aux, update_sopk_lane_aux,
};
use super::origin_step_helpers::{
    CbvByteOffsetState, is_all_ones_exec_src, operand_reason, operand_u32_bound,
    resolve_const_u32_with_m0, resolve_src_origin_with_m0, salu_unknown_reason, tighten_bound,
    try_make_bounded_byte_offset,
};

#[allow(clippy::too_many_arguments)]
pub(super) fn step_sopc_sop1_sopk(
    state: &mut OriginState,
    aux: &mut LaneAuxState,
    cbv_byte_off: &mut CbvByteOffsetState,
    cbv2_pool: &mut Cbv2Pool,
    inst_idx: usize,
    inst: &Rdna2Instruction,
    stage: ShaderStage,
    mut collector: Option<&mut AnalysisCollector>,
    incoming_scc_const: Option<u8>,
) {
    match &inst.detail {
        Rdna2Detail::Sopc {
            op,
            ssrc0,
            ssrc1,
            literal,
        } => {
            state.last_carry_lo_reg = None;
            state.last_scc_bound = {
                let c0 = resolve_const_u32_with_m0(*ssrc0, *literal, state);
                let c1 = resolve_const_u32_with_m0(*ssrc1, *literal, state);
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
                    0x05 => resolve_const_u32_with_m0(*ssrc0, *literal, state)
                        .filter(|&v| state.m0_const == Some(v)),
                    0x07 => resolve_const_u32_with_m0(*ssrc0, *literal, state).map(|v| !v),
                    0x0B => resolve_const_u32_with_m0(*ssrc0, *literal, state)
                        .map(u32::reverse_bits),
                    0x0D..=0x18 => eval_sop1_bitcount_const(state, *op),
                    0x19 => resolve_const_u32_with_m0(*ssrc0, *literal, state)
                        .map(|v| i32::from(v as i8) as u32),
                    0x1A => resolve_const_u32_with_m0(*ssrc0, *literal, state)
                        .map(|v| i32::from(v as i16) as u32),
                    0x1B => state
                        .m0_const
                        .zip(resolve_const_u32_with_m0(*ssrc0, *literal, state))
                        .map(|(v, bit)| v & !(1u32 << (bit & 31))),
                    0x1D => state
                        .m0_const
                        .zip(resolve_const_u32_with_m0(*ssrc0, *literal, state))
                        .map(|(v, bit)| v | (1u32 << (bit & 31))),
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
                            if let Some(bit) = resolve_const_u32_with_m0(*ssrc0, *literal, state) {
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
                        if let Some(v) = resolve_const_u32_with_m0(*ssrc0, *literal, state) {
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
                        resolve_const_u32_with_m0(*ssrc0, *literal, state).map_or(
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
                        if let Some(v) = resolve_const_u32_with_m0(*ssrc0, *literal, state) {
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
                        if let Some(v) = resolve_const_u32_with_m0(*ssrc0, *literal, state) {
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
                        if let Some(bit) = resolve_const_u32_with_m0(*ssrc0, *literal, state) {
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
                        if let Some(bit) = resolve_const_u32_with_m0(*ssrc0, *literal, state) {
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
                        if let Some(v) = resolve_const_u32_with_m0(*ssrc0, *literal, state) {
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
                    0x2E => state
                        .m0_const
                        .and_then(|m0| {
                            u32::from(*ssrc0)
                                .checked_add(m0)
                                .and_then(|v| u8::try_from(v).ok())
                        })
                        .filter(|&base| base <= MAX_TRACKED_SGPR)
                        .map_or(0, |base| operand_u32_bound(state, base, None)),
                    0x1B => operand_u32_bound(state, *sdst, None),
                    0x19 | 0x1A | 0x34 => {
                        let from_src = operand_u32_bound(state, *ssrc0, *literal);
                        let from_next = match next {
                            SgprOrigin::ConstImmediate { value: Some(v), .. }
                                if v < u32::from(MAX_BOUNDED_CBV_HEAP_ELEMS) =>
                            {
                                (v + 1) as u8
                            }
                            _ => 0,
                        };
                        tighten_bound(from_src, from_next)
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
                let next_exact_off = if *op == 0x03 {
                    cbv_byte_off.get_exact(*ssrc0)
                } else {
                    None
                };
                state.set_sgpr_origin_with_reason(*sdst, next, next_reason);
                cbv_byte_off.set(*sdst, next_cbv_off);
                cbv_byte_off.set_exact(*sdst, next_exact_off);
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
                    0x02 => state.m0_const.filter(|&v| v == imm),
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
                let prev_eff_bound = operand_u32_bound(state, *sdst, None);
                let prev_r = state.sgpr_reason(*sdst);
                let imm = i32::from(*simm16 as i16);
                let max_cap = i32::from(MAX_BOUNDED_CBV_HEAP_ELEMS);
                let next_sopk_bound: u8 = match *op {
                    0x00 => {
                        if (0..max_cap).contains(&imm) {
                            (imm + 1) as u8
                        } else {
                            0
                        }
                    }
                    0x02 => {
                        if prev_eff_bound > 0 && (0..max_cap).contains(&imm) {
                            prev_eff_bound.max((imm + 1) as u8)
                        } else {
                            0
                        }
                    }
                    0x0F => {
                        if prev_eff_bound > 0
                            && imm >= 0
                            && (i32::from(prev_eff_bound) + imm) <= max_cap
                        {
                            (i32::from(prev_eff_bound) + imm) as u8
                        } else {
                            0
                        }
                    }
                    0x10 => {
                        if prev_eff_bound > 0 && imm >= 0 {
                            let max_out = (i32::from(prev_eff_bound) - 1) * imm;
                            if max_out < max_cap {
                                (max_out + 1) as u8
                            } else {
                                0
                            }
                        } else {
                            0
                        }
                    }
                    _ => 0,
                };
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
                let next_sopk_exact_off = match *op {
                    0x0F => cbv_byte_off.get_exact(*sdst).and_then(|m| m.add_const_offset(imm)),
                    _ => None,
                };
                state.set_sgpr_origin_with_reason(*sdst, next_sopk, sopk_reason);
                state.set_sgpr_bound(*sdst, next_sopk_bound);
                cbv_byte_off.set(*sdst, next_sopk_cbv_off);
                cbv_byte_off.set_exact(*sdst, next_sopk_exact_off);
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
        _ => {}
    }
}
