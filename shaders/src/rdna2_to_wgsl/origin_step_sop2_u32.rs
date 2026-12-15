//! 32-bit `SOP2` and special-destination (`exec`) transfer function for `origin_analysis`.

use super::super::origin_analysis_cbv2::{
    Cbv2Pool, apply_cbv2_and_const, apply_cbv2_bfe_u32_const, apply_cbv2_const_offset,
    apply_cbv2_lshr_const, apply_cbv2_or_const, combine_cbv2_add, combine_cbv2_shift_add,
    scale_cbv2_by_mul, scale_cbv2_by_shift, try_make_cbv_choice_select,
};
use super::super::origin_lattice::*;
use super::super::types::{CbvRefSource, LaneIndexedHeapSource};
use super::super::unresolved_reason::UnresolvedReason;
use super::origin_analysis_lane::{
    LaneAuxState, eval_unknown_plus_lane_sop2, is_const_plus_scc_carry_hi,
    is_distinct_lane_add_sop2, is_lane_derived_sgpr, promote_sop2_u32_lane_aux,
    update_sop2_u32_lane_aux,
};
use super::origin_step_helpers::{
    CbvByteOffsetState, CbvMaskedByteOffset, combine_add_masked_cbv_byte_offset,
    is_all_ones_exec_src, mask_dword_aligned_origin, operand_u32_bound, resolve_const_u32_with_m0,
    salu_unknown_reason, tighten_bound, try_make_bounded_byte_offset,
};

#[allow(clippy::too_many_arguments)]
pub(super) fn step_sop2_u32(
    op: &u8,
    sdst: &u8,
    ssrc0: &u8,
    ssrc1: &u8,
    literal: &Option<u32>,
    prev_scc_bound: Option<(u8, u8, bool)>,
    state: &mut OriginState,
    aux: &mut LaneAuxState,
    cbv_byte_off: &mut CbvByteOffsetState,
    cbv2_pool: &mut Cbv2Pool,
    inst_idx: usize,
    mut collector: Option<&mut AnalysisCollector>,
) {
    if *sdst <= MAX_TRACKED_SGPR {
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
                if let Some((idx_sgpr, max_elems, in_bounds_when_scc1)) = prev_scc_bound
                    && *sdst != idx_sgpr
                {
                    let s0_mask = c0 == Some(u32::MAX) || *ssrc0 == 126;
                    let s1_mask = c1 == Some(u32::MAX) || *ssrc1 == 126;
                    if (in_bounds_when_scc1 && s0_mask && c1 == Some(0))
                        || (!in_bounds_when_scc1 && c0 == Some(0) && s1_mask)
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
                if let Some((mask_reg, idx_sgpr, max_elems)) = state.last_scc_mask_bound
                    && (*ssrc0 == mask_reg || *ssrc1 == mask_reg)
                    && *sdst != idx_sgpr
                {
                    next_scc_mask_bound = Some((*sdst, idx_sgpr, max_elems));
                }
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
            // s_andn2_b32: `x & !y <= x` and `<= !y`.
            0x14 => {
                if *ssrc0 == *ssrc1 && *ssrc0 <= MAX_TRACKED_SGPR {
                    1
                } else {
                    let mask_b = c1
                        .filter(|&m| (!m) < max_cap_u32)
                        .map_or(0, |m| ((!m) + 1) as u8);
                    tighten_bound(b0, mask_b)
                }
            }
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
            // s_max_i32 / s_max_u32: bounded when both arms have non-negative bounds or with 0.
            0x08 | 0x09 => {
                if *ssrc0 == *ssrc1 && *ssrc0 <= MAX_TRACKED_SGPR {
                    state.sgpr_bound(*ssrc0)
                } else if b0 > 0 && b1 > 0 {
                    b0.max(b1)
                } else if c1 == Some(0) {
                    b0
                } else if c0 == Some(0) {
                    b1
                } else {
                    0
                }
            }
            // s_add_u32 / s_add_i32 / s_or_b32: `(x + y)` and `(x | y) <= (b0 - 1) + (b1 - 1)`.
            0x00 | 0x02 | 0x10 => {
                if *op == 0x10 && *ssrc0 == *ssrc1 && *ssrc0 <= MAX_TRACKED_SGPR {
                    b0
                } else if b0 > 0 && b1 > 0 {
                    let sum = u32::from(b0) + u32::from(b1) - 1;
                    if sum <= max_cap_u32 { sum as u8 } else { 0 }
                } else {
                    0
                }
            }
            // s_sub_u32 / s_sub_i32: subtracting 0 preserves bound; self-sub is 0.
            0x01 | 0x03 => {
                if *ssrc0 == *ssrc1 && *ssrc0 <= MAX_TRACKED_SGPR {
                    1
                } else if c1 == Some(0) {
                    b0
                } else {
                    0
                }
            }
            // s_lshr_b32: high shift (>= 29) bounds unconditionally; known `b0` tightens via shift.
            0x20 => {
                if let Some(raw_sh) = c1 {
                    let sh = raw_sh & 31;
                    let uncond_b = if sh >= 29 { 1u8 << (32 - sh) } else { 0 };
                    let from_b0 = if b0 > 0 {
                        ((u32::from(b0 - 1) >> sh) + 1) as u8
                    } else {
                        0
                    };
                    tighten_bound(uncond_b, from_b0)
                } else {
                    0
                }
            }
            // s_ashr_i32: `0 <= x <= 7` has sign bit 0, so arithmetic shift equals logical shift.
            0x22 => {
                if b0 > 0
                    && let Some(raw_sh) = c1
                {
                    ((u32::from(b0 - 1) >> (raw_sh & 31)) + 1) as u8
                } else {
                    0
                }
            }
            // s_lshl_b32: bounded if `((b0 - 1) << sh) < 8` without 32-bit wrap.
            0x1E => {
                if b0 > 0
                    && let Some(raw_sh) = c1
                {
                    let sh = raw_sh & 31;
                    if sh < 31 {
                        let max_out = u64::from(b0 - 1) << sh;
                        if max_out < u64::from(MAX_BOUNDED_CBV_HEAP_ELEMS) {
                            (max_out + 1) as u8
                        } else {
                            0
                        }
                    } else {
                        0
                    }
                } else {
                    0
                }
            }
            // s_mul_i32: product of two small non-negative bounded operands.
            0x26 => {
                if b0 > 0 && b1 > 0 {
                    let max_out = (u32::from(b0) - 1) * (u32::from(b1) - 1);
                    if max_out < max_cap_u32 {
                        (max_out + 1) as u8
                    } else {
                        0
                    }
                } else {
                    0
                }
            }
            // s_lshl{1..4}_add_u32: `(x << k) + y`.
            0x2E..=0x31 => {
                if b0 > 0 && b1 > 0 {
                    let k = u32::from(*op - 0x2E) + 1;
                    let max_out = ((u32::from(b0) - 1) << k) + (u32::from(b1) - 1);
                    if max_out < max_cap_u32 {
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
        let next_exact_off = match (*op, c0, c1) {
            (0x00 | 0x02, None, Some(imm)) => cbv_byte_off
                .get_exact(*ssrc0)
                .and_then(|m| m.add_const_offset(imm as i32)),
            (0x00 | 0x02, Some(imm), None) => cbv_byte_off
                .get_exact(*ssrc1)
                .and_then(|m| m.add_const_offset(imm as i32)),
            _ => None,
        };
        state.set_sgpr_origin_with_reason(*sdst, next_origin, sop2_reason);
        cbv_byte_off.set(*sdst, next_cbv_off);
        cbv_byte_off.set_exact(*sdst, next_exact_off);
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
