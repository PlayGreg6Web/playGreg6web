//! `SOP2` transfer function: preamble, `s_bfm_b64`, 64-bit SGPR-pair operations, and dispatch to 32-bit `SOP2`.

use crate::rdna2::{Rdna2Detail, Rdna2Instruction, sop2_src_pair_widths};

use super::super::isa_helpers::checked_tracked_sgpr_reg;
use super::super::origin_analysis_cbv2::{
    Cbv2Pool, apply_cbv2_bfe_u32_const, apply_cbv2_lshr_const, scale_cbv2_by_shift,
};
use super::super::origin_lattice::*;
use super::super::types::CbvRefSource;
use super::super::unresolved_reason::UnresolvedReason;
use super::origin_analysis_lane::{
    LaneAuxState, is_lane_derived_sgpr, promote_sop2_lshl_b64_lane_aux,
    update_sop2_pair_lane_aux,
};
use super::origin_step_helpers::{
    CbvByteOffsetState, operand_u32_bound, resolve_const_u32_with_m0, salu_unknown_reason,
    tighten_bound, try_make_bounded_byte_offset,
};

#[allow(clippy::too_many_arguments)]
pub(super) fn step_sop2(
    state: &mut OriginState,
    aux: &mut LaneAuxState,
    cbv_byte_off: &mut CbvByteOffsetState,
    cbv2_pool: &mut Cbv2Pool,
    inst_idx: usize,
    inst: &Rdna2Instruction,
    mut collector: Option<&mut AnalysisCollector>,
) {
    let Rdna2Detail::Sop2 {
        op,
        sdst,
        ssrc0,
        ssrc1,
        literal,
    } = &inst.detail else {
        return;
    };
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
        && resolve_const_u32_with_m0(*ssrc1, *literal, state)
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
        let c0 = resolve_const_u32_with_m0(*ssrc0, *literal, state);
        let c1 = resolve_const_u32_with_m0(*ssrc1, *literal, state);
        state.m0_const = c0.zip(c1).and_then(|(v0, v1)| match *op {
            0x00 | 0x02 => Some(v0.wrapping_add(v1)),
            0x01 | 0x03 => Some(v0.wrapping_sub(v1)),
            0x06 => Some((v0 as i32).min(v1 as i32) as u32),
            0x07 => Some(v0.min(v1)),
            0x08 => Some((v0 as i32).max(v1 as i32) as u32),
            0x09 => Some(v0.max(v1)),
            0x0E => Some(v0 & v1),
            0x10 => Some(v0 | v1),
            0x12 => Some(v0 ^ v1),
            0x14 => Some(v0 & !v1),
            0x16 => Some(v0 | !v1),
            0x1E => Some(v0.wrapping_shl(v1 & 31)),
            0x20 => Some(v0.wrapping_shr(v1 & 31)),
            0x22 => Some(((v0 as i32).wrapping_shr(v1 & 31)) as u32),
            0x26 => Some(v0.wrapping_mul(v1)),
            0x27 => {
                let off = v1 & 31;
                let width = (v1 >> 16) & 0x7F;
                Some(if width == 0 {
                    0
                } else if width >= 32 {
                    v0.wrapping_shr(off)
                } else {
                    v0.wrapping_shr(off) & ((1u32 << width) - 1)
                })
            }
            0x28 => {
                let off = v1 & 31;
                let width = (v1 >> 16) & 0x7F;
                Some(if width == 0 {
                    0
                } else if width >= 32 {
                    ((v0 as i32).wrapping_shr(off)) as u32
                } else {
                    let sh = 32 - width;
                    let ext = v0.wrapping_shr(off);
                    (((ext.wrapping_shl(sh)) as i32).wrapping_shr(sh)) as u32
                })
            }
            0x2E..=0x31 => Some(v0.wrapping_shl(u32::from(*op - 0x2D)).wrapping_add(v1)),
            0x32 => Some((v0 & 0x0000_FFFF) | ((v1 & 0x0000_FFFF) << 16)),
            0x33 => Some((v0 & 0x0000_FFFF) | (v1 & 0xFFFF_0000)),
            0x34 => Some((v0 >> 16) | (v1 & 0xFFFF_0000)),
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
        let b0_lo = operand_u32_bound(state, *ssrc0, *literal);
        let b1_lo = operand_u32_bound(state, *ssrc1, *literal);
        let b0_hi = if *ssrc0 <= MAX_TRACKED_SGPR_PAIR {
            operand_u32_bound(state, ssrc0.saturating_add(1), None)
        } else if is_const_zero(s0_hi) {
            1
        } else {
            0
        };
        let b1_hi = if pair1 {
            if *ssrc1 <= MAX_TRACKED_SGPR_PAIR {
                operand_u32_bound(state, ssrc1.saturating_add(1), None)
            } else if is_const_zero(s1_hi) {
                1
            } else {
                0
            }
        } else {
            0
        };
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
                if let Some((idx_sgpr, max_elems, in_bounds_when_scc1)) = prev_scc_bound
                    && *sdst != idx_sgpr
                    && sdst.saturating_add(1) != idx_sgpr
                {
                    let s0_ones = *ssrc0 == 126
                        || matches!(
                            (s0_lo, s0_hi),
                            (
                                SgprOrigin::ConstImmediate { value: Some(u32::MAX), .. },
                                SgprOrigin::ConstImmediate { value: Some(u32::MAX), .. }
                            )
                        );
                    let s0_zero = is_const_zero(s0_lo) && is_const_zero(s0_hi);
                    let s1_ones = *ssrc1 == 126
                        || matches!(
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
                // s_and_b64: narrowing a bound-carrying wave-mask preserves its out-of-bounds zero guarantee.
                if let Some((mask_reg, idx_sgpr, max_elems)) = state.last_scc_mask_bound
                    && (*ssrc0 == mask_reg || *ssrc1 == mask_reg)
                    && *sdst != idx_sgpr
                    && sdst.saturating_add(1) != idx_sgpr
                {
                    next_scc_mask_bound = Some((*sdst, idx_sgpr, max_elems));
                }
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
                if let Some(raw_sh) = resolve_const_u32_with_m0(*ssrc1, *literal, state) {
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
                        let hi = if is_const_zero(s0_hi)
                            && (origin_proven_bitmask(s0_lo)
                                .is_some_and(|m| (m >> (32 - sh)) == 0)
                                || (b0_lo > 0 && (u32::from(b0_lo - 1) >> (32 - sh)) == 0))
                        {
                            SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(0),
                            }
                        } else {
                            SgprOrigin::Unknown
                        };
                        (lo, hi)
                    } else if sh == 32 {
                        (
                            SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(0),
                            },
                            s0_lo,
                        )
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
                    && let Some(raw_sh) = resolve_const_u32_with_m0(*ssrc1, *literal, state)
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
                    } else if sh > 32 {
                        let mut lo = apply_lshr_const(s0_hi, sh - 32, inst_idx);
                        if matches!(lo, SgprOrigin::Unknown)
                            && let Some(cbv2) =
                                apply_cbv2_lshr_const(s0_hi, sh - 32, inst_idx, cbv2_pool)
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
                    && let Some(param) = resolve_const_u32_with_m0(*ssrc1, *literal, state)
                {
                    let off = param & 63;
                    let width = (param >> 16) & 0x7F;
                    let z = SgprOrigin::ConstImmediate {
                        def_inst_idx: inst_idx,
                        value: Some(0),
                    };
                    if width == 0 {
                        (z, z)
                    } else if off == 0 && width == 32 {
                        (s0_lo, z)
                    } else if off == 32 && width >= 32 {
                        (s0_hi, z)
                    } else if off < 32 && width <= 32 - off {
                        let p32 = (off & 31) | (width << 16);
                        let mut lo = apply_bfe_u32_const(s0_lo, p32, inst_idx);
                        if matches!(lo, SgprOrigin::Unknown)
                            && let Some(cbv2) =
                                apply_cbv2_bfe_u32_const(s0_lo, p32, inst_idx, cbv2_pool)
                        {
                            lo = cbv2;
                        }
                        (lo, z)
                    } else if off >= 32 {
                        let p32 = (off - 32) | (width.min(64 - off) << 16);
                        let mut lo = apply_bfe_u32_const(s0_hi, p32, inst_idx);
                        if matches!(lo, SgprOrigin::Unknown)
                            && let Some(cbv2) =
                                apply_cbv2_bfe_u32_const(s0_hi, p32, inst_idx, cbv2_pool)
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
        let (raw_lo_bound, raw_hi_bound): (u8, u8) = match *op {
            0x0B => {
                // s_cselect_b64
                let lo_b = if b0_lo > 0 && b1_lo > 0 {
                    b0_lo.max(b1_lo)
                } else {
                    0
                };
                let hi_b = if b0_hi > 0 && b1_hi > 0 {
                    b0_hi.max(b1_hi)
                } else {
                    0
                };
                (lo_b, hi_b)
            }
            0x0F => (tighten_bound(b0_lo, b1_lo), tighten_bound(b0_hi, b1_hi)),
            0x15 => {
                // s_andn2_b64
                if *ssrc0 == *ssrc1 && *ssrc0 <= MAX_TRACKED_SGPR_PAIR {
                    (1, 1)
                } else {
                    let max_cap_u32 = u32::from(MAX_BOUNDED_CBV_HEAP_ELEMS);
                    let mask_lo_b = match s1_lo {
                        SgprOrigin::ConstImmediate { value: Some(m), .. }
                            if (!m) < max_cap_u32 =>
                        {
                            ((!m) + 1) as u8
                        }
                        _ => 0,
                    };
                    let mask_hi_b = match s1_hi {
                        SgprOrigin::ConstImmediate { value: Some(m), .. }
                            if (!m) < max_cap_u32 =>
                        {
                            ((!m) + 1) as u8
                        }
                        _ => 0,
                    };
                    (
                        tighten_bound(b0_lo, mask_lo_b),
                        tighten_bound(b0_hi, mask_hi_b),
                    )
                }
            }
            0x21 => {
                // s_lshr_b64
                if let Some(raw_sh) = resolve_const_u32_with_m0(*ssrc1, *literal, state) {
                    let sh = raw_sh & 63;
                    if (61..=63).contains(&sh) {
                        let uncond_b = 1u8 << (64 - sh);
                        let from_hi = if b0_hi > 0 {
                            ((u32::from(b0_hi - 1) >> (sh - 32)) + 1) as u8
                        } else {
                            0
                        };
                        (tighten_bound(uncond_b, from_hi), 1)
                    } else if sh >= 32 {
                        let from_hi = if b0_hi > 0 {
                            ((u32::from(b0_hi - 1) >> (sh - 32)) + 1) as u8
                        } else {
                            0
                        };
                        (from_hi, 1)
                    } else if sh == 0 {
                        (b0_lo, b0_hi)
                    } else if is_const_zero(s0_hi) {
                        let from_lo = if b0_lo > 0 {
                            ((u32::from(b0_lo - 1) >> sh) + 1) as u8
                        } else {
                            0
                        };
                        (from_lo, 1)
                    } else {
                        (0, 0)
                    }
                } else {
                    (0, 0)
                }
            }
            0x29 => {
                // s_bfe_u64
                if let Some(param) = resolve_const_u32_with_m0(*ssrc1, *literal, state) {
                    let off = param & 63;
                    let width = (param >> 16) & 0x7F;
                    if width == 0 {
                        (1, 1)
                    } else if (1..=3).contains(&width) {
                        let bfe_b = 1u8 << width;
                        let lo_b = if off == 0 {
                            tighten_bound(b0_lo, bfe_b)
                        } else if off == 32 {
                            tighten_bound(b0_hi, bfe_b)
                        } else {
                            bfe_b
                        };
                        (lo_b, 1)
                    } else if off == 32 && width >= 32 {
                        (b0_hi, 1)
                    } else if off == 0 && width == 32 {
                        (b0_lo, 1)
                    } else {
                        (0, if is_const_zero(new_hi) { 1 } else { 0 })
                    }
                } else {
                    (0, 0)
                }
            }
            _ => (0, 0),
        };
        let next_lo_bound = if is_const_zero(new_lo) {
            1
        } else {
            raw_lo_bound
        };
        let next_hi_bound = if is_const_zero(new_hi) {
            1
        } else {
            raw_hi_bound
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
        if next_lo_bound > 0 {
            state.set_sgpr_bound(*sdst, next_lo_bound);
        }
        cbv_byte_off.clear(*sdst);
        if let Some(hi_reg) = checked_tracked_sgpr_reg(*sdst, 1) {
            state.set_sgpr_origin_with_reason(hi_reg, new_hi, hi_reason);
            if next_hi_bound > 0 {
                state.set_sgpr_bound(hi_reg, next_hi_bound);
            }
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
    } else {
        super::origin_step_sop2_u32::step_sop2_u32(
            op,
            sdst,
            ssrc0,
            ssrc1,
            literal,
            prev_scc_bound,
            state,
            aux,
            cbv_byte_off,
            cbv2_pool,
            inst_idx,
            collector,
        );
    }
}
