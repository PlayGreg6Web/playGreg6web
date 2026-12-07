//! `VOP1`, `VOPC`, `VOP2`, `VOP3`, and `VOP3P` transfer functions for `origin_analysis`.

use crate::rdna2::{Rdna2Detail, Rdna2Instruction, vop2_is_co_ci, vop3_is_interp_f16};

use super::super::isa_helpers::{
    checked_tracked_sgpr_reg, checked_vgpr_reg, vop3p_is_ternary, vopc_sdwab_sdst,
};
use super::super::origin_lattice::*;
use super::super::unresolved_reason::UnresolvedReason;
use super::origin_analysis_lane::{
    LaneAuxState, WritelaneSpillMap, eval_distinct_lane_add_vop2_like,
    eval_distinct_lane_add_vop3,
};
use super::origin_step_helpers::{CbvByteOffsetState, apply_v_mov_b32, apply_v_swap_b32};

#[allow(clippy::too_many_arguments)]
pub(super) fn step_valu(
    state: &mut OriginState,
    aux: &mut LaneAuxState,
    cbv_byte_off: &mut CbvByteOffsetState,
    spill_map: &WritelaneSpillMap,
    inst_idx: usize,
    inst: &Rdna2Instruction,
    is_wave32: bool,
    mut collector: Option<&mut AnalysisCollector>,
) {
    match &inst.detail {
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
                    } else if *src0 == 124 {
                        state.m0_const.map_or(SgprOrigin::Unknown, |v| {
                            SgprOrigin::ConstImmediate {
                                def_inst_idx: inst_idx,
                                value: Some(v),
                            }
                        })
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
        _ => {}
    }
}
