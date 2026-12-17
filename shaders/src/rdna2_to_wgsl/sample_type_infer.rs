//! Static RDNA2 ISA sample-type inference for load-only integer SRV textures.
//!
//! Without `--sample-type-hints`, every non-depth SRV defaults to `texture_*<f32>`, which causes
//! Dawn's bind-group validator to bind a zero dummy texture whenever the title attaches an integer
//! view (such as the 3D `r32uint` clustered light grid or `r16uint`/`r8uint` tile-mask textures).
//!
//! For any SRV texture slot that is:
//! 1. Not already hinted by `--sample-type-hints`,
//! 2. Never sampled with a sampler (`!tex_has_sample`), never depth/compare (`!tex_is_depth`,
//!    `!tex_has_compare`), and never loaded with `d16=true`,
//! 3. Read via `image_load` / `image_load_mip` whose loaded VGPRs have **zero** float/conflict
//!    consumers across reachable CFG blocks and at least one **strong** integer consumer
//!    (`v_ffbl_b32`, `v_ffbh_*`, `v_cvt_f32_{u,i}32`, `v_bfe_{u,i}32`, integer add/sub/mul/shift,
//!    buffer/image integer address, or non-zero integer compare),
//!
//! this pass statically infers `MrtOutputType::Uint` (or `MrtOutputType::Sint` when strictly
//! signed), ensuring integer SRVs bind cleanly even on first boot before runtime hints exist.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::rdna2::{
    Rdna2Detail, Rdna2ExportTarget, Rdna2Instruction, mimg_addr_vgpr, vop2_reads_vdst,
};
use crate::rdna2_cfg::{BlockId, ControlFlowGraph};

use super::isa_helpers::{
    ResourceKey, StorageDispatch, TexDim, checked_vgpr_reg, mimg_addr_layout,
    mimg_effective_addr_vgpr_count, mtbuf_storage_op, mubuf_storage_op, vop3p_is_ternary,
};
use super::sdwa::{effective_vop1_src0, effective_vop2_srcs, sdwa_src0_operand, sdwa_src1_operand};
use super::storage_format_infer::{
    MAX_VGPRS, ScalarClass, classify_vop1_input, classify_vop2_fixed, classify_vop3_fixed,
    classify_vop3p_class, for_each_rsrc_target, is_float_sign_mask_lit, vop1_is_64_dst,
};
use super::types::{MrtOutputType, Rdna2TranslateOptions, WgslBindingSource};

/// Maximum CFG blocks scanned per `image_load` site (keeps worst-case analysis linear and fast).
const MAX_BLOCKS_PER_LOAD: usize = 128;

#[derive(Default)]
struct LoadSampleEvidence {
    has_float: bool,
    has_strong_int: bool,
    has_uint: bool,
    has_sint: bool,
    has_d16: bool,
}

impl LoadSampleEvidence {
    fn record(&mut self, cls: ScalarClass, strong: bool) {
        match cls {
            ScalarClass::Float | ScalarClass::Conflict => self.has_float = true,
            ScalarClass::Uint => {
                if strong {
                    self.has_strong_int = true;
                }
                self.has_uint = true;
            }
            ScalarClass::Sint => {
                if strong {
                    self.has_strong_int = true;
                }
                self.has_sint = true;
            }
            ScalarClass::Int | ScalarClass::MixedInt => {
                if strong {
                    self.has_strong_int = true;
                }
                if cls == ScalarClass::MixedInt {
                    self.has_uint = true;
                    self.has_sint = true;
                }
            }
            ScalarClass::Unknown | ScalarClass::Zero => {}
        }
    }

    fn resolve(&self) -> Option<MrtOutputType> {
        if self.has_float || self.has_d16 || !self.has_strong_int {
            return None;
        }
        if self.has_sint && !self.has_uint {
            Some(MrtOutputType::Sint)
        } else {
            Some(MrtOutputType::Uint)
        }
    }
}

const TRACK_NONE: u8 = 0;
const TRACK_DIRECT: u8 = 1;
const TRACK_BITWISE: u8 = 2;

#[inline]
const fn is_zero_operand(src: u16, literal: Option<u32>) -> bool {
    src == 128 || (src == 255 && matches!(literal, Some(0)))
}

#[inline]
fn tracked_state(t: &[u8; MAX_VGPRS], src: u16) -> u8 {
    if (256..=511).contains(&src) {
        t[usize::from((src - 256) as u8)]
    } else {
        TRACK_NONE
    }
}

#[inline]
fn is_tracked(t: &[u8; MAX_VGPRS], src: u16) -> bool {
    tracked_state(t, src) != TRACK_NONE
}

#[inline]
fn kill_reg(t: &mut [u8; MAX_VGPRS], cnt: &mut usize, reg: u8) {
    if t[usize::from(reg)] != TRACK_NONE {
        t[usize::from(reg)] = TRACK_NONE;
        *cnt -= 1;
    }
}

#[inline]
fn set_reg(t: &mut [u8; MAX_VGPRS], cnt: &mut usize, reg: u8, state: u8) {
    debug_assert_ne!(state, TRACK_NONE);
    let slot = &mut t[usize::from(reg)];
    if *slot == TRACK_NONE {
        *cnt += 1;
    }
    *slot = state;
}

fn record_vopc_evidence(
    op: u8,
    eff_s0: u16,
    eff_s1: u16,
    eff_lit: Option<u32>,
    tracked: &[u8; MAX_VGPRS],
    ev: &mut LoadSampleEvidence,
) {
    let st0 = tracked_state(tracked, eff_s0);
    let st1 = tracked_state(tracked, eff_s1);
    let t0 = st0 != TRACK_NONE;
    let t1 = st1 != TRACK_NONE;
    if !(t0 || t1) {
        return;
    }
    // `v_cmp[x]_class_f{16,32,64}(src0: float, src1: u32_bitmask)`: `src0` is the floating-point
    // value being classified, while `src1` is a 10-bit unsigned integer class mask (AMD LLVM
    // frequently lowers `(u & (1u << k)) != 0u` as `v_cmp_class_f32 sdst, <const_float_in_class_k>, u`).
    if matches!(op, 0x88 | 0x8F | 0x98 | 0x9F | 0xA8 | 0xB8) {
        if t0 { ev.record(ScalarClass::Float, true); }
        if t1 { ev.record(ScalarClass::Uint, true); }
        return;
    }
    let cls = match op {
        0x00..=0x5F | 0xC8..=0xCF | 0xD8..=0xDF | 0xE8..=0xEF | 0xF8..=0xFF => ScalarClass::Float,
        0x60..=0x67 | 0x70..=0x77 | 0x80..=0x87 | 0x90..=0x97 | 0xA0..=0xA7 | 0xB0..=0xB7 => {
            ScalarClass::Sint
        }
        0x68..=0x6F | 0x78..=0x7F | 0xC0..=0xC7 | 0xD0..=0xD7 | 0xE0..=0xE7 | 0xF0..=0xF7 => {
            ScalarClass::Uint
        }
        _ => ScalarClass::Unknown,
    };
    // `v_cmp_{eq,ne}_u32(x, 0)` on a direct untyped load is also used for bitwise zero-checks on
    // floats, so only treat it as strong integer evidence when comparing against a non-zero
    // operand, using ordered `<`/`>`/`<=`/`>=`, OR testing a bitwise-masked/shifted bitmask
    // (`image_load` -> `v_and_b32` -> `v_cmp_ne_u32 0, v`).
    let is_eq_ne_zero = matches!(
        op,
        0x62 | 0x65 | 0x6A | 0x6D | 0x72 | 0x75 | 0x7A | 0x7D | 0x82 | 0x85 | 0x92 | 0x95 | 0xA2
            | 0xA5 | 0xB2 | 0xB5 | 0xC2 | 0xC5 | 0xD2 | 0xD5 | 0xE2 | 0xE5 | 0xF2 | 0xF5
    ) && ((t0 && is_zero_operand(eff_s1, eff_lit)) || (t1 && is_zero_operand(eff_s0, eff_lit)));
    let from_bitwise = st0 == TRACK_BITWISE || st1 == TRACK_BITWISE;
    ev.record(cls, !is_eq_ne_zero || from_bitwise);
}

/// Scan instructions `[start..end)` updating `tracked` VGPRs and recording consumer evidence.
///
/// When `direct_float_only` is `true`, non-sign-mask bitwise ops (`v_and_b32`, `v_or_b32`,
/// `v_xor_b32`, `v_lshrrev_b32`, `v_lshlrev_b32`) record strong integer evidence and stop
/// propagating tracking (so manual bitfield unpacking of `r32uint` textures is never mistaken
/// for direct floating-point consumption), and float MRT exports (`exp mrt*`) count as float
/// consumers.
#[allow(clippy::too_many_arguments)]
fn scan_insts_for_sample_evidence(
    active: &[Rdna2Instruction],
    start: usize,
    end: usize,
    tracked: &mut [u8; MAX_VGPRS],
    tracked_count: &mut usize,
    ev: &mut LoadSampleEvidence,
    direct_float_only: bool,
    ps_mrt_types: Option<&BTreeMap<u8, MrtOutputType>>,
) {
    for inst in active.iter().take(end.min(active.len())).skip(start) {
        if *tracked_count == 0 || (!direct_float_only && ev.has_float) {
            break;
        }
        if inst.truncated {
            continue;
        }
        match &inst.detail {
            Rdna2Detail::Vop1 { op, vdst, src0, literal } => {
                if matches!(*op, 0x00 | 0x1B | 0x41) {
                    continue;
                }
                let eff_s0 = effective_vop1_src0(*src0, *literal);
                let st0 = tracked_state(tracked, eff_s0);
                if st0 != TRACK_NONE {
                    if *op == 0x01 {
                        set_reg(tracked, tracked_count, *vdst, st0);
                        continue;
                    }
                    ev.record(classify_vop1_input(*op), true);
                }
                if *op != 0x02 {
                    kill_reg(tracked, tracked_count, *vdst);
                    if vop1_is_64_dst(*op) && let Some(hi) = checked_vgpr_reg(*vdst, 1) {
                        kill_reg(tracked, tracked_count, hi);
                    }
                }
            }
            Rdna2Detail::Vopc { op, vsrc1, src0, literal } => {
                let (eff_s0, eff_s1, eff_lit) = if *src0 == 0xF9 && let Some(w1) = *literal {
                    (sdwa_src0_operand(w1), sdwa_src1_operand(w1, *vsrc1), None)
                } else {
                    (*src0, 256 + u16::from(*vsrc1), *literal)
                };
                record_vopc_evidence(*op, eff_s0, eff_s1, eff_lit, tracked, ev);
            }
            Rdna2Detail::Vop2 { op, vdst, vsrc1, src0, literal } => {
                let (eff_s0, eff_s1, eff_lit) = effective_vop2_srcs(*op, *src0, *vsrc1, *literal);
                let st0 = tracked_state(tracked, eff_s0);
                let st1 = tracked_state(tracked, eff_s1);
                let st_dst = if vop2_reads_vdst(*op) { tracked_state(tracked, 256 + u16::from(*vdst)) } else { TRACK_NONE };
                if st0 != TRACK_NONE || st1 != TRACK_NONE || st_dst != TRACK_NONE {
                    match *op {
                        0x00 | 0x01 => {
                            set_reg(tracked, tracked_count, *vdst, st0.max(st1));
                            continue;
                        }
                        0x16 | 0x18 | 0x1A if is_zero_operand(eff_s0, eff_lit) => {
                            if st1 != TRACK_NONE {
                                set_reg(tracked, tracked_count, *vdst, st1);
                            } else {
                                kill_reg(tracked, tracked_count, *vdst);
                            }
                            continue;
                        }
                        0x16 | 0x1A => {
                            if direct_float_only {
                                ev.record(ScalarClass::Uint, true);
                            } else {
                                set_reg(tracked, tracked_count, *vdst, TRACK_BITWISE);
                                continue;
                            }
                        }
                        0x1B..=0x1E => {
                            let is_dpp = matches!(*src0, 0xE9 | 0xEA | 0xFA);
                            if !is_dpp
                                && (is_float_sign_mask_lit(eff_s0, eff_lit)
                                    || is_float_sign_mask_lit(eff_s1, eff_lit))
                            {
                                ev.record(ScalarClass::Float, true);
                            } else if direct_float_only {
                                ev.record(ScalarClass::Uint, true);
                            } else {
                                // Cross-lane DPP bitwise reductions (`v_or_b32 v, dpp16, v`, etc.)
                                // are wave-wide integer bitmask reductions (e.g. 3D light-grid
                                // bitmask OR -> `v_readlane_b32` -> `s_ff1_i32_b32`).
                                if is_dpp {
                                    ev.record(ScalarClass::Uint, true);
                                }
                                set_reg(tracked, tracked_count, *vdst, TRACK_BITWISE);
                                continue;
                            }
                        }
                        _ => ev.record(classify_vop2_fixed(*op), true),
                    }
                }
                kill_reg(tracked, tracked_count, *vdst);
            }
            Rdna2Detail::Vop3 { op, vdst, src0, src1, src2, literal, .. } => {
                if *op <= 0xFF {
                    record_vopc_evidence(*op as u8, *src0, *src1, *literal, tracked, ev);
                    continue;
                }
                let st0 = tracked_state(tracked, *src0);
                let st1 = if (0x180..=0x1FF).contains(op) {
                    TRACK_NONE
                } else {
                    tracked_state(tracked, *src1)
                };
                let st2 = tracked_state(tracked, *src2);
                let st_dst = if (0x100..=0x13F).contains(op) && vop2_reads_vdst((*op - 0x100) as u8) {
                    tracked_state(tracked, 256 + u16::from(*vdst))
                } else {
                    TRACK_NONE
                };
                let max_st = st0.max(st1).max(st2).max(st_dst);
                if matches!(*op, 0x2FF..=0x301) {
                    let hi_src = if (256..511).contains(src1) {
                        tracked_state(tracked, *src1 + 1)
                    } else {
                        TRACK_NONE
                    };
                    if is_zero_operand(*src0, *literal) {
                        // AMD RDNA2 compiler idiom: `v_lsh{l,r}rev_b64 v[d:d+1], 0, v[s:s+1]` is an
                        // untyped 64-bit register-pair move (no `v_mov_b64` in RDNA2), commonly used
                        // to copy float texels directly into `image_store` register ranges.
                        if st1 != TRACK_NONE {
                            set_reg(tracked, tracked_count, *vdst, st1);
                        } else {
                            kill_reg(tracked, tracked_count, *vdst);
                        }
                        if let Some(hi_dst) = checked_vgpr_reg(*vdst, 1) {
                            if hi_src != TRACK_NONE {
                                set_reg(tracked, tracked_count, hi_dst, hi_src);
                            } else {
                                kill_reg(tracked, tracked_count, hi_dst);
                            }
                        }
                        continue;
                    }
                    if st0.max(st1).max(hi_src) != TRACK_NONE {
                        ev.record(classify_vop3_fixed(*op, true), true);
                    }
                    kill_reg(tracked, tracked_count, *vdst);
                    if let Some(hi_dst) = checked_vgpr_reg(*vdst, 1) {
                        kill_reg(tracked, tracked_count, hi_dst);
                    }
                    continue;
                }
                if max_st != TRACK_NONE {
                    match *op {
                        0x100..=0x101 | 0x181 => {
                            set_reg(tracked, tracked_count, *vdst, max_st);
                            continue;
                        }
                        0x116 | 0x118 | 0x11A if is_zero_operand(*src0, *literal) => {
                            if st1 != TRACK_NONE {
                                set_reg(tracked, tracked_count, *vdst, st1);
                            } else {
                                kill_reg(tracked, tracked_count, *vdst);
                            }
                            continue;
                        }
                        0x377 | 0x378 if st0 != TRACK_NONE => {
                            // `v_permlane16_b32` (0x377) / `v_permlanex16_b32` (0x378) preserve value class across lanes.
                            set_reg(tracked, tracked_count, *vdst, st0);
                            continue;
                        }
                        0x116 | 0x11A | 0x178 | 0x36E | 0x36F | 0x371 | 0x376 => {
                            if direct_float_only {
                                ev.record(ScalarClass::Uint, true);
                            } else {
                                set_reg(tracked, tracked_count, *vdst, TRACK_BITWISE);
                                continue;
                            }
                        }
                        0x102..=0x13F => {
                            let v2 = (*op - 0x100) as u8;
                            if matches!(v2, 0x1B..=0x1E) {
                                if is_float_sign_mask_lit(*src0, *literal)
                                    || is_float_sign_mask_lit(*src1, *literal)
                                {
                                    ev.record(ScalarClass::Float, true);
                                } else if direct_float_only {
                                    ev.record(ScalarClass::Uint, true);
                                } else {
                                    set_reg(tracked, tracked_count, *vdst, TRACK_BITWISE);
                                    continue;
                                }
                            } else {
                                ev.record(classify_vop2_fixed(v2), true);
                            }
                        }
                        0x180..=0x1FF => ev.record(classify_vop1_input((*op - 0x180) as u8), true),
                        0x148 => ev.record(ScalarClass::Uint, true), // v_bfe_u32
                        0x149 => ev.record(ScalarClass::Sint, true), // v_bfe_i32
                        0x14A => {
                            if is_float_sign_mask_lit(*src0, *literal) {
                                ev.record(ScalarClass::Float, true);
                            }
                        }
                        _ => ev.record(classify_vop3_fixed(*op, true), true),
                    }
                }
                if !matches!(*op, 0x182 | 0x360) {
                    kill_reg(tracked, tracked_count, *vdst);
                }
            }
            Rdna2Detail::Exp { target: Rdna2ExportTarget::Mrt(mrt_idx), en, compr, vsrc, .. }
                if direct_float_only =>
            {
                let mrt_ty = ps_mrt_types
                    .and_then(|m| m.get(mrt_idx))
                    .copied()
                    .unwrap_or(MrtOutputType::Float);
                if mrt_ty == MrtOutputType::Float {
                    let exports_tracked = if *compr {
                        ((*en & 0x3) != 0 && tracked[usize::from(vsrc[0])] != TRACK_NONE)
                            || ((*en & 0xC) != 0 && tracked[usize::from(vsrc[1])] != TRACK_NONE)
                    } else {
                        (0..4).any(|lane| {
                            (*en & (1u8 << lane)) != 0
                                && tracked[usize::from(vsrc[lane])] != TRACK_NONE
                        })
                    };
                    if exports_tracked {
                        ev.record(ScalarClass::Float, true);
                    }
                }
            }
            Rdna2Detail::Vop3P { op, vdst, src0, src1, src2, .. } => {
                let reads = is_tracked(tracked, *src0)
                    || is_tracked(tracked, *src1)
                    || (vop3p_is_ternary(*op) && is_tracked(tracked, *src2));
                if reads {
                    ev.record(classify_vop3p_class(*op), true);
                }
                kill_reg(tracked, tracked_count, *vdst);
            }
            Rdna2Detail::Mubuf { op, offen, idxen, vaddr, vdata, .. } => {
                if (*offen || *idxen) && tracked[usize::from(*vaddr)] != TRACK_NONE {
                    ev.record(ScalarClass::Uint, true);
                }
                if *offen
                    && *idxen
                    && let Some(v1) = checked_vgpr_reg(*vaddr, 1)
                    && tracked[usize::from(v1)] != TRACK_NONE
                {
                    ev.record(ScalarClass::Uint, true);
                }
                if let Some(buf_op) = mubuf_storage_op(*op) && !buf_op.is_store() {
                    for d in 0..buf_op.vdata_count() {
                        if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                            kill_reg(tracked, tracked_count, reg);
                        }
                    }
                }
            }
            Rdna2Detail::Mtbuf { op, offen, idxen, vaddr, vdata, .. } => {
                if (*offen || *idxen) && tracked[usize::from(*vaddr)] != TRACK_NONE {
                    ev.record(ScalarClass::Uint, true);
                }
                if let Some(buf_op) = mtbuf_storage_op(*op) && !buf_op.is_store() {
                    for d in 0..buf_op.vdata_count() {
                        if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                            kill_reg(tracked, tracked_count, reg);
                        }
                    }
                }
            }
            Rdna2Detail::Mimg { op, dmask, dim, a16, d16, nsize, vaddr, nsa_vaddrs, vdata, .. } => {
                if let Some(layout) = mimg_addr_layout(*op) {
                    let tex_dim = if layout.is_store || layout.is_load {
                        TexDim::from_storage_mimg_dim(*dim)
                    } else {
                        TexDim::from_mimg_dim(*dim)
                    };
                    let addr_cnt = mimg_effective_addr_vgpr_count(layout, *dim, tex_dim, *a16);
                    let addr_cls = if layout.is_load || layout.is_store {
                        ScalarClass::Uint
                    } else {
                        ScalarClass::Float
                    };
                    for a in 0..addr_cnt {
                        if let Some(reg) = mimg_addr_vgpr(*vaddr, *nsize, nsa_vaddrs, a)
                            && tracked[usize::from(reg)] != TRACK_NONE
                        {
                            ev.record(addr_cls, true);
                        }
                    }
                    if !layout.is_store {
                        let eff = if (*dmask & 0xF) == 0 { 0xF } else { *dmask & 0xF };
                        let comps = if layout.is_gather4 { 4 } else { eff.count_ones() };
                        let cnt = if *d16 { comps.div_ceil(2) } else { comps } as u8;
                        for d in 0..cnt {
                            if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                                kill_reg(tracked, tracked_count, reg);
                            }
                        }
                    }
                }
            }
            Rdna2Detail::Flat { op, vdst, .. } if matches!(*op, 0x08..=0x0F) => {
                let cnt = match *op {
                    0x0D => 2u8,
                    0x0F => 3,
                    0x0E => 4,
                    _ => 1,
                };
                for d in 0..cnt {
                    if let Some(reg) = checked_vgpr_reg(*vdst, d) {
                        kill_reg(tracked, tracked_count, reg);
                    }
                }
            }
            Rdna2Detail::Ds { op, vdst, .. }
                if matches!(
                    *op,
                    0x20..=0x30 | 0x35..=0x3F | 0x55 | 0x76..=0x78 | 0xA2..=0xA7
                        | 0xB1..=0xB6 | 0xFE..=0xFF
                ) =>
            {
                kill_reg(tracked, tracked_count, *vdst);
            }
            _ => {}
        }
    }
}

/// Infer `MrtOutputType::{Uint, Sint}` statically for load-only, non-depth, non-compare SRVs not
/// already covered by explicit `--sample-type-hints`.
#[allow(clippy::too_many_arguments)]
pub(super) fn infer_load_only_int_tex_types(
    active: &[Rdna2Instruction],
    reachable_inst: &[bool],
    tex_has_load: &BTreeSet<ResourceKey>,
    tex_has_sample: &BTreeSet<ResourceKey>,
    tex_is_depth: &BTreeSet<ResourceKey>,
    tex_has_compare: &BTreeSet<ResourceKey>,
    inst_tex_keys: &BTreeMap<usize, ResourceKey>,
    inst_tex_dispatches: &BTreeMap<usize, StorageDispatch>,
    already_hinted: &BTreeMap<ResourceKey, MrtOutputType>,
) -> BTreeMap<ResourceKey, MrtOutputType> {
    // Also collect gather4-only SRV keys (keys accessed by non-compare `image_gather4*` and NEVER
    // by non-gather `image_sample*`, e.g. raw uint stencil / tile-mask gathers such as `tex15467`).
    let mut gather4_keys: BTreeSet<ResourceKey> = BTreeSet::new();
    let mut non_gather_sample_keys: BTreeSet<ResourceKey> = BTreeSet::new();
    for (inst_idx, inst) in active.iter().enumerate() {
        if !reachable_inst.get(inst_idx).copied().unwrap_or(false) || inst.truncated {
            continue;
        }
        let Rdna2Detail::Mimg { op, srsrc, .. } = &inst.detail else {
            continue;
        };
        let Some(layout) = mimg_addr_layout(*op) else {
            continue;
        };
        if layout.is_load || layout.is_store || layout.is_atomic || layout.is_get_lod {
            continue;
        }
        for_each_rsrc_target(inst_idx, *srsrc, inst_tex_keys, inst_tex_dispatches, |key| {
            if layout.is_gather4 && layout.compare_off.is_none() {
                gather4_keys.insert(key);
            } else {
                non_gather_sample_keys.insert(key);
            }
        });
    }
    let candidates: BTreeSet<ResourceKey> = tex_has_load
        .iter()
        .copied()
        .filter(|k| !tex_has_sample.contains(k))
        .chain(
            gather4_keys
                .into_iter()
                .filter(|k| !non_gather_sample_keys.contains(k)),
        )
        .filter(|k| {
            !tex_is_depth.contains(k)
                && !tex_has_compare.contains(k)
                && !already_hinted.contains_key(k)
        })
        .collect();
    if candidates.is_empty() || active.is_empty() {
        return BTreeMap::new();
    }

    let cfg = ControlFlowGraph::from_instructions(active);
    let mut evidence: BTreeMap<ResourceKey, LoadSampleEvidence> = BTreeMap::new();

    for block in &cfg.blocks {
        if block.synthetic_exit {
            continue;
        }
        let block_end = block.instr_range.end.min(active.len());
        for inst_idx in block.instr_range.start..block_end {
            if !reachable_inst.get(inst_idx).copied().unwrap_or(false) {
                continue;
            }
            let Rdna2Detail::Mimg {
                op,
                dmask,
                d16,
                srsrc,
                vdata,
                ..
            } = &active[inst_idx].detail
            else {
                continue;
            };
            let Some(layout) = mimg_addr_layout(*op) else {
                continue;
            };
            if (!layout.is_load && !layout.is_gather4)
                || layout.is_store
                || layout.is_atomic
                || layout.compare_off.is_some()
            {
                continue;
            }

            let mut matched_keys: Vec<ResourceKey> = Vec::new();
            for_each_rsrc_target(inst_idx, *srsrc, inst_tex_keys, inst_tex_dispatches, |key| {
                if candidates.contains(&key) {
                    matched_keys.push(key);
                }
            });
            if matched_keys.is_empty() {
                continue;
            }
            if *d16 {
                for key in matched_keys {
                    evidence.entry(key).or_default().has_d16 = true;
                }
                continue;
            }

            let eff = if (*dmask & 0xF) == 0 { 0xF } else { *dmask & 0xF };
            let data_vgprs = if layout.is_gather4 { 4u8 } else { eff.count_ones() as u8 };
            let mut init_tracked = [TRACK_NONE; MAX_VGPRS];
            let mut init_cnt = 0usize;
            for d in 0..data_vgprs {
                if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                    set_reg(&mut init_tracked, &mut init_cnt, reg, TRACK_DIRECT);
                }
            }
            if init_cnt == 0 {
                continue;
            }

            // Bounded forward CFG scan from `inst_idx + 1` while any loaded VGPR remains live.
            let mut local_ev = LoadSampleEvidence::default();
            let mut cur_tracked = init_tracked;
            let mut cur_cnt = init_cnt;
            scan_insts_for_sample_evidence(
                active,
                inst_idx.saturating_add(1),
                block_end,
                &mut cur_tracked,
                &mut cur_cnt,
                &mut local_ev,
                false,
                None,
            );
            if cur_cnt > 0 && !local_ev.has_float {
                let mut visited: BTreeSet<BlockId> = BTreeSet::new();
                visited.insert(block.id);
                let mut queue: VecDeque<(BlockId, [u8; MAX_VGPRS], usize)> = VecDeque::new();
                for succ in block.terminator.successors() {
                    if visited.insert(succ) {
                        queue.push_back((succ, cur_tracked, cur_cnt));
                    }
                }
                let mut blocks_scanned = 0usize;
                while let Some((bid, mut trk, mut cnt)) = queue.pop_front() {
                    if blocks_scanned >= MAX_BLOCKS_PER_LOAD || local_ev.has_float {
                        break;
                    }
                    let Some(b) = cfg.blocks.get(bid) else {
                        continue;
                    };
                    if b.synthetic_exit {
                        continue;
                    }
                    blocks_scanned += 1;
                    scan_insts_for_sample_evidence(
                        active,
                        b.instr_range.start,
                        b.instr_range.end,
                        &mut trk,
                        &mut cnt,
                        &mut local_ev,
                        false,
                        None,
                    );
                    if cnt > 0 && !local_ev.has_float {
                        for succ in b.terminator.successors() {
                            if visited.insert(succ) {
                                queue.push_back((succ, trk, cnt));
                            }
                        }
                    }
                }
            }

            for key in matched_keys {
                let ev = evidence.entry(key).or_default();
                ev.has_float |= local_ev.has_float;
                ev.has_strong_int |= local_ev.has_strong_int;
                ev.has_uint |= local_ev.has_uint;
                ev.has_sint |= local_ev.has_sint;
            }
        }
    }

    let mut inferred = BTreeMap::new();
    for (key, ev) in evidence {
        if let Some(ty) = ev.resolve() {
            inferred.insert(key, ty);
        }
    }
    inferred
}

/// Detect hinted integer SRVs whose loaded/sampled/gathered texels are directly consumed as floats:
/// 1. `image_sample*` and `image_gather4*` whose outputs feed float ALU / float MRT export (or
///    non-gather `d16` `image_sample*`) with zero strong integer/bitwise consumers.
/// 2. Multi-channel (`dmask.count_ones() >= 2`) or `d16` `image_load*` whose outputs feed
///    direct float ALU / float MRT export with zero integer/bitwise consumers.
///
/// A `uint`/`sint` `--sample-type-hints` entry on such a slot is a stale/placeholder hint
/// (e.g. a `1x1 r32uint` fallback captured while RT was disabled, or an `R32_UINT` view on an
/// `RGB9E5` float-twin resource) and must stay `texture_*<f32>` so Dawn binds the real float /
/// `RGB9E5` texture instead of a zero dummy or raw `r32uint` bit-pattern.
///
/// Untyped copies (`image_sample`/`image_load` -> `image_store`), genuinely integer-consumed
/// `image_gather4*` (e.g. `r8uint` tile masks), single-channel `r32uint` loads, and bitfield-
/// unpacked integer loads (`v_and_b32`/`v_lshrrev_b32`/`v_bfe_*`) are unaffected so every valid
/// integer hint continues to apply unchanged.
#[allow(clippy::too_many_arguments)]
pub(super) fn find_float_consumed_hinted_tex_keys(
    active: &[Rdna2Instruction],
    reachable_inst: &[bool],
    hinted_int_types: &BTreeMap<ResourceKey, MrtOutputType>,
    inst_tex_keys: &BTreeMap<usize, ResourceKey>,
    inst_tex_dispatches: &BTreeMap<usize, StorageDispatch>,
    ps_mrt_types: &BTreeMap<u8, MrtOutputType>,
) -> BTreeSet<ResourceKey> {
    if hinted_int_types.is_empty() {
        return BTreeSet::new();
    }

    let cfg = ControlFlowGraph::from_instructions(active);
    let mut key_evidence: BTreeMap<ResourceKey, (bool, bool)> = BTreeMap::new();

    for block in &cfg.blocks {
        if block.synthetic_exit {
            continue;
        }
        let block_end = block.instr_range.end.min(active.len());
        for inst_idx in block.instr_range.start..block_end {
            if !reachable_inst.get(inst_idx).copied().unwrap_or(false) {
                continue;
            }
            let inst = &active[inst_idx];
            if inst.truncated {
                continue;
            }
            let Rdna2Detail::Mimg {
                op,
                dmask,
                d16,
                vdata,
                srsrc,
                ..
            } = &inst.detail
            else {
                continue;
            };
            let Some(layout) = mimg_addr_layout(*op) else {
                continue;
            };
            if layout.is_store
                || layout.is_atomic
                || layout.is_get_lod
                || layout.compare_off.is_some()
            {
                continue;
            }

            let mut matched_keys: Vec<ResourceKey> = Vec::new();
            for_each_rsrc_target(inst_idx, *srsrc, inst_tex_keys, inst_tex_dispatches, |key| {
                if hinted_int_types.contains_key(&key) {
                    matched_keys.push(key);
                }
            });
            if matched_keys.is_empty() {
                continue;
            }

            let eff = if (*dmask & 0xF) == 0 { 0xF } else { *dmask & 0xF };
            let comps = if layout.is_gather4 { 4 } else { eff.count_ones() };
            if layout.is_load && !*d16 && comps < 2 {
                continue;
            }
            if !layout.is_load && !layout.is_gather4 && *d16 {
                for key in matched_keys {
                    key_evidence.entry(key).or_default().0 = true;
                }
                continue;
            }

            let data_vgprs = if *d16 { comps.div_ceil(2) } else { comps } as u8;
            let mut init_tracked = [TRACK_NONE; MAX_VGPRS];
            let mut init_cnt = 0usize;
            for d in 0..data_vgprs {
                if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                    set_reg(&mut init_tracked, &mut init_cnt, reg, TRACK_DIRECT);
                }
            }
            if init_cnt == 0 {
                continue;
            }

            let mut local_ev = LoadSampleEvidence::default();
            let mut cur_tracked = init_tracked;
            let mut cur_cnt = init_cnt;
            scan_insts_for_sample_evidence(
                active,
                inst_idx.saturating_add(1),
                block_end,
                &mut cur_tracked,
                &mut cur_cnt,
                &mut local_ev,
                true,
                Some(ps_mrt_types),
            );
            if cur_cnt > 0 && !local_ev.has_strong_int {
                let mut visited: BTreeSet<BlockId> = BTreeSet::new();
                visited.insert(block.id);
                let mut queue: VecDeque<(BlockId, [u8; MAX_VGPRS], usize)> = VecDeque::new();
                for succ in block.terminator.successors() {
                    if visited.insert(succ) {
                        queue.push_back((succ, cur_tracked, cur_cnt));
                    }
                }
                let mut blocks_scanned = 0usize;
                while let Some((bid, mut trk, mut cnt)) = queue.pop_front() {
                    if blocks_scanned >= MAX_BLOCKS_PER_LOAD || local_ev.has_strong_int {
                        break;
                    }
                    let Some(b) = cfg.blocks.get(bid) else {
                        continue;
                    };
                    if b.synthetic_exit {
                        continue;
                    }
                    blocks_scanned += 1;
                    scan_insts_for_sample_evidence(
                        active,
                        b.instr_range.start,
                        b.instr_range.end,
                        &mut trk,
                        &mut cnt,
                        &mut local_ev,
                        true,
                        Some(ps_mrt_types),
                    );
                    if cnt > 0 && !local_ev.has_strong_int {
                        for succ in b.terminator.successors() {
                            if visited.insert(succ) {
                                queue.push_back((succ, trk, cnt));
                            }
                        }
                    }
                }
            }

            for key in matched_keys {
                let entry = key_evidence.entry(key).or_default();
                entry.0 |= local_ev.has_float;
                entry.1 |= local_ev.has_strong_int;
            }
        }
    }

    key_evidence
        .into_iter()
        .filter_map(|(key, (has_float, has_strong_int))| {
            (has_float && !has_strong_int).then_some(key)
        })
        .collect()
}

/// Resolve final integer SRV types (`texture_*<u32|i32>`):
/// 1. Apply `--sample-type-hints` for non-depth, non-compare, non-sampled-cube slots.
/// 2. Reject poisoned integer hints on float-consumed non-gather `image_sample*` and
///    multi-channel / `d16` `image_load*` slots.
/// 3. Statically infer load-only integer SRVs (`image_load*` -> strong integer consumers).
#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_tex_int_types(
    active: &[Rdna2Instruction],
    reachable_inst: &[bool],
    tex_has_load: &BTreeSet<ResourceKey>,
    tex_has_sample: &BTreeSet<ResourceKey>,
    tex_dims: &BTreeMap<ResourceKey, TexDim>,
    tex_is_depth: &BTreeSet<ResourceKey>,
    tex_has_compare: &BTreeSet<ResourceKey>,
    inst_tex_keys: &BTreeMap<usize, ResourceKey>,
    inst_tex_dispatches: &BTreeMap<usize, StorageDispatch>,
    ps_mrt_types: &BTreeMap<u8, MrtOutputType>,
    options: &Rdna2TranslateOptions,
) -> BTreeMap<ResourceKey, MrtOutputType> {
    let mut tex_int_types: BTreeMap<ResourceKey, MrtOutputType> = if options
        .tex_component_types
        .is_empty()
        && options.tex_component_types_by_source.is_empty()
    {
        BTreeMap::new()
    } else {
        let canonical_source_types: BTreeMap<WgslBindingSource, MrtOutputType> = options
            .tex_component_types_by_source
            .iter()
            .filter_map(|(&src, &ty)| {
                crate::binding_pack::canonicalize_source_hint_key(src).map(|c| (c, ty))
            })
            .collect();
        tex_has_load
            .union(tex_has_sample)
            .filter(|k| !tex_is_depth.contains(k) && !tex_has_compare.contains(k))
            .filter(|k| {
                !tex_has_sample.contains(k)
                    || !matches!(tex_dims.get(k), Some(TexDim::Cube | TexDim::CubeArray))
            })
            .filter_map(|&k| {
                let hinted_ty = match k {
                    ResourceKey::Table {
                        user_sgpr,
                        table_byte_offset,
                    } => options
                        .tex_component_types
                        .get(&(user_sgpr, table_byte_offset))
                        .copied(),
                    ResourceKey::RootDescriptor {
                        user_sgpr,
                        table_byte_offset,
                    } => options
                        .tex_component_types
                        .get(&(user_sgpr, table_byte_offset.unwrap_or(0)))
                        .copied(),
                    other => other
                        .to_source()
                        .and_then(crate::binding_pack::canonicalize_source_hint_key)
                        .and_then(|src| canonical_source_types.get(&src).copied()),
                };
                match hinted_ty {
                    Some(ty @ (MrtOutputType::Uint | MrtOutputType::Sint)) => Some((k, ty)),
                    _ => None,
                }
            })
            .collect()
    };
    let float_consumed_keys = find_float_consumed_hinted_tex_keys(
        active,
        reachable_inst,
        &tex_int_types,
        inst_tex_keys,
        inst_tex_dispatches,
        ps_mrt_types,
    );
    for key in float_consumed_keys {
        tex_int_types.remove(&key);
    }
    tex_int_types.extend(infer_load_only_int_tex_types(
        active,
        reachable_inst,
        tex_has_load,
        tex_has_sample,
        tex_is_depth,
        tex_has_compare,
        inst_tex_keys,
        inst_tex_dispatches,
        &tex_int_types,
    ));
    tex_int_types
}

#[cfg(test)]
mod tests {
    use super::super::types::Rdna2TranslateOptions;
    use super::super::wgsl_emit::translate_rdna2_to_wgsl;

    fn words_to_bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn encode_mimg_load_3d(vdata: u8, vaddr: u8, srsrc_group: u8, dmask: u8) -> [u32; 2] {
        // MIMG: bits 31..26 = 0b111100, dmask = 11..8, dim = 5..3 (2 = 3D), op = 24..18 (0 = image_load)
        let w0 = (0b111100u32 << 26)
            | (u32::from(dmask & 0xF) << 8)
            | (2u32 << 3);
        let w1 = u32::from(vaddr) | (u32::from(vdata) << 8) | (u32::from(srsrc_group & 0x1F) << 16);
        [w0, w1]
    }

    fn encode_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
        (0b0111111u32 << 25)
            | (u32::from(vdst) << 17)
            | (u32::from(op) << 9)
            | u32::from(src0 & 0x1FF)
    }

    fn encode_vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
        (0b0111110u32 << 25)
            | (u32::from(op) << 17)
            | (u32::from(vsrc1) << 9)
            | u32::from(src0 & 0x1FF)
    }

    fn encode_vop2(op: u8, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
        (u32::from(op & 0x3F) << 25)
            | (u32::from(vdst) << 17)
            | (u32::from(vsrc1) << 9)
            | u32::from(src0 & 0x1FF)
    }

    #[test]
    fn infers_uint_for_load_only_3d_light_grid_with_ffbl_across_branch() {
        // image_load v4, v[0:2], s[4:11] dmask:0x1 dim:3d
        // v_cmp_ne_u32 vcc_lo, 0, v4
        // s_cbranch_vccz +1  (skip v_ffbl_b32)
        // v_ffbl_b32 v5, v4  (strong Uint consumer in successor block!)
        // s_endpgm
        let mimg = encode_mimg_load_3d(4, 0, 1, 0x1);
        let vcmp_ne_u32_0 = encode_vopc(0xC5, 128, 4); // v_cmp_ne_u32_e32 vcc_lo, 0, v4
        let cbranch_vccz = 0xBF86_0001u32; // s_cbranch_vccz +1
        let v_ffbl_b32 = encode_vop1(0x3A, 5, 256 + 4);
        let s_endpgm = 0xBF81_0000u32;
        let bytes = words_to_bytes(&[mimg[0], mimg[1], vcmp_ne_u32_0, cbranch_vccz, v_ffbl_b32, s_endpgm]);

        let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default()).expect("translate");
        assert!(
            out.wgsl.contains("texture_3d<u32>"),
            "expected static uint inference for 3D light grid:\n{}",
            out.wgsl
        );
        assert!(
            out.bindings.iter().any(|b| b.kind == "texture_3d" && b.sample_type == Some("uint")),
            "expected sample_type=uint in bindings: {:?}",
            out.bindings
        );
    }

    #[test]
    fn does_not_infer_uint_when_only_zero_tested_then_used_as_float() {
        // image_load v4, v[0:2], s[4:11] dmask:0x1 dim:3d
        // v_cmp_ne_u32 vcc_lo, 0, v4
        // s_cbranch_vccz +1
        // v_mul_f32 v5, v4, v4  (float consumer in successor -> MUST remain f32!)
        // s_endpgm
        let mimg = encode_mimg_load_3d(4, 0, 1, 0x1);
        let vcmp_ne_u32_0 = encode_vopc(0xC5, 128, 4);
        let cbranch_vccz = 0xBF86_0001u32;
        let v_mul_f32 = encode_vop2(0x08, 5, 4, 256 + 4);
        let s_endpgm = 0xBF81_0000u32;
        let bytes = words_to_bytes(&[mimg[0], mimg[1], vcmp_ne_u32_0, cbranch_vccz, v_mul_f32, s_endpgm]);

        let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default()).expect("translate");
        assert!(
            out.wgsl.contains("texture_3d<f32>"),
            "float texture zero-tested before v_mul_f32 must stay f32:\n{}",
            out.wgsl
        );
    }

    #[test]
    fn infers_uint_through_bitwise_and_mask_to_shift() {
        // image_load v4, v[0:2], s[4:11] dmask:0x1 dim:3d
        // v_and_b32 v5, 0x1F, v4       (non-sign bitwise mask -> propagates tracking to v5)
        // v_lshrrev_b32 v6, 2, v5      (logical shift -> propagates tracking to v6)
        // v_add_nc_u32 v7, 1, v6       (strong Int consumer!)
        // s_endpgm
        let mimg = encode_mimg_load_3d(4, 0, 1, 0x1);
        let v_and = encode_vop2(0x1B, 5, 4, 128 + 31); // inline constant 31 (0x1F)
        let v_lshr = encode_vop2(0x16, 6, 5, 128 + 2); // v_lshrrev_b32 v6, 2, v5
        let v_add = encode_vop2(0x25, 7, 6, 128 + 1); // v_add_nc_u32 v7, 1, v6
        let s_endpgm = 0xBF81_0000u32;
        let bytes = words_to_bytes(&[mimg[0], mimg[1], v_and, v_lshr, v_add, s_endpgm]);

        let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default()).expect("translate");
        assert!(
            out.wgsl.contains("texture_3d<u32>"),
            "expected static uint inference through v_and_b32 -> v_lshrrev_b32 -> v_add_nc_u32:\n{}",
            out.wgsl
        );
    }

    #[test]
    fn float_sign_mask_in_v_and_b32_stays_f32() {
        // image_load v4, v[0:2], s[4:11] dmask:0x1 dim:3d
        // v_and_b32 v5, 0x7FFFFFFF, v4 (float abs mask -> strong Float evidence!)
        // s_endpgm
        let mimg = encode_mimg_load_3d(4, 0, 1, 0x1);
        let v_and = encode_vop2(0x1B, 5, 4, 0xFF); // literal constant
        let s_endpgm = 0xBF81_0000u32;
        let bytes = words_to_bytes(&[mimg[0], mimg[1], v_and, 0x7FFF_FFFFu32, s_endpgm]);

        let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default()).expect("translate");
        assert!(
            out.wgsl.contains("texture_3d<f32>"),
            "float sign mask 0x7FFFFFFF must stay f32:\n{}",
            out.wgsl
        );
    }

    fn encode_mimg_2d(op: u8, vdata: u8, vaddr: u8, srsrc_group: u8, ssamp_group: u8, dmask: u8) -> [u32; 2] {
        // MIMG: bits 31..26 = 0b111100, op = 24..18, dmask = 11..8, dim = 5..3 (1 = 2D)
        let w0 = (0b111100u32 << 26)
            | (u32::from(op & 0x7F) << 18)
            | (u32::from(dmask & 0xF) << 8)
            | (1u32 << 3);
        let w1 = u32::from(vaddr)
            | (u32::from(vdata) << 8)
            | (u32::from(srsrc_group & 0x1F) << 16)
            | (u32::from(ssamp_group & 0x1F) << 21);
        [w0, w1]
    }

    #[test]
    fn hinted_uint_ignored_for_float_consumed_image_sample_lz() {
        // s_load_dwordx8 s[40:47], s[4:5], 0x40 (SRV T#, soffset=NULL=0x7D)
        // s_load_dwordx4 s[48:51], s[4:5], 0x80 (S#, soffset=NULL=0x7D)
        // image_sample_lz v[8:11], v[0:1], s[40:47], s[48:51] dmask:0xf dim:2d
        // v_mul_f32 v8, v8, v8 (direct float consumer -> poisoned uint hint must be rejected!)
        let smem_t = [0xF40C_0A02u32, 0xFA00_0040u32]; // s_load_dwordx8 s[40:47], s[4:5], 0x40
        let smem_s = [0xF408_0C02u32, 0xFA00_0080u32]; // s_load_dwordx4 s[48:51], s[4:5], 0x80
        let sample = encode_mimg_2d(0x27, 8, 0, 10, 12, 0xF); // image_sample_lz
        let v_mul_f32 = encode_vop2(0x08, 8, 8, 256 + 8);
        let s_endpgm = 0xBF81_0000u32;
        let bytes = words_to_bytes(&[
            smem_t[0], smem_t[1], smem_s[0], smem_s[1], sample[0], sample[1], v_mul_f32, s_endpgm,
        ]);

        let mut opts = Rdna2TranslateOptions::default();
        opts.tex_component_types.insert((4, 0x40), super::MrtOutputType::Uint);
        let out = translate_rdna2_to_wgsl(&bytes, &opts).expect("translate");
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        let tex = out
            .bindings
            .iter()
            .find(|b| b.kind == "texture_2d")
            .expect("texture_2d binding");
        assert_eq!(
            tex.source,
            Some(crate::rdna2_to_wgsl::WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0x40,
            })
        );
        assert!(
            out.wgsl.contains("texture_2d<f32>"),
            "poisoned uint hint on float-consumed image_sample_lz must stay f32:\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains("textureSampleLevel("),
            "expected hardware textureSampleLevel:\n{}",
            out.wgsl
        );
    }

    #[test]
    fn hinted_uint_ignored_for_float_consumed_image_gather4() {
        // Models GI temporal accumulation (`0xa52ecaeafba319b7`) gathering an RGB9E5 float-twin
        // texture via `image_gather4_lz` (0x47, dmask:0x1 -> 4 taps v[8:11]) where a tap (even
        // tap 3 = v11) feeds float ALU directly: a stale `uint` hint must be rejected so Dawn
        // binds the float `rgb9e5_twin` instead of bitcasting raw packed RGB9E5 bits as f32.
        let smem_t = [0xF40C_0A02u32, 0xFA00_0040u32];
        let smem_s = [0xF408_0C02u32, 0xFA00_0080u32];
        let gather = encode_mimg_2d(0x47, 8, 0, 10, 12, 0x1); // image_gather4_lz v[8:11]
        let v_mul_f32 = encode_vop2(0x08, 11, 11, 256 + 11); // float use on 4th tap (v11)
        let s_endpgm = 0xBF81_0000u32;
        let bytes = words_to_bytes(&[
            smem_t[0], smem_t[1], smem_s[0], smem_s[1], gather[0], gather[1], v_mul_f32, s_endpgm,
        ]);

        let mut opts = Rdna2TranslateOptions::default();
        opts.tex_component_types.insert((4, 0x40), super::MrtOutputType::Uint);
        let out = translate_rdna2_to_wgsl(&bytes, &opts).expect("translate");
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        let tex = out
            .bindings
            .iter()
            .find(|b| b.kind == "texture_2d")
            .expect("texture_2d binding");
        assert_eq!(
            tex.source,
            Some(crate::rdna2_to_wgsl::WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0x40,
            })
        );
        assert!(
            out.wgsl.contains("texture_2d<f32>"),
            "float-consumed image_gather4 must reject poisoned uint hint and stay texture_2d<f32>:\n{}",
            out.wgsl
        );
    }

    #[test]
    fn hinted_uint_kept_for_int_consumed_image_gather4() {
        // Genuine integer `image_gather4_lz` (e.g. `r8uint` tile mask unpacked with bit shifts)
        // must keep `texture_2d<u32>` even if the unpacked integer is later converted to float.
        let smem_t = [0xF40C_0A02u32, 0xFA00_0040u32];
        let smem_s = [0xF408_0C02u32, 0xFA00_0080u32];
        let gather = encode_mimg_2d(0x47, 8, 0, 10, 12, 0x1); // image_gather4_lz v[8:11]
        let v_lshr = encode_vop2(0x16, 12, 9, 128 + 4); // v_lshrrev_b32 v12, 4, v9
        let v_mul_f32 = encode_vop2(0x08, 12, 12, 256 + 12);
        let s_endpgm = 0xBF81_0000u32;
        let bytes = words_to_bytes(&[
            smem_t[0], smem_t[1], smem_s[0], smem_s[1], gather[0], gather[1], v_lshr, v_mul_f32,
            s_endpgm,
        ]);

        let mut opts = Rdna2TranslateOptions::default();
        opts.tex_component_types.insert((4, 0x40), super::MrtOutputType::Uint);
        let out = translate_rdna2_to_wgsl(&bytes, &opts).expect("translate");
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("texture_2d<u32>"),
            "int-consumed image_gather4 must keep texture_2d<u32>:\n{}",
            out.wgsl
        );
    }

    #[test]
    fn infers_uint_for_load_only_3d_light_grid_with_dpp16_or_reduction() {
        // Models `0x0d652abc99a7703d`: 3D `r32uint` light-cluster bitmask loaded into `v4`,
        // masked via `v_cndmask_b32`, then wave-reduced via `v_or_b32 v5, dpp16, v5` ->
        // `v_permlanex16_b32` -> `v_or_b32` (never consumed by float ALU). Must statically infer
        // `texture_3d<u32>` so subnormal/sNaN light bits are never lost through `r32float`.
        let mimg = encode_mimg_load_3d(4, 0, 1, 0x1);
        // VOP2 `v_cndmask_b32 v5, 0, v4` (op=0x01, vdst=5, vsrc1=4, src0=128)
        let v_cndmask = encode_vop2(0x01, 5, 4, 128);
        // VOP2 `v_or_b32 v5, dpp16, v5` (op=0x1C, vdst=5, vsrc1=5, src0=0xFA + DPP16 ctrl word)
        let v_or_dpp_w0 = encode_vop2(0x1C, 5, 5, 0xFA);
        let v_or_dpp_w1 = 0x000F_01B1u32 | 5u32; // src0=v5, quad_perm/row_shr DPP16 word
        // VOP3 `v_permlanex16_b32 v6, v5, 0, 0` (op=0x378) + `v_or_b32 v5, v6, v5`
        let v_permlane_w0 = (0b110101u32 << 26) | (0x378u32 << 16) | 6u32;
        let v_permlane_w1 = (128u32 << 18) | (128u32 << 9) | (256u32 + 5u32);
        let v_or_lane = encode_vop2(0x1C, 5, 5, 256 + 6);
        // VOP3 `v_readlane_b32 s20, v5, 31` (op=0x360, writes SGPR s20 — must NOT taint VGPR v20!)
        let v_readlane_w0 = (0b110101u32 << 26) | (0x360u32 << 16) | 20u32;
        let v_readlane_w1 = ((128u32 + 31u32) << 9) | (256u32 + 5u32);
        let v_mul_v20 = encode_vop2(0x08, 20, 20, 256 + 20);
        let s_endpgm = 0xBF81_0000u32;
        let bytes = words_to_bytes(&[
            mimg[0],
            mimg[1],
            v_cndmask,
            v_or_dpp_w0,
            v_or_dpp_w1,
            v_permlane_w0,
            v_permlane_w1,
            v_or_lane,
            v_readlane_w0,
            v_readlane_w1,
            v_mul_v20,
            s_endpgm,
        ]);

        let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default()).expect("translate");
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("texture_3d<u32>"),
            "3D light-grid with DPP16 bitwise OR reduction must statically infer texture_3d<u32>:\n{}",
            out.wgsl
        );
    }

    #[test]
    fn hinted_uint_ignored_for_multichannel_float_image_load() {
        // Models bloom upsample reading an RGB9E5 texture via 3-channel `image_load dmask:0x7`
        // directly into float arithmetic: a poisoned `uint` hint must stay `texture_2d<f32>`.
        let smem_t = [0xF40C_0A02u32, 0xFA00_0040u32];
        let load = encode_mimg_2d(0x00, 8, 0, 10, 0, 0x7); // image_load dmask:0x7
        let v_mul_f32 = encode_vop2(0x08, 8, 8, 256 + 8);
        let s_endpgm = 0xBF81_0000u32;
        let bytes = words_to_bytes(&[smem_t[0], smem_t[1], load[0], load[1], v_mul_f32, s_endpgm]);

        let mut opts = Rdna2TranslateOptions::default();
        opts.tex_component_types.insert((4, 0x40), super::MrtOutputType::Uint);
        let out = translate_rdna2_to_wgsl(&bytes, &opts).expect("translate");
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("texture_2d<f32>"),
            "multi-channel float-consumed image_load must stay texture_2d<f32>:\n{}",
            out.wgsl
        );
    }

    #[test]
    fn hinted_uint_kept_for_bitfield_unpacked_image_load() {
        // Manual integer bitfield unpacking (`v_lshrrev_b32`) followed by float ops must NOT
        // reject a `uint` hint.
        let smem_t = [0xF40C_0A02u32, 0xFA00_0040u32];
        let load = encode_mimg_2d(0x00, 8, 0, 10, 0, 0x3); // image_load dmask:0x3
        let v_lshr = encode_vop2(0x16, 10, 8, 128 + 9); // v_lshrrev_b32 v10, 9, v8
        let v_mul_f32 = encode_vop2(0x08, 10, 10, 256 + 10);
        let s_endpgm = 0xBF81_0000u32;
        let bytes = words_to_bytes(&[
            smem_t[0], smem_t[1], load[0], load[1], v_lshr, v_mul_f32, s_endpgm,
        ]);

        let mut opts = Rdna2TranslateOptions::default();
        opts.tex_component_types.insert((4, 0x40), super::MrtOutputType::Uint);
        let out = translate_rdna2_to_wgsl(&bytes, &opts).expect("translate");
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("texture_2d<u32>"),
            "bitfield-unpacked image_load must keep texture_2d<u32>:\n{}",
            out.wgsl
        );
    }

    #[test]
    fn hinted_uint_ignored_for_image_sample_exported_to_float_mrt() {
        // Fragment shader sampling directly into float `exp mrt0`: poisoned `uint` hint must be
        // rejected even without intermediate float ALU.
        let smem_t = [0xF40C_0A02u32, 0xFA00_0040u32];
        let smem_s = [0xF408_0C02u32, 0xFA00_0080u32];
        let sample = encode_mimg_2d(0x27, 8, 0, 10, 12, 0xF); // image_sample_lz v[8:11]
        // EXP: bits 31..26 = 0b111110 (0xF8), vm=1 (bit 12), done=1 (bit 11), compr=0, target=0 (mrt0), en=0xF
        let exp_w0 = (0x3Eu32 << 26) | (1u32 << 12) | (1u32 << 11) | 0xFu32;
        let exp_w1 = 8u32 | (9u32 << 8) | (10u32 << 16) | (11u32 << 24);
        let s_endpgm = 0xBF81_0000u32;
        let bytes = words_to_bytes(&[
            smem_t[0], smem_t[1], smem_s[0], smem_s[1], sample[0], sample[1], exp_w0, exp_w1,
            s_endpgm,
        ]);

        let mut opts = Rdna2TranslateOptions::default();
        opts.stage = crate::rdna2_to_wgsl::Rdna2StageOverride::Pixel;
        opts.tex_component_types.insert((4, 0x40), super::MrtOutputType::Uint);
        let out = translate_rdna2_to_wgsl(&bytes, &opts).expect("translate");
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("texture_2d<f32>"),
            "image_sample exported directly to float mrt0 must stay texture_2d<f32>:\n{}",
            out.wgsl
        );
    }

    #[test]
    fn infers_uint_for_2d_bitmask_image_load_and_cmp_ne_zero() {
        // 2D `r16uint` bitmask pattern:
        //   image_load v38, v[0:1], s[4:11] dmask:0x1 dim:2d
        //   v_and_b32 v38, v39, v38          (dynamic bitmask test `texel & (1 << bit)`)
        //   v_cmp_ne_u32_e32 vcc_lo, 0, v38  (non-zero test on bitwise-masked texel)
        //   s_endpgm
        let load = encode_mimg_2d(0x00, 38, 0, 1, 0, 0x1);
        let v_and = encode_vop2(0x1B, 38, 38, 256 + 39);
        let v_cmp_ne_0 = encode_vopc(0xC5, 128, 38);
        let s_endpgm = 0xBF81_0000u32;
        let bytes = words_to_bytes(&[load[0], load[1], v_and, v_cmp_ne_0, s_endpgm]);

        let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default()).expect("translate");
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("texture_2d<u32>"),
            "2D bitmask image_load -> v_and_b32 -> v_cmp_ne_u32 0 must infer texture_2d<u32>:\n{}",
            out.wgsl
        );
        assert!(
            out.bindings.iter().any(|b| b.kind == "texture_2d" && b.sample_type == Some("uint")),
            "expected sample_type=uint in bindings: {:?}",
            out.bindings
        );
    }

    #[test]
    fn infers_uint_for_2d_bitmask_image_load_with_vop3_cmp_ne_u32_e64() {
        // Same bitmask pattern with VOP3-encoded `v_cmp_ne_u32_e64 s[20:21], 0, v38` (op=0x0C5).
        let load = encode_mimg_2d(0x00, 38, 0, 1, 0, 0x1);
        let v_and = encode_vop2(0x1B, 38, 38, 256 + 39);
        let vcmp_e64_w0 = (0b110101u32 << 26) | (0x0C5u32 << 16) | 20u32;
        let vcmp_e64_w1 = ((256u32 + 38u32) << 9) | 128u32;
        let s_endpgm = 0xBF81_0000u32;
        let bytes = words_to_bytes(&[
            load[0],
            load[1],
            v_and,
            vcmp_e64_w0,
            vcmp_e64_w1,
            s_endpgm,
        ]);

        let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default()).expect("translate");
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("texture_2d<u32>"),
            "2D bitmask image_load -> v_and_b32 -> v_cmp_ne_u32_e64 0 must infer texture_2d<u32>:\n{}",
            out.wgsl
        );
    }

    #[test]
    fn branchless_float_and_mask_followed_by_float_alu_stays_f32() {
        // Negative guard: `image_load` -> `v_and_b32` (branchless predicate zero-mask) ->
        // `v_mul_f32` must STILL stay `texture_2d<f32>`.
        let load = encode_mimg_2d(0x00, 38, 0, 1, 0, 0x1);
        let v_and = encode_vop2(0x1B, 38, 38, 256 + 39);
        let v_mul_f32 = encode_vop2(0x08, 40, 38, 256 + 38);
        let s_endpgm = 0xBF81_0000u32;
        let bytes = words_to_bytes(&[load[0], load[1], v_and, v_mul_f32, s_endpgm]);

        let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default()).expect("translate");
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("texture_2d<f32>"),
            "v_and_b32 followed by float consumer must stay texture_2d<f32>:\n{}",
            out.wgsl
        );
    }

    #[test]
    fn lshrrev_b64_zero_pair_copy_after_image_load_stays_f32() {
        // RDNA2 untyped 64-bit register-pair move idiom:
        //   image_load v[2:4], v1, s[16:23] dmask:0xd
        //   v_mov_b32 v8, v2
        //   v_lshrrev_b64 v[10:11], 0, v[3:4]   (op=0x300, src0=0=128)
        //   image_store v[8:11], v1, s[16:23] dmask:0xf
        // Shift-by-zero is a pure copy (not integer arithmetic) so the texture must stay f32.
        let load = encode_mimg_2d(0x00, 2, 0, 4, 0, 0xD);
        let v_mov = 0x7E00_0000u32 | (8u32 << 17) | (0x01u32 << 9) | (256u32 + 2u32);
        let lshr64_zero_w0 = (0b110101u32 << 26) | (0x300u32 << 16) | 10u32;
        let lshr64_zero_w1 = ((256u32 + 3u32) << 9) | 128u32;
        let store = encode_mimg_2d(0x08, 8, 0, 4, 0, 0xF);
        let s_endpgm = 0xBF81_0000u32;
        let bytes = words_to_bytes(&[
            load[0],
            load[1],
            v_mov,
            lshr64_zero_w0,
            lshr64_zero_w1,
            store[0],
            store[1],
            s_endpgm,
        ]);

        let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default()).expect("translate");
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("texture_2d<f32>"),
            "v_lshrrev_b64 shift-by-0 pair copy must NOT infer texture_2d<u32>:\n{}",
            out.wgsl
        );
        assert!(
            !out.wgsl.contains("texture_2d<u32>"),
            "unexpected texture_2d<u32>:\n{}",
            out.wgsl
        );
    }

    #[test]
    fn lshrrev_b64_nonzero_shift_after_image_load_still_infers_u32() {
        // Real non-zero 64-bit shift (`v_lshrrev_b64 v[10:11], 4, v[2:3]`) is genuine integer ops.
        let load = encode_mimg_2d(0x00, 2, 0, 4, 0, 0x3);
        let lshr64_w0 = (0b110101u32 << 26) | (0x300u32 << 16) | 10u32;
        let lshr64_w1 = ((256u32 + 2u32) << 9) | (128u32 + 4u32);
        let store = encode_mimg_2d(0x08, 10, 0, 5, 0, 0x3);
        let s_endpgm = 0xBF81_0000u32;
        let bytes = words_to_bytes(&[load[0], load[1], lshr64_w0, lshr64_w1, store[0], store[1], s_endpgm]);

        let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default()).expect("translate");
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("texture_2d<u32>"),
            "non-zero v_lshrrev_b64 must still infer texture_2d<u32>:\n{}",
            out.wgsl
        );
    }

    #[test]
    fn gather4_only_int_consumed_infers_u32_without_hints() {
        // `image_gather4` (op=0x40, dim=1 2D, dmask=0x2) whose gathered lanes are consumed
        // by `v_cmp_class_f32(0xff800000, v4)` (RDNA2 idiom for `(v4 & 4u) != 0u` where src1 is
        // the integer bitmask) + `v_cmp_ne_i32 0, v4` must infer `texture_2d<u32>`.
        let gather = encode_mimg_2d(0x40, 4, 0, 1, 2, 0x2);
        let v_cmp_ne_0 = 0x7C00_0000u32 | (0x6Du32 << 17) | (4u32 << 9) | 128u32;
        // VOP3 v_cmp_class_f32 s22, lit(0xff800000), v4 (op=0x88, src0=255 lit, src1=256+4)
        let v_class_w0 = (0b110101u32 << 26) | (0x088u32 << 16) | 22u32;
        let v_class_w1 = ((256u32 + 4u32) << 9) | 255u32;
        let s_endpgm = 0xBF81_0000u32;
        let bytes = words_to_bytes(&[
            gather[0], gather[1], v_cmp_ne_0, v_class_w0, v_class_w1, 0xFF80_0000u32, s_endpgm,
        ]);

        let out = translate_rdna2_to_wgsl(&bytes, &Rdna2TranslateOptions::default()).expect("translate");
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("texture_2d<u32>"),
            "int-consumed gather4-only SRV (incl. v_cmp_class_f32 bitmask) must infer texture_2d<u32>:\n{}",
            out.wgsl
        );
    }
}
