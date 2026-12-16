//! Static CFG provenance analysis for GFX10.3 compressed MRT exports (`exp mrt* compr`).
//!
//! On AMD RDNA2 (GFX10.3), `exp mrtN v0, v1, off, off compr` interprets the packed 16-bit pairs
//! in `v0` (R, G) and `v1` (B, A) according to the bound `SPI_SHADER_COL_FORMAT`:
//! - `v_cvt_pkrtz_f16_f32` (FP16) -> `unpack2x16float`
//! - `v_cvt_pknorm_i16_f32` (VOP3 `0x368`, SNORM16) -> `unpack2x16snorm`
//! - `v_cvt_pknorm_u16_f32` (VOP3 `0x369`, UNORM16) -> `unpack2x16unorm`
//!
//! Unconditionally lowering `exp mrt* compr` with `unpack2x16float` corrupts SNORM16/UNORM16
//! exports (`0x7FFF` becomes fp16 `NaN` -> `0.0` in `r16unorm`, and small norm16 integers become
//! fp16 subnormals -> `0.0`). This module runs a bounded forward CFG join-semilattice pass over
//! VGPR packed-format origins and maps each compressed MRT `EXP` instruction backed by
//! `v_cvt_pknorm_i16_f32` / `v_cvt_pknorm_u16_f32` to its exact core-WGSL unpack built-in.

use std::collections::{BTreeMap, BTreeSet};

use naga::MathFunction;

use crate::rdna2::{Rdna2Detail, Rdna2ExportTarget, Rdna2Instruction};
use crate::rdna2_cfg::{BlockId, ControlFlowGraph};

use super::dpp::is_dpp_src0;
use super::isa_helpers::{
    checked_vgpr_reg, mimg_addr_layout, mtbuf_storage_op, mubuf_storage_op,
};
use super::storage_format_infer::vop1_is_64_dst;

const MAX_BLOCK_VISITS: u8 = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ComprExportUnpack {
    Float16,
    Snorm16,
    Unorm16,
}

impl ComprExportUnpack {
    #[inline]
    pub(super) const fn math_function(self) -> MathFunction {
        match self {
            Self::Float16 => MathFunction::Unpack2x16float,
            Self::Snorm16 => MathFunction::Unpack2x16snorm,
            Self::Unorm16 => MathFunction::Unpack2x16unorm,
        }
    }
}

/// Monotonic height-4 join-semilattice tracking packed 16-bit pair provenance per VGPR:
/// `Unset < Zero < Const < {Snorm16, Unorm16, Float16} < Other`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PackOrigin {
    Unset,
    Zero,
    Const,
    Snorm16,
    Unorm16,
    Float16,
    Other,
}

impl PackOrigin {
    #[inline]
    const fn join(self, other: Self) -> Self {
        use PackOrigin::*;
        match (self, other) {
            (Unset, x) | (x, Unset) => x,
            (a, b) if a as u8 == b as u8 => a,
            (Zero, x) | (x, Zero) => x,
            (Const, x @ (Snorm16 | Unorm16 | Float16))
            | (x @ (Snorm16 | Unorm16 | Float16), Const) => x,
            _ => Other,
        }
    }
}

#[inline]
fn read_src_origin(state: &[PackOrigin; 256], src: u16, literal: Option<u32>) -> PackOrigin {
    match src {
        256..=511 => state[usize::from((src - 256) as u8)],
        128 => PackOrigin::Zero,
        255 if literal == Some(0) => PackOrigin::Zero,
        129..=208 | 240..=248 | 255 => PackOrigin::Const,
        _ => PackOrigin::Other,
    }
}

#[inline]
fn clobber_range(state: &mut [PackOrigin; 256], base: u8, count: u8) {
    for k in 0..count {
        if let Some(reg) = checked_vgpr_reg(base, k) {
            state[usize::from(reg)] = PackOrigin::Other;
        }
    }
}

fn step_inst(state: &mut [PackOrigin; 256], inst: &Rdna2Instruction) {
    if inst.truncated {
        return;
    }
    match &inst.detail {
        Rdna2Detail::Vop1 {
            op,
            vdst,
            src0,
            literal,
        } => {
            if matches!(*op, 0x00 | 0x02 | 0x1B | 0x41) {
                return;
            }
            if *op == 0x01 && *src0 != 0xF9 && !is_dpp_src0(*src0) {
                state[usize::from(*vdst)] = read_src_origin(state, *src0, *literal);
            } else if *op == 0x65 {
                if (256..=511).contains(src0) {
                    state.swap(usize::from(*vdst), usize::from((*src0 - 256) as u8));
                } else {
                    state[usize::from(*vdst)] = PackOrigin::Other;
                }
            } else if *op == 0x0A {
                state[usize::from(*vdst)] = PackOrigin::Float16;
            } else {
                let width = if vop1_is_64_dst(*op) { 2 } else { 1 };
                clobber_range(state, *vdst, width);
            }
        }
        Rdna2Detail::Vop2 {
            op,
            vdst,
            vsrc1,
            src0,
            literal,
        } => {
            if *op == 0x01 && *src0 != 0xF9 && !is_dpp_src0(*src0) {
                let a = read_src_origin(state, *src0, *literal);
                let b = state[usize::from(*vsrc1)];
                state[usize::from(*vdst)] = a.join(b);
            } else if *op == 0x2F || matches!(*op, 0x32..=0x3C) {
                state[usize::from(*vdst)] = PackOrigin::Float16;
            } else {
                state[usize::from(*vdst)] = PackOrigin::Other;
            }
        }
        Rdna2Detail::Vop3 {
            op,
            vdst,
            src0,
            src1,
            abs,
            neg,
            omod,
            clamp,
            literal,
            ..
        } => {
            if *op <= 0xFF || matches!(*op, 0x182 | 0x360) {
                return;
            }
            match *op {
                0x368 => state[usize::from(*vdst)] = PackOrigin::Snorm16,
                0x369 => state[usize::from(*vdst)] = PackOrigin::Unorm16,
                0x12E | 0x12F | 0x132..=0x13C | 0x18A | 0x357 | 0x367 => {
                    state[usize::from(*vdst)] = PackOrigin::Float16;
                }
                0x181 if *abs == 0 && *neg == 0 && *omod == 0 && !*clamp => {
                    state[usize::from(*vdst)] = read_src_origin(state, *src0, *literal);
                }
                0x101 if *abs == 0 && *neg == 0 && *omod == 0 && !*clamp => {
                    let a = read_src_origin(state, *src0, *literal);
                    let b = read_src_origin(state, *src1, *literal);
                    state[usize::from(*vdst)] = a.join(b);
                }
                0x1E5 => {
                    if (256..=511).contains(src0) {
                        state.swap(usize::from(*vdst), usize::from((*src0 - 256) as u8));
                    } else {
                        state[usize::from(*vdst)] = PackOrigin::Other;
                    }
                }
                0x280 | 0x2FF..=0x301 => clobber_range(state, *vdst, 2),
                0x180..=0x1FF if vop1_is_64_dst((*op - 0x180) as u8) => {
                    clobber_range(state, *vdst, 2);
                }
                _ => state[usize::from(*vdst)] = PackOrigin::Other,
            }
        }
        Rdna2Detail::Vop3P { op, vdst, .. } => {
            state[usize::from(*vdst)] = if matches!(*op, 0x0E..=0x13 | 0x20..=0x22) {
                PackOrigin::Float16
            } else {
                PackOrigin::Other
            };
        }
        Rdna2Detail::Vintrp { vdst, .. } => {
            state[usize::from(*vdst)] = PackOrigin::Other;
        }
        Rdna2Detail::Mubuf { op, vdata, .. } => {
            if mubuf_storage_op(*op).is_none_or(|b| !b.is_store()) {
                clobber_range(state, *vdata, 4);
            }
        }
        Rdna2Detail::Mtbuf { op, vdata, .. } => {
            if mtbuf_storage_op(*op).is_none_or(|b| !b.is_store()) {
                clobber_range(state, *vdata, 4);
            }
        }
        Rdna2Detail::Mimg {
            op,
            dmask,
            d16,
            vdata,
            ..
        } => {
            if let Some(layout) = mimg_addr_layout(*op) {
                if !layout.is_store {
                    let eff = if (*dmask & 0xF) == 0 { 0xF } else { *dmask & 0xF };
                    let comps = if layout.is_gather4 { 4 } else { eff.count_ones() };
                    let cnt = if *d16 { comps.div_ceil(2) } else { comps } as u8;
                    clobber_range(state, *vdata, cnt);
                }
            } else {
                clobber_range(state, *vdata, 5);
            }
        }
        Rdna2Detail::Flat { op, vdst, .. } => {
            if !matches!(*op, 0x18..=0x1F) {
                clobber_range(state, *vdst, 4);
            }
        }
        Rdna2Detail::Ds { op, vdst, .. }
            if matches!(
                *op,
                0x20..=0x30
                    | 0x35..=0x3F
                    | 0x55
                    | 0x76..=0x78
                    | 0xA2..=0xA7
                    | 0xB1..=0xB6
                    | 0xFE..=0xFF
            ) =>
        {
            clobber_range(state, *vdst, 4);
        }
        _ => {}
    }
}

#[inline]
const fn resolve_exp_unpack(lo: PackOrigin, hi: PackOrigin) -> ComprExportUnpack {
    use PackOrigin::*;
    if matches!(lo, Float16) || matches!(hi, Float16) {
        return ComprExportUnpack::Float16;
    }
    match (lo, hi) {
        (Snorm16, Unorm16) | (Unorm16, Snorm16) => ComprExportUnpack::Float16,
        (Snorm16, _) | (_, Snorm16) => ComprExportUnpack::Snorm16,
        (Unorm16, _) | (_, Unorm16) => ComprExportUnpack::Unorm16,
        _ => ComprExportUnpack::Float16,
    }
}

/// Analyze compressed MRT `EXP` instructions in `active` and return each instruction index whose
/// packed VGPR source(s) originate from `v_cvt_pknorm_i16_f32` (`Snorm16`) or
/// `v_cvt_pknorm_u16_f32` (`Unorm16`). Default FP16 exports are omitted from the map.
pub(super) fn analyze_exp_compr_unpack(
    active: &[Rdna2Instruction],
    cfg: &ControlFlowGraph,
) -> BTreeMap<usize, ComprExportUnpack> {
    let has_compr_mrt = active.iter().any(|inst| {
        !inst.truncated
            && matches!(
                inst.detail,
                Rdna2Detail::Exp {
                    target: Rdna2ExportTarget::Mrt(_),
                    compr: true,
                    ..
                }
            )
    });
    if !has_compr_mrt {
        return BTreeMap::new();
    }
    let Some(entry) = cfg.entry() else {
        return BTreeMap::new();
    };

    let num_blocks = cfg.blocks.len();
    let mut block_in: Vec<Option<[PackOrigin; 256]>> = vec![None; num_blocks];
    let mut visits = vec![0u8; num_blocks];
    block_in[entry] = Some([PackOrigin::Unset; 256]);
    let mut worklist: BTreeSet<BlockId> = BTreeSet::from([entry]);

    while let Some(bid) = worklist.pop_first() {
        let Some(block) = cfg.blocks.get(bid) else {
            continue;
        };
        if block.synthetic_exit || visits[bid] >= MAX_BLOCK_VISITS {
            continue;
        }
        visits[bid] += 1;
        let Some(mut state) = block_in[bid] else {
            continue;
        };
        let end = block.instr_range.end.min(active.len());
        for inst in active.iter().take(end).skip(block.instr_range.start) {
            step_inst(&mut state, inst);
        }
        for succ in block.terminator.successors() {
            let Some(slot) = block_in.get_mut(succ) else {
                continue;
            };
            let changed = match slot {
                None => {
                    *slot = Some(state);
                    true
                }
                Some(existing) => {
                    let mut diff = false;
                    for (dst, &src) in existing.iter_mut().zip(state.iter()) {
                        let next = dst.join(src);
                        if next != *dst {
                            *dst = next;
                            diff = true;
                        }
                    }
                    diff
                }
            };
            if changed {
                worklist.insert(succ);
            }
        }
    }

    let mut result = BTreeMap::new();
    for (bid, block) in cfg.blocks.iter().enumerate() {
        if block.synthetic_exit {
            continue;
        }
        let Some(mut state) = block_in[bid] else {
            continue;
        };
        let end = block.instr_range.end.min(active.len());
        for (inst_idx, inst) in active
            .iter()
            .enumerate()
            .take(end)
            .skip(block.instr_range.start)
        {
            if !inst.truncated
                && let Rdna2Detail::Exp {
                    target: Rdna2ExportTarget::Mrt(_),
                    en,
                    compr: true,
                    vsrc,
                    ..
                } = &inst.detail
            {
                let lo = if (*en & 0b0001) != 0 {
                    state[usize::from(vsrc[0])]
                } else {
                    PackOrigin::Unset
                };
                let hi = if (*en & 0b0100) != 0 {
                    state[usize::from(vsrc[1])]
                } else {
                    PackOrigin::Unset
                };
                let unpack = resolve_exp_unpack(lo, hi);
                if unpack != ComprExportUnpack::Float16 {
                    result.insert(inst_idx, unpack);
                }
            }
            step_inst(&mut state, inst);
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::super::tests::{
        assert_naga_wgsl_valid, enc_exp, enc_sopp, enc_vintrp, enc_vop1, enc_vop2, enc_vop3,
        enc_vopc, words_to_bytes,
    };
    use super::super::types::{Rdna2StageOverride, Rdna2TranslateOptions};
    use super::super::wgsl_emit::translate_rdna2_to_wgsl;

    fn translate_ps(words: &[u32]) -> super::super::types::Rdna2WgslOutput {
        let out = translate_rdna2_to_wgsl(
            &words_to_bytes(words),
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Pixel,
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("fragment shader must translate");
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert_naga_wgsl_valid(&out.wgsl);
        out
    }

    #[test]
    fn exp_mrt_compr_after_v_cvt_pknorm_i16_f32_emits_unpack2x16snorm() {
        let mut words = Vec::new();
        words.push(enc_vintrp(0, 2, 0, 0, 0));
        words.push(enc_vintrp(0, 3, 0, 1, 0));
        // v_cvt_pknorm_i16_f32 v4, v2, v3 (VOP3 0x368)
        words.extend_from_slice(&enc_vop3(0x368, 4, 256 + 2, 256 + 3, 0, false, 0, 0, 0));
        // exp mrt0 v4, v4, off, off compr done vm
        words.extend_from_slice(&enc_exp(0, 0x5, true, true, true, [4, 4, 0, 0]));
        words.push(enc_sopp(0x01, 0));

        let out = translate_ps(&words);
        assert!(
            out.wgsl.contains("unpack2x16snorm("),
            "v_cvt_pknorm_i16_f32 -> exp mrt0 compr must emit unpack2x16snorm:\n{}",
            out.wgsl
        );
        assert!(
            !out.wgsl.contains("unpack2x16float("),
            "SNORM16 compressed MRT export must not use unpack2x16float:\n{}",
            out.wgsl
        );
    }

    #[test]
    fn exp_mrt_compr_after_v_cvt_pknorm_u16_f32_emits_unpack2x16unorm() {
        let mut words = Vec::new();
        words.push(enc_vintrp(0, 2, 0, 0, 0));
        words.push(enc_vintrp(0, 3, 0, 1, 0));
        // v_cvt_pknorm_u16_f32 v4, v2, v3 (VOP3 0x369)
        words.extend_from_slice(&enc_vop3(0x369, 4, 256 + 2, 256 + 3, 0, false, 0, 0, 0));
        // v_mov_b32 v5, 0 (zero BA pair compatible with UNORM16)
        words.push(enc_vop1(0x01, 5, 128));
        words.extend_from_slice(&enc_exp(0, 0x5, true, true, true, [4, 5, 0, 0]));
        words.push(enc_sopp(0x01, 0));

        let out = translate_ps(&words);
        assert!(
            out.wgsl.contains("unpack2x16unorm("),
            "v_cvt_pknorm_u16_f32 -> exp mrt0 compr must emit unpack2x16unorm:\n{}",
            out.wgsl
        );
        assert!(
            !out.wgsl.contains("unpack2x16float("),
            "UNORM16 compressed MRT export must not use unpack2x16float:\n{}",
            out.wgsl
        );
    }

    #[test]
    fn exp_mrt_compr_propagates_pknorm_through_mov_cndmask_and_keeps_pkrtz_as_float() {
        let mut words = Vec::new();
        words.push(enc_vintrp(0, 2, 0, 0, 0));
        words.push(enc_vintrp(0, 3, 0, 1, 0));
        // MRT0: v_cvt_pknorm_i16_f32 -> v_mov_b32 -> v_cndmask_b32(0, v6) -> exp mrt0 compr
        words.extend_from_slice(&enc_vop3(0x368, 4, 256 + 2, 256 + 3, 0, false, 0, 0, 0));
        words.push(enc_vop1(0x01, 6, 256 + 4));
        words.push(enc_vopc(0xC2, 128, 2)); // v_cmp_eq_u32 vcc, 0, v2
        words.push(enc_vop2(0x01, 7, 128, 6)); // v_cndmask_b32 v7, 0, v6
        words.extend_from_slice(&enc_exp(0, 0x1, true, false, true, [7, 0, 0, 0]));
        // MRT1: v_cvt_pkrtz_f16_f32 -> exp mrt1 compr (must stay unpack2x16float!)
        words.push(enc_vop2(0x2F, 8, 256 + 2, 3));
        words.extend_from_slice(&enc_exp(1, 0x5, true, true, true, [8, 8, 0, 0]));
        words.push(enc_sopp(0x01, 0));

        let out = translate_ps(&words);
        assert!(
            out.wgsl.contains("unpack2x16snorm("),
            "MRT0 SNORM16 through mov+cndmask must emit unpack2x16snorm:\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains("unpack2x16float("),
            "MRT1 FP16 via v_cvt_pkrtz_f16_f32 must remain unpack2x16float:\n{}",
            out.wgsl
        );
    }

    #[test]
    fn exp_mrt_compr_conflict_between_pknorm_and_pkrtz_stays_unpack2x16float() {
        let mut words = Vec::new();
        words.push(enc_vintrp(0, 2, 0, 0, 0));
        words.push(enc_vintrp(0, 3, 0, 1, 0));
        words.extend_from_slice(&enc_vop3(0x368, 4, 256 + 2, 256 + 3, 0, false, 0, 0, 0));
        words.push(enc_vop2(0x2F, 5, 256 + 2, 3));
        words.extend_from_slice(&enc_exp(0, 0x5, true, true, true, [4, 5, 0, 0]));
        words.push(enc_sopp(0x01, 0));

        let out = translate_ps(&words);
        assert!(
            out.wgsl.contains("unpack2x16float("),
            "conflicting Snorm16 + Float16 pair must conservatively stay unpack2x16float:\n{}",
            out.wgsl
        );
        assert!(
            !out.wgsl.contains("unpack2x16snorm("),
            "conflicting pair must not emit unpack2x16snorm:\n{}",
            out.wgsl
        );
    }
}
