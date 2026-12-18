//! HDR vs SDR 8-bit unorm/sRGB provenance analysis for `image_store` vector data (`vdata`).
//!
//! Extracted from `tsharp_dims.rs` to keep storage-format inference modules cohesive and
//! well within per-file line budgets.

use crate::rdna2::{Rdna2Detail, Rdna2Instruction};

use super::isa_helpers::{checked_vgpr_reg, mimg_addr_layout, smem_load_dword_count};
use super::storage_format_infer::{ScalarClass, classify_vop3_fixed, vop1_is_64_dst};
use super::tsharp_dims::inst_writes_vgpr;

fn sgpr_const_literal_in_block(
    active: &[Rdna2Instruction],
    block_start: usize,
    before_idx: usize,
    sgpr: u8,
) -> Option<u32> {
    for j in (block_start..before_idx).rev() {
        let Some(inst) = active.get(j) else { continue };
        match &inst.detail {
            Rdna2Detail::Sop1 { op: 0x03, sdst, ssrc0, literal } if *sdst == sgpr => {
                return (*ssrc0 == 0xFF).then_some(*literal).flatten();
            }
            Rdna2Detail::Sop1 { sdst, .. }
            | Rdna2Detail::Sop2 { sdst, .. }
            | Rdna2Detail::Sopk { sdst, .. }
                if *sdst == sgpr =>
            {
                return None;
            }
            Rdna2Detail::Smem { op, sdata, .. } => {
                let cnt = smem_load_dword_count(*op).unwrap_or(0);
                if sgpr >= *sdata && sgpr < sdata.saturating_add(cnt) {
                    return None;
                }
            }
            _ => {}
        }
    }
    None
}

/// Inspect the producing instructions of a non-splatted, `d16=false` 3/4-channel `image_store`
/// within `[block_start..inst_idx)` to distinguish unclamped HDR/signed float writes from SDR
/// 8-bit unorm packing (`* (1.0 / 255.0)` or IEC 61966-2-1 linear-to-sRGB encoding).
///
/// Returns `(has_hdr_float, has_sdr_unorm8_scale)`.
pub(super) fn analyze_hdr_float_store_vdata(
    active: &[Rdna2Instruction],
    block_start: usize,
    inst_idx: usize,
    vdata: u8,
    eff_mask: u8,
) -> (bool, bool) {
    const INV_255_BITS: u32 = 0x3B80_8081;
    const SRGB_NEG_0055_BITS: u32 = 0xBD61_47AE;
    let comp_cnt = (eff_mask & 0xF).count_ones().min(4) as usize;
    if comp_cnt == 0 {
        return (false, false);
    }
    let (mut cur_reg, mut done) = ([0u8; 4], [true; 4]);
    for ch in 0..comp_cnt {
        if let Some(r) = checked_vgpr_reg(vdata, ch as u8) {
            cur_reg[ch] = r;
            done[ch] = false;
        }
    }
    let (mut has_hdr, mut has_sdr_unorm8) = (false, false);
    for i in (block_start.max(inst_idx.saturating_sub(48))..inst_idx).rev() {
        if done.iter().all(|&d| d) {
            break;
        }
        let Some(inst) = active.get(i) else { continue };
        match &inst.detail {
            Rdna2Detail::Vop1 { op: 0x01, vdst, src0, literal } => {
                for ch in 0..comp_cnt {
                    if !done[ch] && cur_reg[ch] == *vdst {
                        if (256..=511).contains(src0) && literal.is_none() {
                            cur_reg[ch] = (*src0 - 256) as u8;
                        } else {
                            done[ch] = true;
                        }
                    }
                }
            }
            Rdna2Detail::Vop1 { op, vdst, src0, .. }
                if !matches!(*op, 0x00 | 0x02 | 0x1B | 0x41) =>
            {
                let is_hdr = *src0 != 0xF9 && matches!(*op, 0x25 | 0x27 | 0x2A | 0x2E);
                let hi = vop1_is_64_dst(*op)
                    .then(|| checked_vgpr_reg(*vdst, 1))
                    .flatten();
                for ch in 0..comp_cnt {
                    if !done[ch] && (cur_reg[ch] == *vdst || hi == Some(cur_reg[ch])) {
                        if is_hdr && cur_reg[ch] == *vdst {
                            has_hdr = true;
                        }
                        done[ch] = true;
                    }
                }
            }
            Rdna2Detail::Vop2 { op: 0x01, vdst, src0, literal: None, .. } => {
                // Follow `v_cndmask_b32 vdst, vsrc0, vsrc1, vcc` into `vsrc0` so sRGB piecewise
                // selects (`v_fmaak_f32 ..., -0.055f` -> `v_cndmask_b32`) are recognized as SDR.
                for ch in 0..comp_cnt {
                    if !done[ch] && cur_reg[ch] == *vdst {
                        if (256..=511).contains(src0) {
                            cur_reg[ch] = (*src0 - 256) as u8;
                        } else {
                            done[ch] = true;
                        }
                    }
                }
            }
            Rdna2Detail::Vop2 { op, vdst, src0, literal, .. } => {
                let is_inv255 = matches!(*op, 0x07 | 0x08)
                    && ((*src0 == 0xFF && *literal == Some(INV_255_BITS))
                        || (*src0 <= 105
                            && sgpr_const_literal_in_block(active, block_start, i, *src0 as u8)
                                == Some(INV_255_BITS)));
                let is_srgb = *op == 0x2D && *literal == Some(SRGB_NEG_0055_BITS);
                let is_sdr = is_inv255 || is_srgb;
                let is_hdr = *src0 != 0xF9 && matches!(*op, 0x04 | 0x05 | 0x10 | 0x2B..=0x2D);
                for ch in 0..comp_cnt {
                    if !done[ch] && cur_reg[ch] == *vdst {
                        if is_sdr {
                            has_sdr_unorm8 = true;
                        } else if is_hdr {
                            has_hdr = true;
                        }
                        done[ch] = true;
                    }
                }
            }
            Rdna2Detail::Vop3 { op: 0x300, vdst, src0: 128, src1, literal: None, .. }
                if (256..=510).contains(src1) =>
            {
                let base_src = (*src1 - 256) as u8;
                let hi_dst = checked_vgpr_reg(*vdst, 1);
                for ch in 0..comp_cnt {
                    if !done[ch] {
                        if cur_reg[ch] == *vdst {
                            cur_reg[ch] = base_src;
                        } else if hi_dst == Some(cur_reg[ch]) {
                            cur_reg[ch] = base_src + 1;
                        }
                    }
                }
            }
            Rdna2Detail::Vop3 { op, vdst, src0, src1, clamp, neg, literal, .. }
                if *op > 0xFF && !matches!(*op, 0x182 | 0x360) =>
            {
                if *op == 0x181 {
                    for ch in 0..comp_cnt {
                        if !done[ch] && cur_reg[ch] == *vdst {
                            if !*clamp && *neg != 0 {
                                has_hdr = true;
                                done[ch] = true;
                            } else if !*clamp && (256..=511).contains(src0) && literal.is_none() {
                                cur_reg[ch] = (*src0 - 256) as u8;
                            } else {
                                done[ch] = true;
                            }
                        }
                    }
                    continue;
                }
                let is_sdr = matches!(*op, 0x107 | 0x108)
                    && (((*src0 == 0xFF || *src1 == 0xFF) && *literal == Some(INV_255_BITS))
                        || [*src0, *src1].into_iter().any(|s| {
                            s <= 105
                                && sgpr_const_literal_in_block(active, block_start, i, s as u8)
                                    == Some(INV_255_BITS)
                        }));
                let is_hdr = !*clamp
                    && (matches!(
                        *op,
                        0x104 | 0x105 | 0x110 | 0x12B | 0x14B | 0x154 | 0x1A5 | 0x1A7 | 0x1AA | 0x1AE
                    ) || (*neg != 0 && classify_vop3_fixed(*op, false) == ScalarClass::Float));
                let hi = matches!(
                    *op,
                    0x14C | 0x160 | 0x164 | 0x16E | 0x170 | 0x171 | 0x280 | 0x2FF..=0x301 | 0x367
                )
                .then(|| checked_vgpr_reg(*vdst, 1))
                .flatten();
                for ch in 0..comp_cnt {
                    if !done[ch] && (cur_reg[ch] == *vdst || hi == Some(cur_reg[ch])) {
                        if cur_reg[ch] == *vdst {
                            if is_sdr {
                                has_sdr_unorm8 = true;
                            } else if is_hdr {
                                has_hdr = true;
                            }
                        }
                        done[ch] = true;
                    }
                }
            }
            Rdna2Detail::Vop3P { op, vdst, clamp, .. } => {
                for ch in 0..comp_cnt {
                    if !done[ch] && cur_reg[ch] == *vdst {
                        if !*clamp && *op == 0x20 {
                            has_hdr = true;
                        }
                        done[ch] = true;
                    }
                }
            }
            Rdna2Detail::Mimg { op, .. } if mimg_addr_layout(*op).is_some_and(|l| l.is_store) => {}
            _ => {
                for ch in 0..comp_cnt {
                    if !done[ch] && inst_writes_vgpr(inst, cur_reg[ch]) {
                        done[ch] = true;
                    }
                }
            }
        }
    }
    (has_hdr, has_sdr_unorm8)
}
