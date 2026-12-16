//! Compute workgroup-ID (`TGID.x` / `TGID.y` / `TGID.z`) SGPR auto-seeding (`#2350`, Refs `#663`).
//!
//! On AMD RDNA2 (GFX10.3 / Xbox Series), hardware seeds compute workgroup IDs (`TGID.x/y/z`)
//! immediately after the shader's user-data SGPR block (`s0..s(USER_SGPR-1)`), rather than
//! unconditionally at `s0`. When `Rdna2TranslateOptions::workgroup_id_sgpr_base` is `None`,
//! this module infers the exact `wg_base` by combining:
//! 1. All occupied user-data SGPRs (resolved descriptor tables, 64-bit root descriptors, root
//!    constants, heap indices, and read-before-written SMEM descriptor bases in `s0..s31`).
//! 2. Direct global-thread-ID pattern detection (`(sN << shift) + v0`, `(sN << shift) | v0`,
//!    `(sN * K) + v0` via `v_lshl_add_u32`, `v_lshl_or_b32`, `v_mad_u32_u24`, `s_lshl_b32`,
//!    `s_mul_i32`, etc.), which cleanly pinpoints `TGID.x` even when unreflected 1-dword root
//!    constants sit between the last descriptor user SGPR and `TGID.x`.
//! 3. Clean fallback to `max_occupied_user_sgpr + 1` (or `0` when no user SGPRs are present,
//!    preserving full backwards compatibility with standalone synthetic compute shaders).

use std::collections::{BTreeMap, BTreeSet};

use crate::rdna2::{Rdna2Detail, Rdna2Instruction};

use super::isa_helpers::{
    CbvKey, ResourceKey, StorageDispatch, checked_descriptor_sgpr, checked_sgpr_reg,
    checked_vgpr_reg, mimg_addr_layout, mtbuf_load_components, mubuf_load_components,
    smem_load_dword_count,
};
use super::origin_lattice::{DescriptorAnalysis, sop1_reads_pair, sop1_writes_pair};
use super::types::{CbvRefSource, WgslBindingSource};
use crate::rdna2::{sop2_src_pair_widths, sopc_src_pair_widths};
use crate::rdna2_cfg::classify_exec_mask_op;

const MAX_USER_DATA_TGID_SGPR: u8 = 31;

#[inline]
fn mark_sgpr_if_user(reg: u32, occupied: &mut u32) {
    if reg <= u32::from(MAX_USER_DATA_TGID_SGPR) {
        *occupied |= 1u32 << reg;
    }
}

#[inline]
const fn user_mask_contains(mask: u32, reg: u8) -> bool {
    reg <= MAX_USER_DATA_TGID_SGPR && (mask & (1u32 << reg)) != 0
}

fn record_cbv_ref_user_sgprs(
    cbv: CbvRefSource,
    smem_rbw_mask: u32,
    occupied: &mut u32,
    include_speculative_indices: bool,
) {
    match cbv {
        CbvRefSource::Table { user_sgpr, .. } => {
            mark_sgpr_if_user(user_sgpr, occupied);
            if let Some(hi) = u8::try_from(user_sgpr).ok().and_then(|u| u.checked_add(1))
                && user_mask_contains(smem_rbw_mask, hi)
            {
                mark_sgpr_if_user(u32::from(hi), occupied);
            }
        }
        CbvRefSource::RootDescriptor { user_sgpr } => {
            mark_sgpr_if_user(user_sgpr, occupied);
            mark_sgpr_if_user(user_sgpr.saturating_add(1), occupied);
            for extra in 2u32..4 {
                if let Some(r) = user_sgpr
                    .checked_add(extra)
                    .and_then(|v| u8::try_from(v).ok())
                    && user_mask_contains(smem_rbw_mask, r)
                {
                    mark_sgpr_if_user(u32::from(r), occupied);
                }
            }
        }
        CbvRefSource::RootConstants { user_sgpr } => {
            if include_speculative_indices {
                mark_sgpr_if_user(user_sgpr, occupied);
            }
        }
    }
}

fn record_binding_source_user_sgprs(
    src: WgslBindingSource,
    smem_rbw_mask: u32,
    occupied: &mut u32,
    include_speculative_indices: bool,
) {
    match src {
        WgslBindingSource::Table { user_sgpr, .. } => {
            mark_sgpr_if_user(user_sgpr, occupied);
            if let Some(hi) = u8::try_from(user_sgpr).ok().and_then(|u| u.checked_add(1))
                && user_mask_contains(smem_rbw_mask, hi)
            {
                mark_sgpr_if_user(u32::from(hi), occupied);
            }
        }
        WgslBindingSource::RootDescriptor {
            user_sgpr,
            table_byte_offset,
        } => {
            mark_sgpr_if_user(user_sgpr, occupied);
            if table_byte_offset.is_some() {
                if let Some(hi) = u8::try_from(user_sgpr).ok().and_then(|u| u.checked_add(1))
                    && user_mask_contains(smem_rbw_mask, hi)
                {
                    mark_sgpr_if_user(u32::from(hi), occupied);
                }
            } else {
                // 64-bit GPU VA root descriptor occupies a 2-SGPR pair (or 4-SGPR inline V#).
                mark_sgpr_if_user(user_sgpr.saturating_add(1), occupied);
                for extra in 2u32..4 {
                    if let Some(r) = user_sgpr
                        .checked_add(extra)
                        .and_then(|v| u8::try_from(v).ok())
                        && user_mask_contains(smem_rbw_mask, r)
                    {
                        mark_sgpr_if_user(u32::from(r), occupied);
                    }
                }
            }
        }
        WgslBindingSource::RootConstants { user_sgpr } => {
            if include_speculative_indices {
                mark_sgpr_if_user(user_sgpr, occupied);
            }
        }
        WgslBindingSource::SamplerHeap {
            base_user_sgpr,
            index_user_sgpr,
            ..
        }
        | WgslBindingSource::ResourceHeap {
            base_user_sgpr,
            index_user_sgpr,
            ..
        } => {
            mark_sgpr_if_user(base_user_sgpr, occupied);
            if let Some(hi) = u8::try_from(base_user_sgpr)
                .ok()
                .and_then(|u| u.checked_add(1))
                && user_mask_contains(smem_rbw_mask, hi)
            {
                mark_sgpr_if_user(u32::from(hi), occupied);
            }
            if include_speculative_indices {
                mark_sgpr_if_user(index_user_sgpr, occupied);
            }
        }
        WgslBindingSource::CbvIndexedResourceHeap(h)
        | WgslBindingSource::CbvIndexedSamplerHeap(h) => {
            record_cbv_ref_user_sgprs(h.cbv, smem_rbw_mask, occupied, include_speculative_indices);
            if include_speculative_indices
                && let Some(idx_off) = h.index_offset
            {
                mark_sgpr_if_user(idx_off.user_sgpr, occupied);
            }
        }
        WgslBindingSource::Cbv2IndexedResourceHeap {
            heap: h,
            cbv_index_offset,
            ..
        }
        | WgslBindingSource::Cbv2IndexedSamplerHeap {
            heap: h,
            cbv_index_offset,
            ..
        } => {
            record_cbv_ref_user_sgprs(h.cbv, smem_rbw_mask, occupied, include_speculative_indices);
            record_cbv_ref_user_sgprs(
                cbv_index_offset.cbv,
                smem_rbw_mask,
                occupied,
                include_speculative_indices,
            );
            if include_speculative_indices
                && let Some(idx_off) = cbv_index_offset.index_offset
            {
                mark_sgpr_if_user(idx_off.user_sgpr, occupied);
            }
        }
        WgslBindingSource::LaneIndexedResourceHeap(h)
        | WgslBindingSource::LaneIndexedSamplerHeap(h) => {
            if let Some(wb) = h.window_base {
                record_cbv_ref_user_sgprs(
                    wb.cbv,
                    smem_rbw_mask,
                    occupied,
                    include_speculative_indices,
                );
                if include_speculative_indices
                    && let Some(idx_off) = wb.index_offset
                {
                    mark_sgpr_if_user(idx_off.user_sgpr, occupied);
                }
            }
        }
        WgslBindingSource::LaneIndexedResourceHeapWithCbvOffset {
            heap: h,
            cbv_index_offset,
            ..
        }
        | WgslBindingSource::LaneIndexedSamplerHeapWithCbvOffset {
            heap: h,
            cbv_index_offset,
            ..
        } => {
            if let Some(wb) = h.window_base {
                record_cbv_ref_user_sgprs(
                    wb.cbv,
                    smem_rbw_mask,
                    occupied,
                    include_speculative_indices,
                );
            }
            record_cbv_ref_user_sgprs(
                cbv_index_offset.cbv,
                smem_rbw_mask,
                occupied,
                include_speculative_indices,
            );
            if include_speculative_indices
                && let Some(idx_off) = cbv_index_offset.index_offset
            {
                mark_sgpr_if_user(idx_off.user_sgpr, occupied);
            }
        }
        WgslBindingSource::StaticSampler { .. }
        | WgslBindingSource::InlineSampler { .. }
        | WgslBindingSource::RoPack
        | WgslBindingSource::StSpill
        | WgslBindingSource::CubeArrayLut | WgslBindingSource::SbufStrideTable | WgslBindingSource::TexBankLut(_) | WgslBindingSource::TexBankSlot { .. }
        | WgslBindingSource::IndexChain(_)
        | WgslBindingSource::DynHeap(_) => {}
    }
}

#[inline]
fn decode_small_const_u32(src: u16, literal: Option<u32>) -> Option<u32> {
    match src {
        128..=192 => Some(u32::from(src - 128)),
        255 => literal,
        _ => None,
    }
}

#[inline]
fn is_tgid_shift_const(val: u32) -> bool {
    (1..=10).contains(&val)
}

#[inline]
fn is_tgid_mul_const(val: u32) -> bool {
    (2..=1024).contains(&val)
}

/// Bitmask used by RDNA2 (`COMPUTE_PGM_RSRC2.TG_SIZE_EN`) to extract `wave_id_in_tg * 64`
/// from the hardware-seeded `TG_SIZE` SGPR (`bits [11:6]`) before `v_mbcnt_lo_u32_b32`.
const TG_SIZE_WAVE_ID_MASK: u32 = 0x0000_0FC0;

#[inline]
fn is_all_ones_src(src: u16, literal: Option<u32>) -> bool {
    src == 193 || (src == 255 && literal == Some(u32::MAX))
}

/// Detect the hardware-seeded RDNA2 compute `TG_SIZE` SGPR (`COMPUTE_PGM_RSRC2.TG_SIZE_EN = 1`),
/// which hardware places immediately after the enabled `TGID` SGPRs and encodes
/// `(wave_id_in_tg << 6)` in bits `[11:6]` (`0x0FC0`), consumed by `v_mbcnt_lo_u32_b32 vdst, -1, sX`
/// to reconstruct `SV_GroupIndex` (`#663`, `#2419`).
pub(super) fn detect_compute_tg_size_sgpr(
    active: &[Rdna2Instruction],
    occupied_user_mask: u32,
) -> Option<u8> {
    let mut sgpr_entry_origin: [Option<u8>; 106] = [None; 106];
    for r in 0..=MAX_USER_DATA_TGID_SGPR {
        if !user_mask_contains(occupied_user_mask, r) {
            sgpr_entry_origin[usize::from(r)] = Some(r);
        }
    }
    let mut sgpr_tg_size_masked: [Option<u8>; 106] = [None; 106];

    for inst in active {
        if inst.truncated {
            continue;
        }
        match &inst.detail {
            Rdna2Detail::Sop1 {
                op, sdst, ssrc0, ..
            } => {
                if *sdst <= 105 {
                    let dst = usize::from(*sdst);
                    if *op == 0x03 && *ssrc0 <= 105 {
                        let src = usize::from(*ssrc0);
                        sgpr_entry_origin[dst] = sgpr_entry_origin[src];
                        sgpr_tg_size_masked[dst] = sgpr_tg_size_masked[src];
                    } else if !matches!(*op, 0x20 | 0x22) {
                        sgpr_entry_origin[dst] = None;
                        sgpr_tg_size_masked[dst] = None;
                    }
                }
            }
            Rdna2Detail::Sopk { op, sdst, .. } => {
                if *sdst <= 105 && !matches!(*op, 0x03..=0x0E | 0x12 | 0x13 | 0x17..=0x1A) {
                    let dst = usize::from(*sdst);
                    sgpr_entry_origin[dst] = None;
                    sgpr_tg_size_masked[dst] = None;
                }
            }
            Rdna2Detail::Sop2 {
                op,
                sdst,
                ssrc0,
                ssrc1,
                literal,
            } => {
                if *sdst <= 105 {
                    let dst = usize::from(*sdst);
                    let mut next_masked = None;
                    if *op == 0x0E {
                        // s_and_b32 sdst, sEntry, 0x00000fc0
                        if *ssrc0 <= 105
                            && decode_small_const_u32(u16::from(*ssrc1), *literal)
                                == Some(TG_SIZE_WAVE_ID_MASK)
                        {
                            next_masked = sgpr_entry_origin[usize::from(*ssrc0)];
                        } else if *ssrc1 <= 105
                            && decode_small_const_u32(u16::from(*ssrc0), *literal)
                                == Some(TG_SIZE_WAVE_ID_MASK)
                        {
                            next_masked = sgpr_entry_origin[usize::from(*ssrc1)];
                        }
                    }
                    sgpr_entry_origin[dst] = None;
                    sgpr_tg_size_masked[dst] = next_masked;
                }
            }
            Rdna2Detail::Smem { op, sdata, .. } => {
                if let Some(count) = smem_load_dword_count(*op) {
                    for k in 0..count {
                        if let Some(r) = checked_sgpr_reg(*sdata, k) {
                            sgpr_entry_origin[usize::from(r)] = None;
                            sgpr_tg_size_masked[usize::from(r)] = None;
                        }
                    }
                }
            }
            Rdna2Detail::Vop1 { op, vdst, .. } if *op == 0x02 => {
                let sd = *vdst & 0x7F;
                if sd <= 105 {
                    sgpr_entry_origin[usize::from(sd)] = None;
                    sgpr_tg_size_masked[usize::from(sd)] = None;
                }
            }
            Rdna2Detail::Vop3 {
                op,
                vdst,
                src0,
                src1,
                literal,
                ..
            } => {
                if *op == 0x365
                    && is_all_ones_src(*src0, *literal)
                    && *src1 <= 105
                    && let Some(tg_size_reg) = sgpr_tg_size_masked[usize::from(*src1)]
                {
                    return Some(tg_size_reg);
                }
                if matches!(*op, 0x182 | 0x360) {
                    let sd = *vdst & 0x7F;
                    if sd <= 105 {
                        sgpr_entry_origin[usize::from(sd)] = None;
                        sgpr_tg_size_masked[usize::from(sd)] = None;
                    }
                }
            }
            _ => {}
        }
    }
    None
}

/// Detect an entry-live SGPR `sN` (`N <= 31`, read-before-written, not an occupied descriptor
/// user SGPR) used in a compute global-thread-ID expression combining scaled `sN` with `local_id.x`
/// (`v0`), such as:
/// - Tier 1 (direct): `(sN << shift) + v0`, `(sN << shift) | v0`, `(sN * K) + v0`, masked sub-tile
///   expressions like `((sN << 3) & 8) + v0`, or swizzled sub-tile `((sN & 3) << 3) + (tile_x + v0)`.
/// - Tier 2 (indirect tile-table / swizzled local-ID fallback, only used when Tier 1 finds no
///   direct match): per-workgroup tile buffer lookup indexed by `sN` (`buffer_load_format_x` or
///   `s_buffer_load_dword*` with `soffset = sN << shift`) whose loaded tile coordinate is scaled
///   and combined with `local_id` (`v0` / `v1` / `v_mbcnt` `SV_GroupIndex`), or scaled `sN`
///   combined with Morton-unswizzled `local_id`.
fn detect_compute_tgid_x_sgpr(
    active: &[Rdna2Instruction],
    read_before_write_sgprs: &BTreeSet<u8>,
    occupied_user_mask: u32,
    tg_size_sgpr: Option<u8>,
) -> Option<u8> {
    let mut sgpr_entry_origin: [Option<u8>; 106] = [None; 106];
    for &r in read_before_write_sgprs {
        if r <= MAX_USER_DATA_TGID_SGPR
            && !user_mask_contains(occupied_user_mask, r)
            && tg_size_sgpr != Some(r)
        {
            sgpr_entry_origin[usize::from(r)] = Some(r);
        }
    }
    let mut sgpr_scaled_from: [Option<u8>; 106] = [None; 106];
    let mut vgpr_entry_origin: [Option<u8>; 256] = [None; 256];
    let mut vgpr_scaled_from: [Option<u8>; 256] = [None; 256];
    let mut vgpr_is_v0: [bool; 256] = [false; 256];
    vgpr_is_v0[0] = true;

    // Tier 2 state: indirect workgroup tile-table lookups (`buf[TGID.x]`) and swizzled local IDs.
    let mut sgpr_tile_from: [Option<u8>; 106] = [None; 106];
    let mut sgpr_tile_scaled_from: [Option<u8>; 106] = [None; 106];
    let mut vgpr_tile_from: [Option<u8>; 256] = [None; 256];
    let mut vgpr_has_local_id: [bool; 256] = [false; 256];
    vgpr_has_local_id[0] = true;
    vgpr_has_local_id[1] = true;
    let mut tier2_candidate: Option<u8> = None;

    let resolve_sgpr = |src: u16, arr: &[Option<u8>; 106]| -> Option<u8> {
        if src <= 105 {
            arr[usize::from(src)]
        } else {
            None
        }
    };
    let resolve_vgpr = |src: u16, arr: &[Option<u8>; 256]| -> Option<u8> {
        if (256..=511).contains(&src) {
            arr[usize::from(src - 256)]
        } else {
            None
        }
    };
    let resolve_both =
        |src: u16, s_arr: &[Option<u8>; 106], v_arr: &[Option<u8>; 256]| -> Option<u8> {
            if src <= 105 {
                s_arr[usize::from(src)]
            } else if (256..=511).contains(&src) {
                v_arr[usize::from(src - 256)]
            } else {
                None
            }
        };
    let is_vgpr_flag = |src: u16, flags: &[bool; 256]| -> bool {
        (256..=511).contains(&src) && flags[usize::from(src - 256)]
    };

    for inst in active {
        if inst.truncated {
            continue;
        }
        match &inst.detail {
            Rdna2Detail::Sop1 {
                op, sdst, ssrc0, ..
            } => {
                if *sdst <= 105 {
                    let dst = usize::from(*sdst);
                    if *op == 0x03 && *ssrc0 <= 105 {
                        // s_mov_b32
                        let src = usize::from(*ssrc0);
                        sgpr_entry_origin[dst] = sgpr_entry_origin[src];
                        sgpr_scaled_from[dst] = sgpr_scaled_from[src];
                        sgpr_tile_from[dst] = sgpr_tile_from[src];
                        sgpr_tile_scaled_from[dst] = sgpr_tile_scaled_from[src];
                    } else if !matches!(*op, 0x20 | 0x22) {
                        sgpr_entry_origin[dst] = None;
                        sgpr_scaled_from[dst] = None;
                        sgpr_tile_from[dst] = None;
                        sgpr_tile_scaled_from[dst] = None;
                    }
                }
            }
            Rdna2Detail::Sopk {
                op, sdst, simm16, ..
            } => {
                if *sdst <= 105 && !matches!(*op, 0x03..=0x0E | 0x12 | 0x13 | 0x17..=0x1A) {
                    let dst = usize::from(*sdst);
                    let imm = i32::from(*simm16 as i16);
                    if *op == 0x10 && imm > 0 && is_tgid_mul_const(imm as u32) {
                        // s_mulk_i32 sdst, K
                        sgpr_scaled_from[dst] = sgpr_entry_origin[dst];
                        sgpr_tile_scaled_from[dst] = sgpr_tile_from[dst];
                        sgpr_entry_origin[dst] = None;
                        sgpr_tile_from[dst] = None;
                    } else {
                        sgpr_entry_origin[dst] = None;
                        sgpr_scaled_from[dst] = None;
                        sgpr_tile_from[dst] = None;
                        sgpr_tile_scaled_from[dst] = None;
                    }
                }
            }
            Rdna2Detail::Sop2 {
                op,
                sdst,
                ssrc0,
                ssrc1,
                literal,
            } => {
                if *sdst <= 105 {
                    let dst = usize::from(*sdst);
                    let s0 = u16::from(*ssrc0);
                    let s1 = u16::from(*ssrc1);
                    let e0 = resolve_sgpr(s0, &sgpr_entry_origin);
                    let e1 = resolve_sgpr(s1, &sgpr_entry_origin);
                    let sc0 = resolve_sgpr(s0, &sgpr_scaled_from);
                    let sc1 = resolve_sgpr(s1, &sgpr_scaled_from);
                    let t0 = resolve_sgpr(s0, &sgpr_tile_from);
                    let t1 = resolve_sgpr(s1, &sgpr_tile_from);
                    let ts0 = resolve_sgpr(s0, &sgpr_tile_scaled_from);
                    let ts1 = resolve_sgpr(s1, &sgpr_tile_scaled_from);
                    let c0 = decode_small_const_u32(s0, *literal);
                    let c1 = decode_small_const_u32(s1, *literal);

                    let mut next_entry = None;
                    let mut next_scaled = None;
                    let mut next_tile = None;
                    let mut next_tile_scaled = None;

                    match *op {
                        0x1E => {
                            // s_lshl_b32 sdst, ssrc0, shift
                            if let Some(sh) = c1
                                && is_tgid_shift_const(sh)
                            {
                                next_scaled = e0;
                                next_tile_scaled = t0;
                            }
                        }
                        0x20 => {
                            // s_lshr_b32 sdst, ssrc0, shift_or_scc
                            if c1.is_some_and(is_tgid_shift_const) || s1 == 253 {
                                next_entry = e0;
                                next_tile = t0;
                            }
                        }
                        0x0E => {
                            // s_and_b32 sdst, ssrc0, ssrc1
                            let is_tg_size_mask = c0 == Some(TG_SIZE_WAVE_ID_MASK)
                                || c1 == Some(TG_SIZE_WAVE_ID_MASK);
                            if !is_tg_size_mask {
                                if sc0.is_some() && c1.is_some_and(|m| m != 0) {
                                    next_scaled = sc0;
                                } else if sc1.is_some() && c0.is_some_and(|m| m != 0) {
                                    next_scaled = sc1;
                                } else if e0.is_some() && (e1.is_none() || e1 == e0) {
                                    next_entry = e0;
                                } else if e1.is_some() && e0.is_none() {
                                    next_entry = e1;
                                }
                                if ts0.is_some() && c1.is_some_and(|m| m != 0) {
                                    next_tile_scaled = ts0;
                                } else if ts1.is_some() && c0.is_some_and(|m| m != 0) {
                                    next_tile_scaled = ts1;
                                } else if t0.is_some() && (t1.is_none() || t1 == t0) {
                                    next_tile = t0;
                                } else if t1.is_some() && t0.is_none() {
                                    next_tile = t1;
                                }
                            }
                        }
                        0x0A => {
                            // s_cselect_b32 sdst, ssrc0, ssrc1
                            if e0.is_some() && (e0 == e1 || s1 == 128) {
                                next_entry = e0;
                            } else if e1.is_some() && s0 == 128 {
                                next_entry = e1;
                            }
                            if t0.is_some() && (t0 == t1 || s1 == 128) {
                                next_tile = t0;
                            } else if t1.is_some() && s0 == 128 {
                                next_tile = t1;
                            }
                        }
                        0x26 => {
                            // s_mul_i32 sdst, ssrc0, ssrc1
                            if let Some(k) = c1
                                && is_tgid_mul_const(k)
                            {
                                next_scaled = e0;
                                next_tile_scaled = t0;
                            } else if let Some(k) = c0
                                && is_tgid_mul_const(k)
                            {
                                next_scaled = e1;
                                next_tile_scaled = t1;
                            } else if t0.is_some() && (t1.is_none() || t1 == t0) {
                                next_tile = t0;
                            } else if t1.is_some() && t0.is_none() {
                                next_tile = t1;
                            }
                        }
                        0x35 => {
                            // s_mul_hi_u32 (used in tile_idx / grid_width reciprocal divmod)
                            if t0.is_some() && (t1.is_none() || t1 == t0) {
                                next_tile = t0;
                            } else if t1.is_some() && t0.is_none() {
                                next_tile = t1;
                            }
                        }
                        0x00..=0x03 => {
                            // s_add_u32 / s_sub_u32 / s_add_i32 / s_sub_i32 (divmod remainder or tile offset)
                            if ts0.is_some() && ts1.is_none() {
                                next_tile_scaled = ts0;
                            } else if ts1.is_some() && ts0.is_none() {
                                next_tile_scaled = ts1;
                            } else if t0.is_some() && (t1.is_none() || t1 == t0) {
                                next_tile = t0;
                            } else if t1.is_some() && t0.is_none() {
                                next_tile = t1;
                            }
                        }
                        _ => {}
                    }
                    sgpr_entry_origin[dst] = next_entry;
                    sgpr_scaled_from[dst] = next_scaled;
                    sgpr_tile_from[dst] = next_tile;
                    sgpr_tile_scaled_from[dst] = next_tile_scaled;
                }
            }
            Rdna2Detail::Smem {
                op, sdata, soffset, ..
            } => {
                if let Some(count) = smem_load_dword_count(*op) {
                    let loaded_tile_from = if *soffset != 0x7D {
                        let off = u16::from(*soffset);
                        resolve_sgpr(off, &sgpr_scaled_from)
                            .or_else(|| resolve_sgpr(off, &sgpr_entry_origin))
                    } else {
                        None
                    };
                    for k in 0..count {
                        if let Some(r) = checked_sgpr_reg(*sdata, k) {
                            let idx = usize::from(r);
                            sgpr_entry_origin[idx] = None;
                            sgpr_scaled_from[idx] = None;
                            sgpr_tile_from[idx] = loaded_tile_from;
                            sgpr_tile_scaled_from[idx] = None;
                        }
                    }
                }
            }
            Rdna2Detail::Mubuf {
                op,
                idxen,
                offen,
                vaddr,
                vdata,
                ..
            } => {
                if let Some(comps) = mubuf_load_components(*op) {
                    let loaded_tile_from = if *idxen || *offen {
                        vgpr_entry_origin[usize::from(*vaddr)]
                            .or_else(|| vgpr_scaled_from[usize::from(*vaddr)])
                    } else {
                        None
                    };
                    for d in 0..comps {
                        if let Some(v) = checked_vgpr_reg(*vdata, d) {
                            let idx = usize::from(v);
                            vgpr_entry_origin[idx] = None;
                            vgpr_scaled_from[idx] = None;
                            vgpr_is_v0[idx] = false;
                            vgpr_tile_from[idx] = loaded_tile_from;
                            vgpr_has_local_id[idx] = false;
                        }
                    }
                }
            }
            Rdna2Detail::Mtbuf {
                op,
                idxen,
                offen,
                vaddr,
                vdata,
                ..
            } => {
                if let Some(comps) = mtbuf_load_components(*op) {
                    let loaded_tile_from = if *idxen || *offen {
                        vgpr_entry_origin[usize::from(*vaddr)]
                            .or_else(|| vgpr_scaled_from[usize::from(*vaddr)])
                    } else {
                        None
                    };
                    for d in 0..comps {
                        if let Some(v) = checked_vgpr_reg(*vdata, d) {
                            let idx = usize::from(v);
                            vgpr_entry_origin[idx] = None;
                            vgpr_scaled_from[idx] = None;
                            vgpr_is_v0[idx] = false;
                            vgpr_tile_from[idx] = loaded_tile_from;
                            vgpr_has_local_id[idx] = false;
                        }
                    }
                }
            }
            Rdna2Detail::Vop1 { op, vdst, src0, .. } => {
                if *op == 0x01 {
                    // v_mov_b32
                    let dst = usize::from(*vdst);
                    vgpr_is_v0[dst] = is_vgpr_flag(*src0, &vgpr_is_v0);
                    vgpr_has_local_id[dst] = is_vgpr_flag(*src0, &vgpr_has_local_id);
                    vgpr_entry_origin[dst] =
                        resolve_both(*src0, &sgpr_entry_origin, &vgpr_entry_origin);
                    vgpr_scaled_from[dst] =
                        resolve_both(*src0, &sgpr_scaled_from, &vgpr_scaled_from);
                    vgpr_tile_from[dst] = resolve_both(*src0, &sgpr_tile_from, &vgpr_tile_from);
                } else if *op == 0x02 {
                    // v_readfirstlane_b32 sdst, vsrc0
                    let sd = *vdst & 0x7F;
                    if sd <= 105 {
                        let dst = usize::from(sd);
                        sgpr_entry_origin[dst] = None;
                        sgpr_scaled_from[dst] = None;
                        sgpr_tile_from[dst] = resolve_vgpr(*src0, &vgpr_tile_from);
                        sgpr_tile_scaled_from[dst] = None;
                    }
                } else if !matches!(*op, 0x00 | 0x1B | 0x41) {
                    let dst = usize::from(*vdst);
                    vgpr_is_v0[dst] = false;
                    vgpr_has_local_id[dst] = false;
                    vgpr_entry_origin[dst] = None;
                    vgpr_scaled_from[dst] = None;
                    vgpr_tile_from[dst] = None;
                }
            }
            Rdna2Detail::Vop2 {
                op,
                vdst,
                vsrc1,
                src0,
                literal,
            } => {
                let s1 = 256 + u16::from(*vsrc1);
                let dst = usize::from(*vdst);
                let mut next_scaled = None;
                let mut next_is_v0 = false;
                let mut next_has_local = false;
                match *op {
                    0x25 | 0x1C => {
                        // v_add_nc_u32 (0x25) / v_or_b32 (0x1C): scaled_tgid + local_id.x
                        if let Some(tgid) =
                            resolve_both(*src0, &sgpr_scaled_from, &vgpr_scaled_from)
                            && is_vgpr_flag(s1, &vgpr_is_v0)
                        {
                            return Some(tgid);
                        }
                        if let Some(tgid) = resolve_both(s1, &sgpr_scaled_from, &vgpr_scaled_from)
                            && is_vgpr_flag(*src0, &vgpr_is_v0)
                        {
                            return Some(tgid);
                        }
                        // Tier 2: scaled indirect tile-table coord + local_id (e.g. v_mbcnt).
                        if tier2_candidate.is_none() {
                            if let Some(tgid) = resolve_sgpr(*src0, &sgpr_tile_scaled_from)
                                && is_vgpr_flag(s1, &vgpr_has_local_id)
                            {
                                tier2_candidate = Some(tgid);
                            } else if let Some(tgid) = resolve_sgpr(s1, &sgpr_tile_scaled_from)
                                && is_vgpr_flag(*src0, &vgpr_has_local_id)
                            {
                                tier2_candidate = Some(tgid);
                            }
                        }
                        // Preserve `local_id.x` through `v_add_nc_u32 vdst, tile_base, v0`
                        // (e.g. `v_add_nc_u32 v3, sdwa, v0` before `v_lshl_add_u32 v4, s20, 3, v3`).
                        if *op == 0x25
                            && ((is_vgpr_flag(s1, &vgpr_is_v0)
                                && resolve_sgpr(*src0, &sgpr_entry_origin).is_none())
                                || (is_vgpr_flag(*src0, &vgpr_is_v0)
                                    && resolve_sgpr(s1, &sgpr_entry_origin).is_none()))
                        {
                            next_is_v0 = true;
                        }
                        if is_vgpr_flag(*src0, &vgpr_has_local_id)
                            || is_vgpr_flag(s1, &vgpr_has_local_id)
                        {
                            next_has_local = true;
                        }
                    }
                    0x1A => {
                        // v_lshlrev_b32 vdst, shift, sN
                        if let (Some(sh), Some(base)) = (
                            decode_small_const_u32(*src0, *literal),
                            resolve_sgpr(s1, &sgpr_entry_origin),
                        ) && is_tgid_shift_const(sh)
                        {
                            next_scaled = Some(base);
                        }
                        next_has_local = is_vgpr_flag(s1, &vgpr_has_local_id);
                    }
                    0x09 | 0x0B => {
                        // v_mul_i32_i24 / v_mul_u32_u24
                        if let (Some(base), Some(k)) = (
                            resolve_sgpr(*src0, &sgpr_entry_origin),
                            decode_small_const_u32(s1, *literal),
                        ) && is_tgid_mul_const(k)
                        {
                            next_scaled = Some(base);
                        }
                    }
                    0x1B => {
                        // v_and_b32 vdst, mask, v0 (e.g. `v0 & 0x3ff` extracting local_id.x from packed v0)
                        if decode_small_const_u32(*src0, *literal).is_some()
                            && is_vgpr_flag(s1, &vgpr_is_v0)
                        {
                            next_is_v0 = true;
                        }
                        next_has_local = is_vgpr_flag(s1, &vgpr_has_local_id);
                    }
                    0x12 | 0x16 | 0x26 => {
                        // v_max_i32 / v_lshrrev_b32 / v_sub_nc_u32 (local-id divmod & unswizzle)
                        next_has_local = is_vgpr_flag(*src0, &vgpr_has_local_id)
                            || is_vgpr_flag(s1, &vgpr_has_local_id);
                    }
                    _ => {}
                }
                vgpr_is_v0[dst] = next_is_v0;
                vgpr_has_local_id[dst] = next_has_local;
                vgpr_entry_origin[dst] = None;
                vgpr_scaled_from[dst] = next_scaled;
                vgpr_tile_from[dst] = None;
            }
            Rdna2Detail::Vop3 {
                op,
                vdst,
                src0,
                src1,
                src2,
                literal,
                ..
            } => {
                match *op {
                    0x346 | 0x36F => {
                        // v_lshl_add_u32 (0x346) / v_lshl_or_b32 (0x36F): (src0 << src1) +/| src2
                        if let (Some(base), Some(sh)) = (
                            resolve_sgpr(*src0, &sgpr_entry_origin),
                            decode_small_const_u32(*src1, *literal),
                        ) && is_tgid_shift_const(sh)
                            && is_vgpr_flag(*src2, &vgpr_is_v0)
                        {
                            return Some(base);
                        }
                        // Tier 2: (indirect_tile << shift) + v0  OR  (local_id_derived << shift) + scaled_tgid
                        if tier2_candidate.is_none() {
                            if let (Some(base), Some(sh)) = (
                                resolve_sgpr(*src0, &sgpr_tile_from),
                                decode_small_const_u32(*src1, *literal),
                            ) && is_tgid_shift_const(sh)
                                && is_vgpr_flag(*src2, &vgpr_has_local_id)
                            {
                                tier2_candidate = Some(base);
                            } else if *op == 0x346
                                && is_vgpr_flag(*src0, &vgpr_has_local_id)
                                && decode_small_const_u32(*src1, *literal)
                                    .is_some_and(is_tgid_shift_const)
                                && let Some(base) = resolve_sgpr(*src2, &sgpr_scaled_from)
                            {
                                tier2_candidate = Some(base);
                            }
                        }
                        let dst = usize::from(*vdst);
                        vgpr_is_v0[dst] = false;
                        vgpr_has_local_id[dst] = is_vgpr_flag(*src0, &vgpr_has_local_id)
                            || is_vgpr_flag(*src2, &vgpr_has_local_id);
                        vgpr_entry_origin[dst] = None;
                        vgpr_scaled_from[dst] = None;
                        vgpr_tile_from[dst] = None;
                        continue;
                    }
                    0x142 | 0x143 | 0x340 => {
                        // v_mad_i32_i24 (0x142) / v_mad_u32_u24 (0x143) / v_mad_u16 (0x340)
                        if is_vgpr_flag(*src2, &vgpr_is_v0) {
                            if let (Some(base), Some(k)) = (
                                resolve_sgpr(*src0, &sgpr_entry_origin),
                                decode_small_const_u32(*src1, *literal),
                            ) && is_tgid_mul_const(k)
                            {
                                return Some(base);
                            }
                            if let (Some(base), Some(k)) = (
                                resolve_sgpr(*src1, &sgpr_entry_origin),
                                decode_small_const_u32(*src0, *literal),
                            ) && is_tgid_mul_const(k)
                            {
                                return Some(base);
                            }
                        }
                    }
                    0x125 | 0x11C | 0x30F => {
                        // VOP3-promoted v_add_nc_u32 / v_or_b32 / v_add_co_u32
                        if let Some(tgid) =
                            resolve_both(*src0, &sgpr_scaled_from, &vgpr_scaled_from)
                            && is_vgpr_flag(*src1, &vgpr_is_v0)
                        {
                            return Some(tgid);
                        }
                        if let Some(tgid) =
                            resolve_both(*src1, &sgpr_scaled_from, &vgpr_scaled_from)
                            && is_vgpr_flag(*src0, &vgpr_is_v0)
                        {
                            return Some(tgid);
                        }
                        if tier2_candidate.is_none() {
                            if let Some(tgid) = resolve_sgpr(*src0, &sgpr_tile_scaled_from)
                                && is_vgpr_flag(*src1, &vgpr_has_local_id)
                            {
                                tier2_candidate = Some(tgid);
                            } else if let Some(tgid) = resolve_sgpr(*src1, &sgpr_tile_scaled_from)
                                && is_vgpr_flag(*src0, &vgpr_has_local_id)
                            {
                                tier2_candidate = Some(tgid);
                            }
                        }
                        let dst = usize::from(*vdst);
                        vgpr_is_v0[dst] = *op == 0x125
                            && ((is_vgpr_flag(*src1, &vgpr_is_v0)
                                && resolve_sgpr(*src0, &sgpr_entry_origin).is_none())
                                || (is_vgpr_flag(*src0, &vgpr_is_v0)
                                    && resolve_sgpr(*src1, &sgpr_entry_origin).is_none()));
                        vgpr_has_local_id[dst] = is_vgpr_flag(*src0, &vgpr_has_local_id)
                            || is_vgpr_flag(*src1, &vgpr_has_local_id);
                        vgpr_entry_origin[dst] = None;
                        vgpr_scaled_from[dst] = None;
                        vgpr_tile_from[dst] = None;
                        continue;
                    }
                    0x11A => {
                        // VOP3 v_lshlrev_b32 vdst, shift, sN
                        let dst = usize::from(*vdst);
                        vgpr_is_v0[dst] = false;
                        vgpr_has_local_id[dst] = is_vgpr_flag(*src1, &vgpr_has_local_id);
                        vgpr_entry_origin[dst] = None;
                        vgpr_tile_from[dst] = None;
                        vgpr_scaled_from[dst] = if let (Some(sh), Some(base)) = (
                            decode_small_const_u32(*src0, *literal),
                            resolve_sgpr(*src1, &sgpr_entry_origin),
                        ) && is_tgid_shift_const(sh)
                        {
                            Some(base)
                        } else {
                            None
                        };
                        continue;
                    }
                    0x109 | 0x10B | 0x169 | 0x16A => {
                        // VOP3 v_mul_i32_i24 / v_mul_u32_u24 / v_mul_lo_u32 / v_mul_hi_u32
                        let dst = usize::from(*vdst);
                        vgpr_is_v0[dst] = false;
                        vgpr_has_local_id[dst] = is_vgpr_flag(*src0, &vgpr_has_local_id)
                            || is_vgpr_flag(*src1, &vgpr_has_local_id);
                        vgpr_entry_origin[dst] = None;
                        vgpr_tile_from[dst] = None;
                        vgpr_scaled_from[dst] = if *op == 0x16A {
                            None
                        } else if let (Some(base), Some(k)) = (
                            resolve_sgpr(*src0, &sgpr_entry_origin),
                            decode_small_const_u32(*src1, *literal),
                        ) && is_tgid_mul_const(k)
                        {
                            Some(base)
                        } else if let (Some(base), Some(k)) = (
                            resolve_sgpr(*src1, &sgpr_entry_origin),
                            decode_small_const_u32(*src0, *literal),
                        ) && is_tgid_mul_const(k)
                        {
                            Some(base)
                        } else {
                            None
                        };
                        continue;
                    }
                    0x11B => {
                        // VOP3 v_and_b32 vdst, mask, v0
                        let dst = usize::from(*vdst);
                        vgpr_entry_origin[dst] = None;
                        vgpr_scaled_from[dst] = None;
                        vgpr_tile_from[dst] = None;
                        vgpr_is_v0[dst] = (decode_small_const_u32(*src0, *literal).is_some()
                            && is_vgpr_flag(*src1, &vgpr_is_v0))
                            || (decode_small_const_u32(*src1, *literal).is_some()
                                && is_vgpr_flag(*src0, &vgpr_is_v0));
                        vgpr_has_local_id[dst] = is_vgpr_flag(*src0, &vgpr_has_local_id)
                            || is_vgpr_flag(*src1, &vgpr_has_local_id);
                        continue;
                    }
                    0x365 | 0x366 => {
                        // v_mbcnt_lo_u32_b32 / v_mbcnt_hi_u32_b32: constructs SV_GroupIndex / lane ID.
                        let dst = usize::from(*vdst);
                        vgpr_is_v0[dst] = false;
                        vgpr_has_local_id[dst] = true;
                        vgpr_entry_origin[dst] = None;
                        vgpr_scaled_from[dst] = None;
                        vgpr_tile_from[dst] = None;
                        continue;
                    }
                    0x148 | 0x158 | 0x371 => {
                        // v_bfe_u32 / v_med3_i32 / v_and_or_b32 (Morton/tile local-ID unswizzle)
                        let dst = usize::from(*vdst);
                        vgpr_is_v0[dst] = false;
                        vgpr_has_local_id[dst] = is_vgpr_flag(*src0, &vgpr_has_local_id)
                            || is_vgpr_flag(*src1, &vgpr_has_local_id)
                            || is_vgpr_flag(*src2, &vgpr_has_local_id);
                        vgpr_entry_origin[dst] = None;
                        vgpr_scaled_from[dst] = None;
                        vgpr_tile_from[dst] = None;
                        continue;
                    }
                    0x182 | 0x360 => {
                        let sd = *vdst & 0x7F;
                        if sd <= 105 {
                            let dst = usize::from(sd);
                            sgpr_entry_origin[dst] = None;
                            sgpr_scaled_from[dst] = None;
                            sgpr_tile_from[dst] = if *op == 0x182 {
                                resolve_vgpr(*src0, &vgpr_tile_from)
                            } else {
                                None
                            };
                            sgpr_tile_scaled_from[dst] = None;
                        }
                        continue;
                    }
                    _ => {}
                }
                if *op > 0xFF {
                    let dst = usize::from(*vdst);
                    vgpr_is_v0[dst] = false;
                    vgpr_has_local_id[dst] = false;
                    vgpr_entry_origin[dst] = None;
                    vgpr_scaled_from[dst] = None;
                    vgpr_tile_from[dst] = None;
                }
            }
            _ => {}
        }
    }

    tier2_candidate
}

fn collect_user_sgpr_masks(
    smem_rbw_mask: u32,
    cbv_sources: &BTreeMap<CbvKey, WgslBindingSource>,
    inst_tex_keys: &BTreeMap<usize, ResourceKey>,
    inst_samp_keys: &BTreeMap<usize, ResourceKey>,
    inst_storage_buf_keys: &BTreeMap<usize, ResourceKey>,
    inst_storage_tex_keys: &BTreeMap<usize, ResourceKey>,
    inst_storage_buf_dispatches: &BTreeMap<usize, StorageDispatch>,
    inst_storage_tex_dispatches: &BTreeMap<usize, StorageDispatch>,
    inst_tex_dispatches: &BTreeMap<usize, StorageDispatch>,
    inst_samp_dispatches: &BTreeMap<usize, StorageDispatch>,
) -> (u32, u32) {
    let mut occupied_user_mask: u32 = smem_rbw_mask;
    let mut pointer_user_mask: u32 = smem_rbw_mask;
    for &src in cbv_sources.values() {
        record_binding_source_user_sgprs(src, smem_rbw_mask, &mut occupied_user_mask, true);
        record_binding_source_user_sgprs(src, smem_rbw_mask, &mut pointer_user_mask, false);
    }
    let dispatch_keys = inst_storage_buf_dispatches
        .values()
        .chain(inst_storage_tex_dispatches.values())
        .chain(inst_tex_dispatches.values())
        .chain(inst_samp_dispatches.values())
        .flat_map(|d| match d {
            StorageDispatch::TwoWayChoice { keys, .. } => keys.as_slice(),
            StorageDispatch::BoundedIndexed { keys, .. } => keys.as_slice(),
        });
    for &key in inst_tex_keys
        .values()
        .chain(inst_samp_keys.values())
        .chain(inst_storage_buf_keys.values())
        .chain(inst_storage_tex_keys.values())
        .chain(dispatch_keys)
    {
        if let Some(src) = key.to_source() {
            record_binding_source_user_sgprs(src, smem_rbw_mask, &mut occupied_user_mask, true);
            record_binding_source_user_sgprs(src, smem_rbw_mask, &mut pointer_user_mask, false);
        }
    }
    (occupied_user_mask, pointer_user_mask)
}

/// Fast single-pass scan of `active` collecting read-before-written SGPRs (`0..=31`) and
/// read-before-written SMEM `sbase` SGPRs (`0..=31`). Only invoked when a compute shader has
/// speculative user-SGPR index bindings that might collide with hardware-seeded `TGID.{x,y,z}`.
fn scan_compute_user_rbw_sgprs(active: &[Rdna2Instruction]) -> (BTreeSet<u8>, u32) {
    let mut rbw: BTreeSet<u8> = BTreeSet::new();
    let mut written: u32 = 0;
    let mut smem_rbw_mask: u32 = 0;

    let mark_read = |src: u16, written: u32, rbw: &mut BTreeSet<u8>| {
        if src <= u16::from(MAX_USER_DATA_TGID_SGPR) {
            let r = src as u8;
            if (written & (1u32 << r)) == 0 {
                rbw.insert(r);
            }
        }
    };
    let mark_read_pair_hi = |src: u16, written: u32, rbw: &mut BTreeSet<u8>| {
        if src < u16::from(MAX_USER_DATA_TGID_SGPR) {
            let r = (src as u8) + 1;
            if (written & (1u32 << r)) == 0 {
                rbw.insert(r);
            }
        }
    };
    let mark_write = |reg: u8, written: &mut u32| {
        if reg <= MAX_USER_DATA_TGID_SGPR {
            *written |= 1u32 << reg;
        }
    };

    for inst in active {
        if inst.truncated {
            continue;
        }
        match &inst.detail {
            Rdna2Detail::Sopc {
                op, ssrc0, ssrc1, ..
            } => {
                mark_read(u16::from(*ssrc0), written, &mut rbw);
                mark_read(u16::from(*ssrc1), written, &mut rbw);
                let (p0, p1) = sopc_src_pair_widths(*op);
                if p0 {
                    mark_read_pair_hi(u16::from(*ssrc0), written, &mut rbw);
                }
                if p1 {
                    mark_read_pair_hi(u16::from(*ssrc1), written, &mut rbw);
                }
            }
            Rdna2Detail::Sop1 {
                op, sdst, ssrc0, ..
            } => {
                mark_read(u16::from(*ssrc0), written, &mut rbw);
                if let Some(exec_w) = classify_exec_mask_op(inst) {
                    if exec_w.wave64 {
                        mark_read_pair_hi(u16::from(*ssrc0), written, &mut rbw);
                    }
                    mark_write(*sdst, &mut written);
                    if exec_w.wave64 {
                        mark_write(sdst.saturating_add(1), &mut written);
                    }
                } else {
                    if sop1_reads_pair(*op) {
                        mark_read_pair_hi(u16::from(*ssrc0), written, &mut rbw);
                    }
                    if matches!(*op, 0x05 | 0x06 | 0x1B..=0x1E) {
                        mark_read(u16::from(*sdst), written, &mut rbw);
                        if matches!(*op, 0x06 | 0x1C | 0x1E) {
                            mark_read_pair_hi(u16::from(*sdst), written, &mut rbw);
                        }
                    }
                    if !matches!(*op, 0x20 | 0x22) {
                        mark_write(*sdst, &mut written);
                        if sop1_writes_pair(*op) {
                            mark_write(sdst.saturating_add(1), &mut written);
                        }
                    }
                }
            }
            Rdna2Detail::Sop2 {
                op,
                sdst,
                ssrc0,
                ssrc1,
                ..
            } => {
                mark_read(u16::from(*ssrc0), written, &mut rbw);
                mark_read(u16::from(*ssrc1), written, &mut rbw);
                let (p0, p1) = sop2_src_pair_widths(*op);
                if p0 {
                    mark_read_pair_hi(u16::from(*ssrc0), written, &mut rbw);
                }
                if p1 {
                    mark_read_pair_hi(u16::from(*ssrc1), written, &mut rbw);
                }
                mark_write(*sdst, &mut written);
                if p0 || *op == 0x25 {
                    mark_write(sdst.saturating_add(1), &mut written);
                }
            }
            Rdna2Detail::Sopk { op, sdst, .. } => {
                if !matches!(*op, 0x00 | 0x01) {
                    mark_read(u16::from(*sdst), written, &mut rbw);
                }
                if !matches!(*op, 0x03..=0x0E | 0x12..=0x14) {
                    mark_write(*sdst, &mut written);
                    if *op == 0x16 {
                        mark_write(sdst.saturating_add(1), &mut written);
                    }
                }
            }
            Rdna2Detail::Smem {
                op,
                sdata,
                sbase,
                soffset,
                ..
            } => {
                let is_load = smem_load_dword_count(*op).is_some();
                let is_store = matches!(*op, 0x10..=0x13 | 0x18..=0x1B);
                if is_load || is_store {
                    let base_count: u8 = if matches!(*op, 0x08..=0x0C | 0x18..=0x1B) {
                        4
                    } else {
                        2
                    };
                    if let Some(base_reg) = checked_descriptor_sgpr(*sbase, 2) {
                        for k in 0..base_count {
                            if let Some(r) = checked_sgpr_reg(base_reg, k)
                                && r <= MAX_USER_DATA_TGID_SGPR
                                && (written & (1u32 << r)) == 0
                            {
                                smem_rbw_mask |= 1u32 << r;
                                rbw.insert(r);
                            }
                        }
                    }
                }
                mark_read(u16::from(*soffset), written, &mut rbw);
                if let Some(cnt) = smem_load_dword_count(*op) {
                    for k in 0..cnt {
                        if let Some(r) = checked_sgpr_reg(*sdata, k) {
                            mark_write(r, &mut written);
                        }
                    }
                }
            }
            Rdna2Detail::Vop1 { op, vdst, src0, .. } => {
                mark_read(*src0, written, &mut rbw);
                if *op == 0x02 {
                    mark_write(*vdst & 0x7F, &mut written);
                }
            }
            Rdna2Detail::Vop2 { src0, .. } => {
                mark_read(*src0, written, &mut rbw);
            }
            Rdna2Detail::Vopc { src0, .. } => {
                mark_read(*src0, written, &mut rbw);
            }
            Rdna2Detail::Vop3 {
                op,
                vdst,
                sdst,
                src0,
                src1,
                src2,
                ..
            } => {
                mark_read(*src0, written, &mut rbw);
                mark_read(*src1, written, &mut rbw);
                mark_read(*src2, written, &mut rbw);
                if let Some(sd) = sdst {
                    mark_write(*sd & 0x7F, &mut written);
                }
                if (*op <= 0xFF && (*op & 0x10) == 0) || matches!(*op, 0x182 | 0x360) {
                    mark_write(*vdst & 0x7F, &mut written);
                }
            }
            Rdna2Detail::Vop3P {
                src0, src1, src2, ..
            } => {
                mark_read(*src0, written, &mut rbw);
                mark_read(*src1, written, &mut rbw);
                mark_read(*src2, written, &mut rbw);
            }
            Rdna2Detail::Mubuf { srsrc, soffset, .. } | Rdna2Detail::Mtbuf { srsrc, soffset, .. } => {
                if let Some(base) = checked_descriptor_sgpr(*srsrc, 4) {
                    for k in 0..4u8 {
                        if let Some(r) = checked_sgpr_reg(base, k) {
                            mark_read(u16::from(r), written, &mut rbw);
                        }
                    }
                }
                mark_read(u16::from(*soffset), written, &mut rbw);
            }
            Rdna2Detail::Mimg {
                op,
                r128,
                srsrc,
                ssamp,
                ..
            } => {
                let rsrc_words = if *r128 { 4u8 } else { 8u8 };
                if let Some(base) = checked_descriptor_sgpr(*srsrc, 4) {
                    for k in 0..rsrc_words {
                        if let Some(r) = checked_sgpr_reg(base, k) {
                            mark_read(u16::from(r), written, &mut rbw);
                        }
                    }
                }
                let uses_sampler = mimg_addr_layout(*op)
                    .is_some_and(|l| !l.is_load && !l.is_store && !l.is_atomic);
                if uses_sampler
                    && let Some(base) = checked_descriptor_sgpr(*ssamp, 4)
                {
                    for k in 0..4u8 {
                        if let Some(r) = checked_sgpr_reg(base, k) {
                            mark_read(u16::from(r), written, &mut rbw);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    (rbw, smem_rbw_mask)
}

/// `(sgpr, wg_id component)` pairs the hardware seeds from `COMPUTE_PGM_RSRC2`: one system SGPR
/// per set `TGID_{X,Y,Z}_EN` bit (bits 7..9), packed in that order right after the
/// `USER_SGPR` (bits 1..5) user-data SGPRs.
pub(super) fn rsrc2_tgid_sgprs(rsrc2: u32) -> Vec<(u8, u32)> {
    let mut reg = ((rsrc2 >> 1) & 0x1F) as u8;
    let mut out = Vec::with_capacity(3);
    for c in 0..3u32 {
        if rsrc2 & (1 << (7 + c)) != 0 {
            out.push((reg, c));
            reg += 1;
        }
    }
    out
}

/// Hardware `TG_SIZE` SGPR (`COMPUTE_PGM_RSRC2.TG_SIZE_EN`, bit 10), placed immediately after
/// `USER_SGPR` and the enabled `TGID_{X,Y,Z}_EN` system SGPRs.
pub(super) fn rsrc2_tg_size_sgpr(rsrc2: u32) -> Option<u8> {
    if (rsrc2 & (1 << 10)) == 0 {
        return None;
    }
    let user_sgprs = ((rsrc2 >> 1) & 0x1F) as u8;
    let tgid_count = ((rsrc2 >> 7) & 0x7).count_ones() as u8;
    user_sgprs
        .checked_add(tgid_count)
        .filter(|&r| r <= MAX_USER_DATA_TGID_SGPR)
}

/// Detect whether any speculative root-constant / `index_offset` / `index_user_sgpr` user SGPR in
/// `desc_analysis` collides with hardware-seeded compute `TGID.{x,y,z}` SGPRs (e.g. `s8 = TGID.x`
/// proven via `v_lshl_add_u32 v0, s8, shift, v0`, while `s9 = TGID.y` is multiplied by a struct
/// stride to index a CBV). Returns the bitmask of proven `TGID` SGPRs to exclude from `UserTable`
/// on a clean re-analysis pass, or `0` if there is no overlap.
pub(super) fn detect_speculative_tgid_overlap_mask(
    active: &[Rdna2Instruction],
    explicit_wg_base: Option<u8>,
    compute_pgm_rsrc2: Option<u32>,
    desc_analysis: &DescriptorAnalysis,
) -> u32 {
    let (full_no_smem, ptr_no_smem) = collect_user_sgpr_masks(
        0,
        &desc_analysis.cbv_sources,
        &desc_analysis.inst_tex_keys,
        &desc_analysis.inst_samp_keys,
        &desc_analysis.inst_storage_buf_keys,
        &desc_analysis.inst_storage_tex_keys,
        &desc_analysis.inst_storage_buf_dispatches,
        &desc_analysis.inst_storage_tex_dispatches,
        &desc_analysis.inst_tex_dispatches,
        &desc_analysis.inst_samp_dispatches,
    );
    let spec_mask = full_no_smem & !ptr_no_smem;
    if spec_mask == 0 {
        return 0;
    }

    let (rbw_sgprs, smem_rbw_mask) = scan_compute_user_rbw_sgprs(active);
    let (_, pointer_user_mask) = collect_user_sgpr_masks(
        smem_rbw_mask,
        &desc_analysis.cbv_sources,
        &desc_analysis.inst_tex_keys,
        &desc_analysis.inst_samp_keys,
        &desc_analysis.inst_storage_buf_keys,
        &desc_analysis.inst_storage_tex_keys,
        &desc_analysis.inst_storage_buf_dispatches,
        &desc_analysis.inst_storage_tex_dispatches,
        &desc_analysis.inst_tex_dispatches,
        &desc_analysis.inst_samp_dispatches,
    );
    let max_pointer = if pointer_user_mask == 0 {
        None
    } else {
        Some((31 - pointer_user_mask.leading_zeros()) as u8)
    };

    if explicit_wg_base.is_none()
        && let Some(rsrc2) = compute_pgm_rsrc2
    {
        let detected_tg_size = detect_compute_tg_size_sgpr(active, pointer_user_mask)
            .filter(|&r| rbw_sgprs.contains(&r) && max_pointer.is_none_or(|m| r > m));
        let tg_size = detected_tg_size.or_else(|| {
            rsrc2_tg_size_sgpr(rsrc2)
                .filter(|&r| rbw_sgprs.contains(&r) && max_pointer.is_none_or(|m| r > m))
        });
        let mut tgid_mask = rsrc2_tgid_sgprs(rsrc2)
            .into_iter()
            .filter(|&(reg, _)| {
                reg <= MAX_USER_DATA_TGID_SGPR
                    && rbw_sgprs.contains(&reg)
                    && detected_tg_size.is_none_or(|ts| reg < ts)
            })
            .fold(0u32, |m, (reg, _)| m | (1u32 << reg));
        if let Some(ts) = tg_size {
            tgid_mask |= 1u32 << ts;
        }
        return if (tgid_mask & spec_mask) != 0 { tgid_mask } else { 0 };
    }
    let (tgid_base, detected_tg_size) = if let Some(wg_base) = explicit_wg_base {
        (Some(wg_base), None)
    } else {
        let tg_size = detect_compute_tg_size_sgpr(active, pointer_user_mask)
            .filter(|&r| rbw_sgprs.contains(&r) && max_pointer.is_none_or(|m| r > m));
        let tgid_x = detect_compute_tgid_x_sgpr(active, &rbw_sgprs, pointer_user_mask, tg_size)
            .filter(|&x| {
                max_pointer.is_none_or(|m| x > m) && tg_size.is_none_or(|ts| x < ts)
            });
        (tgid_x, tg_size)
    };

    let Some(base) = tgid_base else {
        return 0;
    };
    let mut tgid_mask: u32 = 0;
    for c in 0..3u8 {
        if let Some(reg) = checked_sgpr_reg(base, c) {
            if detected_tg_size.is_some_and(|ts| reg >= ts) {
                break;
            }
            if reg <= MAX_USER_DATA_TGID_SGPR
                && rbw_sgprs.contains(&reg)
                && !user_mask_contains(pointer_user_mask, reg)
            {
                tgid_mask |= 1u32 << reg;
            }
        }
    }
    if (tgid_mask & spec_mask) != 0 {
        tgid_mask
    } else {
        0
    }
}

/// Infer the `(sgpr_reg, wg_id_component)` pairs to seed from `@builtin(workgroup_id)` and the
/// optional hardware `TG_SIZE` SGPR (`COMPUTE_PGM_RSRC2.TG_SIZE_EN`) in a compute entry point.
#[allow(clippy::too_many_arguments)]
pub(super) fn infer_compute_seed_wg_sgprs(
    active: &[Rdna2Instruction],
    is_mesh: bool,
    explicit_wg_base: Option<u8>,
    compute_pgm_rsrc2: Option<u32>,
    sgprs: &BTreeSet<u8>,
    read_before_write_sgprs: &BTreeSet<u8>,
    written_sgprs: &BTreeSet<u8>,
    smem_rbw_base_sgprs: &BTreeSet<u8>,
    cbv_sources: &BTreeMap<CbvKey, WgslBindingSource>,
    inst_tex_keys: &BTreeMap<usize, ResourceKey>,
    inst_samp_keys: &BTreeMap<usize, ResourceKey>,
    inst_storage_buf_keys: &BTreeMap<usize, ResourceKey>,
    inst_storage_tex_keys: &BTreeMap<usize, ResourceKey>,
    inst_storage_buf_dispatches: &BTreeMap<usize, StorageDispatch>,
    inst_storage_tex_dispatches: &BTreeMap<usize, StorageDispatch>,
    inst_tex_dispatches: &BTreeMap<usize, StorageDispatch>,
    inst_samp_dispatches: &BTreeMap<usize, StorageDispatch>,
) -> (Vec<(u8, u32)>, Option<u8>) {
    let mut seeded = Vec::new();
    if let Some(wg_base) = explicit_wg_base {
        for c in 0..3u8 {
            if let Some(reg) = checked_sgpr_reg(wg_base, c)
                && sgprs.contains(&reg)
            {
                seeded.push((reg, u32::from(c)));
            }
        }
        return (seeded, None);
    }

    let mut smem_rbw_mask: u32 = 0;
    for &r in smem_rbw_base_sgprs {
        if r <= MAX_USER_DATA_TGID_SGPR {
            smem_rbw_mask |= 1u32 << r;
        }
    }
    let (occupied_user_mask, pointer_user_mask) = collect_user_sgpr_masks(
        smem_rbw_mask,
        cbv_sources,
        inst_tex_keys,
        inst_samp_keys,
        inst_storage_buf_keys,
        inst_storage_tex_keys,
        inst_storage_buf_dispatches,
        inst_storage_tex_dispatches,
        inst_tex_dispatches,
        inst_samp_dispatches,
    );

    if is_mesh {
        for c in 0..3u8 {
            if sgprs.contains(&c)
                && read_before_write_sgprs.contains(&c)
                && !user_mask_contains(occupied_user_mask, c)
            {
                seeded.push((c, u32::from(c)));
            }
        }
        return (seeded, None);
    }

    let max_occupied = if occupied_user_mask == 0 {
        None
    } else {
        Some((31 - occupied_user_mask.leading_zeros()) as u8)
    };
    let max_pointer = if pointer_user_mask == 0 {
        None
    } else {
        Some((31 - pointer_user_mask.leading_zeros()) as u8)
    };
    let detected_tg_size = detect_compute_tg_size_sgpr(active, pointer_user_mask).filter(|&r| {
        sgprs.contains(&r) && read_before_write_sgprs.contains(&r) && max_pointer.is_none_or(|m| r > m)
    });

    // The stage's `COMPUTE_PGM_RSRC2` names the workgroup-ID SGPRs directly, but a native binary
    // linked to an embedded DXBC twin's FSSM can still carry its own hardware `TG_SIZE` SGPR
    // (proven via `s_and_b32 sT, sT, 0x0FC0` -> `v_mbcnt_lo_u32_b32 -1, sT`); never mis-seed that
    // register or anything at/above it as `TGID`.
    if let Some(rsrc2) = compute_pgm_rsrc2 {
        let tg_size = detected_tg_size.or_else(|| {
            rsrc2_tg_size_sgpr(rsrc2).filter(|&r| {
                sgprs.contains(&r)
                    && read_before_write_sgprs.contains(&r)
                    && max_pointer.is_none_or(|m| r > m)
            })
        });
        seeded.extend(
            rsrc2_tgid_sgprs(rsrc2)
                .into_iter()
                .filter(|(reg, _)| sgprs.contains(reg) && detected_tg_size.is_none_or(|ts| *reg < ts)),
        );
        return (seeded, tg_size);
    }
    let detected_tgid_x = detect_compute_tgid_x_sgpr(
        active,
        read_before_write_sgprs,
        pointer_user_mask,
        detected_tg_size,
    );

    // When `TG_SIZE` (`COMPUTE_PGM_RSRC2.TG_SIZE_EN`) is detected at `sT` without an explicit
    // `TGID.x` match, walk backward across the contiguous live-on-entry non-occupied SGPRs
    // immediately preceding `sT` (up to 3 for `TGID.{x,y,z}`).
    let tg_size_inferred_tgid_x = detected_tg_size
        .filter(|&r| max_occupied.is_none_or(|m| r > m))
        .and_then(|tg_size_reg| {
            let mut base = None;
            for back in 1..=3u8 {
                let Some(cand) = tg_size_reg.checked_sub(back) else {
                    break;
                };
                if max_occupied.is_some_and(|m| cand <= m)
                    || user_mask_contains(occupied_user_mask, cand)
                    || !read_before_write_sgprs.contains(&cand)
                {
                    break;
                }
                base = Some(cand);
            }
            base
        });

    let direct_tgid_override = detected_tgid_x.filter(|&tgid_x| {
        max_pointer.is_none_or(|m| tgid_x > m) && detected_tg_size.is_none_or(|ts| tgid_x < ts)
    });
    let (wg_base, seed_exclude_mask) = if let Some(tgid_x) = direct_tgid_override {
        (tgid_x, pointer_user_mask)
    } else if let Some(tgid_x) = tg_size_inferred_tgid_x {
        (tgid_x, occupied_user_mask)
    } else if let Some(max_u) = max_occupied {
        let mut base = max_u.saturating_add(1);
        // When an even table/descriptor user SGPR (`s4`) uses a 32-bit pointer and its paired
        // odd slot (`s5`) is completely unused padding, advance to the next aligned SGPR (`s6`)
        // if that register is read-before-written.
        if base < MAX_USER_DATA_TGID_SGPR
            && max_u % 2 == 0
            && !read_before_write_sgprs.contains(&base)
            && !written_sgprs.contains(&base)
            && read_before_write_sgprs.contains(&(base + 1))
            && !user_mask_contains(occupied_user_mask, base + 1)
            && detected_tg_size != Some(base + 1)
        {
            base += 1;
        }
        (base, occupied_user_mask)
    } else {
        (0, occupied_user_mask)
    };

    let collect_seeded = |base: u8, exclude_mask: u32| -> Vec<(u8, u32)> {
        let mut out = Vec::with_capacity(3);
        for c in 0..3u8 {
            if let Some(reg) = checked_sgpr_reg(base, c) {
                if detected_tg_size.is_some_and(|ts| reg >= ts) {
                    break;
                }
                if sgprs.contains(&reg)
                    && read_before_write_sgprs.contains(&reg)
                    && !user_mask_contains(exclude_mask, reg)
                {
                    out.push((reg, u32::from(c)));
                }
            }
        }
        out
    };

    let mut out = collect_seeded(wg_base, seed_exclude_mask);
    // If no SGPR in `wg_base..wg_base+3` is live-on-entry (e.g. a shader with user SGPRs at `s4+`
    // that still expects legacy `s0..s2` workgroup IDs), fall back to `0` while skipping any
    // occupied user SGPRs.
    if out.is_empty() && wg_base != 0 {
        out = collect_seeded(0, occupied_user_mask);
    }
    (out, detected_tg_size)
}
