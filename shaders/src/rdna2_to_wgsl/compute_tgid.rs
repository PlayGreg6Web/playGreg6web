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

use super::isa_helpers::{CbvKey, ResourceKey, StorageDispatch, checked_sgpr_reg};
use super::types::{CbvRefSource, WgslBindingSource};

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

fn record_cbv_ref_user_sgprs(cbv: CbvRefSource, smem_rbw_mask: u32, occupied: &mut u32) {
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
            mark_sgpr_if_user(user_sgpr, occupied);
        }
    }
}

fn record_binding_source_user_sgprs(src: WgslBindingSource, smem_rbw_mask: u32, occupied: &mut u32) {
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
            mark_sgpr_if_user(user_sgpr, occupied);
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
            mark_sgpr_if_user(index_user_sgpr, occupied);
        }
        WgslBindingSource::CbvIndexedResourceHeap(h)
        | WgslBindingSource::CbvIndexedSamplerHeap(h) => {
            record_cbv_ref_user_sgprs(h.cbv, smem_rbw_mask, occupied);
            if let Some(idx_off) = h.index_offset {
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
            record_cbv_ref_user_sgprs(h.cbv, smem_rbw_mask, occupied);
            record_cbv_ref_user_sgprs(cbv_index_offset.cbv, smem_rbw_mask, occupied);
            if let Some(idx_off) = cbv_index_offset.index_offset {
                mark_sgpr_if_user(idx_off.user_sgpr, occupied);
            }
        }
        WgslBindingSource::LaneIndexedResourceHeap(h)
        | WgslBindingSource::LaneIndexedSamplerHeap(h) => {
            if let Some(wb) = h.window_base {
                record_cbv_ref_user_sgprs(wb.cbv, smem_rbw_mask, occupied);
                if let Some(idx_off) = wb.index_offset {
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
                record_cbv_ref_user_sgprs(wb.cbv, smem_rbw_mask, occupied);
            }
            record_cbv_ref_user_sgprs(cbv_index_offset.cbv, smem_rbw_mask, occupied);
            if let Some(idx_off) = cbv_index_offset.index_offset {
                mark_sgpr_if_user(idx_off.user_sgpr, occupied);
            }
        }
        WgslBindingSource::StaticSampler { .. }
        | WgslBindingSource::InlineSampler { .. }
        | WgslBindingSource::RoPack
        | WgslBindingSource::StSpill => {}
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

/// Detect an entry-live SGPR `sN` (`N <= 31`, read-before-written, not an occupied descriptor
/// user SGPR) used in a compute global-thread-ID expression combining scaled `sN` with `local_id.x`
/// (`v0`), such as `(sN << shift) + v0`, `(sN << shift) | v0`, or `(sN * wg_x) + v0`.
fn detect_compute_tgid_x_sgpr(
    active: &[Rdna2Instruction],
    read_before_write_sgprs: &BTreeSet<u8>,
    occupied_user_mask: u32,
) -> Option<u8> {
    let mut sgpr_entry_origin: [Option<u8>; 106] = [None; 106];
    for &r in read_before_write_sgprs {
        if r <= MAX_USER_DATA_TGID_SGPR && !user_mask_contains(occupied_user_mask, r) {
            sgpr_entry_origin[usize::from(r)] = Some(r);
        }
    }
    let mut sgpr_scaled_from: [Option<u8>; 106] = [None; 106];
    let mut vgpr_scaled_from: [Option<u8>; 256] = [None; 256];
    let mut vgpr_is_v0: [bool; 256] = [false; 256];
    vgpr_is_v0[0] = true;

    let resolve_entry_sgpr = |src: u16, entry: &[Option<u8>; 106]| -> Option<u8> {
        if src <= 105 {
            entry[usize::from(src)]
        } else {
            None
        }
    };
    let resolve_scaled =
        |src: u16, s_scaled: &[Option<u8>; 106], v_scaled: &[Option<u8>; 256]| -> Option<u8> {
            if src <= 105 {
                s_scaled[usize::from(src)]
            } else if (256..=511).contains(&src) {
                v_scaled[usize::from(src - 256)]
            } else {
                None
            }
        };
    let is_local_id_x = |src: u16, v_is_v0: &[bool; 256]| -> bool {
        (256..=511).contains(&src) && v_is_v0[usize::from(src - 256)]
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
                    } else if !matches!(*op, 0x20 | 0x22) {
                        sgpr_entry_origin[dst] = None;
                        sgpr_scaled_from[dst] = None;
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
                        sgpr_entry_origin[dst] = None;
                    } else {
                        sgpr_entry_origin[dst] = None;
                        sgpr_scaled_from[dst] = None;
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
                    let mut next_scaled = None;
                    match *op {
                        0x1E => {
                            // s_lshl_b32 sdst, ssrc0, shift
                            if let (Some(base), Some(sh)) = (
                                resolve_entry_sgpr(u16::from(*ssrc0), &sgpr_entry_origin),
                                decode_small_const_u32(u16::from(*ssrc1), *literal),
                            ) && is_tgid_shift_const(sh)
                            {
                                next_scaled = Some(base);
                            }
                        }
                        0x26 => {
                            // s_mul_i32 sdst, ssrc0, ssrc1
                            if let (Some(base), Some(k)) = (
                                resolve_entry_sgpr(u16::from(*ssrc0), &sgpr_entry_origin),
                                decode_small_const_u32(u16::from(*ssrc1), *literal),
                            ) && is_tgid_mul_const(k)
                            {
                                next_scaled = Some(base);
                            } else if let (Some(base), Some(k)) = (
                                resolve_entry_sgpr(u16::from(*ssrc1), &sgpr_entry_origin),
                                decode_small_const_u32(u16::from(*ssrc0), *literal),
                            ) && is_tgid_mul_const(k)
                            {
                                next_scaled = Some(base);
                            }
                        }
                        _ => {}
                    }
                    sgpr_entry_origin[dst] = None;
                    sgpr_scaled_from[dst] = next_scaled;
                }
            }
            Rdna2Detail::Smem { op, sdata, .. } => {
                if let Some(count) = super::isa_helpers::smem_load_dword_count(*op) {
                    for k in 0..count {
                        if let Some(r) = checked_sgpr_reg(*sdata, k) {
                            sgpr_entry_origin[usize::from(r)] = None;
                            sgpr_scaled_from[usize::from(r)] = None;
                        }
                    }
                }
            }
            Rdna2Detail::Vop1 { op, vdst, src0, .. } => {
                if *op == 0x01 {
                    // v_mov_b32
                    let dst = usize::from(*vdst);
                    vgpr_is_v0[dst] = is_local_id_x(*src0, &vgpr_is_v0);
                    vgpr_scaled_from[dst] =
                        resolve_scaled(*src0, &sgpr_scaled_from, &vgpr_scaled_from);
                } else if *op == 0x02 {
                    let sd = *vdst & 0x7F;
                    if sd <= 105 {
                        sgpr_entry_origin[usize::from(sd)] = None;
                        sgpr_scaled_from[usize::from(sd)] = None;
                    }
                } else if !matches!(*op, 0x00 | 0x1B | 0x41) {
                    let dst = usize::from(*vdst);
                    vgpr_is_v0[dst] = false;
                    vgpr_scaled_from[dst] = None;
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
                match *op {
                    0x25 | 0x1C => {
                        // v_add_nc_u32 (0x25) / v_or_b32 (0x1C): scaled_tgid + local_id.x
                        if let Some(tgid) = resolve_scaled(*src0, &sgpr_scaled_from, &vgpr_scaled_from)
                            && is_local_id_x(s1, &vgpr_is_v0)
                        {
                            return Some(tgid);
                        }
                        if let Some(tgid) = resolve_scaled(s1, &sgpr_scaled_from, &vgpr_scaled_from)
                            && is_local_id_x(*src0, &vgpr_is_v0)
                        {
                            return Some(tgid);
                        }
                    }
                    0x1A => {
                        // v_lshlrev_b32 vdst, shift, sN
                        if let (Some(sh), Some(base)) = (
                            decode_small_const_u32(*src0, *literal),
                            resolve_entry_sgpr(s1, &sgpr_entry_origin),
                        ) && is_tgid_shift_const(sh)
                        {
                            next_scaled = Some(base);
                        }
                    }
                    0x09 | 0x0B => {
                        // v_mul_i32_i24 / v_mul_u32_u24
                        if let (Some(base), Some(k)) = (
                            resolve_entry_sgpr(*src0, &sgpr_entry_origin),
                            decode_small_const_u32(s1, *literal),
                        ) && is_tgid_mul_const(k)
                        {
                            next_scaled = Some(base);
                        }
                    }
                    0x1B => {
                        // v_and_b32 vdst, mask, v0 (e.g. `v0 & 0x3ff` extracting local_id.x from packed v0)
                        if decode_small_const_u32(*src0, *literal).is_some()
                            && is_local_id_x(s1, &vgpr_is_v0)
                        {
                            next_is_v0 = true;
                        }
                    }
                    _ => {}
                }
                vgpr_is_v0[dst] = next_is_v0;
                vgpr_scaled_from[dst] = next_scaled;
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
                            resolve_entry_sgpr(*src0, &sgpr_entry_origin),
                            decode_small_const_u32(*src1, *literal),
                        ) && is_tgid_shift_const(sh)
                            && is_local_id_x(*src2, &vgpr_is_v0)
                        {
                            return Some(base);
                        }
                    }
                    0x142 | 0x143 | 0x340 => {
                        // v_mad_i32_i24 (0x142) / v_mad_u32_u24 (0x143) / v_mad_u16 (0x340)
                        if is_local_id_x(*src2, &vgpr_is_v0) {
                            if let (Some(base), Some(k)) = (
                                resolve_entry_sgpr(*src0, &sgpr_entry_origin),
                                decode_small_const_u32(*src1, *literal),
                            ) && is_tgid_mul_const(k)
                            {
                                return Some(base);
                            }
                            if let (Some(base), Some(k)) = (
                                resolve_entry_sgpr(*src1, &sgpr_entry_origin),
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
                            resolve_scaled(*src0, &sgpr_scaled_from, &vgpr_scaled_from)
                            && is_local_id_x(*src1, &vgpr_is_v0)
                        {
                            return Some(tgid);
                        }
                        if let Some(tgid) =
                            resolve_scaled(*src1, &sgpr_scaled_from, &vgpr_scaled_from)
                            && is_local_id_x(*src0, &vgpr_is_v0)
                        {
                            return Some(tgid);
                        }
                    }
                    0x11A => {
                        // VOP3 v_lshlrev_b32 vdst, shift, sN
                        let dst = usize::from(*vdst);
                        vgpr_is_v0[dst] = false;
                        vgpr_scaled_from[dst] = if let (Some(sh), Some(base)) = (
                            decode_small_const_u32(*src0, *literal),
                            resolve_entry_sgpr(*src1, &sgpr_entry_origin),
                        ) && is_tgid_shift_const(sh)
                        {
                            Some(base)
                        } else {
                            None
                        };
                        continue;
                    }
                    0x109 | 0x10B | 0x169 => {
                        // VOP3 v_mul_i32_i24 / v_mul_u32_u24 / v_mul_lo_u32
                        let dst = usize::from(*vdst);
                        vgpr_is_v0[dst] = false;
                        vgpr_scaled_from[dst] = if let (Some(base), Some(k)) = (
                            resolve_entry_sgpr(*src0, &sgpr_entry_origin),
                            decode_small_const_u32(*src1, *literal),
                        ) && is_tgid_mul_const(k)
                        {
                            Some(base)
                        } else if let (Some(base), Some(k)) = (
                            resolve_entry_sgpr(*src1, &sgpr_entry_origin),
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
                        vgpr_scaled_from[dst] = None;
                        vgpr_is_v0[dst] = (decode_small_const_u32(*src0, *literal).is_some()
                            && is_local_id_x(*src1, &vgpr_is_v0))
                            || (decode_small_const_u32(*src1, *literal).is_some()
                                && is_local_id_x(*src0, &vgpr_is_v0));
                        continue;
                    }
                    0x182 | 0x360 => {
                        let sd = *vdst & 0x7F;
                        if sd <= 105 {
                            sgpr_entry_origin[usize::from(sd)] = None;
                            sgpr_scaled_from[usize::from(sd)] = None;
                        }
                        continue;
                    }
                    _ => {}
                }
                if *op > 0xFF {
                    let dst = usize::from(*vdst);
                    vgpr_is_v0[dst] = false;
                    vgpr_scaled_from[dst] = None;
                }
            }
            _ => {}
        }
    }

    None
}

/// Infer the `(sgpr_reg, wg_id_component)` pairs to seed from `@builtin(workgroup_id)` in a
/// compute entry point.
#[allow(clippy::too_many_arguments)]
pub(super) fn infer_compute_seed_wg_sgprs(
    active: &[Rdna2Instruction],
    is_mesh: bool,
    explicit_wg_base: Option<u8>,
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
) -> Vec<(u8, u32)> {
    let mut seeded = Vec::new();
    if let Some(wg_base) = explicit_wg_base {
        for c in 0..3u8 {
            if let Some(reg) = checked_sgpr_reg(wg_base, c)
                && sgprs.contains(&reg)
            {
                seeded.push((reg, u32::from(c)));
            }
        }
        return seeded;
    }

    if is_mesh {
        for c in 0..3u8 {
            if sgprs.contains(&c) && read_before_write_sgprs.contains(&c) {
                seeded.push((c, u32::from(c)));
            }
        }
        return seeded;
    }

    let mut smem_rbw_mask: u32 = 0;
    for &r in smem_rbw_base_sgprs {
        if r <= MAX_USER_DATA_TGID_SGPR {
            smem_rbw_mask |= 1u32 << r;
        }
    }
    let mut occupied_user_mask: u32 = smem_rbw_mask;
    for &src in cbv_sources.values() {
        record_binding_source_user_sgprs(src, smem_rbw_mask, &mut occupied_user_mask);
    }
    let dispatch_keys = inst_storage_buf_dispatches
        .values()
        .chain(inst_storage_tex_dispatches.values())
        .chain(inst_tex_dispatches.values())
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
            record_binding_source_user_sgprs(src, smem_rbw_mask, &mut occupied_user_mask);
        }
    }

    let max_occupied = if occupied_user_mask == 0 {
        None
    } else {
        Some((31 - occupied_user_mask.leading_zeros()) as u8)
    };
    let detected_tgid_x =
        detect_compute_tgid_x_sgpr(active, read_before_write_sgprs, occupied_user_mask);

    let wg_base = if let Some(tgid_x) = detected_tgid_x
        && max_occupied.is_none_or(|m| tgid_x > m)
    {
        tgid_x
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
        {
            base += 1;
        }
        base
    } else {
        0
    };

    let collect_seeded = |base: u8| -> Vec<(u8, u32)> {
        let mut out = Vec::with_capacity(3);
        for c in 0..3u8 {
            if let Some(reg) = checked_sgpr_reg(base, c)
                && sgprs.contains(&reg)
                && read_before_write_sgprs.contains(&reg)
                && !user_mask_contains(occupied_user_mask, reg)
            {
                out.push((reg, u32::from(c)));
            }
        }
        out
    };

    let mut out = collect_seeded(wg_base);
    // If no SGPR in `wg_base..wg_base+3` is live-on-entry (e.g. a shader with user SGPRs at `s4+`
    // that still expects legacy `s0..s2` workgroup IDs), fall back to `0` while skipping any
    // occupied user SGPRs.
    if out.is_empty() && wg_base != 0 {
        out = collect_seeded(0);
    }
    out
}
