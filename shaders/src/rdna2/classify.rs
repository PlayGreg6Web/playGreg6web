//! Instruction classification helpers (atomics, waitcnt, DS/LDS, wave/subgroup, mesh metadata).

use super::operands::SENDMSG_ID_GS;
use super::types::{
    Rdna2AtomicDomain, Rdna2AtomicInfo, Rdna2AtomicOp, Rdna2Detail, Rdna2DsOpInfo, Rdna2DsOpKind,
    Rdna2ExportTarget, Rdna2Instruction, Rdna2MeshMetadata, Rdna2WaitcntInfo, Rdna2WaveOpInfo,
    Rdna2WaveOpKind, decode_ds_swizzle_offset,
};

fn collect_u8_bitset(bits: &[u64; 4]) -> Vec<u8> {
    let count: usize = bits.iter().map(|w| w.count_ones() as usize).sum();
    let mut out = Vec::with_capacity(count);
    for (word_idx, &word) in bits.iter().enumerate() {
        let mut w = word;
        let base = (word_idx * 64) as u8;
        while w != 0 {
            let tz = w.trailing_zeros() as u8;
            out.push(base + tz);
            w &= w - 1;
        }
    }
    out
}

/// Extract mesh-shader allocation/export, atomic, barrier, LDS, and wave metadata from decoded
/// instructions without mutating [`Rdna2ProgramSummary`].
pub fn extract_mesh_metadata(instructions: &[Rdna2Instruction]) -> Rdna2MeshMetadata {
    let mut meta = Rdna2MeshMetadata::default();
    let mut pos_bits = [0u64; 4];
    let mut param_bits = [0u64; 4];
    let mut has_gs_msg = false;
    let mut offsets_sorted = true;
    let mut prev_offset = 0usize;

    for inst in instructions {
        if inst.offset < prev_offset {
            offsets_sorted = false;
        }
        prev_offset = inst.offset;
        if let Some(msg) = inst.sendmsg_info() {
            if msg.is_gs_alloc_req {
                meta.gs_alloc_req_offsets.push(inst.offset);
            }
            if msg.is_gs_done {
                meta.gs_done_offsets.push(inst.offset);
                has_gs_msg = true;
            }
            if msg.msg_id == SENDMSG_ID_GS {
                has_gs_msg = true;
            }
        }
        if let Rdna2Detail::Exp { target, done, .. } = inst.detail {
            match target {
                Rdna2ExportTarget::Prim => meta.prim_export_offsets.push(inst.offset),
                Rdna2ExportTarget::Pos(idx) => {
                    pos_bits[(idx >> 6) as usize] |= 1u64 << (idx & 63);
                }
                Rdna2ExportTarget::Param(idx) => {
                    param_bits[(idx >> 6) as usize] |= 1u64 << (idx & 63);
                }
                _ => {}
            }
            if done {
                meta.done_export_offsets.push(inst.offset);
            }
        }
        if inst.is_atomic() {
            meta.atomic_count += 1;
        }
        if inst.is_barrier() {
            meta.barrier_count += 1;
        }
        if inst.is_waitcnt() {
            meta.waitcnt_count += 1;
        }
        if inst.ds_op_info().is_some() {
            meta.lds_op_count += 1;
        }
        if inst.wave_op_info().is_some() {
            meta.wave_op_count += 1;
        }
    }

    if !offsets_sorted {
        meta.gs_alloc_req_offsets.sort_unstable();
        meta.gs_done_offsets.sort_unstable();
        meta.prim_export_offsets.sort_unstable();
        meta.done_export_offsets.sort_unstable();
    }
    meta.pos_export_slots = collect_u8_bitset(&pos_bits);
    meta.param_export_slots = collect_u8_bitset(&param_bits);
    meta.is_mesh_shader = !meta.gs_alloc_req_offsets.is_empty()
        || !meta.prim_export_offsets.is_empty()
        || has_gs_msg;
    meta
}

pub(super) const fn classify_waitcnt_detail(detail: &Rdna2Detail) -> Option<Rdna2WaitcntInfo> {
    match *detail {
        Rdna2Detail::Sopp {
            op: 0x0C, simm16, ..
        } => {
            let vmcnt = ((simm16 & 0xF) | (((simm16 >> 14) & 0x3) << 4)) as u8;
            let expcnt = ((simm16 >> 4) & 0x7) as u8;
            let lgkmcnt = ((simm16 >> 8) & 0x3F) as u8;
            Some(Rdna2WaitcntInfo {
                vmcnt: if vmcnt != 0x3F { Some(vmcnt) } else { None },
                expcnt: if expcnt != 0x7 { Some(expcnt) } else { None },
                lgkmcnt: if lgkmcnt != 0x3F { Some(lgkmcnt) } else { None },
                vscnt: None,
                is_depctr: false,
            })
        }
        Rdna2Detail::Sopp { op: 0x23, .. } => Some(Rdna2WaitcntInfo {
            vmcnt: None,
            expcnt: None,
            lgkmcnt: None,
            vscnt: None,
            is_depctr: true,
        }),
        Rdna2Detail::Sopk {
            op: 0x17, simm16, ..
        } => Some(Rdna2WaitcntInfo {
            vmcnt: None,
            expcnt: None,
            lgkmcnt: None,
            vscnt: Some(simm16),
            is_depctr: false,
        }),
        Rdna2Detail::Sopk {
            op: 0x18, simm16, ..
        } => Some(Rdna2WaitcntInfo {
            vmcnt: Some((simm16 & 0x3F) as u8),
            expcnt: None,
            lgkmcnt: None,
            vscnt: None,
            is_depctr: false,
        }),
        Rdna2Detail::Sopk {
            op: 0x19, simm16, ..
        } => Some(Rdna2WaitcntInfo {
            vmcnt: None,
            expcnt: Some((simm16 & 0x7) as u8),
            lgkmcnt: None,
            vscnt: None,
            is_depctr: false,
        }),
        Rdna2Detail::Sopk {
            op: 0x1A, simm16, ..
        } => Some(Rdna2WaitcntInfo {
            vmcnt: None,
            expcnt: None,
            lgkmcnt: Some((simm16 & 0x3F) as u8),
            vscnt: None,
            is_depctr: false,
        }),
        _ => None,
    }
}

pub(super) const fn classify_buf_or_flat_atomic_op(op: u8) -> Option<(Rdna2AtomicOp, bool, bool, u8)> {
    // Returns (atomic_op, is_64bit, is_float, data_vgpr_count)
    match op {
        0x30 => Some((Rdna2AtomicOp::Swap, false, false, 1)),
        0x31 => Some((Rdna2AtomicOp::CmpSwap, false, false, 2)),
        0x32 => Some((Rdna2AtomicOp::Add, false, false, 1)),
        0x33 => Some((Rdna2AtomicOp::Sub, false, false, 1)),
        0x34 => Some((Rdna2AtomicOp::CSub, false, false, 1)),
        0x35 => Some((Rdna2AtomicOp::SMin, false, false, 1)),
        0x36 => Some((Rdna2AtomicOp::UMin, false, false, 1)),
        0x37 => Some((Rdna2AtomicOp::SMax, false, false, 1)),
        0x38 => Some((Rdna2AtomicOp::UMax, false, false, 1)),
        0x39 => Some((Rdna2AtomicOp::And, false, false, 1)),
        0x3A => Some((Rdna2AtomicOp::Or, false, false, 1)),
        0x3B => Some((Rdna2AtomicOp::Xor, false, false, 1)),
        0x3C => Some((Rdna2AtomicOp::Inc, false, false, 1)),
        0x3D => Some((Rdna2AtomicOp::Dec, false, false, 1)),
        0x3E => Some((Rdna2AtomicOp::FCmpSwap, false, true, 2)),
        0x3F => Some((Rdna2AtomicOp::FMin, false, true, 1)),
        0x40 => Some((Rdna2AtomicOp::FMax, false, true, 1)),
        0x50 => Some((Rdna2AtomicOp::Swap, true, false, 2)),
        0x51 => Some((Rdna2AtomicOp::CmpSwap, true, false, 4)),
        0x52 => Some((Rdna2AtomicOp::Add, true, false, 2)),
        0x53 => Some((Rdna2AtomicOp::Sub, true, false, 2)),
        0x55 => Some((Rdna2AtomicOp::SMin, true, false, 2)),
        0x56 => Some((Rdna2AtomicOp::UMin, true, false, 2)),
        0x57 => Some((Rdna2AtomicOp::SMax, true, false, 2)),
        0x58 => Some((Rdna2AtomicOp::UMax, true, false, 2)),
        0x59 => Some((Rdna2AtomicOp::And, true, false, 2)),
        0x5A => Some((Rdna2AtomicOp::Or, true, false, 2)),
        0x5B => Some((Rdna2AtomicOp::Xor, true, false, 2)),
        0x5C => Some((Rdna2AtomicOp::Inc, true, false, 2)),
        0x5D => Some((Rdna2AtomicOp::Dec, true, false, 2)),
        0x5E => Some((Rdna2AtomicOp::FCmpSwap, true, true, 4)),
        0x5F => Some((Rdna2AtomicOp::FMin, true, true, 2)),
        0x60 => Some((Rdna2AtomicOp::FMax, true, true, 2)),
        _ => None,
    }
}

const fn classify_mimg_atomic_op(op: u8, dmask: u8) -> Option<(Rdna2AtomicOp, bool, bool, u8)> {
    let is_cmpswap = matches!(op, 0x10 | 0x1D);
    let regs = dmask.count_ones() as u8;
    let is_64bit = if is_cmpswap { regs >= 4 } else { regs >= 2 };
    let data_vgprs = if regs > 0 {
        regs
    } else if is_cmpswap {
        2
    } else {
        1
    };
    let (kind, is_float) = match op {
        0x0F => (Rdna2AtomicOp::Swap, false),
        0x10 => (Rdna2AtomicOp::CmpSwap, false),
        0x11 => (Rdna2AtomicOp::Add, false),
        0x12 => (Rdna2AtomicOp::Sub, false),
        0x14 => (Rdna2AtomicOp::SMin, false),
        0x15 => (Rdna2AtomicOp::UMin, false),
        0x16 => (Rdna2AtomicOp::SMax, false),
        0x17 => (Rdna2AtomicOp::UMax, false),
        0x18 => (Rdna2AtomicOp::And, false),
        0x19 => (Rdna2AtomicOp::Or, false),
        0x1A => (Rdna2AtomicOp::Xor, false),
        0x1B => (Rdna2AtomicOp::Inc, false),
        0x1C => (Rdna2AtomicOp::Dec, false),
        0x1D => (Rdna2AtomicOp::FCmpSwap, true),
        0x1E => (Rdna2AtomicOp::FMin, true),
        0x1F => (Rdna2AtomicOp::FMax, true),
        _ => return None,
    };
    Some((kind, is_64bit, is_float, data_vgprs))
}

const fn classify_ds_atomic_op(op: u8) -> Option<(Rdna2AtomicOp, bool, bool, u8)> {
    // Returns (atomic_op, is_64bit, returns_value, data_vgpr_count)
    match op {
        0x00 => Some((Rdna2AtomicOp::Add, false, false, 1)),
        0x01 => Some((Rdna2AtomicOp::Sub, false, false, 1)),
        0x03 => Some((Rdna2AtomicOp::Inc, false, false, 1)),
        0x04 => Some((Rdna2AtomicOp::Dec, false, false, 1)),
        0x05 => Some((Rdna2AtomicOp::SMin, false, false, 1)),
        0x06 => Some((Rdna2AtomicOp::SMax, false, false, 1)),
        0x07 => Some((Rdna2AtomicOp::UMin, false, false, 1)),
        0x08 => Some((Rdna2AtomicOp::UMax, false, false, 1)),
        0x09 => Some((Rdna2AtomicOp::And, false, false, 1)),
        0x0A => Some((Rdna2AtomicOp::Or, false, false, 1)),
        0x0B => Some((Rdna2AtomicOp::Xor, false, false, 1)),
        0x20 => Some((Rdna2AtomicOp::Add, false, true, 1)),
        0x21 => Some((Rdna2AtomicOp::Sub, false, true, 1)),
        0x23 => Some((Rdna2AtomicOp::Inc, false, true, 1)),
        0x24 => Some((Rdna2AtomicOp::Dec, false, true, 1)),
        0x25 => Some((Rdna2AtomicOp::SMin, false, true, 1)),
        0x26 => Some((Rdna2AtomicOp::SMax, false, true, 1)),
        0x27 => Some((Rdna2AtomicOp::UMin, false, true, 1)),
        0x28 => Some((Rdna2AtomicOp::UMax, false, true, 1)),
        0x29 => Some((Rdna2AtomicOp::And, false, true, 1)),
        0x2A => Some((Rdna2AtomicOp::Or, false, true, 1)),
        0x2B => Some((Rdna2AtomicOp::Xor, false, true, 1)),
        0x2D => Some((Rdna2AtomicOp::Swap, false, true, 1)),
        0x30 => Some((Rdna2AtomicOp::CmpSwap, false, true, 2)),
        _ => None,
    }
}

pub(super) const fn classify_atomic_detail(detail: &Rdna2Detail) -> Option<Rdna2AtomicInfo> {
    match *detail {
        Rdna2Detail::Mubuf { op, glc, .. } => {
            let Some((atomic_op, is_64bit, is_float, data_vgpr_count)) =
                classify_buf_or_flat_atomic_op(op)
            else {
                return None;
            };
            Some(Rdna2AtomicInfo {
                domain: Rdna2AtomicDomain::Buffer,
                op: atomic_op,
                is_64bit,
                is_float,
                returns_value: glc,
                data_vgpr_count,
            })
        }
        Rdna2Detail::Mimg { op, dmask, glc, .. } => {
            let Some((atomic_op, is_64bit, is_float, data_vgpr_count)) =
                classify_mimg_atomic_op(op, dmask)
            else {
                return None;
            };
            Some(Rdna2AtomicInfo {
                domain: Rdna2AtomicDomain::Image,
                op: atomic_op,
                is_64bit,
                is_float,
                returns_value: glc,
                data_vgpr_count,
            })
        }
        Rdna2Detail::Flat { seg, op, glc, .. } => {
            let Some((atomic_op, is_64bit, is_float, data_vgpr_count)) =
                classify_buf_or_flat_atomic_op(op)
            else {
                return None;
            };
            let domain = match seg {
                0 => Rdna2AtomicDomain::Flat,
                1 => Rdna2AtomicDomain::Scratch,
                _ => Rdna2AtomicDomain::Global,
            };
            Some(Rdna2AtomicInfo {
                domain,
                op: atomic_op,
                is_64bit,
                is_float,
                returns_value: glc,
                data_vgpr_count,
            })
        }
        Rdna2Detail::Ds { op, .. } => {
            let Some((atomic_op, is_64bit, returns_value, data_vgpr_count)) =
                classify_ds_atomic_op(op)
            else {
                return None;
            };
            Some(Rdna2AtomicInfo {
                domain: Rdna2AtomicDomain::Lds,
                op: atomic_op,
                is_64bit,
                is_float: false,
                returns_value,
                data_vgpr_count,
            })
        }
        _ => None,
    }
}

pub(super) const fn classify_ds_detail(detail: &Rdna2Detail) -> Option<Rdna2DsOpInfo> {
    let Rdna2Detail::Ds {
        op,
        gds,
        offset0,
        offset1,
        ..
    } = *detail
    else {
        return None;
    };
    let offset16 = (offset0 as u16) | ((offset1 as u16) << 8);
    let (kind, data_vgprs, is_wave_cross_lane, swizzle_mode) = match op {
        0x0D | 0x1E | 0x1F => (Rdna2DsOpKind::Write, 1, false, None),
        0x0E | 0x0F | 0x4D => (Rdna2DsOpKind::Write, 2, false, None),
        0xDE => (Rdna2DsOpKind::Write, 3, false, None),
        0xDF => (Rdna2DsOpKind::Write, 4, false, None),
        0x36 | 0x39..=0x3C => (Rdna2DsOpKind::Read, 1, false, None),
        0x37 | 0x38 | 0x76 => (Rdna2DsOpKind::Read, 2, false, None),
        0xFE => (Rdna2DsOpKind::Read, 3, false, None),
        0xFF => (Rdna2DsOpKind::Read, 4, false, None),
        0x35 | 0x3D => (
            Rdna2DsOpKind::Swizzle,
            1,
            true,
            Some(decode_ds_swizzle_offset(offset16)),
        ),
        0xB2 | 0xB6 => (Rdna2DsOpKind::Permute, 1, true, None),
        0xB3 | 0xB5 => (Rdna2DsOpKind::BPermute, 1, true, None),
        _ => match classify_ds_atomic_op(op) {
            Some((_, _, _, regs)) => (Rdna2DsOpKind::Atomic, regs, false, None),
            None => (Rdna2DsOpKind::Other, 1, false, None),
        },
    };
    Some(Rdna2DsOpInfo {
        kind,
        data_vgprs,
        offset16,
        is_wave_cross_lane,
        is_gds: gds,
        swizzle_mode,
    })
}

pub(super) const fn classify_wave_detail(detail: &Rdna2Detail) -> Option<Rdna2WaveOpInfo> {
    match *detail {
        Rdna2Detail::Sop1 { op, .. } => match op {
            0x09 => Some(Rdna2WaveOpInfo {
                kind: Rdna2WaveOpKind::Wqm,
                is_wave64_mask: false,
                is_cross_lane: true,
            }),
            0x0A => Some(Rdna2WaveOpInfo {
                kind: Rdna2WaveOpKind::Wqm,
                is_wave64_mask: true,
                is_cross_lane: true,
            }),
            0x0D => Some(Rdna2WaveOpInfo {
                kind: Rdna2WaveOpKind::Bcnt0B32,
                is_wave64_mask: false,
                is_cross_lane: false,
            }),
            0x0E => Some(Rdna2WaveOpInfo {
                kind: Rdna2WaveOpKind::Bcnt0B64,
                is_wave64_mask: true,
                is_cross_lane: false,
            }),
            0x0F => Some(Rdna2WaveOpInfo {
                kind: Rdna2WaveOpKind::Bcnt1B32,
                is_wave64_mask: false,
                is_cross_lane: false,
            }),
            0x10 => Some(Rdna2WaveOpInfo {
                kind: Rdna2WaveOpKind::Bcnt1B64,
                is_wave64_mask: true,
                is_cross_lane: false,
            }),
            0x11 => Some(Rdna2WaveOpInfo {
                kind: Rdna2WaveOpKind::Ff0B32,
                is_wave64_mask: false,
                is_cross_lane: false,
            }),
            0x12 => Some(Rdna2WaveOpInfo {
                kind: Rdna2WaveOpKind::Ff0B64,
                is_wave64_mask: true,
                is_cross_lane: false,
            }),
            0x13 => Some(Rdna2WaveOpInfo {
                kind: Rdna2WaveOpKind::Ff1B32,
                is_wave64_mask: false,
                is_cross_lane: false,
            }),
            0x14 => Some(Rdna2WaveOpInfo {
                kind: Rdna2WaveOpKind::Ff1B64,
                is_wave64_mask: true,
                is_cross_lane: false,
            }),
            0x15 => Some(Rdna2WaveOpInfo {
                kind: Rdna2WaveOpKind::FlbitB32,
                is_wave64_mask: false,
                is_cross_lane: false,
            }),
            0x16 => Some(Rdna2WaveOpInfo {
                kind: Rdna2WaveOpKind::FlbitB64,
                is_wave64_mask: true,
                is_cross_lane: false,
            }),
            0x17 => Some(Rdna2WaveOpInfo {
                kind: Rdna2WaveOpKind::FlbitI32,
                is_wave64_mask: false,
                is_cross_lane: false,
            }),
            0x18 => Some(Rdna2WaveOpInfo {
                kind: Rdna2WaveOpKind::FlbitI64,
                is_wave64_mask: true,
                is_cross_lane: false,
            }),
            0x2C => Some(Rdna2WaveOpInfo {
                kind: Rdna2WaveOpKind::QuadMask,
                is_wave64_mask: false,
                is_cross_lane: true,
            }),
            0x2D => Some(Rdna2WaveOpInfo {
                kind: Rdna2WaveOpKind::QuadMask,
                is_wave64_mask: true,
                is_cross_lane: true,
            }),
            _ => None,
        },
        Rdna2Detail::Vop1 { op: 0x02, .. } => Some(Rdna2WaveOpInfo {
            kind: Rdna2WaveOpKind::ReadFirstLane,
            is_wave64_mask: false,
            is_cross_lane: true,
        }),
        Rdna2Detail::Vopc { .. } => Some(Rdna2WaveOpInfo {
            kind: Rdna2WaveOpKind::BallotCmp,
            is_wave64_mask: false,
            is_cross_lane: true,
        }),
        Rdna2Detail::Vop3 { op, .. } => match op {
            0x000..=0x0FF => Some(Rdna2WaveOpInfo {
                kind: Rdna2WaveOpKind::BallotCmp,
                is_wave64_mask: false,
                is_cross_lane: true,
            }),
            0x182 => Some(Rdna2WaveOpInfo {
                kind: Rdna2WaveOpKind::ReadFirstLane,
                is_wave64_mask: false,
                is_cross_lane: true,
            }),
            0x360 => Some(Rdna2WaveOpInfo {
                kind: Rdna2WaveOpKind::ReadLane,
                is_wave64_mask: false,
                is_cross_lane: true,
            }),
            0x361 => Some(Rdna2WaveOpInfo {
                kind: Rdna2WaveOpKind::WriteLane,
                is_wave64_mask: false,
                is_cross_lane: true,
            }),
            0x365 => Some(Rdna2WaveOpInfo {
                kind: Rdna2WaveOpKind::MbcntLo,
                is_wave64_mask: false,
                is_cross_lane: false,
            }),
            0x366 => Some(Rdna2WaveOpInfo {
                kind: Rdna2WaveOpKind::MbcntHi,
                is_wave64_mask: true,
                is_cross_lane: false,
            }),
            0x377 => Some(Rdna2WaveOpInfo {
                kind: Rdna2WaveOpKind::PermLane16,
                is_wave64_mask: false,
                is_cross_lane: true,
            }),
            0x378 => Some(Rdna2WaveOpInfo {
                kind: Rdna2WaveOpKind::PermLaneX16,
                is_wave64_mask: false,
                is_cross_lane: true,
            }),
            _ => None,
        },
        Rdna2Detail::Ds { op, .. } => match op {
            0x35 | 0x3D => Some(Rdna2WaveOpInfo {
                kind: Rdna2WaveOpKind::DsSwizzle,
                is_wave64_mask: false,
                is_cross_lane: true,
            }),
            0xB2 | 0xB6 => Some(Rdna2WaveOpInfo {
                kind: Rdna2WaveOpKind::DsPermute,
                is_wave64_mask: false,
                is_cross_lane: true,
            }),
            0xB3 | 0xB5 => Some(Rdna2WaveOpInfo {
                kind: Rdna2WaveOpKind::DsBPermute,
                is_wave64_mask: false,
                is_cross_lane: true,
            }),
            _ => None,
        },
        _ => None,
    }
}
