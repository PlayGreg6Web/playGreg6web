//! Vertex `@builtin(instance_index)` (`v3`) live-in detection and scalar-read console user-data
//! SGPR -> `WgslBindingSource::RootConstants` uniform-buffer inference (`#663`).
//!
//! 1. **Vertex `InstanceID` (`v3`):** On AMD RDNA2 (GFX10.3), legacy vertex shaders receive
//!    `SV_VertexID` in `v0` and `SV_InstanceID` in `v3`. [`detect_vs_uses_instance_index`] runs a
//!    CFG-aware backward liveness check on `v3` so `@builtin(instance_index)` is emitted (for both
//!    `VertexIndex` and `Attributes` modes) iff the vertex shader actually reads `v3` before
//!    writing it.
//! 2. **Scalar-read user SGPRs -> `RootConstants`:** Console root constants (`Constants32Bit`) are
//!    passed directly in stage user-data SGPRs (`s8..s31` graphics, `s4..s31` compute, `s16..s47`
//!    mesh). When a shader reads them directly as scalars (e.g. `s_cmp_lg_i32 s10, 0`,
//!    `s_mulk_i32 s13, 336`, `v_fma_mix_f32 ..., s11, ..., s12`), leaving them unseeded folds them
//!    to `0u`. [`infer_scalar_root_const_blocks`] performs exact CFG-aware backward demand
//!    analysis to separate runtime-consumed scalar user SGPRs from descriptor-table pointers, root
//!    descriptors, implicit heap pointers, raw GPU-VA pointers, and compute `TGID` SGPRs, and
//!    groups them into `RootConstants { user_sgpr }` uniform blocks matching
//!    `runtime/gpu/stage_reflection.cpp` and `web/workers/reflection_loader.js`.

use std::collections::{BTreeMap, BTreeSet};

use crate::convert::ShaderStage;
use crate::rdna2::{
    Rdna2Detail, Rdna2Instruction, SENDMSG_ID_GS_ALLOC_REQ, mimg_addr_vgpr,
    mimg_bvh_addr_vgpr_count, sendmsg_id, sop2_src_pair_widths, sopc_src_pair_widths,
    vop2_is_madk, vop3_is_interp_f16,
};
use crate::rdna2_cfg::{BranchKind, ControlFlowGraph, Terminator, classify_exec_mask_op};

use super::compute_tgid::detect_compute_tg_size_sgpr;
use super::dpp::{decode_dpp16, dpp_src0_operand, is_dpp_src0};
use super::isa_helpers::{
    CbvKey, DsLdsOp, DsPlanOp, MAX_SGPR_INDEX, ResourceKey, StorageDispatch, TexDim,
    checked_descriptor_sgpr, checked_sgpr_reg, checked_vgpr_reg, ds_plan_op, mimg_addr_layout,
    mimg_effective_addr_vgpr_count, mtbuf_load_components, mtbuf_storage_op, mubuf_load_components,
    mubuf_storage_op, smem_load_dword_count, vop3p_is_ternary, vopc_sdwab_sdst,
};
use super::origin_analysis::{initial_user_sgpr_base, initial_user_sgpr_limit};
use super::origin_lattice::{decode_const_lane_index, sop1_reads_pair, sop1_writes_pair};
use super::sdwa::decode_sdwa;
use super::types::{CbvRefSource, WgslBindingSource};

/// One contiguous (non-barrier-separated) block of scalar-read console user-data SGPRs backed by
/// a `var<uniform>` binding with `source: WgslBindingSource::RootConstants { user_sgpr }`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ScalarRootConstBlock {
    /// Starting console user-data SGPR (`Constants32Bit` parameter start) emitted in
    /// `WgslBindingSource::RootConstants { user_sgpr: u32::from(base_sgpr) }`.
    pub(super) base_sgpr: u8,
    /// Number of 32-bit dwords covered by the uniform buffer (`base_sgpr..base_sgpr+dword_count`).
    pub(super) dword_count: u32,
    /// Sorted `(sgpr_reg, dword_offset)` pairs to seed in `IrEmitter::emit_prologue`.
    pub(super) seeded_sgprs: Vec<(u8, u32)>,
}

const INSTANCE_ID_VGPR: u8 = 3;
const INSTANCE_ID_SRC: u16 = 256 + INSTANCE_ID_VGPR as u16;

#[inline]
fn vgpr_range_has_v3(base: u8, count: u8) -> bool {
    (0..count).any(|d| checked_vgpr_reg(base, d) == Some(INSTANCE_ID_VGPR))
}

#[inline]
fn buf_addr_has_v3(offen: bool, idxen: bool, vaddr: u8) -> bool {
    ((offen || idxen) && vaddr == INSTANCE_ID_VGPR)
        || (offen && idxen && checked_vgpr_reg(vaddr, 1) == Some(INSTANCE_ID_VGPR))
}

#[inline]
fn mimg_addr_has_v3(vaddr: u8, nsize: u8, nsa_vaddrs: &[u8; 12], count: u8) -> bool {
    (0..count).any(|a| mimg_addr_vgpr(vaddr, nsize, nsa_vaddrs, a) == Some(INSTANCE_ID_VGPR))
}

/// Resolve `(eff_src0, eff_src1, preserves_vdst)` for `VOP1`/`VOP2`/`VOPC` with SDWA/DPP.
#[inline]
fn decode_vop_ext_operands(src0: u16, vsrc1: u8, lit: Option<u32>, ext: bool) -> (u16, u16, bool) {
    if ext && let Some(w1) = lit {
        if src0 == 0xF9 {
            let s = decode_sdwa(w1, vsrc1);
            return (s.src0.src, s.src1.src, s.dst_sel < 6 && s.dst_unused >= 2);
        }
        if is_dpp_src0(src0) {
            let preserves = src0 == 0xFA && {
                let d = decode_dpp16(w1);
                d.row_mask != 0xF
                    || d.bank_mask != 0xF
                    || (!d.bound_ctrl && matches!(d.dpp_ctrl, 0x101..=0x11F | 0x130 | 0x134 | 0x142 | 0x143))
            };
            return (dpp_src0_operand(w1), 256 + u16::from(vsrc1), preserves);
        }
    }
    (src0, 256 + u16::from(vsrc1), false)
}

#[inline]
const fn vop1_is_64_src(op: u8) -> bool {
    matches!(op, 0x03 | 0x0F | 0x15 | 0x17..=0x1A | 0x2F | 0x31 | 0x34 | 0x3C..=0x3E)
}

#[inline]
const fn vop1_is_64_dst(op: u8) -> bool {
    matches!(op, 0x04 | 0x10 | 0x16..=0x1A | 0x2F | 0x31 | 0x34 | 0x3D | 0x3E)
}

/// Exact CFG-aware backward liveness check for whether a vertex shader reads `v3`
/// (`SV_InstanceID`) before writing it along any reachable path from entry.
///
/// Excludes IA vertex-buffer fetches (`!vertex_storage_buf_insts.contains(&inst_idx)`), whose
/// `vaddr` is not emitted in WGSL because WebGPU vertex-buffer step mode supplies attributes via
/// `VsIn`.
pub(super) fn detect_vs_uses_instance_index(
    active: &[Rdna2Instruction],
    vertex_storage_buf_insts: &BTreeSet<usize>,
) -> bool {
    if active.is_empty() {
        return false;
    }
    let cfg = ControlFlowGraph::from_instructions(active);
    let Some(entry) = cfg.entry() else {
        return false;
    };

    let inst_v3_read_write = |inst_idx: usize, inst: &Rdna2Instruction| -> (bool, bool) {
        if inst.truncated {
            return (false, false);
        }
        let (mut reads, mut writes) = (false, false);
        match &inst.detail {
            Rdna2Detail::Vop1 { op, vdst, src0, literal } => {
                if matches!(*op, 0x00 | 0x1B | 0x41) {
                    return (false, false);
                }
                let (eff_s0, _, preserves) = decode_vop_ext_operands(*src0, 0, *literal, true);
                reads |= eff_s0 == INSTANCE_ID_SRC || (vop1_is_64_src(*op) && eff_s0 == INSTANCE_ID_SRC - 1);
                if *op == 0x65 {
                    if *vdst == INSTANCE_ID_VGPR {
                        reads = true;
                        writes = true;
                    }
                    writes |= eff_s0 == INSTANCE_ID_SRC;
                } else if *op != 0x02 {
                    reads |= preserves && *vdst == INSTANCE_ID_VGPR;
                    writes |= *vdst == INSTANCE_ID_VGPR
                        || (vop1_is_64_dst(*op) && checked_vgpr_reg(*vdst, 1) == Some(INSTANCE_ID_VGPR));
                }
            }
            Rdna2Detail::Vopc { op, vsrc1, src0, literal } => {
                let (s0, s1, _) = decode_vop_ext_operands(*src0, *vsrc1, *literal, true);
                let is_64 = matches!(*op, 0x20..=0x3F | 0xA0..=0xA8 | 0xB0..=0xB8 | 0xE0..=0xE7 | 0xF0..=0xF7);
                reads = s0 == INSTANCE_ID_SRC
                    || s1 == INSTANCE_ID_SRC
                    || (is_64 && (s0 == INSTANCE_ID_SRC - 1 || (!matches!(*op, 0xA8 | 0xB8) && s1 == INSTANCE_ID_SRC - 1)));
            }
            Rdna2Detail::Vop2 { op, vdst, vsrc1, src0, literal } => {
                let (s0, s1, preserves) = decode_vop_ext_operands(*src0, *vsrc1, *literal, !vop2_is_madk(*op));
                reads |= s0 == INSTANCE_ID_SRC
                    || s1 == INSTANCE_ID_SRC
                    || ((preserves || matches!(*op, 0x02 | 0x06 | 0x0D | 0x0E | 0x1F | 0x2B | 0x36 | 0x3C))
                        && *vdst == INSTANCE_ID_VGPR);
                writes |= *vdst == INSTANCE_ID_VGPR;
            }
            Rdna2Detail::Vop3 { op, vdst, src0, src1, src2, .. } => {
                if matches!(*op, 0x180 | 0x19B | 0x1C1) {
                    return (false, false);
                }
                if vop3_is_interp_f16(*op) {
                    return (
                        *src1 == INSTANCE_ID_SRC || (matches!(*op, 0x343 | 0x35A) && *src2 == INSTANCE_ID_SRC),
                        *vdst == INSTANCE_ID_VGPR,
                    );
                }
                let is_unary = (0x180..=0x1FF).contains(op);
                let is_s0_64 = (is_unary && vop1_is_64_src((*op - 0x180) as u8))
                    || matches!(*op, 0x020..=0x03F | 0x0A0..=0x0A8 | 0x0B0..=0x0B8 | 0x0E0..=0x0E7 | 0x0F0..=0x0F7 | 0x14C | 0x160 | 0x164 | 0x16E | 0x280 | 0x367 | 0x368);
                reads |= *src0 == INSTANCE_ID_SRC || (is_s0_64 && *src0 == INSTANCE_ID_SRC - 1);
                if !is_unary {
                    let is_s1_64 = matches!(*op, 0x020..=0x03F | 0x0A0..=0x0A7 | 0x0B0..=0x0B7 | 0x0E0..=0x0E7 | 0x0F0..=0x0F7 | 0x14C | 0x160 | 0x164 | 0x16E | 0x280 | 0x2FF..=0x301 | 0x367);
                    reads |= *src1 == INSTANCE_ID_SRC || (is_s1_64 && *src1 == INSTANCE_ID_SRC - 1);
                }
                if matches!(*op, 0x100 | 0x101 | 0x128..=0x12A | 0x140..=0x165 | 0x16D..=0x171 | 0x178 | 0x340..=0x35F | 0x36D..=0x373 | 0x377 | 0x378) {
                    reads |= *src2 == INSTANCE_ID_SRC
                        || (matches!(*op, 0x14C | 0x160 | 0x164 | 0x16E | 0x170 | 0x171) && *src2 == INSTANCE_ID_SRC - 1);
                }
                if matches!(*op, 0x102 | 0x106 | 0x10D | 0x10E | 0x11F | 0x12B | 0x136 | 0x13C | 0x1E5)
                    && *vdst == INSTANCE_ID_VGPR
                {
                    reads = true;
                }
                // `v_writelane_b32` (0x361) only writes a per-lane spill slot, leaving `v_3` live.
                if *op > 0xFF && !matches!(*op, 0x182 | 0x360 | 0x361) {
                    let is_64_dst = (is_unary && vop1_is_64_dst((*op - 0x180) as u8))
                        || matches!(*op, 0x14C | 0x160 | 0x164 | 0x16E | 0x170 | 0x171 | 0x280 | 0x2FF..=0x301 | 0x367 | 0x368);
                    writes |= *vdst == INSTANCE_ID_VGPR
                        || (*op == 0x1E5 && *src0 == INSTANCE_ID_SRC)
                        || (is_64_dst && checked_vgpr_reg(*vdst, 1) == Some(INSTANCE_ID_VGPR));
                }
            }
            Rdna2Detail::Vop3P { op, vdst, src0, src1, src2, .. } => {
                reads |= *src0 == INSTANCE_ID_SRC
                    || *src1 == INSTANCE_ID_SRC
                    || (vop3p_is_ternary(*op) && *src2 == INSTANCE_ID_SRC)
                    || (matches!(*op, 0x21 | 0x22) && *vdst == INSTANCE_ID_VGPR);
                writes |= *vdst == INSTANCE_ID_VGPR;
            }
            Rdna2Detail::Vintrp { op, vdst, vsrc, .. } => {
                reads |= (matches!(*op, 0 | 1) && *vsrc == INSTANCE_ID_VGPR)
                    || (*op == 1 && *vdst == INSTANCE_ID_VGPR);
                writes |= *vdst == INSTANCE_ID_VGPR;
            }
            Rdna2Detail::Mubuf { op, offen, idxen, lds, vaddr, vdata, .. } => {
                if let Some(atomic) = inst.atomic_info() {
                    reads |= buf_addr_has_v3(*offen, *idxen, *vaddr)
                        || vgpr_range_has_v3(*vdata, atomic.data_vgpr_count);
                    if atomic.returns_value {
                        writes |= vgpr_range_has_v3(*vdata, if atomic.is_64bit { 2 } else { 1 });
                    }
                } else if !vertex_storage_buf_insts.contains(&inst_idx)
                    && let Some(comps) = mubuf_load_components(*op)
                {
                    writes |= !*lds && vgpr_range_has_v3(*vdata, comps);
                } else if let Some(buf_op) = mubuf_storage_op(*op) {
                    reads |= buf_addr_has_v3(*offen, *idxen, *vaddr);
                    if buf_op.is_store() {
                        reads |= vgpr_range_has_v3(*vdata, buf_op.vdata_count());
                    } else if !*lds {
                        writes |= vgpr_range_has_v3(*vdata, buf_op.vdata_count());
                    }
                }
            }
            Rdna2Detail::Mtbuf { op, offen, idxen, vaddr, vdata, .. } => {
                if !vertex_storage_buf_insts.contains(&inst_idx)
                    && let Some(comps) = mtbuf_load_components(*op)
                {
                    writes |= vgpr_range_has_v3(*vdata, comps);
                } else if let Some((is_store, cnt)) = mtbuf_storage_op(*op)
                    .map(|b| (b.is_store(), b.vdata_count()))
                    .or_else(|| matches!(*op, 0x08..=0x0F).then(|| (*op >= 0x0C, ((*op & 3) + 1).div_ceil(2))))
                {
                    reads |= buf_addr_has_v3(*offen, *idxen, *vaddr);
                    if is_store {
                        reads |= vgpr_range_has_v3(*vdata, cnt);
                    } else {
                        writes |= vgpr_range_has_v3(*vdata, cnt);
                    }
                }
            }
            Rdna2Detail::Mimg { op, dmask, dim, a16, d16, nsize, vaddr, nsa_vaddrs, vdata, .. } => {
                if let Some(addr_cnt) = mimg_bvh_addr_vgpr_count(*op, *a16) {
                    reads |= mimg_addr_has_v3(*vaddr, *nsize, nsa_vaddrs, addr_cnt);
                    writes |= vgpr_range_has_v3(*vdata, 4);
                } else if *op == 0x0E {
                    reads |= mimg_addr_has_v3(*vaddr, *nsize, nsa_vaddrs, 1);
                    let comps = if *dmask == 0 { 4 } else { dmask.count_ones() };
                    writes |= vgpr_range_has_v3(*vdata, if *d16 { comps.div_ceil(2) } else { comps } as u8);
                } else if let Some(atomic) = inst.atomic_info() {
                    let addr_vgprs = if *a16 {
                        match *dim & 0x7 { 0 | 1 | 4 => 1, _ => 2 }
                    } else {
                        match *dim & 0x7 { 0 => 1, 1 | 4 => 2, 7 => 4, _ => 3 }
                    };
                    reads |= mimg_addr_has_v3(*vaddr, *nsize, nsa_vaddrs, addr_vgprs)
                        || vgpr_range_has_v3(*vdata, atomic.data_vgpr_count);
                    if atomic.returns_value {
                        writes |= vgpr_range_has_v3(*vdata, if atomic.is_64bit { 2 } else { 1 });
                    }
                } else if let Some(layout) = mimg_addr_layout(*op) {
                    let comps = if layout.is_gather4 || *dmask == 0 { 4 } else { dmask.count_ones() };
                    let data_vgprs = if *d16 { comps.div_ceil(2) } else { comps } as u8;
                    if !layout.is_get_lod {
                        let td = if layout.is_load || layout.is_store {
                            TexDim::from_storage_mimg_dim(*dim)
                        } else {
                            TexDim::from_mimg_dim(*dim)
                        };
                        reads |= mimg_addr_has_v3(*vaddr, *nsize, nsa_vaddrs, mimg_effective_addr_vgpr_count(layout, *dim, td, *a16));
                    }
                    if layout.is_store {
                        reads |= vgpr_range_has_v3(*vdata, data_vgprs);
                    } else {
                        writes |= vgpr_range_has_v3(*vdata, data_vgprs);
                    }
                }
            }
            Rdna2Detail::Flat { seg, op, lds, addr, data, saddr, vdst, .. } => {
                let addr_cnt: u8 = if *seg == 0 || (*seg == 2 && crate::rdna2::is_flat_saddr_off(*saddr)) { 2 } else { 1 };
                reads |= vgpr_range_has_v3(*addr, addr_cnt);
                if let Some(atomic) = inst.atomic_info() {
                    reads |= vgpr_range_has_v3(*data, atomic.data_vgpr_count);
                    if atomic.returns_value {
                        writes |= vgpr_range_has_v3(*vdst, if atomic.is_64bit { 2 } else { 1 });
                    }
                } else if matches!(*op, 0x18..=0x1F) {
                    let cnt: u8 = match *op { 0x1D => 2, 0x1F => 3, 0x1E => 4, _ => 1 };
                    reads |= vgpr_range_has_v3(*data, cnt);
                } else if matches!(*op, 0x08..=0x0F) && (!*lds || *seg == 1) {
                    let cnt: u8 = match *op { 0x0D => 2, 0x0F => 3, 0x0E => 4, _ => 1 };
                    writes |= vgpr_range_has_v3(*vdst, cnt);
                } else if matches!(*op, 0x20..=0x27) && (!*lds || *seg == 1) && *vdst == INSTANCE_ID_VGPR {
                    reads = true;
                    writes = true;
                }
            }
            Rdna2Detail::Ds { op, addr, data0, data1, vdst, .. } => {
                if matches!(*op, 0x35 | 0x3D) {
                    reads |= *addr == INSTANCE_ID_VGPR;
                    writes |= *vdst == INSTANCE_ID_VGPR;
                } else if matches!(*op, 0xB2 | 0xB3 | 0xB5 | 0xB6) {
                    reads |= *addr == INSTANCE_ID_VGPR || *data0 == INSTANCE_ID_VGPR;
                    writes |= *vdst == INSTANCE_ID_VGPR;
                } else if matches!(*op, 0x15 | 0x55) {
                    reads |= *addr == INSTANCE_ID_VGPR || *data0 == INSTANCE_ID_VGPR;
                    writes |= *op == 0x55 && *vdst == INSTANCE_ID_VGPR;
                } else if let Some(plan_op) = ds_plan_op(*op) {
                    if !matches!(plan_op, DsPlanOp::Append | DsPlanOp::WriteAddTid | DsPlanOp::ReadAddTid) {
                        reads |= *addr == INSTANCE_ID_VGPR;
                    }
                    match plan_op {
                        DsPlanOp::Lowerable(DsLdsOp::ReadContiguous(n)) => writes |= vgpr_range_has_v3(*vdst, n),
                        DsPlanOp::Lowerable(DsLdsOp::Read2 { .. }) => writes |= vgpr_range_has_v3(*vdst, 2),
                        DsPlanOp::Read2B64 { .. } => writes |= vgpr_range_has_v3(*vdst, 4),
                        DsPlanOp::Lowerable(DsLdsOp::WriteContiguous(n)) => reads |= vgpr_range_has_v3(*data0, n),
                        DsPlanOp::Lowerable(DsLdsOp::Write2 { .. }) => reads |= *data0 == INSTANCE_ID_VGPR || *data1 == INSTANCE_ID_VGPR,
                        DsPlanOp::Write2B64 { .. } => reads |= vgpr_range_has_v3(*data0, 2) || vgpr_range_has_v3(*data1, 2),
                        DsPlanOp::Lowerable(DsLdsOp::Atomic { returns_value, .. })
                        | DsPlanOp::SignedAtomic { returns_value, .. } => {
                            reads |= *data0 == INSTANCE_ID_VGPR;
                            writes |= returns_value && *vdst == INSTANCE_ID_VGPR;
                        }
                        DsPlanOp::Cmpst { returns_value } => {
                            reads |= *data0 == INSTANCE_ID_VGPR || *data1 == INSTANCE_ID_VGPR;
                            writes |= returns_value && *vdst == INSTANCE_ID_VGPR;
                        }
                        DsPlanOp::WriteD16Hi | DsPlanOp::WriteAddTid => reads |= *data0 == INSTANCE_ID_VGPR,
                        DsPlanOp::ReadD16 { .. } => {
                            reads |= *vdst == INSTANCE_ID_VGPR;
                            writes |= *vdst == INSTANCE_ID_VGPR;
                        }
                        DsPlanOp::Append | DsPlanOp::OrderedCount | DsPlanOp::ReadAddTid => writes |= *vdst == INSTANCE_ID_VGPR,
                        DsPlanOp::Lowerable(DsLdsOp::Swizzle | DsLdsOp::Permute | DsLdsOp::BPermute) => {}
                    }
                }
            }
            Rdna2Detail::Exp { en, compr, vsrc, .. } => {
                reads |= if *compr {
                    ((*en & 0b0001) != 0 && vsrc[0] == INSTANCE_ID_VGPR)
                        || ((*en & 0b0100) != 0 && vsrc[1] == INSTANCE_ID_VGPR)
                } else {
                    vsrc.iter().enumerate().any(|(i, &r)| (*en & (1 << i)) != 0 && r == INSTANCE_ID_VGPR)
                };
            }
            _ => {}
        }
        (reads, writes)
    };

    let num_blocks = cfg.blocks.len();
    let mut block_gen = vec![false; num_blocks];
    let mut block_kill = vec![false; num_blocks];
    for (bid, block) in cfg.blocks.iter().enumerate() {
        if block.synthetic_exit {
            continue;
        }
        let mut read_before_write = false;
        let mut kill = false;
        for inst_idx in block.instr_range.clone() {
            if let Some(inst) = active.get(inst_idx) {
                let (r, w) = inst_v3_read_write(inst_idx, inst);
                if r && !kill {
                    read_before_write = true;
                }
                if w {
                    kill = true;
                }
            }
        }
        block_gen[bid] = read_before_write;
        block_kill[bid] = kill;
    }

    let mut live_in = block_gen.clone();
    loop {
        let mut changed = false;
        for bid in (0..num_blocks).rev() {
            let block = &cfg.blocks[bid];
            if block.synthetic_exit {
                continue;
            }
            let live_out = block
                .terminator
                .successors()
                .iter()
                .any(|&succ| live_in.get(succ).copied().unwrap_or(false));
            let next_in = block_gen[bid] || (live_out && !block_kill[bid]);
            if next_in != live_in[bid] {
                live_in[bid] = next_in;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    live_in[entry]
}

#[inline]
fn mark_u64(reg: u32, limit: u8, mask: &mut u64) {
    if reg < u32::from(limit) {
        *mask |= 1u64 << reg;
    }
}

#[inline]
fn smem_mask_has(smem_rbw_mask: u64, reg: u32) -> bool {
    reg < 64 && (smem_rbw_mask & (1u64 << reg)) != 0
}

fn classify_cbv_ref_sgprs(
    cbv: CbvRefSource,
    user_limit: u8,
    smem_rbw_mask: u64,
    non_rc_mask: &mut u64,
    known_rc_mask: &mut u64,
) {
    match cbv {
        CbvRefSource::Table { user_sgpr, .. } => {
            mark_u64(user_sgpr, user_limit, non_rc_mask);
            if let Some(hi) = user_sgpr.checked_add(1)
                && smem_mask_has(smem_rbw_mask, hi)
            {
                mark_u64(hi, user_limit, non_rc_mask);
            }
        }
        CbvRefSource::RootDescriptor { user_sgpr } => {
            mark_u64(user_sgpr, user_limit, non_rc_mask);
            mark_u64(user_sgpr.saturating_add(1), user_limit, non_rc_mask);
            for extra in 2u32..4 {
                if let Some(r) = user_sgpr.checked_add(extra)
                    && smem_mask_has(smem_rbw_mask, r)
                {
                    mark_u64(r, user_limit, non_rc_mask);
                }
            }
        }
        CbvRefSource::RootConstants { user_sgpr } => {
            mark_u64(user_sgpr, user_limit, known_rc_mask);
        }
    }
}

fn classify_binding_source_sgprs(
    src: WgslBindingSource,
    user_limit: u8,
    smem_rbw_mask: u64,
    non_rc_mask: &mut u64,
    known_rc_mask: &mut u64,
    has_sm66_implicit_heap: &mut bool,
) {
    match src {
        WgslBindingSource::Table { user_sgpr, .. } => {
            mark_u64(user_sgpr, user_limit, non_rc_mask);
            if let Some(hi) = user_sgpr.checked_add(1)
                && smem_mask_has(smem_rbw_mask, hi)
            {
                mark_u64(hi, user_limit, non_rc_mask);
            }
        }
        WgslBindingSource::RootDescriptor {
            user_sgpr,
            table_byte_offset,
        } => {
            mark_u64(user_sgpr, user_limit, non_rc_mask);
            if table_byte_offset.is_some() {
                if let Some(hi) = user_sgpr.checked_add(1)
                    && smem_mask_has(smem_rbw_mask, hi)
                {
                    mark_u64(hi, user_limit, non_rc_mask);
                }
            } else {
                mark_u64(user_sgpr.saturating_add(1), user_limit, non_rc_mask);
                for extra in 2u32..4 {
                    if let Some(r) = user_sgpr.checked_add(extra)
                        && smem_mask_has(smem_rbw_mask, r)
                    {
                        mark_u64(r, user_limit, non_rc_mask);
                    }
                }
            }
        }
        WgslBindingSource::RootConstants { user_sgpr } => {
            mark_u64(user_sgpr, user_limit, known_rc_mask);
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
            mark_u64(base_user_sgpr, user_limit, non_rc_mask);
            if let Some(hi) = base_user_sgpr.checked_add(1)
                && smem_mask_has(smem_rbw_mask, hi)
            {
                mark_u64(hi, user_limit, non_rc_mask);
            }
            mark_u64(index_user_sgpr, user_limit, known_rc_mask);
        }
        WgslBindingSource::CbvIndexedResourceHeap(h)
        | WgslBindingSource::CbvIndexedSamplerHeap(h) => {
            *has_sm66_implicit_heap = true;
            classify_cbv_ref_sgprs(h.cbv, user_limit, smem_rbw_mask, non_rc_mask, known_rc_mask);
            if let Some(idx_off) = h.index_offset {
                mark_u64(idx_off.user_sgpr, user_limit, known_rc_mask);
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
            *has_sm66_implicit_heap = true;
            classify_cbv_ref_sgprs(h.cbv, user_limit, smem_rbw_mask, non_rc_mask, known_rc_mask);
            classify_cbv_ref_sgprs(
                cbv_index_offset.cbv,
                user_limit,
                smem_rbw_mask,
                non_rc_mask,
                known_rc_mask,
            );
            if let Some(idx_off) = cbv_index_offset.index_offset {
                mark_u64(idx_off.user_sgpr, user_limit, known_rc_mask);
            }
        }
        WgslBindingSource::LaneIndexedResourceHeap(h)
        | WgslBindingSource::LaneIndexedSamplerHeap(h) => {
            *has_sm66_implicit_heap = true;
            if let Some(wb) = h.window_base {
                classify_cbv_ref_sgprs(
                    wb.cbv,
                    user_limit,
                    smem_rbw_mask,
                    non_rc_mask,
                    known_rc_mask,
                );
                if let Some(idx_off) = wb.index_offset {
                    mark_u64(idx_off.user_sgpr, user_limit, known_rc_mask);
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
            *has_sm66_implicit_heap = true;
            if let Some(wb) = h.window_base {
                classify_cbv_ref_sgprs(
                    wb.cbv,
                    user_limit,
                    smem_rbw_mask,
                    non_rc_mask,
                    known_rc_mask,
                );
            }
            classify_cbv_ref_sgprs(
                cbv_index_offset.cbv,
                user_limit,
                smem_rbw_mask,
                non_rc_mask,
                known_rc_mask,
            );
            if let Some(idx_off) = cbv_index_offset.index_offset {
                mark_u64(idx_off.user_sgpr, user_limit, known_rc_mask);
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

/// Maximum distinct VGPRs tracked for exact `(vgpr, lane)` SGPR spill/reload demand (`v_writelane_b32`
/// / `v_readlane_b32`). RDNA2 has 106 SGPRs total and each VGPR holds 32–64 spill lanes, so 16
/// slots covers >512 simultaneous spilled SGPRs with zero heap allocation in the dataflow loop.
const MAX_TRACKED_SPILL_VGPRS: usize = 16;

struct SpillVgprTable {
    slot_of_vgpr: [u8; 256],
    slot_count: usize,
    read_as_vector: [bool; 256],
}

#[inline]
fn is_vop3_ternary(op: u16) -> bool {
    matches!(
        op,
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
    )
}

#[inline]
fn mark_src_vgpr_read(src: u16, read_as_vector: &mut [bool; 256]) {
    if (256..=511).contains(&src) {
        read_as_vector[(src - 256) as usize] = true;
    }
}

fn collect_spill_vgpr_table(active: &[Rdna2Instruction]) -> SpillVgprTable {
    let mut slot_of_vgpr = [u8::MAX; 256];
    let mut slot_count = 0usize;
    let mut read_as_vector = [false; 256];

    for inst in active {
        if inst.truncated {
            continue;
        }
        match &inst.detail {
            Rdna2Detail::Vop1 {
                op,
                vdst,
                src0,
                literal,
            } => {
                if !matches!(*op, 0x00 | 0x1B | 0x41) {
                    let (eff_s0, _, preserves) = decode_vop_ext_operands(*src0, 0, *literal, true);
                    mark_src_vgpr_read(eff_s0, &mut read_as_vector);
                    if *op == 0x65 || preserves {
                        read_as_vector[usize::from(*vdst)] = true;
                    }
                }
            }
            Rdna2Detail::Vopc {
                vsrc1,
                src0,
                literal,
                ..
            } => {
                let (eff_s0, eff_s1, _) = decode_vop_ext_operands(*src0, *vsrc1, *literal, true);
                mark_src_vgpr_read(eff_s0, &mut read_as_vector);
                mark_src_vgpr_read(eff_s1, &mut read_as_vector);
            }
            Rdna2Detail::Vop2 {
                op,
                vdst,
                vsrc1,
                src0,
                literal,
            } => {
                let (eff_s0, eff_s1, preserves) =
                    decode_vop_ext_operands(*src0, *vsrc1, *literal, !vop2_is_madk(*op));
                mark_src_vgpr_read(eff_s0, &mut read_as_vector);
                mark_src_vgpr_read(eff_s1, &mut read_as_vector);
                if preserves || matches!(*op, 0x02 | 0x06 | 0x1F | 0x2B | 0x36 | 0x3C) {
                    read_as_vector[usize::from(*vdst)] = true;
                }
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
                if *op == 0x361 {
                    if decode_const_lane_index(*src1, *literal).is_some() {
                        let idx = usize::from(*vdst);
                        if slot_of_vgpr[idx] == u8::MAX && slot_count < MAX_TRACKED_SPILL_VGPRS {
                            slot_of_vgpr[idx] = slot_count as u8;
                            slot_count += 1;
                        }
                    }
                } else if *op == 0x360 {
                    // Tracked via per-lane spill slots in `step_demand_backward`.
                } else if !matches!(*op, 0x180 | 0x19B | 0x1C1) && !vop3_is_interp_f16(*op) {
                    mark_src_vgpr_read(*src0, &mut read_as_vector);
                    if !(0x180..=0x1FF).contains(op) {
                        mark_src_vgpr_read(*src1, &mut read_as_vector);
                        if matches!(*op, 0x2FF..=0x301) && (256..=510).contains(src1) {
                            mark_src_vgpr_read(*src1 + 1, &mut read_as_vector);
                        }
                    }
                    if is_vop3_ternary(*op) {
                        mark_src_vgpr_read(*src2, &mut read_as_vector);
                    }
                    if matches!(*op, 0x102 | 0x106 | 0x11F | 0x12B | 0x136 | 0x13C | 0x1E5) {
                        read_as_vector[usize::from(*vdst)] = true;
                    }
                }
            }
            Rdna2Detail::Vop3P {
                op,
                src0,
                src1,
                src2,
                ..
            } => {
                mark_src_vgpr_read(*src0, &mut read_as_vector);
                mark_src_vgpr_read(*src1, &mut read_as_vector);
                if vop3p_is_ternary(*op) {
                    mark_src_vgpr_read(*src2, &mut read_as_vector);
                }
            }
            Rdna2Detail::Mubuf {
                op,
                offen,
                idxen,
                vaddr,
                vdata,
                ..
            } => {
                if *offen || *idxen {
                    read_as_vector[usize::from(*vaddr)] = true;
                    if *offen
                        && *idxen
                        && let Some(v) = checked_vgpr_reg(*vaddr, 1)
                    {
                        read_as_vector[usize::from(v)] = true;
                    }
                }
                if let Some(buf_op) = mubuf_storage_op(*op)
                    && buf_op.is_store()
                {
                    for d in 0..buf_op.vdata_count() {
                        if let Some(v) = checked_vgpr_reg(*vdata, d) {
                            read_as_vector[usize::from(v)] = true;
                        }
                    }
                }
            }
            Rdna2Detail::Mtbuf {
                op,
                offen,
                idxen,
                vaddr,
                vdata,
                ..
            } => {
                if *offen || *idxen {
                    read_as_vector[usize::from(*vaddr)] = true;
                    if *offen
                        && *idxen
                        && let Some(v) = checked_vgpr_reg(*vaddr, 1)
                    {
                        read_as_vector[usize::from(v)] = true;
                    }
                }
                if let Some(buf_op) = mtbuf_storage_op(*op)
                    && buf_op.is_store()
                {
                    for d in 0..buf_op.vdata_count() {
                        if let Some(v) = checked_vgpr_reg(*vdata, d) {
                            read_as_vector[usize::from(v)] = true;
                        }
                    }
                }
            }
            Rdna2Detail::Mimg {
                op,
                vaddr,
                nsize,
                nsa_vaddrs,
                vdata,
                ..
            } => {
                for a in 0..8u8 {
                    if let Some(v) = mimg_addr_vgpr(*vaddr, *nsize, nsa_vaddrs, a) {
                        read_as_vector[usize::from(v)] = true;
                    }
                }
                if let Some(layout) = mimg_addr_layout(*op)
                    && layout.is_store
                {
                    for d in 0..4u8 {
                        if let Some(v) = checked_vgpr_reg(*vdata, d) {
                            read_as_vector[usize::from(v)] = true;
                        }
                    }
                }
            }
            Rdna2Detail::Exp {
                en, compr, vsrc, ..
            } => {
                if *compr {
                    if (*en & 0b0001) != 0 {
                        read_as_vector[usize::from(vsrc[0])] = true;
                    }
                    if (*en & 0b0100) != 0 {
                        read_as_vector[usize::from(vsrc[1])] = true;
                    }
                } else {
                    for (idx, &reg) in vsrc.iter().enumerate() {
                        if (*en & (1 << idx)) != 0 {
                            read_as_vector[usize::from(reg)] = true;
                        }
                    }
                }
            }
            Rdna2Detail::Ds {
                addr, data0, data1, ..
            } => {
                read_as_vector[usize::from(*addr)] = true;
                read_as_vector[usize::from(*data0)] = true;
                read_as_vector[usize::from(*data1)] = true;
            }
            Rdna2Detail::Flat { addr, data, .. } => {
                read_as_vector[usize::from(*addr)] = true;
                if let Some(v) = checked_vgpr_reg(*addr, 1) {
                    read_as_vector[usize::from(v)] = true;
                }
                for d in 0..4u8 {
                    if let Some(v) = checked_vgpr_reg(*data, d) {
                        read_as_vector[usize::from(v)] = true;
                    }
                }
            }
            Rdna2Detail::Vintrp { vsrc, .. } => {
                read_as_vector[usize::from(*vsrc)] = true;
            }
            _ => {}
        }
    }

    SpillVgprTable {
        slot_of_vgpr,
        slot_count,
        read_as_vector,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct LiveDemandState {
    scalar_sgprs: u128,
    scalar_scc: bool,
    scalar_m0: bool,
    mask_sgprs: u128,
    mask_vcc: bool,
    mask_exec: bool,
    ptr_sgprs: u128,
    ptr_scc: bool,
    scalar_lanes: [u64; MAX_TRACKED_SPILL_VGPRS],
    mask_lanes: [u64; MAX_TRACKED_SPILL_VGPRS],
    ptr_lanes: [u64; MAX_TRACKED_SPILL_VGPRS],
}

impl LiveDemandState {
    #[inline]
    fn join_from(&mut self, other: Self, spill_slots: usize) {
        self.scalar_sgprs |= other.scalar_sgprs;
        self.scalar_scc |= other.scalar_scc;
        self.scalar_m0 |= other.scalar_m0;
        self.mask_sgprs |= other.mask_sgprs;
        self.mask_vcc |= other.mask_vcc;
        self.mask_exec |= other.mask_exec;
        self.ptr_sgprs |= other.ptr_sgprs;
        self.ptr_scc |= other.ptr_scc;
        for i in 0..spill_slots {
            self.scalar_lanes[i] |= other.scalar_lanes[i];
            self.mask_lanes[i] |= other.mask_lanes[i];
            self.ptr_lanes[i] |= other.ptr_lanes[i];
        }
    }

    #[inline]
    fn lane_in_scalar(self, slot: u8, lane: u8) -> bool {
        (self.scalar_lanes[usize::from(slot)] & (1u64 << (lane & 63))) != 0
    }

    #[inline]
    fn lane_in_mask(self, slot: u8, lane: u8) -> bool {
        (self.mask_lanes[usize::from(slot)] & (1u64 << (lane & 63))) != 0
    }

    #[inline]
    fn lane_in_ptr(self, slot: u8, lane: u8) -> bool {
        (self.ptr_lanes[usize::from(slot)] & (1u64 << (lane & 63))) != 0
    }

    #[inline]
    fn any_lane_in_scalar(self, slot: u8) -> bool {
        self.scalar_lanes[usize::from(slot)] != 0
    }

    #[inline]
    fn any_lane_in_mask(self, slot: u8) -> bool {
        self.mask_lanes[usize::from(slot)] != 0
    }

    #[inline]
    fn any_lane_in_ptr(self, slot: u8) -> bool {
        self.ptr_lanes[usize::from(slot)] != 0
    }

    #[inline]
    fn add_scalar_lane(&mut self, slot: u8, lane: u8) {
        self.scalar_lanes[usize::from(slot)] |= 1u64 << (lane & 63);
    }

    #[inline]
    fn add_mask_lane(&mut self, slot: u8, lane: u8) {
        self.mask_lanes[usize::from(slot)] |= 1u64 << (lane & 63);
    }

    #[inline]
    fn add_ptr_lane(&mut self, slot: u8, lane: u8) {
        self.ptr_lanes[usize::from(slot)] |= 1u64 << (lane & 63);
    }

    #[inline]
    fn add_scalar_all_lanes(&mut self, slot: u8) {
        self.scalar_lanes[usize::from(slot)] = u64::MAX;
    }

    #[inline]
    fn add_mask_all_lanes(&mut self, slot: u8) {
        self.mask_lanes[usize::from(slot)] = u64::MAX;
    }

    #[inline]
    fn add_ptr_all_lanes(&mut self, slot: u8) {
        self.ptr_lanes[usize::from(slot)] = u64::MAX;
    }

    #[inline]
    fn kill_lane(&mut self, slot: u8, lane: u8) {
        let mask = !(1u64 << (lane & 63));
        self.scalar_lanes[usize::from(slot)] &= mask;
        self.mask_lanes[usize::from(slot)] &= mask;
        self.ptr_lanes[usize::from(slot)] &= mask;
    }

    #[inline]
    fn sgpr_bit(reg: u8) -> u128 {
        if reg <= MAX_SGPR_INDEX {
            1u128 << reg
        } else {
            0
        }
    }

    #[inline]
    fn dst_in_scalar(self, reg: u8, pair: bool) -> bool {
        let mut mask = Self::sgpr_bit(reg);
        if pair && let Some(hi) = checked_sgpr_reg(reg, 1) {
            mask |= Self::sgpr_bit(hi);
        }
        (self.scalar_sgprs & mask) != 0
    }

    #[inline]
    fn dst_in_mask(self, reg: u8, pair: bool) -> bool {
        if reg <= MAX_SGPR_INDEX {
            let mut mask = Self::sgpr_bit(reg);
            if pair && let Some(hi) = checked_sgpr_reg(reg, 1) {
                mask |= Self::sgpr_bit(hi);
            }
            (self.mask_sgprs & mask) != 0
        } else if reg == 106 {
            self.mask_vcc
        } else if reg == 126 {
            self.mask_exec
        } else {
            false
        }
    }

    #[inline]
    fn dst_in_ptr(self, reg: u8, pair: bool) -> bool {
        let mut mask = Self::sgpr_bit(reg);
        if pair && let Some(hi) = checked_sgpr_reg(reg, 1) {
            mask |= Self::sgpr_bit(hi);
        }
        (self.ptr_sgprs & mask) != 0
    }

    #[inline]
    fn kill_reg(&mut self, reg: u8, pair: bool) {
        if reg <= MAX_SGPR_INDEX {
            let mut mask = Self::sgpr_bit(reg);
            if pair && let Some(hi) = checked_sgpr_reg(reg, 1) {
                mask |= Self::sgpr_bit(hi);
            }
            self.scalar_sgprs &= !mask;
            self.mask_sgprs &= !mask;
            self.ptr_sgprs &= !mask;
        } else if reg == 106 {
            self.mask_vcc = false;
        } else if reg == 124 {
            self.scalar_m0 = false;
        } else if reg == 126 {
            self.mask_exec = false;
        }
    }

    #[inline]
    fn kill_range(&mut self, base: u8, count: u8) {
        for k in 0..count {
            if let Some(r) = checked_sgpr_reg(base, k) {
                let bit = Self::sgpr_bit(r);
                self.scalar_sgprs &= !bit;
                self.mask_sgprs &= !bit;
                self.ptr_sgprs &= !bit;
            }
        }
        if base == 106 {
            self.mask_vcc = false;
        } else if base == 124 {
            self.scalar_m0 = false;
        } else if base == 126 {
            self.mask_exec = false;
        }
    }

    #[inline]
    fn add_scalar_src(&mut self, src: u16, pair: bool) {
        match src {
            0..=105 => {
                let r = src as u8;
                self.scalar_sgprs |= Self::sgpr_bit(r);
                if pair && let Some(hi) = checked_sgpr_reg(r, 1) {
                    self.scalar_sgprs |= Self::sgpr_bit(hi);
                }
            }
            106 | 107 => self.mask_vcc = true,
            124 => self.scalar_m0 = true,
            126 | 127 => self.mask_exec = true,
            253 => self.scalar_scc = true,
            _ => {}
        }
    }

    #[inline]
    fn add_mask_src(&mut self, src: u16, pair: bool) {
        match src {
            0..=105 => {
                let r = src as u8;
                self.mask_sgprs |= Self::sgpr_bit(r);
                if pair && let Some(hi) = checked_sgpr_reg(r, 1) {
                    self.mask_sgprs |= Self::sgpr_bit(hi);
                }
            }
            106 | 107 => self.mask_vcc = true,
            126 | 127 => self.mask_exec = true,
            253 => self.scalar_scc = true,
            _ => {}
        }
    }

    #[inline]
    fn add_ptr_src(&mut self, src: u16, pair: bool) {
        match src {
            0..=105 => {
                let r = src as u8;
                self.ptr_sgprs |= Self::sgpr_bit(r);
                if pair && let Some(hi) = checked_sgpr_reg(r, 1) {
                    self.ptr_sgprs |= Self::sgpr_bit(hi);
                }
            }
            253 => self.ptr_scc = true,
            _ => {}
        }
    }

    #[inline]
    fn add_ptr_range(&mut self, base: u8, count: u8) {
        for k in 0..count {
            if let Some(r) = checked_sgpr_reg(base, k) {
                self.ptr_sgprs |= Self::sgpr_bit(r);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn step_demand_backward(
    state: &mut LiveDemandState,
    inst_idx: usize,
    inst: &Rdna2Instruction,
    stage: ShaderStage,
    is_mesh: bool,
    vsharp_fetch_insts: &BTreeSet<usize>,
    rodata_smem_const_loads: &BTreeMap<usize, Vec<u32>>,
    rodata_smem_pool_loads: &BTreeMap<usize, usize>,
    rodata_buf_loads: &BTreeMap<usize, usize>,
    vertex_storage_buf_insts: &BTreeSet<usize>,
    spill_vgprs: &SpillVgprTable,
) {
    if inst.truncated {
        return;
    }
    match &inst.detail {
        Rdna2Detail::Sopp { op, simm16, .. } => {
            if matches!(*op, 0x10 | 0x11) && sendmsg_id(*simm16) == SENDMSG_ID_GS_ALLOC_REQ {
                state.scalar_m0 = true;
            }
        }
        Rdna2Detail::Sopc {
            op, ssrc0, ssrc1, ..
        } => {
            let needed = state.scalar_scc;
            state.scalar_scc = false;
            state.ptr_scc = false;
            if needed {
                let (p0, p1) = sopc_src_pair_widths(*op);
                state.add_scalar_src(u16::from(*ssrc0), p0);
                state.add_scalar_src(u16::from(*ssrc1), p1);
            }
        }
        Rdna2Detail::Sop1 {
            op, sdst, ssrc0, ..
        } => {
            if stage == ShaderStage::Vertex && *op == 0x21 {
                return;
            }
            if let Some(write) = classify_exec_mask_op(inst) {
                let needed = state.mask_exec
                    || state.scalar_scc
                    || state.dst_in_mask(*sdst, write.wave64)
                    || state.dst_in_scalar(*sdst, write.wave64);
                state.kill_reg(*sdst, write.wave64);
                state.scalar_scc = false;
                state.ptr_scc = false;
                if needed {
                    state.mask_exec = true;
                    state.add_mask_src(u16::from(*ssrc0), write.wave64);
                }
                return;
            }
            let reads_pair = sop1_reads_pair(*op);
            let writes_pair = sop1_writes_pair(*op);
            let writes_scc = !matches!(*op, 0x03..=0x06 | 0x1F..=0x22 | 0x2E..=0x31 | 0x49);
            let reads_scc = matches!(*op, 0x05 | 0x06);
            let reads_sdst = matches!(*op, 0x05 | 0x06 | 0x1B..=0x1E);
            let writes_sdst = !matches!(*op, 0x20 | 0x22 | 0x30 | 0x31 | 0x49);

            let is_wave_mask_op = matches!(*op, 0x09 | 0x0A | 0x2C | 0x2D);
            let dst_is_mask_reg = matches!(*sdst, 106 | 126);
            let scc_is_mask_op =
                (is_wave_mask_op || *op == 0x08) && writes_scc && state.scalar_scc;
            let dst_mask = writes_sdst && state.dst_in_mask(*sdst, writes_pair);
            let mask_needed = (is_wave_mask_op || dst_is_mask_reg || matches!(*op, 0x03..=0x08))
                && (dst_mask || scc_is_mask_op);

            let scalar_needed = !is_wave_mask_op
                && !dst_is_mask_reg
                && ((*sdst == 124 && state.scalar_m0)
                    || (writes_sdst && state.dst_in_scalar(*sdst, writes_pair))
                    || (writes_scc && state.scalar_scc && !scc_is_mask_op)
                    || matches!(*op, 0x30 | 0x31));
            let ptr_needed =
                matches!(*op, 0x03..=0x06) && writes_sdst && state.dst_in_ptr(*sdst, writes_pair);

            if writes_sdst {
                state.kill_reg(*sdst, writes_pair);
            }
            if writes_scc {
                state.scalar_scc = false;
                state.ptr_scc = false;
            }
            if scalar_needed {
                if matches!(*op, 0x2E | 0x2F | 0x30 | 0x31 | 0x49) {
                    state.scalar_m0 = true;
                }
                state.add_scalar_src(u16::from(*ssrc0), reads_pair);
                if reads_sdst {
                    state.add_scalar_src(u16::from(*sdst), writes_pair);
                }
                if reads_scc {
                    state.scalar_scc = true;
                }
            }
            if mask_needed {
                state.add_mask_src(u16::from(*ssrc0), reads_pair);
                if reads_sdst {
                    state.add_mask_src(u16::from(*sdst), writes_pair);
                }
                if reads_scc {
                    state.scalar_scc = true;
                }
            }
            if ptr_needed {
                state.add_ptr_src(u16::from(*ssrc0), reads_pair);
                if reads_sdst {
                    state.add_ptr_src(u16::from(*sdst), writes_pair);
                }
            }
        }
        Rdna2Detail::Sopk { op, sdst, .. } => match *op {
            0x03..=0x0E => {
                let needed = state.scalar_scc;
                state.scalar_scc = false;
                state.ptr_scc = false;
                if needed {
                    state.add_scalar_src(u16::from(*sdst), false);
                }
            }
            0x00 | 0x11 => {
                state.kill_reg(*sdst, false);
            }
            0x02 => {
                if state.dst_in_scalar(*sdst, false)
                    || state.dst_in_mask(*sdst, false)
                    || (*sdst == 124 && state.scalar_m0)
                {
                    state.scalar_scc = true;
                }
            }
            0x0F | 0x10 => {
                let writes_scc = *op == 0x0F;
                let scalar_needed = state.dst_in_scalar(*sdst, false)
                    || (*sdst == 124 && state.scalar_m0)
                    || (writes_scc && state.scalar_scc);
                let ptr_needed = *op == 0x0F && state.dst_in_ptr(*sdst, false);
                state.kill_reg(*sdst, false);
                if writes_scc {
                    state.scalar_scc = false;
                    state.ptr_scc = false;
                }
                if scalar_needed {
                    state.add_scalar_src(u16::from(*sdst), false);
                }
                if ptr_needed {
                    state.add_ptr_src(u16::from(*sdst), false);
                }
            }
            0x16 => {
                state.kill_reg(*sdst, true);
            }
            _ => {}
        },
        Rdna2Detail::Sop2 {
            op,
            sdst,
            ssrc0,
            ssrc1,
            ..
        } => {
            let (p0, p1) = sop2_src_pair_widths(*op);
            let writes_pair = p0 || *op == 0x25;
            let reads_scc = matches!(*op, 0x04 | 0x05 | 0x0A | 0x0B);
            let writes_scc = !matches!(
                *op,
                0x0A | 0x0B | 0x24 | 0x25 | 0x26 | 0x2C | 0x2D | 0x32..=0x34
            );
            let is_64bit_bitwise =
                matches!(*op, 0x0F | 0x11 | 0x13 | 0x15 | 0x17 | 0x19 | 0x1B | 0x1D);
            let is_32bit_bitwise =
                matches!(*op, 0x0E | 0x10 | 0x12 | 0x14 | 0x16 | 0x18 | 0x1A | 0x1C);
            let is_cselect = matches!(*op, 0x0A | 0x0B);
            let dst_is_mask_reg = matches!(*sdst, 106 | 126);
            let src_is_mask_reg = matches!(*ssrc0, 106 | 107 | 126 | 127)
                || matches!(*ssrc1, 106 | 107 | 126 | 127);
            let touches_mask_reg = dst_is_mask_reg || src_is_mask_reg;
            let dst_scalar = !dst_is_mask_reg && state.dst_in_scalar(*sdst, writes_pair);
            let dst_mask = state.dst_in_mask(*sdst, writes_pair);
            let scc_demanded = writes_scc && state.scalar_scc;

            let (scalar_needed, mask_needed) = if is_64bit_bitwise {
                let s = dst_scalar && !touches_mask_reg;
                let m = !s && (dst_mask || scc_demanded);
                (s, m)
            } else if is_32bit_bitwise || is_cselect {
                let s = !touches_mask_reg
                    && ((*sdst == 124 && state.scalar_m0) || dst_scalar || scc_demanded);
                let m = dst_mask || (touches_mask_reg && scc_demanded);
                (s, m)
            } else {
                let s = (*sdst == 124 && state.scalar_m0) || dst_scalar || scc_demanded;
                (s, false)
            };
            let ptr_op = matches!(
                *op,
                0x00..=0x05 | 0x0A | 0x0B | 0x0E..=0x13 | 0x32..=0x34
            );
            let is_lshl_add = matches!(*op, 0x2E..=0x31);
            let dst_or_scc_ptr =
                state.dst_in_ptr(*sdst, writes_pair) || (writes_scc && state.ptr_scc);
            let ptr_needed = ptr_op && dst_or_scc_ptr;
            let lshl_add_ptr_needed = is_lshl_add && dst_or_scc_ptr;

            state.kill_reg(*sdst, writes_pair);
            if writes_scc {
                state.scalar_scc = false;
                state.ptr_scc = false;
            }
            if scalar_needed {
                state.add_scalar_src(u16::from(*ssrc0), p0);
                state.add_scalar_src(u16::from(*ssrc1), p1);
                if reads_scc {
                    state.scalar_scc = true;
                }
            }
            if mask_needed {
                state.add_mask_src(u16::from(*ssrc0), p0);
                state.add_mask_src(u16::from(*ssrc1), p1);
                if reads_scc {
                    state.scalar_scc = true;
                }
            }
            if ptr_needed {
                state.add_ptr_src(u16::from(*ssrc0), p0);
                state.add_ptr_src(u16::from(*ssrc1), p1);
                if matches!(*op, 0x04 | 0x05) {
                    state.ptr_scc = true;
                }
            } else if lshl_add_ptr_needed {
                // `s_lshl{1..4}_add_u32 sdst, sIndex, sBase`: only the unshifted `ssrc1` is the
                // descriptor-table / heap base pointer (`ssrc0` is a scaled index).
                state.add_ptr_src(u16::from(*ssrc1), false);
            }
        }
        Rdna2Detail::Smem {
            op,
            sdata,
            sbase,
            soffset,
            ..
        } => {
            if let Some(count) = smem_load_dword_count(*op) {
                state.kill_range(*sdata, count);
                if rodata_smem_const_loads.contains_key(&inst_idx) {
                    return;
                }
                let is_vsharp_fetch = vsharp_fetch_insts.contains(&inst_idx);
                if !is_vsharp_fetch && *soffset != 0x7D {
                    state.add_scalar_src(u16::from(*soffset), false);
                }
                // Even when a V#/T#/S# descriptor fetch is elided in WGSL (`vsharp_fetch_insts`),
                // its `sbase` SGPR pair is still a descriptor-table or SM 6.6 implicit resource/
                // sampler heap base pointer and must propagate `ptr_sgprs` backward (critical for
                // `lane_indexed_*` / `cbv_indexed_*` / unresolved dynamic-offset heap fetches
                // whose `WgslBindingSource` does not carry `base_user_sgpr`, #663).
                if !rodata_smem_pool_loads.contains_key(&inst_idx) {
                    let base_count: u8 = if matches!(*op, 0x08..=0x0C) { 4 } else { 2 };
                    if let Some(base_reg) = checked_descriptor_sgpr(*sbase, 2) {
                        state.add_ptr_range(base_reg, base_count);
                    }
                }
            } else if matches!(*op, 0x10..=0x13 | 0x18..=0x1B) {
                let base_count: u8 = if matches!(*op, 0x18..=0x1B) { 4 } else { 2 };
                if let Some(base_reg) = checked_descriptor_sgpr(*sbase, 2) {
                    state.add_ptr_range(base_reg, base_count);
                }
            }
        }
        Rdna2Detail::Vop1 {
            op,
            vdst,
            src0,
            literal,
        } => {
            if matches!(*op, 0x00 | 0x1B | 0x41) {
                return;
            }
            let (eff_s0, _, _) = decode_vop_ext_operands(*src0, 0, *literal, true);
            if *op == 0x02 {
                let sd = *vdst & 0x7F;
                let needed = state.dst_in_scalar(sd, false) || (sd == 124 && state.scalar_m0);
                state.kill_reg(sd, false);
                if needed {
                    state.add_scalar_src(eff_s0, false);
                }
            } else {
                state.add_scalar_src(eff_s0, vop1_is_64_src(*op));
            }
        }
        Rdna2Detail::Vopc {
            op,
            vsrc1,
            src0,
            literal,
        } => {
            if let Some(sd) = vopc_sdwab_sdst(*op, *src0, *literal) {
                state.kill_reg(sd, false);
            } else if (*op & 0x10) == 0 {
                // Non-`cmpx` VOPC overwrites `vcc`.
                state.mask_vcc = false;
            }
            let (eff_s0, eff_s1, _) = decode_vop_ext_operands(*src0, *vsrc1, *literal, true);
            state.add_scalar_src(eff_s0, false);
            state.add_scalar_src(eff_s1, false);
        }
        Rdna2Detail::Vop2 {
            op,
            vsrc1,
            src0,
            literal,
            ..
        } => {
            if matches!(*op, 0x00 | 0x28 | 0x29 | 0x2A) {
                state.mask_vcc = true;
            }
            let (eff_s0, eff_s1, _) =
                decode_vop_ext_operands(*src0, *vsrc1, *literal, !vop2_is_madk(*op));
            state.add_scalar_src(eff_s0, false);
            state.add_scalar_src(eff_s1, false);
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
            if matches!(*op, 0x180 | 0x19B | 0x1C1) || vop3_is_interp_f16(*op) {
                return;
            }
            if let Some(sd) = sdst {
                state.kill_reg(*sd & 0x7F, true);
            }
            if *op <= 0xFF {
                state.kill_reg(*vdst & 0x7F, true);
            } else if *op == 0x182 {
                let sd = *vdst & 0x7F;
                let needed = state.dst_in_scalar(sd, false) || (sd == 124 && state.scalar_m0);
                state.kill_reg(sd, false);
                if needed {
                    state.add_scalar_src(*src0, false);
                }
                return;
            } else if *op == 0x360 {
                // `v_readlane_b32 sdst, vsrc0, lane`: propagate scalar, lane-mask, and pointer-base
                // demand backward into the spilled `(vgpr, lane)` slot so SGPR spills of
                // implicit resource-heap base pointers and wave masks stay classified accurately (#663).
                let sd = *vdst & 0x7F;
                let scalar_needed =
                    state.dst_in_scalar(sd, false) || (sd == 124 && state.scalar_m0);
                let mask_needed = state.dst_in_mask(sd, false);
                let ptr_needed = state.dst_in_ptr(sd, false);
                state.kill_reg(sd, false);
                if (256..=511).contains(src0) {
                    let vsrc = (*src0 - 256) as u8;
                    let slot = spill_vgprs.slot_of_vgpr[usize::from(vsrc)];
                    if slot != u8::MAX {
                        if let Some(lane) = decode_const_lane_index(*src1, *literal) {
                            if scalar_needed {
                                state.add_scalar_lane(slot, lane);
                            }
                            if mask_needed {
                                state.add_mask_lane(slot, lane);
                            }
                            if ptr_needed {
                                state.add_ptr_lane(slot, lane);
                            }
                        } else {
                            if scalar_needed {
                                state.add_scalar_src(*src1, false);
                                state.add_scalar_all_lanes(slot);
                            }
                            if mask_needed {
                                state.add_mask_all_lanes(slot);
                            }
                            if ptr_needed {
                                state.add_ptr_all_lanes(slot);
                            }
                        }
                        return;
                    }
                }
                if scalar_needed {
                    state.add_scalar_src(*src0, false);
                    state.add_scalar_src(*src1, false);
                }
                if mask_needed {
                    state.add_mask_src(*src0, false);
                }
                if ptr_needed {
                    state.add_ptr_src(*src0, false);
                }
                return;
            } else if *op == 0x361 {
                // `v_writelane_b32 vdst, src0, lane`: an SGPR-to-VGPR spill must only propagate
                // scalar/mask/pointer demand that is actually consumed from `(vdst, lane)` (or from
                // lane 0 when `vdst` is read as a regular vector VGPR), never unconditionally
                // turning a spilled implicit heap pointer or wave mask into a scalar root constant (#663).
                let vidx = usize::from(*vdst);
                let slot = spill_vgprs.slot_of_vgpr[vidx];
                if slot != u8::MAX {
                    let vec_read = spill_vgprs.read_as_vector[vidx];
                    if let Some(lane) = decode_const_lane_index(*src1, *literal) {
                        let scalar_needed =
                            state.lane_in_scalar(slot, lane) || (lane == 0 && vec_read);
                        let mask_needed = state.lane_in_mask(slot, lane);
                        let ptr_needed = state.lane_in_ptr(slot, lane);
                        state.kill_lane(slot, lane);
                        if scalar_needed {
                            state.add_scalar_src(*src0, false);
                        }
                        if mask_needed {
                            state.add_mask_src(*src0, false);
                        }
                        if ptr_needed {
                            state.add_ptr_src(*src0, false);
                        }
                    } else {
                        if state.any_lane_in_scalar(slot) || vec_read {
                            state.add_scalar_src(*src0, false);
                            state.add_scalar_src(*src1, false);
                        }
                        if state.any_lane_in_mask(slot) {
                            state.add_mask_src(*src0, false);
                        }
                        if state.any_lane_in_ptr(slot) {
                            state.add_ptr_src(*src0, false);
                        }
                    }
                } else {
                    state.add_scalar_src(*src0, false);
                    state.add_scalar_src(*src1, false);
                }
                return;
            }
            state.add_scalar_src(*src0, *op == 0x280);
            if !(0x180..=0x1FF).contains(op) {
                state.add_scalar_src(*src1, matches!(*op, 0x280 | 0x2FF..=0x301));
            }
            if is_vop3_ternary(*op) {
                if matches!(*op, 0x100 | 0x128..=0x12A) {
                    state.add_mask_src(*src2, true);
                } else {
                    state.add_scalar_src(*src2, false);
                }
            }
        }
        Rdna2Detail::Vop3P {
            op,
            src0,
            src1,
            src2,
            ..
        } => {
            state.add_scalar_src(*src0, false);
            state.add_scalar_src(*src1, false);
            if vop3p_is_ternary(*op) {
                state.add_scalar_src(*src2, false);
            }
        }
        Rdna2Detail::Mubuf { srsrc, soffset, .. } | Rdna2Detail::Mtbuf { srsrc, soffset, .. } => {
            if let Some(base_reg) = checked_descriptor_sgpr(*srsrc, 4)
                && !rodata_buf_loads.contains_key(&inst_idx)
            {
                state.add_ptr_range(base_reg, 4);
            }
            let is_ia_vertex_fetch =
                stage == ShaderStage::Vertex && !vertex_storage_buf_insts.contains(&inst_idx);
            if !is_ia_vertex_fetch {
                state.add_scalar_src(u16::from(*soffset), false);
            }
        }
        Rdna2Detail::Mimg {
            op,
            r128,
            a16,
            srsrc,
            ssamp,
            ..
        } => {
            if mimg_bvh_addr_vgpr_count(*op, *a16).is_some() {
                if let Some(base_reg) = checked_descriptor_sgpr(*srsrc, 4) {
                    state.add_ptr_range(base_reg, 4);
                }
            } else {
                let rsrc_words = if *r128 { 4 } else { 8 };
                if let Some(base_reg) = checked_descriptor_sgpr(*srsrc, 4) {
                    state.add_ptr_range(base_reg, rsrc_words);
                }
                let uses_sampler = mimg_addr_layout(*op)
                    .is_some_and(|l| !l.is_load && !l.is_store && !l.is_atomic);
                if uses_sampler
                    && let Some(samp_reg) = checked_descriptor_sgpr(*ssamp, 4)
                {
                    state.add_ptr_range(samp_reg, 4);
                }
            }
        }
        Rdna2Detail::Flat {
            seg,
            op,
            lds,
            saddr,
            ..
        } => {
            if stage != ShaderStage::Vertex
                && !is_mesh
                && !*lds
                && *seg == 2
                && !crate::rdna2::is_flat_saddr_off(*saddr)
                && matches!(*op, 0x08..=0x0F)
            {
                state.add_ptr_range(*saddr, 2);
            }
        }
        Rdna2Detail::Vintrp { .. }
        | Rdna2Detail::Ds { .. }
        | Rdna2Detail::Exp { .. }
        | Rdna2Detail::Unknown { .. } => {}
    }
}

/// Detect the hardware-seeded RDNA2 fragment `PRIM_MASK` SGPR (`s(USER_SGPR)`) that the shader
/// copies into `m0` (directly or through pure `s_mov_b32` register moves) to drive `v_interp_*`
/// attribute interpolation (`#663`, `#2419`).
///
/// On AMD GFX10.3 fragment shaders, `PRIM_MASK` is placed immediately after the last user-data
/// SGPR (`s(USER_SGPR)`), so every explicit root-signature SGPR strictly precedes it.
fn detect_fragment_prim_mask_sgpr(
    active: &[Rdna2Instruction],
    cfg: &ControlFlowGraph,
    entry: usize,
    user_base: u8,
    user_limit: u8,
    explicit_mask: u64,
) -> Option<u8> {
    let has_interp = active.iter().any(|inst| {
        !inst.truncated
            && match &inst.detail {
                Rdna2Detail::Vintrp { .. } => true,
                Rdna2Detail::Vop3 { op, .. } => vop3_is_interp_f16(*op),
                _ => false,
            }
    });
    if !has_interp {
        return None;
    }

    const SGPR_SLOTS: usize = (MAX_SGPR_INDEX as usize) + 1;
    const UNVISITED: u8 = 0;
    const NON_ENTRY: u8 = u8::MAX;

    #[inline]
    fn join_origin(a: u8, b: u8) -> u8 {
        if a == UNVISITED {
            b
        } else if b == UNVISITED || a == b {
            a
        } else {
            NON_ENTRY
        }
    }

    #[inline]
    fn kill_origin(state: &mut [u8; SGPR_SLOTS], reg: u8, pair: bool) {
        if reg <= MAX_SGPR_INDEX {
            state[usize::from(reg)] = NON_ENTRY;
            if pair && let Some(hi) = checked_sgpr_reg(reg, 1) {
                state[usize::from(hi)] = NON_ENTRY;
            }
        }
    }

    let num_blocks = cfg.blocks.len();
    let mut block_in = vec![[UNVISITED; SGPR_SLOTS]; num_blocks];
    let mut entry_state = [NON_ENTRY; SGPR_SLOTS];
    for r in user_base..user_limit {
        entry_state[usize::from(r)] = r + 1;
    }
    block_in[entry] = entry_state;

    let mut m0_origin_mask: u64 = 0;
    let max_iters = num_blocks.saturating_mul(4).saturating_add(8);
    for _ in 0..max_iters {
        let mut changed = false;
        for bid in 0..num_blocks {
            let block = &cfg.blocks[bid];
            if block.synthetic_exit {
                continue;
            }
            let mut cur = block_in[bid];
            if cur[usize::from(user_base)] == UNVISITED {
                continue;
            }
            for inst_idx in block.instr_range.clone() {
                let Some(inst) = active.get(inst_idx) else {
                    continue;
                };
                if inst.truncated {
                    continue;
                }
                match &inst.detail {
                    Rdna2Detail::Sop1 {
                        op, sdst, ssrc0, ..
                    } => {
                        if *op == 0x03 {
                            let src_origin = if *ssrc0 <= MAX_SGPR_INDEX {
                                cur[usize::from(*ssrc0)]
                            } else {
                                NON_ENTRY
                            };
                            if *sdst == 124 {
                                if src_origin != UNVISITED && src_origin != NON_ENTRY {
                                    let orig = src_origin - 1;
                                    if orig >= user_base && orig < user_limit {
                                        m0_origin_mask |= 1u64 << orig;
                                    }
                                }
                            } else if *sdst <= MAX_SGPR_INDEX {
                                cur[usize::from(*sdst)] = src_origin;
                            }
                        } else if !matches!(*op, 0x20 | 0x22 | 0x30 | 0x31 | 0x49) {
                            kill_origin(&mut cur, *sdst, sop1_writes_pair(*op));
                        }
                    }
                    Rdna2Detail::Sopk { op, sdst, .. } => {
                        if matches!(*op, 0x00 | 0x02 | 0x0F | 0x10 | 0x11) {
                            kill_origin(&mut cur, *sdst, false);
                        } else if *op == 0x16 {
                            kill_origin(&mut cur, *sdst, true);
                        }
                    }
                    Rdna2Detail::Sop2 { op, sdst, .. } => {
                        let (p0, _) = sop2_src_pair_widths(*op);
                        kill_origin(&mut cur, *sdst, p0 || *op == 0x25);
                    }
                    Rdna2Detail::Smem { op, sdata, .. } => {
                        if let Some(count) = smem_load_dword_count(*op) {
                            for k in 0..count {
                                if let Some(r) = checked_sgpr_reg(*sdata, k) {
                                    cur[usize::from(r)] = NON_ENTRY;
                                }
                            }
                        }
                    }
                    Rdna2Detail::Vop1 { op, vdst, .. } if *op == 0x02 => {
                        kill_origin(&mut cur, *vdst & 0x7F, false);
                    }
                    Rdna2Detail::Vopc {
                        op, src0, literal, ..
                    } => {
                        if let Some(sd) = vopc_sdwab_sdst(*op, *src0, *literal) {
                            kill_origin(&mut cur, sd, false);
                        }
                    }
                    Rdna2Detail::Vop3 {
                        op, vdst, sdst, ..
                    } => {
                        if let Some(sd) = sdst {
                            kill_origin(&mut cur, *sd & 0x7F, true);
                        }
                        if *op <= 0xFF {
                            kill_origin(&mut cur, *vdst & 0x7F, true);
                        } else if matches!(*op, 0x182 | 0x360) {
                            kill_origin(&mut cur, *vdst & 0x7F, false);
                        }
                    }
                    _ => {}
                }
            }
            for succ in block.terminator.successors() {
                if let Some(succ_in) = block_in.get_mut(succ) {
                    for slot in 0..SGPR_SLOTS {
                        let joined = join_origin(succ_in[slot], cur[slot]);
                        if joined != succ_in[slot] {
                            succ_in[slot] = joined;
                            changed = true;
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    let max_explicit = if explicit_mask == 0 {
        None
    } else {
        Some((63 - explicit_mask.leading_zeros()) as u8)
    };
    (user_base..user_limit).find(|&r| {
        (m0_origin_mask & (1u64 << r)) != 0 && max_explicit.is_none_or(|max_e| r > max_e)
    })
}

/// Infer scalar-read console user-data SGPR blocks that must be backed by `var<uniform>`
/// `WgslBindingSource::RootConstants { user_sgpr }` bindings and seeded in the entry-point
/// prologue.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn infer_scalar_root_const_blocks(
    active: &[Rdna2Instruction],
    stage: ShaderStage,
    is_mesh: bool,
    vsharp_fetch_insts: &BTreeSet<usize>,
    rodata_smem_const_loads: &BTreeMap<usize, Vec<u32>>,
    rodata_smem_pool_loads: &BTreeMap<usize, usize>,
    rodata_buf_loads: &BTreeMap<usize, usize>,
    vertex_storage_buf_insts: &BTreeSet<usize>,
    smem_rbw_base_sgprs: &BTreeSet<u8>,
    compute_seed_wg_sgprs: &[(u8, u32)],
    cbv_sources: &BTreeMap<CbvKey, WgslBindingSource>,
    inst_tex_keys: &BTreeMap<usize, ResourceKey>,
    inst_samp_keys: &BTreeMap<usize, ResourceKey>,
    inst_storage_buf_keys: &BTreeMap<usize, ResourceKey>,
    inst_storage_tex_keys: &BTreeMap<usize, ResourceKey>,
    inst_storage_buf_dispatches: &BTreeMap<usize, StorageDispatch>,
    inst_storage_tex_dispatches: &BTreeMap<usize, StorageDispatch>,
) -> Vec<ScalarRootConstBlock> {
    static EMPTY_DISPATCHES: BTreeMap<usize, StorageDispatch> = BTreeMap::new();
    infer_scalar_root_const_blocks_with_tex_dispatches(
        active,
        stage,
        is_mesh,
        vsharp_fetch_insts,
        rodata_smem_const_loads,
        rodata_smem_pool_loads,
        rodata_buf_loads,
        vertex_storage_buf_insts,
        smem_rbw_base_sgprs,
        compute_seed_wg_sgprs,
        None,
        cbv_sources,
        inst_tex_keys,
        inst_samp_keys,
        inst_storage_buf_keys,
        inst_storage_tex_keys,
        inst_storage_buf_dispatches,
        inst_storage_tex_dispatches,
        &EMPTY_DISPATCHES,
        &EMPTY_DISPATCHES,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn infer_scalar_root_const_blocks_with_tex_dispatches(
    active: &[Rdna2Instruction],
    stage: ShaderStage,
    is_mesh: bool,
    vsharp_fetch_insts: &BTreeSet<usize>,
    rodata_smem_const_loads: &BTreeMap<usize, Vec<u32>>,
    rodata_smem_pool_loads: &BTreeMap<usize, usize>,
    rodata_buf_loads: &BTreeMap<usize, usize>,
    vertex_storage_buf_insts: &BTreeSet<usize>,
    smem_rbw_base_sgprs: &BTreeSet<u8>,
    compute_seed_wg_sgprs: &[(u8, u32)],
    compute_seed_tg_size_sgpr: Option<u8>,
    cbv_sources: &BTreeMap<CbvKey, WgslBindingSource>,
    inst_tex_keys: &BTreeMap<usize, ResourceKey>,
    inst_samp_keys: &BTreeMap<usize, ResourceKey>,
    inst_storage_buf_keys: &BTreeMap<usize, ResourceKey>,
    inst_storage_tex_keys: &BTreeMap<usize, ResourceKey>,
    inst_storage_buf_dispatches: &BTreeMap<usize, StorageDispatch>,
    inst_storage_tex_dispatches: &BTreeMap<usize, StorageDispatch>,
    inst_tex_dispatches: &BTreeMap<usize, StorageDispatch>,
    inst_samp_dispatches: &BTreeMap<usize, StorageDispatch>,
) -> Vec<ScalarRootConstBlock> {
    if active.is_empty() {
        return Vec::new();
    }

    let user_base = initial_user_sgpr_base(stage, is_mesh) as u8;
    let mut user_limit = initial_user_sgpr_limit(is_mesh) as u8;

    // On RDNA2 non-mesh compute stages, all user-data SGPRs strictly precede `TGID.x` (`s(USER_SGPR)`)
    // and any hardware-seeded `TG_SIZE` (`COMPUTE_PGM_RSRC2.TG_SIZE_EN`) SGPR.
    if stage == ShaderStage::Compute && !is_mesh {
        if let Some(min_tgid) = compute_seed_wg_sgprs.iter().map(|&(r, _)| r).min() {
            user_limit = user_limit.min(min_tgid);
        }
        let mut smem_mask32: u32 = 0;
        for &r in smem_rbw_base_sgprs {
            if r < 32 {
                smem_mask32 |= 1u32 << r;
            }
        }
        if let Some(tg_size_sgpr) =
            compute_seed_tg_size_sgpr.or_else(|| detect_compute_tg_size_sgpr(active, smem_mask32))
        {
            user_limit = user_limit.min(tg_size_sgpr);
        }
    }
    if user_limit <= user_base {
        return Vec::new();
    }

    let mut smem_rbw_mask: u64 = 0;
    for &r in smem_rbw_base_sgprs {
        if r < user_limit {
            smem_rbw_mask |= 1u64 << r;
        }
    }

    let mut non_rc_mask: u64 = smem_rbw_mask;
    let mut known_rc_mask: u64 = 0;
    let mut has_sm66_implicit_heap = false;
    for &(r, _) in compute_seed_wg_sgprs {
        mark_u64(u32::from(r), user_limit, &mut non_rc_mask);
    }
    for &src in cbv_sources.values() {
        classify_binding_source_sgprs(
            src,
            user_limit,
            smem_rbw_mask,
            &mut non_rc_mask,
            &mut known_rc_mask,
            &mut has_sm66_implicit_heap,
        );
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
            classify_binding_source_sgprs(
                src,
                user_limit,
                smem_rbw_mask,
                &mut non_rc_mask,
                &mut known_rc_mask,
                &mut has_sm66_implicit_heap,
            );
        }
    }

    let cfg = ControlFlowGraph::from_instructions(active);
    let Some(entry) = cfg.entry() else {
        return Vec::new();
    };

    // On RDNA2 fragment stages, hardware seeds `PRIM_MASK` into `s(USER_SGPR)` strictly after all
    // user-data SGPRs; the shader copies it to `m0` for `v_interp_*`. Cap `user_limit` at
    // `PRIM_MASK` so neither `PRIM_MASK` itself (even if `m0` is later spilled via `v_writelane`)
    // nor any scratch SGPR above it can ever be misattributed as `RootConstants` (`#663`, `#2419`).
    if stage == ShaderStage::Fragment
        && !is_mesh
        && let Some(prim_mask_sgpr) = detect_fragment_prim_mask_sgpr(
            active,
            &cfg,
            entry,
            user_base,
            user_limit,
            non_rc_mask | known_rc_mask,
        )
    {
        user_limit = user_limit.min(prim_mask_sgpr);
        if user_limit <= user_base {
            return Vec::new();
        }
    }

    let spill_vgprs = collect_spill_vgpr_table(active);
    let num_blocks = cfg.blocks.len();
    let mut block_in = vec![LiveDemandState::default(); num_blocks];

    // Monotone backward dataflow fixpoint on
    // `(scalar_sgprs, scalar_scc/m0, mask_sgprs, mask_vcc/exec, ptr_sgprs, ptr_scc, spill lanes)`.
    loop {
        let mut changed = false;
        for bid in (0..num_blocks).rev() {
            let block = &cfg.blocks[bid];
            if block.synthetic_exit {
                continue;
            }
            let mut state = LiveDemandState::default();
            for succ in block.terminator.successors() {
                if let Some(&succ_in) = block_in.get(succ) {
                    state.join_from(succ_in, spill_vgprs.slot_count);
                }
            }
            if let Terminator::CondBranch { kind, .. } = block.terminator {
                match kind {
                    BranchKind::Scc0 | BranchKind::Scc1 => state.scalar_scc = true,
                    BranchKind::Execz | BranchKind::Execnz => state.mask_exec = true,
                    BranchKind::Vccz | BranchKind::Vccnz => state.mask_vcc = true,
                    BranchKind::Unconditional => {}
                }
            }
            for inst_idx in block.instr_range.clone().rev() {
                if let Some(inst) = active.get(inst_idx) {
                    step_demand_backward(
                        &mut state,
                        inst_idx,
                        inst,
                        stage,
                        is_mesh,
                        vsharp_fetch_insts,
                        rodata_smem_const_loads,
                        rodata_smem_pool_loads,
                        rodata_buf_loads,
                        vertex_storage_buf_insts,
                        &spill_vgprs,
                    );
                }
            }
            if state != block_in[bid] {
                block_in[bid] = state;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let entry_demand = block_in[entry];

    // Fold unresolved pointer-base SGPRs into `non_rc_mask` (never overriding proven root-constant
    // indices in `known_rc_mask`).
    let mut inferred_ptr_mask: u64 = 0;
    for r in user_base..user_limit {
        let bit64 = 1u64 << r;
        let bit128 = 1u128 << r;
        if (entry_demand.ptr_sgprs & bit128) != 0 && (known_rc_mask & bit64) == 0 {
            if (non_rc_mask & bit64) == 0 {
                inferred_ptr_mask |= bit64;
            }
            non_rc_mask |= bit64;
        }
    }

    // On compute and mesh stages (`ShaderStage::Compute`) using SM 6.6 directly-indexed descriptor
    // heaps (`lane_indexed_*` / `cbv_indexed_*`), the console appends `s_res`/`s_smp` strictly
    // after all explicit root parameters (`base + total_root_dwords`,
    // `runtime/gpu/stage_reflection.cpp`). When an inferred heap-pointer SGPR `r` sits strictly
    // above all explicit root-parameter SGPRs (and no explicit binding or `known_rc_mask` exists
    // above `r`), no explicit `Constants32Bit` root parameter can occupy `>= r` (#663, #2419).
    if stage == ShaderStage::Compute && has_sm66_implicit_heap && inferred_ptr_mask != 0 {
        let explicit_any_mask = (non_rc_mask & !inferred_ptr_mask) | known_rc_mask;
        let max_explicit = if explicit_any_mask == 0 {
            None
        } else {
            Some((63 - explicit_any_mask.leading_zeros()) as u8)
        };
        let trailing_heap_sgpr = (user_base..user_limit).find(|&r| {
            (inferred_ptr_mask & (1u64 << r)) != 0 && max_explicit.is_none_or(|max_e| r > max_e)
        });
        if let Some(heap_sgpr) = trailing_heap_sgpr {
            user_limit = user_limit.min(heap_sgpr);
        }
    }

    // Group scalar-read user SGPRs into `RootConstants` blocks split only by `non_rc_mask`
    // barriers (table pointers, root descriptors, heap bases, unresolved pointer bases). Any
    // proven root-constant SGPR in `known_rc_mask` within the same barrier-free segment anchors
    // `base_sgpr` so every scalar dword offset aligns with the D3D12 `Constants32Bit` parameter.
    let mut blocks = Vec::new();
    let mut seg_anchor_min: Option<u8> = None;
    let mut seg_scalars: Vec<u8> = Vec::new();

    let flush_segment =
        |anchor_min: &mut Option<u8>, scalars: &mut Vec<u8>, out: &mut Vec<ScalarRootConstBlock>| {
            if let Some(base_sgpr) = *anchor_min
                && !scalars.is_empty()
            {
                let max_sgpr = *scalars.last().unwrap();
                let dword_count = u32::from(max_sgpr - base_sgpr) + 1;
                let seeded_sgprs = scalars
                    .iter()
                    .map(|&reg| (reg, u32::from(reg - base_sgpr)))
                    .collect();
                out.push(ScalarRootConstBlock {
                    base_sgpr,
                    dword_count,
                    seeded_sgprs,
                });
            }
            *anchor_min = None;
            scalars.clear();
        };

    for r in user_base..user_limit {
        let bit64 = 1u64 << r;
        if (non_rc_mask & bit64) != 0 {
            flush_segment(&mut seg_anchor_min, &mut seg_scalars, &mut blocks);
            continue;
        }
        let is_scalar = (entry_demand.scalar_sgprs & (1u128 << r)) != 0;
        let is_known_rc = (known_rc_mask & bit64) != 0;
        if is_scalar || is_known_rc {
            seg_anchor_min.get_or_insert(r);
            if is_scalar {
                seg_scalars.push(r);
            }
        }
    }
    flush_segment(&mut seg_anchor_min, &mut seg_scalars, &mut blocks);

    blocks
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rdna2::decode_program;
    use crate::rdna2_to_wgsl::tests::{
        assert_naga_wgsl_valid, enc_exp, enc_mimg, enc_mubuf_full, enc_smem, enc_sop1, enc_sop2,
        enc_sopp, enc_vop1, enc_vop2, enc_vop3, enc_vopc, words_to_bytes,
    };
    use crate::rdna2_to_wgsl::translate_rdna2_to_wgsl;
    use crate::rdna2_to_wgsl::types::{
        LaneIndexedHeapSource, Rdna2StageOverride, Rdna2TranslateOptions, Rdna2WgslOutput,
        WgslBindingInfo,
    };

    fn translate_stage(words: &[u32], stage: Rdna2StageOverride) -> Rdna2WgslOutput {
        let bytes = words_to_bytes(words);
        translate_rdna2_to_wgsl(
            &bytes,
            &Rdna2TranslateOptions {
                stage,
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("translate_rdna2_to_wgsl should succeed")
    }

    fn root_const_sgprs(bindings: &[WgslBindingInfo]) -> Vec<u32> {
        let mut out: Vec<u32> = bindings
            .iter()
            .filter_map(|b| match b.source {
                Some(WgslBindingSource::RootConstants { user_sgpr }) => Some(user_sgpr),
                _ => None,
            })
            .collect();
        out.sort_unstable();
        out
    }

    #[test]
    fn compute_implicit_heap_ptr_vsharp_fetch_carry_and_trailing_tgid_excluded() {
        // Reproduces the live compute pattern (`0x4b6bf6db06efc497`, #663):
        //   s4  = explicit DescriptorTable (output UAV at +0x00)
        //   s5  = genuine 32-bit scalar root constant (MUST still emit RootConstants { user_sgpr: 5 })
        //   s10 = SM 6.6 implicit resource heap pointer used in a lane-indexed waterfall
        //         (`s_add_u32 s34, s10, s17; s_add_u32 s35, 0, src_scc; s_load_dwordx4 s[36:39], s[34:35], 0`)
        //         where `s35` is also touched by a downstream scalar op on a join path.
        //   s12 = undetected hardware TGID.x sitting above `s10 = s_res` (`s_mul_hi_u32 s33, s12, s33`).
        let mut words = Vec::new();
        // s4 table -> UAV V# in s[24:27]
        words.push(enc_sop1(0x03, 8, 4));
        words.push(enc_sop1(0x03, 9, 128));
        words.extend_from_slice(&enc_smem(0x02, 24, 4, 0x7D, 0x00, false, false)); // idx 2
        // Lane-indexed waterfall using implicit heap pointer s10:
        words.push(enc_vop1(0x02, 17, 256 + 0)); // v_readfirstlane_b32 s17, v0
        words.push(enc_vopc(0x52, 17, 0)); // v_cmpx_eq_i32 exec, s17, v0
        words.push(enc_sop2(0x00, 34, 10, 17)); // s_add_u32 s34, s10, s17
        words.push(enc_sop2(0x00, 35, 128, 253)); // s_add_u32 s35, 0, src_scc
        words.extend_from_slice(&enc_smem(0x02, 36, 17, 0x7D, 0x00, false, false)); // s[36:39] <- [s34:s35]
        // Spurious downstream scalar read of s35 (exact pattern that pulled s10 into scalar_sgprs)
        words.push(enc_vop2(0x25, 2, 35, 0)); // v_add_nc_u32 v2, s35, v0
        // Genuine scalar root constant s5 read before s10
        words.push(enc_vop2(0x25, 2, 5, 2)); // v_add_nc_u32 v2, s5, v2
        // Undetected TGID.x in s12 above s10 (`s_mul_hi_u32`)
        words.push(enc_sop2(0x35, 33, 12, 128 + 3)); // s_mul_hi_u32 s33, s12, 3
        words.push(enc_vop2(0x25, 2, 33, 2)); // v_add_nc_u32 v2, s33, v2
        words.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 0, 2, 6, 0x80));
        words.push(enc_sopp(0x01, 0));

        let bytes = words_to_bytes(&words);
        let instructions = decode_program(&bytes);
        let mut vsharp_fetch_insts = BTreeSet::new();
        // Both s_load_dwordx4 instructions (table fetch & heap fetch) are elided V# fetches.
        for (idx, inst) in instructions.iter().enumerate() {
            if matches!(inst.detail, Rdna2Detail::Smem { op: 0x02, .. }) {
                vsharp_fetch_insts.insert(idx);
            }
        }
        assert_eq!(vsharp_fetch_insts.len(), 2);

        let mut inst_storage_buf_keys = BTreeMap::new();
        inst_storage_buf_keys.insert(
            0,
            ResourceKey::Table {
                user_sgpr: 4,
                table_byte_offset: 0,
            },
        );
        inst_storage_buf_keys.insert(
            1,
            ResourceKey::LaneIndexedResourceHeap(LaneIndexedHeapSource {
                max_count: 64,
                shift: 5,
                stride: 32,
                window_base: None,
            }),
        );

        let blocks = infer_scalar_root_const_blocks(
            &instructions,
            ShaderStage::Compute,
            false,
            &vsharp_fetch_insts,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeSet::new(),
            &BTreeSet::new(),
            &[],
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeMap::new(),
            &inst_storage_buf_keys,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeMap::new(),
        );

        assert_eq!(
            blocks,
            vec![ScalarRootConstBlock {
                base_sgpr: 5,
                dword_count: 1,
                seeded_sgprs: vec![(5, 0)],
            }],
            "implicit heap ptr s10 and trailing TGID s12 must be excluded while preserving s5"
        );
    }

    #[test]
    fn compute_implicit_heap_ptr_spilled_via_writelane_and_reloaded_for_vsharp_fetch_excluded() {
        // Reproduces the live compute pattern (`0x808981ad6b45ccf8`, `0xb360cd54d3865bcb`,
        // `0x6d5ed78a88b906e4`, #663):
        //   s4 = DescriptorTable 0 (UAV at +0x00)
        //   s6 = SM 6.6 implicit resource heap pointer spilled via `v_writelane_b32 v125, s6, 38`,
        //        then reloaded via `v_readlane_b32 s52, v125, 38; s_mov_b32 s53, 0` and used as the
        //        base of a dynamically offset `s_load_dwordx8` T# fetch (`dynamic_offset_unbounded`).
        let mut words = Vec::new();
        // s4 table -> UAV V# s[24:27]
        words.push(enc_sop1(0x03, 8, 4));
        words.push(enc_sop1(0x03, 9, 128));
        words.extend_from_slice(&enc_smem(0x02, 24, 4, 0x7D, 0x00, false, false));
        // Spill s6 into v125 lane 38 (`v_writelane_b32 v125, s6, 38`)
        words.extend_from_slice(&enc_vop3(0x361, 125, 6, 128 + 38, 0, false, 0, 0, 0));
        // Compute dynamic unbounded byte offset in s63 from VGPR v0
        words.push(enc_vop1(0x02, 63, 256 + 0)); // v_readfirstlane_b32 s63, v0
        words.push(enc_sop2(0x1E, 63, 63, 128 + 5)); // s_lshl_b32 s63, s63, 5
        // Reload s6 from v125[38] into s52, zero s53, fetch T# s[88:95]
        words.extend_from_slice(&enc_vop3(0x360, 52, 256 + 125, 128 + 38, 0, false, 0, 0, 0));
        words.push(enc_sop1(0x03, 53, 128)); // s_mov_b32 s53, 0
        words.extend_from_slice(&enc_smem(0x03, 88, 26, 63, 0, false, false)); // s[88:95], s[52:53], s63
        // Build inline S# in s[40:43] and sample the dynamically fetched T#
        words.push(enc_sop1(0x03, 40, 128));
        words.push(enc_sop1(0x03, 41, 128));
        words.push(enc_sop1(0x03, 42, 128));
        words.push(enc_sop1(0x03, 43, 128));
        words.push(enc_vop1(0x01, 2, 128));
        words.push(enc_vop1(0x01, 3, 128));
        words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 2, 4, 22, 10)); // srsrc=22 (s88), ssamp=10 (s40)
        words.extend_from_slice(&enc_mubuf_full(0x1C, 0, true, false, 0, 4, 6, 0x80));
        words.push(enc_sopp(0x01, 0));

        let out = translate_stage(&words, Rdna2StageOverride::Compute);
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        assert_eq!(
            root_const_sgprs(&out.bindings),
            Vec::<u32>::new(),
            "spilled implicit heap pointer s6 must NOT emit RootConstants: {:?}",
            out.bindings
        );
        assert_naga_wgsl_valid(&out.wgsl);
    }

    #[test]
    fn mesh_implicit_heap_ptr_spilled_and_xor_swapped_for_vsharp_fetch_excluded() {
        // Reproduces the 185-hit live mesh pattern (`0x73e5786811b05e38` / `0x24765549c2a3acd4`, #663):
        //   s16 = explicit DescriptorTable 0
        //   s23 = SM 6.6 implicit resource heap pointer spilled via `v_writelane_b32 v167, s23, 0`,
        //         overwritten during a scratch loop, restored via `v_readlane_b32 s12, v167, 0` +
        //         3-instruction in-place `s_xor_b32` swap (leaving the loop scalar in `s12` and
        //         the heap pointer back in `s23`), then copied to `s[24:25]` for `s_load_dwordx8`.
        let mut words = Vec::new();
        // Spill s23 into v167[0], overwrite s23 with scratch, then XOR-swap restore from v167[0]
        words.extend_from_slice(&enc_vop3(0x361, 167, 23, 128 + 0, 0, false, 0, 0, 0));
        words.push(enc_sop1(0x03, 23, 128 + 7)); // s23 = 7 (scratch)
        words.extend_from_slice(&enc_vop3(0x360, 12, 256 + 167, 128 + 0, 0, false, 0, 0, 0));
        words.push(enc_sop2(0x12, 23, 23, 12)); // s_xor_b32 s23, s23, s12
        words.push(enc_sop2(0x12, 12, 23, 12)); // s_xor_b32 s12, s23, s12
        words.push(enc_sop2(0x12, 23, 23, 12)); // s_xor_b32 s23, s23, s12
        // Consume s12 as a scalar (loop result) so `scalar_sgprs` flows through the XOR swap
        words.push(enc_vop2(0x25, 4, 12, 0));
        // Move restored s23 into s24, zero s25, and fetch T# s[40:47] via `vsharp_fetch_insts`
        words.push(enc_sop1(0x03, 24, 23));
        words.push(enc_sop1(0x03, 25, 128));
        words.push(enc_vop1(0x02, 63, 256 + 0));
        words.push(enc_sop2(0x1E, 63, 63, 128 + 5));
        words.extend_from_slice(&enc_smem(0x03, 40, 12, 63, 0, false, false)); // s[40:47], s[24:25], s63
        words.push(enc_sopp(0x01, 0));

        let bytes = words_to_bytes(&words);
        let instructions = decode_program(&bytes);
        let mut vsharp_fetch_insts = BTreeSet::new();
        for (idx, inst) in instructions.iter().enumerate() {
            if matches!(inst.detail, Rdna2Detail::Smem { op: 0x03, .. }) {
                vsharp_fetch_insts.insert(idx);
            }
        }
        assert_eq!(vsharp_fetch_insts.len(), 1);

        let blocks = infer_scalar_root_const_blocks(
            &instructions,
            ShaderStage::Compute,
            true,
            &vsharp_fetch_insts,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeSet::new(),
            &BTreeSet::new(),
            &[],
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeMap::new(),
        );

        assert!(
            blocks.is_empty(),
            "mesh implicit heap pointer s23 spilled + XOR-swapped must NOT emit RootConstants: {blocks:?}"
        );
    }

    #[test]
    fn spilled_genuine_scalar_root_constant_preserved_while_spilled_heap_ptr_splits_blocks() {
        // Positive + negative combined regression test:
        //   s10 = genuine 32-bit scalar root constant spilled to v125[5] and reloaded as scalar
        //   s11 = implicit heap pointer spilled to v125[6] (same VGPR!) and reloaded ONLY for T# fetch
        //   s12 = genuine 32-bit scalar root constant read directly
        // Expected: TWO RootConstants blocks at user_sgpr 10 and 12 (s11 excluded AND splits them!).
        let mut words = Vec::new();
        // Spill s10 -> v125[5], spill s11 -> v125[6]
        words.extend_from_slice(&enc_vop3(0x361, 125, 10, 128 + 5, 0, false, 0, 0, 0));
        words.extend_from_slice(&enc_vop3(0x361, 125, 11, 128 + 6, 0, false, 0, 0, 0));
        // Reload s11 from v125[6] -> s[30:31] -> dynamic T# fetch s[40:47] + sample
        words.push(enc_vop1(0x02, 63, 256 + 0));
        words.push(enc_sop2(0x1E, 63, 63, 128 + 5));
        words.extend_from_slice(&enc_vop3(0x360, 30, 256 + 125, 128 + 6, 0, false, 0, 0, 0));
        words.push(enc_sop1(0x03, 31, 128));
        words.extend_from_slice(&enc_smem(0x03, 40, 15, 63, 0, false, false)); // s[40:47], s[30:31], s63
        words.push(enc_sop1(0x03, 48, 128));
        words.push(enc_sop1(0x03, 49, 128));
        words.push(enc_sop1(0x03, 50, 128));
        words.push(enc_sop1(0x03, 51, 128));
        words.push(enc_vop1(0x01, 2, 128));
        words.push(enc_vop1(0x01, 3, 128));
        words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 2, 4, 10, 12)); // srsrc=10 (s40), ssamp=12 (s48)
        // Reload genuine root constant s10 from v125[5] into s20 and consume it + direct s12
        words.extend_from_slice(&enc_vop3(0x360, 20, 256 + 125, 128 + 5, 0, false, 0, 0, 0));
        words.push(enc_vop2(0x03, 4, 20, 4)); // v4 = s20 + v4
        words.push(enc_vop2(0x03, 5, 12, 5)); // v5 = s12 + v5
        words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [4, 5, 6, 7]));
        words.push(enc_sopp(0x01, 0));

        let out = translate_stage(&words, Rdna2StageOverride::Vertex);
        assert!(out.naga_validated, "WGSL:\n{}", out.wgsl);
        assert_eq!(
            root_const_sgprs(&out.bindings),
            vec![10, 12],
            "spilled scalar s10 and direct scalar s12 must emit separate RootConstants split by spilled heap ptr s11: {:?}",
            out.bindings
        );
        assert_naga_wgsl_valid(&out.wgsl);
    }

    #[test]
    fn lshl4_add_u32_sampler_heap_excludes_base_preserves_scalar_root_const_index() {
        // `s_lshl4_add_u32 s20, s10, s8` computes `(s10 << 4) + s8` (16-byte sampler heap indexing):
        //   s8  = implicit sampler heap base pointer -> MUST be excluded from RootConstants
        //   s10 = root constant index ALSO read as a scalar -> MUST stay RootConstants { user_sgpr: 10 }
        let mut words = Vec::new();
        words.push(enc_sop2(0x31, 20, 10, 8)); // s_lshl4_add_u32 s20, s10, s8
        words.push(enc_sop1(0x03, 21, 128)); // s_mov_b32 s21, 0
        words.extend_from_slice(&enc_smem(0x02, 24, 10, 0x7D, 0, false, false)); // s[24:27] <- [s20:s21]
        words.push(enc_vop2(0x03, 4, 10, 0)); // scalar read of s10
        words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [4, 4, 4, 4]));
        words.push(enc_sopp(0x01, 0));

        let bytes = words_to_bytes(&words);
        let instructions = decode_program(&bytes);
        let mut vsharp_fetch_insts = BTreeSet::new();
        for (idx, inst) in instructions.iter().enumerate() {
            if matches!(inst.detail, Rdna2Detail::Smem { op: 0x02, .. }) {
                vsharp_fetch_insts.insert(idx);
            }
        }
        assert_eq!(vsharp_fetch_insts.len(), 1);

        let blocks = infer_scalar_root_const_blocks(
            &instructions,
            ShaderStage::Vertex,
            false,
            &vsharp_fetch_insts,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeSet::new(),
            &BTreeSet::new(),
            &[],
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeMap::new(),
        );

        assert_eq!(
            blocks,
            vec![ScalarRootConstBlock {
                base_sgpr: 10,
                dword_count: 1,
                seeded_sgprs: vec![(10, 0)],
            }],
            "s_lshl4_add_u32 must exclude base pointer s8 while preserving scalar root constant s10"
        );
    }
}
