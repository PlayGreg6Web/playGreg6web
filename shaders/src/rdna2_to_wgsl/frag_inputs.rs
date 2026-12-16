//! AMD RDNA2 (GFX10.3) Fragment Shader input VGPR resolver (`SPI_PS_INPUT_ENA` + static
//! instruction evidence analysis for `@builtin(position)`, `@builtin(front_facing)`, and
//! `@builtin(sample_index)`).

use std::collections::BTreeSet;

use crate::rdna2::{
    Rdna2Detail, Rdna2Instruction, mimg_addr_vgpr, mimg_bvh_addr_vgpr_count, vop2_is_madk,
    vop3_is_interp_f16,
};
use crate::rdna2_cfg::{BranchKind, ControlFlowGraph};

use super::frag_quad_rgb9e5::decode_fragment_quad_swizzle;
use super::isa_helpers::{
    DsLdsOp, TexDim, checked_vgpr_reg, ds_lds_op, mimg_addr_layout,
    mimg_effective_addr_vgpr_count, mtbuf_storage_op, mubuf_atomic_op, mubuf_storage_op,
    vop3p_is_ternary,
};
use super::sdwa::{decode_sdwa, sdwa_src0_operand, sdwa_src1_operand};

/// Hardware fragment-shader built-in value seeded into an input VGPR at entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FragInputSeedKind {
    /// `POS_X_FLOAT` (`SPI_PS_INPUT_ENA` bit 8): `frag_pos.x`.
    PosX,
    /// `POS_Y_FLOAT` (`SPI_PS_INPUT_ENA` bit 9): `frag_pos.y`.
    PosY,
    /// `POS_Z_FLOAT` (`SPI_PS_INPUT_ENA` bit 10): `frag_pos.z`.
    PosZ,
    /// `POS_W_FLOAT` (`SPI_PS_INPUT_ENA` bit 11): Xbox D3D12 `clip.w = 1.0 / frag_pos.w`.
    PosW,
    /// `FRONT_FACE` (`SPI_PS_INPUT_ENA` bit 12): Xbox GFX10.3 `f32` `select(-1.0, 1.0, front_facing)`.
    FrontFace,
    /// `ANCILLARY` (`SPI_PS_INPUT_ENA` bit 13): `(sample_index & 0xFu) << 8u`.
    Ancillary,
    /// `POS_FIXED_PT` (`SPI_PS_INPUT_ENA` bit 15): packed `(u16(pos.x) | (u16(pos.y) << 16u))`.
    PosFixedPt,
}

/// Planned fragment-shader VGPR built-in seeds and required WGSL entry-point `@builtin` arguments.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct FragInputPlan {
    pub(super) seeds: Vec<(u32, FragInputSeedKind)>,
    pub(super) needs_position: bool,
    pub(super) needs_front_facing: bool,
    pub(super) needs_sample_index: bool,
}

impl FragInputPlan {
    fn from_filtered_seeds(mut seeds: Vec<(u32, FragInputSeedKind)>, live_in_mask: u32) -> Self {
        seeds.sort_by_key(|&(reg, _)| reg);
        seeds.dedup_by_key(|entry| entry.0);
        seeds.retain(|&(reg, _)| reg < 32 && (live_in_mask & (1u32 << reg)) != 0);
        let needs_position = seeds.iter().any(|&(_, kind)| {
            matches!(
                kind,
                FragInputSeedKind::PosX
                    | FragInputSeedKind::PosY
                    | FragInputSeedKind::PosZ
                    | FragInputSeedKind::PosW
                    | FragInputSeedKind::PosFixedPt
            )
        });
        let needs_front_facing = seeds
            .iter()
            .any(|&(_, kind)| kind == FragInputSeedKind::FrontFace);
        let needs_sample_index = seeds
            .iter()
            .any(|&(_, kind)| kind == FragInputSeedKind::Ancillary);
        Self {
            seeds,
            needs_position,
            needs_front_facing,
            needs_sample_index,
        }
    }
}

#[inline]
fn vgpr_bit(reg: u8) -> u32 {
    if reg < 32 { 1u32 << reg } else { 0 }
}

#[inline]
fn src_vgpr_bit(src: u16) -> u32 {
    if (256..288).contains(&src) {
        1u32 << (src - 256)
    } else {
        0
    }
}

#[inline]
fn live_vgpr_0_7(src: u16, written_mask: u32) -> Option<usize> {
    if (256..=263).contains(&src) {
        let idx = (src - 256) as usize;
        if (written_mask & (1u32 << idx)) == 0 {
            return Some(idx);
        }
    }
    None
}

/// Bitmask of VGPRs (`v0..=v31`) written by `inst`.
fn inst_written_vgpr_mask(inst: &Rdna2Instruction) -> u32 {
    if inst.truncated {
        return 0;
    }
    let mut mask = 0u32;
    match &inst.detail {
        Rdna2Detail::Vop1 { op, vdst, src0, .. } => {
            if !matches!(*op, 0x00 | 0x02 | 0x1B | 0x41) {
                mask |= vgpr_bit(*vdst);
                if *op == 0x65 {
                    mask |= src_vgpr_bit(*src0);
                }
            }
        }
        Rdna2Detail::Vop2 { vdst, .. } => {
            mask |= vgpr_bit(*vdst);
        }
        Rdna2Detail::Vop3 {
            op, vdst, src0, ..
        } => {
            if vop3_is_interp_f16(*op) {
                mask |= vgpr_bit(*vdst);
            } else if !matches!(*op, 0x180 | 0x19B | 0x1C1)
                && *op > 0xFF
                && !matches!(*op, 0x182 | 0x360)
            {
                mask |= vgpr_bit(*vdst);
                if *op == 0x1E5 {
                    mask |= src_vgpr_bit(*src0);
                }
                if matches!(*op, 0x280 | 0x2FF..=0x301)
                    && let Some(hi) = checked_vgpr_reg(*vdst, 1)
                {
                    mask |= vgpr_bit(hi);
                }
            }
        }
        Rdna2Detail::Vop3P { vdst, .. } | Rdna2Detail::Vintrp { vdst, .. } => {
            mask |= vgpr_bit(*vdst);
        }
        Rdna2Detail::Mimg {
            op,
            dmask,
            a16,
            d16,
            vdata,
            ..
        } => {
            if mimg_bvh_addr_vgpr_count(*op, *a16).is_some() {
                for d in 0..4u8 {
                    if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                        mask |= vgpr_bit(reg);
                    }
                }
            } else if let Some(layout) = mimg_addr_layout(*op)
                && !layout.is_store
            {
                let eff_mask = if *dmask == 0 { 0xF } else { *dmask };
                let comp_cnt = if layout.is_gather4 {
                    4
                } else {
                    eff_mask.count_ones()
                };
                let data_vgprs = if *d16 { comp_cnt.div_ceil(2) } else { comp_cnt } as u8;
                for d in 0..data_vgprs {
                    if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                        mask |= vgpr_bit(reg);
                    }
                }
            }
        }
        Rdna2Detail::Mubuf {
            op, glc, vdata, ..
        } => {
            if let Some(buf_op) = mubuf_storage_op(*op)
                && !buf_op.is_store()
            {
                for d in 0..buf_op.vdata_count() {
                    if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                        mask |= vgpr_bit(reg);
                    }
                }
            } else if mubuf_atomic_op(*op).is_some() && *glc {
                mask |= vgpr_bit(*vdata);
            }
        }
        Rdna2Detail::Mtbuf { op, vdata, .. } => {
            if let Some(buf_op) = mtbuf_storage_op(*op)
                && !buf_op.is_store()
            {
                for d in 0..buf_op.vdata_count() {
                    if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                        mask |= vgpr_bit(reg);
                    }
                }
            }
        }
        Rdna2Detail::Flat {
            seg,
            op,
            lds,
            vdst,
            ..
        } => {
            if !*lds && matches!(*seg, 0 | 2) && matches!(*op, 0x08..=0x0F) {
                let dst_count: u8 = match *op {
                    0x0D => 2,
                    0x0F => 3,
                    0x0E => 4,
                    _ => 1,
                };
                for k in 0..dst_count {
                    if let Some(reg) = checked_vgpr_reg(*vdst, k) {
                        mask |= vgpr_bit(reg);
                    }
                }
            }
        }
        Rdna2Detail::Ds { op, vdst, .. } => {
            if let Some(lds_op) = ds_lds_op(*op) {
                use super::isa_helpers::DsLdsOp;
                match lds_op {
                    DsLdsOp::ReadContiguous(n) => {
                        for k in 0..n {
                            if let Some(reg) = checked_vgpr_reg(*vdst, k) {
                                mask |= vgpr_bit(reg);
                            }
                        }
                    }
                    DsLdsOp::Read2 { .. } => {
                        for k in 0..2u8 {
                            if let Some(reg) = checked_vgpr_reg(*vdst, k) {
                                mask |= vgpr_bit(reg);
                            }
                        }
                    }
                    DsLdsOp::Atomic {
                        returns_value: true,
                        ..
                    }
                    | DsLdsOp::Swizzle
                    | DsLdsOp::Permute
                    | DsLdsOp::BPermute => {
                        mask |= vgpr_bit(*vdst);
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
    mask
}

/// Bitmask of VGPRs (`v0..=v31`) read by `inst` (excluding `v_interp` barycentric `vsrc`,
/// and accurately decoding SDWA `src0`/`src1` and MIMG `a16` address VGPR counts).
fn inst_read_vgpr_mask(inst: &Rdna2Instruction) -> u32 {
    if inst.truncated {
        return 0;
    }
    let mut mask = 0u32;
    match &inst.detail {
        Rdna2Detail::Vop1 {
            op,
            vdst,
            src0,
            literal,
        } => {
            if !matches!(*op, 0x00 | 0x1B | 0x41) {
                let eff_src0 = if *src0 == 0xF9
                    && let Some(w1) = *literal
                {
                    sdwa_src0_operand(w1)
                } else {
                    *src0
                };
                mask |= src_vgpr_bit(eff_src0);
                if *op == 0x65 {
                    mask |= vgpr_bit(*vdst);
                }
            }
        }
        Rdna2Detail::Vopc {
            vsrc1,
            src0,
            literal,
            ..
        } => {
            let (eff_s0, eff_s1) = if *src0 == 0xF9
                && let Some(w1) = *literal
            {
                (sdwa_src0_operand(w1), sdwa_src1_operand(w1, *vsrc1))
            } else {
                (*src0, 256 + u16::from(*vsrc1))
            };
            mask |= src_vgpr_bit(eff_s0) | src_vgpr_bit(eff_s1);
        }
        Rdna2Detail::Vop2 {
            op,
            vdst,
            vsrc1,
            src0,
            literal,
        } => {
            let (eff_s0, eff_s1) = if *src0 == 0xF9
                && !vop2_is_madk(*op)
                && let Some(w1) = *literal
            {
                (sdwa_src0_operand(w1), sdwa_src1_operand(w1, *vsrc1))
            } else {
                (*src0, 256 + u16::from(*vsrc1))
            };
            mask |= src_vgpr_bit(eff_s0) | src_vgpr_bit(eff_s1);
            if matches!(*op, 0x02 | 0x06 | 0x1F | 0x2B | 0x36 | 0x3C) {
                mask |= vgpr_bit(*vdst);
            }
        }
        Rdna2Detail::Vop3 {
            op,
            vdst,
            src0,
            src1,
            src2,
            ..
        } => {
            if matches!(*op, 0x180 | 0x19B | 0x1C1) || vop3_is_interp_f16(*op) {
                return 0;
            }
            mask |= src_vgpr_bit(*src0);
            if !(0x180..=0x1FF).contains(op) {
                mask |= src_vgpr_bit(*src1);
            }
            let is_ternary = matches!(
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
                mask |= src_vgpr_bit(*src2);
            }
            if matches!(*op, 0x102 | 0x106 | 0x11F | 0x12B | 0x136 | 0x13C | 0x1E5) {
                mask |= vgpr_bit(*vdst);
            }
            if matches!(*op, 0x2FF..=0x301) && (256..=510).contains(src1) {
                mask |= src_vgpr_bit(*src1 + 1);
            }
        }
        Rdna2Detail::Vop3P {
            op,
            src0,
            src1,
            src2,
            ..
        } => {
            mask |= src_vgpr_bit(*src0) | src_vgpr_bit(*src1);
            if vop3p_is_ternary(*op) {
                mask |= src_vgpr_bit(*src2);
            }
        }
        Rdna2Detail::Mimg {
            op,
            dmask,
            dim,
            a16,
            d16,
            nsize,
            vaddr,
            nsa_vaddrs,
            vdata,
            ..
        } => {
            if let Some(addr_count) = mimg_bvh_addr_vgpr_count(*op, *a16) {
                for a in 0..addr_count {
                    if let Some(reg) = mimg_addr_vgpr(*vaddr, *nsize, nsa_vaddrs, a) {
                        mask |= vgpr_bit(reg);
                    }
                }
            } else if let Some(layout) = mimg_addr_layout(*op)
                && !layout.is_get_lod
            {
                let tex_dim = if layout.is_store || layout.is_load {
                    TexDim::from_storage_mimg_dim(*dim)
                } else {
                    TexDim::from_mimg_dim(*dim)
                };
                let addr_vgprs = mimg_effective_addr_vgpr_count(layout, *dim, tex_dim, *a16);
                for a in 0..addr_vgprs {
                    if let Some(reg) = mimg_addr_vgpr(*vaddr, *nsize, nsa_vaddrs, a) {
                        mask |= vgpr_bit(reg);
                    }
                }
                if layout.is_store {
                    let eff_mask = if *dmask == 0 { 0xF } else { *dmask };
                    let comp_cnt = eff_mask.count_ones();
                    let data_vgprs = if *d16 { comp_cnt.div_ceil(2) } else { comp_cnt } as u8;
                    for d in 0..data_vgprs {
                        if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                            mask |= vgpr_bit(reg);
                        }
                    }
                }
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
                mask |= vgpr_bit(*vaddr);
            }
            if *offen
                && *idxen
                && let Some(v1) = checked_vgpr_reg(*vaddr, 1)
            {
                mask |= vgpr_bit(v1);
            }
            if let Some(buf_op) = mubuf_storage_op(*op)
                && buf_op.is_store()
            {
                for d in 0..buf_op.vdata_count() {
                    if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                        mask |= vgpr_bit(reg);
                    }
                }
            } else if let Some(atomic_op) = mubuf_atomic_op(*op) {
                for d in 0..atomic_op.data_vgpr_count() {
                    if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                        mask |= vgpr_bit(reg);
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
                mask |= vgpr_bit(*vaddr);
            }
            if *offen
                && *idxen
                && let Some(v1) = checked_vgpr_reg(*vaddr, 1)
            {
                mask |= vgpr_bit(v1);
            }
            if let Some(buf_op) = mtbuf_storage_op(*op)
                && buf_op.is_store()
            {
                for d in 0..buf_op.vdata_count() {
                    if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                        mask |= vgpr_bit(reg);
                    }
                }
            }
        }
        Rdna2Detail::Exp {
            en, compr, vsrc, ..
        } => {
            if *compr {
                if (*en & 0b0001) != 0 {
                    mask |= vgpr_bit(vsrc[0]);
                }
                if (*en & 0b0100) != 0 {
                    mask |= vgpr_bit(vsrc[1]);
                }
            } else {
                for (idx, &reg) in vsrc.iter().enumerate() {
                    if (*en & (1 << idx)) != 0 {
                        mask |= vgpr_bit(reg);
                    }
                }
            }
        }
        Rdna2Detail::Flat {
            seg,
            op,
            lds,
            addr,
            saddr,
            ..
        } => {
            if !*lds && matches!(*seg, 0 | 2) && matches!(*op, 0x08..=0x0F) {
                mask |= vgpr_bit(*addr);
                if !(*seg == 2 && !crate::rdna2::is_flat_saddr_off(*saddr))
                    && let Some(v1) = checked_vgpr_reg(*addr, 1)
                {
                    mask |= vgpr_bit(v1);
                }
            }
        }
        _ => {}
    }
    mask
}

/// Compute per-instruction CFG-aware must-written VGPR bitmasks (`v0..=v31`) so an input VGPR
/// written on one branch arm is still recognized as live-in on the sibling branch arm.
fn compute_written_before_inst(active: &[Rdna2Instruction], reachable_inst: &[bool]) -> Vec<u32> {
    let mut written_before = vec![0u32; active.len()];
    if active.is_empty() {
        return written_before;
    }

    let cfg = ControlFlowGraph::from_instructions(active);
    let real_block_count = cfg.blocks.iter().filter(|b| !b.synthetic_exit).count();
    let has_branch = active.iter().any(|inst| {
        matches!(inst.detail, Rdna2Detail::Sopp { op, .. } if BranchKind::from_sopp_op(op).is_some())
    });

    if real_block_count <= 1 && !has_branch {
        let mut written = 0u32;
        for (idx, inst) in active.iter().enumerate() {
            if !reachable_inst.get(idx).copied().unwrap_or(false) {
                continue;
            }
            written_before[idx] = written;
            written |= inst_written_vgpr_mask(inst);
        }
        return written_before;
    }

    let Some(entry) = cfg.entry() else {
        return written_before;
    };
    let num_blocks = cfg.blocks.len();
    let mut block_gen = vec![0u32; num_blocks];
    for (bid, block) in cfg.blocks.iter().enumerate() {
        if block.synthetic_exit {
            continue;
        }
        let mut g = 0u32;
        for idx in block.instr_range.clone() {
            if let Some(inst) = active.get(idx) {
                g |= inst_written_vgpr_mask(inst);
            }
        }
        block_gen[bid] = g;
    }

    let mut block_in: Vec<Option<u32>> = vec![None; num_blocks];
    let mut worklist: BTreeSet<usize> = BTreeSet::new();
    block_in[entry] = Some(0);
    worklist.insert(entry);

    while let Some(bid) = worklist.pop_first() {
        let block = &cfg.blocks[bid];
        if block.synthetic_exit {
            continue;
        }
        let Some(in_mask) = block_in[bid] else {
            continue;
        };
        let out_mask = in_mask | block_gen[bid];
        for succ in block.terminator.successors() {
            if cfg.blocks.get(succ).is_none_or(|b| b.synthetic_exit) {
                continue;
            }
            match block_in[succ] {
                None => {
                    block_in[succ] = Some(out_mask);
                    worklist.insert(succ);
                }
                Some(prev) => {
                    let next = prev & out_mask;
                    if next != prev {
                        block_in[succ] = Some(next);
                        worklist.insert(succ);
                    }
                }
            }
        }
    }

    for (bid, block) in cfg.blocks.iter().enumerate() {
        if block.synthetic_exit {
            continue;
        }
        let Some(mut written) = block_in[bid] else {
            continue;
        };
        for idx in block.instr_range.clone() {
            if idx < written_before.len() {
                written_before[idx] = written;
                if let Some(inst) = active.get(idx) {
                    written |= inst_written_vgpr_mask(inst);
                }
            }
        }
    }

    written_before
}

#[derive(Debug, Default, Clone, Copy)]
struct VgprEvidence {
    pos_fixed_pt: bool,
    has_shr16: bool,
    has_mask_ffff: bool,
    ancillary: bool,
    front_face: bool,
    pos_z: bool,
    pos_w: bool,
    mul_f32_count: u8,
    cvt_or_floor_f32: bool,
    mul_fma_independent: bool,
}

impl VgprEvidence {
    #[inline]
    fn is_pos_fixed_pt(self) -> bool {
        self.pos_fixed_pt || (self.has_shr16 && self.has_mask_ffff)
    }

    #[inline]
    fn is_pos_w(self) -> bool {
        self.pos_w || self.mul_f32_count >= 3
    }
}

/// Resolve fragment-shader built-in VGPR seeds from either explicit FSSM `SPI_PS_INPUT_ENA`
/// (Path 1) or static RDNA2 instruction evidence analysis (Path 2).
pub(super) fn resolve_fragment_inputs(
    active: &[Rdna2Instruction],
    reachable_inst: &[bool],
    ps_input_ena: Option<u32>,
) -> FragInputPlan {
    let written_before = compute_written_before_inst(active, reachable_inst);
    let mut live_in_mask = 0u32;
    for (idx, inst) in active.iter().enumerate() {
        if !reachable_inst.get(idx).copied().unwrap_or(false) {
            continue;
        }
        live_in_mask |= inst_read_vgpr_mask(inst) & !written_before[idx];
    }

    // Path 1: Explicit FSSM `SPI_PS_INPUT_ENA` hardware register mask.
    // Note: when a manifest pairs a PSO-specialized native PS binary (e.g., lowered to
    // `POS_FIXED_PT` in `v1` via `image_load ... a16`) with an unspecialized pre-PSO DXBC
    // `FSSM` blob (e.g., `0x0302` expecting `v2`/`v3` float `PosX`/`PosY`), Path 1 may leave
    // live-in non-barycentric VGPRs unseeded. In that case we run Path 2 static analysis and
    // either fall back to it (if Path 1 seeded nothing) or fill in the unseeded live-in VGPRs.
    let fssm_plan: Option<FragInputPlan> = ps_input_ena.map(|mask| {
        let mut raw_seeds = Vec::new();
        let mut next_vgpr: u32 = 0;
        // Bits 0..=6: perspective & linear barycentrics (+2 each, except PERSP_PULL_MODEL bit 3 = +3)
        for bit in 0..=6u32 {
            if (mask & (1u32 << bit)) != 0 {
                next_vgpr += if bit == 3 { 3 } else { 2 };
            }
        }
        // Bit 7: LINE_STIPPLE_TEX (+1)
        if (mask & (1u32 << 7)) != 0 {
            next_vgpr += 1;
        }
        // Bits 8..=13: POS_X/Y/Z/W_FLOAT, FRONT_FACE, ANCILLARY
        const BIT_KINDS: [(u32, Option<FragInputSeedKind>); 8] = [
            (8, Some(FragInputSeedKind::PosX)),
            (9, Some(FragInputSeedKind::PosY)),
            (10, Some(FragInputSeedKind::PosZ)),
            (11, Some(FragInputSeedKind::PosW)),
            (12, Some(FragInputSeedKind::FrontFace)),
            (13, Some(FragInputSeedKind::Ancillary)),
            (14, None), // SAMPLE_COVERAGE
            (15, Some(FragInputSeedKind::PosFixedPt)),
        ];
        for (bit, kind) in BIT_KINDS {
            if (mask & (1u32 << bit)) != 0 {
                if let Some(k) = kind {
                    raw_seeds.push((next_vgpr, k));
                }
                next_vgpr += 1;
            }
        }
        FragInputPlan::from_filtered_seeds(raw_seeds, live_in_mask)
    });

    // Path 2: Static RDNA2 instruction analysis on reachable instructions (`v0..=v7`).
    let mut bary_vgprs: BTreeSet<u8> = BTreeSet::new();
    let mut ev = [VgprEvidence::default(); 8];
    // Tracks `vdst -> source live-in VGPR` for `v_add_f32(vdst, sK, v)` -> `v_rcp_f32(_, vdst)`.
    let mut add_sgpr_src: [Option<usize>; 256] = [None; 256];

    for (idx, inst) in active.iter().enumerate() {
        if inst.truncated || !reachable_inst.get(idx).copied().unwrap_or(false) {
            continue;
        }
        let written = written_before[idx];
        match &inst.detail {
            Rdna2Detail::Vintrp { op, vdst, vsrc, .. } => {
                if matches!(*op, 0 | 1) && *vsrc <= 7 && (written & (1u32 << *vsrc)) == 0 {
                    bary_vgprs.insert(*vsrc);
                }
                add_sgpr_src[usize::from(*vdst)] = None;
            }
            Rdna2Detail::Mimg {
                op,
                a16,
                nsize,
                vaddr,
                ..
            } => {
                if *a16
                    && *nsize == 0
                    && !matches!(*op, 0xE6 | 0xE7)
                    && *vaddr <= 7
                    && (written & (1u32 << *vaddr)) == 0
                {
                    ev[usize::from(*vaddr)].pos_fixed_pt = true;
                }
            }
            Rdna2Detail::Vop1 {
                op,
                vdst,
                src0,
                literal,
            } => {
                let eff_src0 = if *src0 == 0xF9
                    && let Some(w1) = *literal
                {
                    let sdwa = decode_sdwa(w1, 0);
                    if let Some(v) = live_vgpr_0_7(sdwa.src0.src, written)
                        && matches!(sdwa.src0.sel, 4 | 5)
                    {
                        ev[v].pos_fixed_pt = true;
                    }
                    sdwa.src0.src
                } else {
                    *src0
                };
                if matches!(*op, 0x07 | 0x08 | 0x0D | 0x24)
                    && let Some(v) = live_vgpr_0_7(eff_src0, written)
                {
                    ev[v].cvt_or_floor_f32 = true;
                }
                if matches!(*op, 0x2A | 0x2B)
                    && (256..=511).contains(&eff_src0)
                    && let Some(src_v) = add_sgpr_src[(eff_src0 - 256) as usize]
                {
                    ev[src_v].pos_z = true;
                }
                if !matches!(*op, 0x00 | 0x02 | 0x1B | 0x41) {
                    add_sgpr_src[usize::from(*vdst)] = None;
                }
            }
            Rdna2Detail::Vopc {
                op,
                vsrc1,
                src0,
                literal,
            } => {
                let (s0, s1) = if *src0 == 0xF9
                    && let Some(w1) = *literal
                {
                    let sdwa = decode_sdwa(w1, *vsrc1);
                    if let Some(v) = live_vgpr_0_7(sdwa.src0.src, written)
                        && matches!(sdwa.src0.sel, 4 | 5)
                    {
                        ev[v].pos_fixed_pt = true;
                    }
                    if let Some(v) = live_vgpr_0_7(sdwa.src1.src, written)
                        && matches!(sdwa.src1.sel, 4 | 5)
                    {
                        ev[v].pos_fixed_pt = true;
                    }
                    (sdwa.src0.src, sdwa.src1.src)
                } else {
                    (*src0, 256 + u16::from(*vsrc1))
                };
                if *op <= 0x1F {
                    record_float_cmp_evidence(s0, s1, written, &mut ev);
                }
            }
            Rdna2Detail::Vop2 {
                op,
                vdst,
                vsrc1,
                src0,
                literal,
            } => {
                let is_sdwa = *src0 == 0xF9 && !vop2_is_madk(*op) && literal.is_some();
                let (s0, s1, sdwa_clamp) = if is_sdwa
                    && let Some(w1) = *literal
                {
                    let sdwa = decode_sdwa(w1, *vsrc1);
                    if let Some(v) = live_vgpr_0_7(sdwa.src0.src, written)
                        && matches!(sdwa.src0.sel, 4 | 5)
                    {
                        ev[v].pos_fixed_pt = true;
                    }
                    if let Some(v) = live_vgpr_0_7(sdwa.src1.src, written)
                        && matches!(sdwa.src1.sel, 4 | 5)
                    {
                        ev[v].pos_fixed_pt = true;
                    }
                    (sdwa.src0.src, sdwa.src1.src, sdwa.clamp)
                } else {
                    (*src0, 256 + u16::from(*vsrc1), false)
                };
                let eff_lit = if is_sdwa { None } else { *literal };
                record_vop2_like_evidence(
                    *op,
                    *vdst,
                    s0,
                    s1,
                    eff_lit,
                    sdwa_clamp,
                    written,
                    &mut ev,
                    &mut add_sgpr_src,
                );
            }
            Rdna2Detail::Vop3 {
                op,
                vdst,
                src0,
                src1,
                src2,
                clamp,
                literal,
                ..
            } => {
                if vop3_is_interp_f16(*op) {
                    if let Some(v) = live_vgpr_0_7(*src1, written) {
                        bary_vgprs.insert(v as u8);
                    }
                    add_sgpr_src[usize::from(*vdst)] = None;
                    continue;
                }
                if *op <= 0x01F {
                    record_float_cmp_evidence(*src0, *src1, written, &mut ev);
                } else if (0x100..=0x13F).contains(op) {
                    record_vop2_like_evidence(
                        (*op - 0x100) as u8,
                        *vdst,
                        *src0,
                        *src1,
                        *literal,
                        *clamp,
                        written,
                        &mut ev,
                        &mut add_sgpr_src,
                    );
                } else if (0x180..=0x1FF).contains(op) {
                    let v1_op = (*op - 0x180) as u8;
                    if matches!(v1_op, 0x07 | 0x08 | 0x0D | 0x24)
                        && let Some(v) = live_vgpr_0_7(*src0, written)
                    {
                        ev[v].cvt_or_floor_f32 = true;
                    }
                    if matches!(v1_op, 0x2A | 0x2B)
                        && (256..=511).contains(src0)
                        && let Some(src_v) = add_sgpr_src[(*src0 - 256) as usize]
                    {
                        ev[src_v].pos_z = true;
                    }
                    if !matches!(v1_op, 0x00 | 0x02 | 0x1B | 0x41) {
                        add_sgpr_src[usize::from(*vdst)] = None;
                    }
                } else {
                    match *op {
                        // v_bfe_u32
                        0x148 => {
                            if let Some(v) = live_vgpr_0_7(*src0, written) {
                                if (*src1 == 128 || *src1 == 144) && *src2 == 144 {
                                    ev[v].pos_fixed_pt = true;
                                } else if *src1 == 136 && *src2 == 132 {
                                    ev[v].ancillary = true;
                                }
                            }
                        }
                        // v_mad_legacy_f32 / v_mad_f32 / v_fma_f32
                        0x140 | 0x141 | 0x14B => {
                            let is_depth_scale = *literal == Some(0x4b7f_ffff)
                                && (*src0 == 255 || *src1 == 255 || *src2 == 255);
                            let live_ops = [
                                live_vgpr_0_7(*src0, written),
                                live_vgpr_0_7(*src1, written),
                                live_vgpr_0_7(*src2, written),
                            ];
                            for (slot_i, opt_v) in live_ops.iter().enumerate() {
                                if let Some(v) = *opt_v {
                                    if is_depth_scale {
                                        ev[v].pos_z = true;
                                    }
                                    let has_other_live = live_ops
                                        .iter()
                                        .enumerate()
                                        .any(|(j, o)| j != slot_i && o.is_some_and(|ov| ov != v));
                                    if !has_other_live {
                                        ev[v].mul_fma_independent = true;
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                    if *op > 0xFF && !matches!(*op, 0x182 | 0x360) {
                        add_sgpr_src[usize::from(*vdst)] = None;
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
                if matches!(*op, 0x20 | 0x21) && *src2 == 128 {
                    if let Some(v) = live_vgpr_0_7(*src0, written) {
                        ev[v].front_face = true;
                    }
                    if let Some(v) = live_vgpr_0_7(*src1, written) {
                        ev[v].front_face = true;
                    }
                }
                add_sgpr_src[usize::from(*vdst)] = None;
            }
            _ => {}
        }
    }

    let bary_end: usize = bary_vgprs.iter().next_back().map_or(0, |&m| usize::from(m) + 1);
    let is_live_in = |v: usize| (live_in_mask & (1u32 << v)) != 0;
    let is_pos_xy_float_pair = |a: usize, b: usize| -> bool {
        b < 8
            && is_live_in(a)
            && is_live_in(b)
            && ((ev[a].cvt_or_floor_f32 && ev[b].cvt_or_floor_f32)
                || (ev[a].mul_fma_independent && ev[b].mul_fma_independent))
    };

    // Find POS_FIXED_PT VGPR (highest matching VGPR at or above `bary_end`, since bit 15 is last).
    let pfp_v = (bary_end..8)
        .rev()
        .find(|&v| is_live_in(v) && ev[v].is_pos_fixed_pt());

    let mut seeds: Vec<(u32, FragInputSeedKind)> = Vec::new();
    if let Some(p) = pfp_v {
        seeds.push((p as u32, FragInputSeedKind::PosFixedPt));
        let slot_base = if bary_end > 0 {
            bary_end
        } else if p <= 3 {
            1
        } else {
            2
        };
        let mut mid = Vec::new();
        for (v, info) in ev.iter().enumerate().take(p).skip(slot_base) {
            if info.ancillary {
                seeds.push((v as u32, FragInputSeedKind::Ancillary));
            } else {
                mid.push(v);
            }
        }
        match mid.as_slice() {
            [] => {}
            &[a] => {
                let kind = if ev[a].front_face {
                    FragInputSeedKind::FrontFace
                } else if ev[a].pos_z && !ev[a].is_pos_w() {
                    FragInputSeedKind::PosZ
                } else if ev[a].is_pos_w() {
                    FragInputSeedKind::PosW
                } else {
                    FragInputSeedKind::PosZ
                };
                seeds.push((a as u32, kind));
            }
            &[a, b] => {
                if ev[b].front_face || (ev[a].is_pos_w() && !ev[a].pos_z) {
                    let kind_a = if ev[a].pos_z {
                        FragInputSeedKind::PosZ
                    } else {
                        FragInputSeedKind::PosW
                    };
                    seeds.push((a as u32, kind_a));
                    seeds.push((b as u32, FragInputSeedKind::FrontFace));
                } else {
                    seeds.push((a as u32, FragInputSeedKind::PosZ));
                    seeds.push((b as u32, FragInputSeedKind::PosW));
                }
            }
            &[a, b, c] => {
                seeds.push((a as u32, FragInputSeedKind::PosZ));
                seeds.push((b as u32, FragInputSeedKind::PosW));
                seeds.push((c as u32, FragInputSeedKind::FrontFace));
            }
            more => {
                let mut rest = more;
                if rest.len() >= 2 && is_pos_xy_float_pair(rest[0], rest[1]) {
                    seeds.push((rest[0] as u32, FragInputSeedKind::PosX));
                    seeds.push((rest[1] as u32, FragInputSeedKind::PosY));
                    rest = &rest[2..];
                }
                for &v in rest {
                    if ev[v].front_face {
                        seeds.push((v as u32, FragInputSeedKind::FrontFace));
                    } else if ev[v].is_pos_w() && !ev[v].pos_z {
                        seeds.push((v as u32, FragInputSeedKind::PosW));
                    } else if ev[v].pos_z {
                        seeds.push((v as u32, FragInputSeedKind::PosZ));
                    }
                }
            }
        }
    } else {
        let mut cursor = bary_end;
        if cursor + 1 < 8 && is_pos_xy_float_pair(cursor, cursor + 1) {
            seeds.push((cursor as u32, FragInputSeedKind::PosX));
            seeds.push(((cursor + 1) as u32, FragInputSeedKind::PosY));
            cursor += 2;
        }
        let end = (cursor + 3).min(7);
        for (v, info) in ev.iter().enumerate().take(end + 1).skip(cursor) {
            if !is_live_in(v) {
                continue;
            }
            if info.ancillary {
                seeds.push((v as u32, FragInputSeedKind::Ancillary));
            } else if info.front_face {
                seeds.push((v as u32, FragInputSeedKind::FrontFace));
            } else if info.is_pos_w() && !info.pos_z {
                seeds.push((v as u32, FragInputSeedKind::PosW));
            } else if info.pos_z {
                seeds.push((v as u32, FragInputSeedKind::PosZ));
            }
        }
    }

    let needs_quad_swizzle_pos = active.iter().enumerate().any(|(i, inst)| {
        if !reachable_inst.get(i).copied().unwrap_or(false) || inst.truncated {
            return false;
        }
        match &inst.detail {
            Rdna2Detail::Ds {
                op,
                offset0,
                offset1,
                ..
            } => {
                if ds_lds_op(*op) != Some(DsLdsOp::Swizzle) {
                    return false;
                }
                let imm16 = u16::from(*offset0) | (u16::from(*offset1) << 8);
                decode_fragment_quad_swizzle(imm16).is_some_and(|lanes| lanes != [0, 1, 2, 3])
            }
            Rdna2Detail::Vop1 {
                src0,
                literal: Some(w1),
                ..
            }
            | Rdna2Detail::Vop2 {
                src0,
                literal: Some(w1),
                ..
            }
            | Rdna2Detail::Vopc {
                src0,
                literal: Some(w1),
                ..
            } if super::dpp::is_dpp_src0(*src0) => {
                let lanes = if *src0 == 0xFA {
                    super::dpp::decode_dpp16_fragment_quad(super::dpp::decode_dpp16(*w1).dpp_ctrl)
                } else {
                    super::dpp::decode_dpp8_fragment_quad(super::dpp::decode_dpp8(*src0, *w1).sel)
                };
                lanes.is_some_and(|l| l != [0, 1, 2, 3])
            }
            _ => false,
        }
    });

    let static_plan = FragInputPlan::from_filtered_seeds(seeds, live_in_mask);
    let mut resolved = if let Some(plan) = fssm_plan {
        // Detect stale pre-PSO FSSM `SPI_PS_INPUT_ENA` directly contradicting the compiled
        // RDNA2 binary: e.g. FSSM reports `0x0302` (float `POS_X_FLOAT` in `v2`, `POS_Y_FLOAT`
        // in `v3`) while the PSO-specialized native binary unpacks `v2` or `v3` as packed 16-bit
        // integer `POS_FIXED_PT` (`SDWA WORD_0/WORD_1`, `a16 MIMG`, `bfe(0|16, 16)`, or
        // `shr16 + &0xFFFF`) or `ANCILLARY` (`bfe(8, 4)`). When such a contradiction exists,
        // the FSSM slot layout is shifted and invalid for the whole stage (e.g. `PosZ` in `v2`
        // + `PosFixedPt` in `v3` were wrongly seeded as `PosX`/`PosY`); use `static_plan`.
        let fssm_contradicts_binary = (0..8usize).any(|v| {
            if !is_live_in(v) {
                return false;
            }
            let fssm_kind = plan
                .seeds
                .iter()
                .find(|&&(reg, _)| reg == v as u32)
                .map(|&(_, k)| k);
            (ev[v].is_pos_fixed_pt() && fssm_kind != Some(FragInputSeedKind::PosFixedPt))
                || (ev[v].ancillary && fssm_kind != Some(FragInputSeedKind::Ancillary))
        });
        if fssm_contradicts_binary && !static_plan.seeds.is_empty() {
            static_plan
        } else {
            let mut fssm_seeded_mask: u32 = 0;
            for &(v, _) in &plan.seeds {
                if v < 32 {
                    fssm_seeded_mask |= 1u32 << v;
                }
            }
            let mut bary_mask: u32 = 0;
            for &b in &bary_vgprs {
                bary_mask |= 1u32 << b;
            }
            let unseeded_live = (live_in_mask & 0xFF) & !fssm_seeded_mask & !bary_mask;
            if unseeded_live == 0 || static_plan.seeds.is_empty() {
                plan
            } else if plan.seeds.is_empty() {
                static_plan
            } else {
                let mut merged = plan.seeds;
                for &(v, kind) in &static_plan.seeds {
                    if v < 32 && (unseeded_live & (1u32 << v)) != 0 {
                        merged.push((v, kind));
                    }
                }
                FragInputPlan::from_filtered_seeds(merged, live_in_mask)
            }
        }
    } else {
        static_plan
    };
    if needs_quad_swizzle_pos {
        resolved.needs_position = true;
    }
    resolved
}

fn record_float_cmp_evidence(s0: u16, s1: u16, written: u32, ev: &mut [VgprEvidence; 8]) {
    if let Some(v) = live_vgpr_0_7(s0, written) {
        if s1 == 128 {
            ev[v].front_face = true;
        } else {
            ev[v].pos_z = true;
        }
    }
    if let Some(v) = live_vgpr_0_7(s1, written) {
        if s0 == 128 {
            ev[v].front_face = true;
        } else {
            ev[v].pos_z = true;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn record_vop2_like_evidence(
    op: u8,
    vdst: u8,
    s0: u16,
    s1: u16,
    literal: Option<u32>,
    clamp: bool,
    written: u32,
    ev: &mut [VgprEvidence; 8],
    add_sgpr_src: &mut [Option<usize>; 256],
) {
    let mut next_add_src: Option<usize> = None;
    match op {
        // v_add_f32
        0x03 => {
            if clamp {
                if let Some(v) = live_vgpr_0_7(s0, written)
                    && s1 == 128
                {
                    ev[v].pos_z = true;
                }
                if let Some(v) = live_vgpr_0_7(s1, written)
                    && s0 == 128
                {
                    ev[v].pos_z = true;
                }
            }
            if let Some(v) = live_vgpr_0_7(s0, written)
                && s1 <= 105
            {
                next_add_src = Some(v);
            } else if let Some(v) = live_vgpr_0_7(s1, written)
                && s0 <= 105
            {
                next_add_src = Some(v);
            }
        }
        // v_subrev_f32
        0x05 => {
            if let Some(v) = live_vgpr_0_7(s1, written)
                && s0 <= 105
            {
                ev[v].pos_w = true;
            }
            if let Some(v) = live_vgpr_0_7(s0, written)
                && s1 <= 105
            {
                ev[v].pos_w = true;
            }
        }
        // v_mul_f32 / v_mul_legacy_f32
        0x07 | 0x08 => {
            let v0 = live_vgpr_0_7(s0, written);
            let v1 = live_vgpr_0_7(s1, written);
            if let Some(v) = v0 {
                if op == 0x08 {
                    ev[v].mul_f32_count = ev[v].mul_f32_count.saturating_add(1);
                    if clamp {
                        ev[v].pos_w = true;
                    }
                }
                if v1.is_none_or(|o| o == v) {
                    ev[v].mul_fma_independent = true;
                }
            }
            if let Some(v) = v1 {
                if op == 0x08 {
                    ev[v].mul_f32_count = ev[v].mul_f32_count.saturating_add(1);
                    if clamp {
                        ev[v].pos_w = true;
                    }
                }
                if v0.is_none_or(|o| o == v) {
                    ev[v].mul_fma_independent = true;
                }
            }
        }
        // v_lshrrev_b32(_, 16, v)
        0x16 => {
            if s0 == 144
                && let Some(v) = live_vgpr_0_7(s1, written)
            {
                ev[v].has_shr16 = true;
            }
        }
        // v_and_b32(_, 0xFFFF, v)
        0x1B => {
            if literal == Some(0xFFFF) {
                if s0 == 255
                    && let Some(v) = live_vgpr_0_7(s1, written)
                {
                    ev[v].has_mask_ffff = true;
                }
                if s1 == 255
                    && let Some(v) = live_vgpr_0_7(s0, written)
                {
                    ev[v].has_mask_ffff = true;
                }
            }
        }
        // v_add_nc_u32 with small inline int constant (ULP depth bias)
        0x25 => {
            if let Some(v) = live_vgpr_0_7(s0, written)
                && (128..=208).contains(&s1)
            {
                ev[v].pos_z = true;
            }
            if let Some(v) = live_vgpr_0_7(s1, written)
                && (128..=208).contains(&s0)
            {
                ev[v].pos_z = true;
            }
        }
        // v_fmac_f32 / v_fmac_legacy_f32 / v_mac_f32 / v_fmamk_f32 / v_fmaak_f32 / v_madmk_f32 / v_madak_f32
        0x06 | 0x1F | 0x20 | 0x21 | 0x2B | 0x2C | 0x2D => {
            let is_depth_scale = matches!(op, 0x20 | 0x21 | 0x2C | 0x2D)
                && literal == Some(0x4b7f_ffff);
            let v0 = live_vgpr_0_7(s0, written);
            let v1 = live_vgpr_0_7(s1, written);
            if let Some(v) = v0 {
                if is_depth_scale {
                    ev[v].pos_z = true;
                }
                if v1.is_none_or(|o| o == v) {
                    ev[v].mul_fma_independent = true;
                }
            }
            if let Some(v) = v1 {
                if is_depth_scale {
                    ev[v].pos_z = true;
                }
                if v0.is_none_or(|o| o == v) {
                    ev[v].mul_fma_independent = true;
                }
            }
        }
        _ => {}
    }
    add_sgpr_src[usize::from(vdst)] = next_add_src;
}

/// Statically infers `MrtOutputType::Uint` / `Sint` for compressed `exp mrtN ... compr` exports
/// lacking DXBC OSGN metadata when every enabled VGPR is unambiguously packed by
/// `v_cvt_pk_u16_u32` (VOP3 `0x36A`) or `v_cvt_pk_i16_i32` (VOP3 `0x36B`).
pub(super) fn infer_compr_mrt_types(
    active: &[Rdna2Instruction],
    ps_mrt_types: &mut std::collections::BTreeMap<u8, super::MrtOutputType>,
) {
    use crate::rdna2::Rdna2ExportTarget;
    use super::MrtOutputType;

    // 0 = none, 1 = uint, 2 = sint, 3 = conflict
    let mut mrt_vote = [0u8; 8];
    for (idx, inst) in active.iter().enumerate() {
        let Rdna2Detail::Exp { target: Rdna2ExportTarget::Mrt(n), en, compr, vsrc, .. } = &inst.detail else { continue };
        if *n >= 8 || ps_mrt_types.contains_key(n) { continue; }
        let slot = usize::from(*n);
        if !*compr { mrt_vote[slot] = 3; continue; }
        let mut regs = [None::<u8>; 2];
        if (*en & 0b0001) != 0 { regs[0] = Some(vsrc[0]); }
        if (*en & 0b0100) != 0 { regs[1] = Some(vsrc[1]); }
        for reg in regs.into_iter().flatten() {
            let mut found = 3u8;
            for j in (idx.saturating_sub(32)..idx).rev() {
                let prev = &active[j].detail;
                if matches!(prev, Rdna2Detail::Sopp { op: 0x02..=0x09 | 0x17..=0x1A, .. }) { break; }
                let (vdst, kind) = match prev {
                    Rdna2Detail::Vop3 { op: 0x36A, vdst, .. } => (Some(*vdst), 1u8),
                    Rdna2Detail::Vop3 { op: 0x36B, vdst, .. } => (Some(*vdst), 2u8),
                    Rdna2Detail::Vop1 { vdst, .. } | Rdna2Detail::Vop2 { vdst, .. }
                    | Rdna2Detail::Vop3 { vdst, .. } | Rdna2Detail::Vop3P { vdst, .. }
                    | Rdna2Detail::Ds { vdst, .. } | Rdna2Detail::Flat { vdst, .. } => (Some(*vdst), 3u8),
                    _ => (None, 0u8),
                };
                if vdst == Some(reg) { found = kind; break; }
            }
            mrt_vote[slot] = match (mrt_vote[slot], found) { (0, k) => k, (a, b) if a == b => a, _ => 3 };
        }
    }
    for (n, &vote) in mrt_vote.iter().enumerate() {
        if vote == 1 { ps_mrt_types.insert(n as u8, MrtOutputType::Uint); }
        else if vote == 2 { ps_mrt_types.insert(n as u8, MrtOutputType::Sint); }
    }
}
