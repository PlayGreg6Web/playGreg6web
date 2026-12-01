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
    vop3_is_interp_f16,
};
use crate::rdna2_cfg::{BranchKind, ControlFlowGraph, Terminator, classify_exec_mask_op};

use super::isa_helpers::{
    CbvKey, MAX_SGPR_INDEX, ResourceKey, StorageDispatch, TexDim, checked_descriptor_sgpr,
    checked_sgpr_reg, checked_vgpr_reg, mimg_addr_layout, mtbuf_load_components, mtbuf_storage_op,
    mubuf_load_components, mubuf_storage_op, smem_load_dword_count, vop3p_is_ternary,
    vopc_sdwab_sdst,
};
use super::origin_analysis::{initial_user_sgpr_base, initial_user_sgpr_limit};
use super::origin_lattice::{sop1_reads_pair, sop1_writes_pair};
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
        let mut reads = false;
        let mut writes = false;
        match &inst.detail {
            Rdna2Detail::Vop1 { op, vdst, src0, .. } => {
                if matches!(*op, 0x00 | 0x1B | 0x41) {
                    return (false, false);
                }
                if *src0 == INSTANCE_ID_SRC {
                    reads = true;
                }
                if *op == 0x65 {
                    // v_swap_b32 vdst, vsrc0: reads and writes both operands.
                    if *vdst == INSTANCE_ID_VGPR {
                        reads = true;
                        writes = true;
                    }
                    if *src0 == INSTANCE_ID_SRC {
                        writes = true;
                    }
                } else if *op != 0x02 && *vdst == INSTANCE_ID_VGPR {
                    writes = true;
                }
            }
            Rdna2Detail::Vopc { vsrc1, src0, .. } => {
                reads = *src0 == INSTANCE_ID_SRC || *vsrc1 == INSTANCE_ID_VGPR;
            }
            Rdna2Detail::Vop2 {
                op,
                vdst,
                vsrc1,
                src0,
                ..
            } => {
                if *src0 == INSTANCE_ID_SRC || *vsrc1 == INSTANCE_ID_VGPR {
                    reads = true;
                }
                if matches!(*op, 0x02 | 0x06 | 0x1F | 0x2B | 0x36 | 0x3C)
                    && *vdst == INSTANCE_ID_VGPR
                {
                    reads = true;
                }
                if *vdst == INSTANCE_ID_VGPR {
                    writes = true;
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
                    return (false, false);
                }
                if *src0 == INSTANCE_ID_SRC {
                    reads = true;
                }
                let is_unary = (0x180..=0x1FF).contains(op);
                if !is_unary {
                    if *src1 == INSTANCE_ID_SRC {
                        reads = true;
                    }
                    if matches!(*op, 0x2FF..=0x301) && *src1 + 1 == INSTANCE_ID_SRC {
                        reads = true;
                    }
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
                if is_ternary && *src2 == INSTANCE_ID_SRC {
                    reads = true;
                }
                if matches!(*op, 0x102 | 0x106 | 0x11F | 0x12B | 0x136 | 0x13C | 0x1E5)
                    && *vdst == INSTANCE_ID_VGPR
                {
                    reads = true;
                }
                // `v_writelane_b32` (0x361) only writes a per-lane spill slot, leaving `v_3` live.
                if *op > 0xFF && !matches!(*op, 0x182 | 0x360 | 0x361) {
                    if *vdst == INSTANCE_ID_VGPR {
                        writes = true;
                    }
                    if *op == 0x1E5 && *src0 == INSTANCE_ID_SRC {
                        writes = true;
                    }
                    if matches!(*op, 0x2FF..=0x301 | 0x364)
                        && checked_vgpr_reg(*vdst, 1) == Some(INSTANCE_ID_VGPR)
                    {
                        writes = true;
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
                if *src0 == INSTANCE_ID_SRC
                    || *src1 == INSTANCE_ID_SRC
                    || (vop3p_is_ternary(*op) && *src2 == INSTANCE_ID_SRC)
                {
                    reads = true;
                }
                if *vdst == INSTANCE_ID_VGPR {
                    writes = true;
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
                if !vertex_storage_buf_insts.contains(&inst_idx) {
                    if let Some(comps) = mubuf_load_components(*op) {
                        for d in 0..comps {
                            if checked_vgpr_reg(*vdata, d) == Some(INSTANCE_ID_VGPR) {
                                writes = true;
                            }
                        }
                    }
                } else if let Some(buf_op) = mubuf_storage_op(*op) {
                    if (*offen || *idxen) && *vaddr == INSTANCE_ID_VGPR {
                        reads = true;
                    }
                    if *offen && *idxen && checked_vgpr_reg(*vaddr, 1) == Some(INSTANCE_ID_VGPR) {
                        reads = true;
                    }
                    if !buf_op.is_store() {
                        for d in 0..buf_op.vdata_count() {
                            if checked_vgpr_reg(*vdata, d) == Some(INSTANCE_ID_VGPR) {
                                writes = true;
                            }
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
                if !vertex_storage_buf_insts.contains(&inst_idx) {
                    if let Some(comps) = mtbuf_load_components(*op) {
                        for d in 0..comps {
                            if checked_vgpr_reg(*vdata, d) == Some(INSTANCE_ID_VGPR) {
                                writes = true;
                            }
                        }
                    }
                } else if let Some(buf_op) = mtbuf_storage_op(*op) {
                    if (*offen || *idxen) && *vaddr == INSTANCE_ID_VGPR {
                        reads = true;
                    }
                    if *offen && *idxen && checked_vgpr_reg(*vaddr, 1) == Some(INSTANCE_ID_VGPR) {
                        reads = true;
                    }
                    if !buf_op.is_store() {
                        for d in 0..buf_op.vdata_count() {
                            if checked_vgpr_reg(*vdata, d) == Some(INSTANCE_ID_VGPR) {
                                writes = true;
                            }
                        }
                    }
                }
            }
            Rdna2Detail::Mimg {
                op,
                dmask,
                dim,
                d16,
                nsize,
                vaddr,
                nsa_vaddrs,
                vdata,
                ..
            } => {
                if let Some(layout) = mimg_addr_layout(*op) {
                    let eff_mask = if *dmask == 0 { 0xF } else { *dmask };
                    let comp_cnt = if layout.is_gather4 {
                        4
                    } else {
                        eff_mask.count_ones()
                    };
                    let data_vgprs = if *d16 { comp_cnt.div_ceil(2) } else { comp_cnt } as u8;
                    if !layout.is_get_lod && !layout.is_store {
                        let tex_dim = if layout.is_load {
                            TexDim::from_storage_mimg_dim(*dim)
                        } else {
                            TexDim::from_mimg_dim(*dim)
                        };
                        let extra_grad = if layout.grad_off.is_some() && tex_dim.has_3d_grad() {
                            2u8
                        } else {
                            0u8
                        };
                        let addr_vgprs = layout
                            .total_vgprs
                            .saturating_add(extra_grad)
                            .saturating_add(tex_dim.extra_coord_vgprs());
                        for a in 0..addr_vgprs {
                            if mimg_addr_vgpr(*vaddr, *nsize, nsa_vaddrs, a)
                                == Some(INSTANCE_ID_VGPR)
                            {
                                reads = true;
                            }
                        }
                    }
                    if !layout.is_store {
                        for d in 0..data_vgprs {
                            if checked_vgpr_reg(*vdata, d) == Some(INSTANCE_ID_VGPR) {
                                writes = true;
                            }
                        }
                    }
                }
            }
            Rdna2Detail::Exp {
                en, compr, vsrc, ..
            } => {
                if *compr {
                    if ((*en & 0b0001) != 0 && vsrc[0] == INSTANCE_ID_VGPR)
                        || ((*en & 0b0100) != 0 && vsrc[1] == INSTANCE_ID_VGPR)
                    {
                        reads = true;
                    }
                } else {
                    for (idx, &reg) in vsrc.iter().enumerate() {
                        if (*en & (1 << idx)) != 0 && reg == INSTANCE_ID_VGPR {
                            reads = true;
                        }
                    }
                }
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
            classify_cbv_ref_sgprs(h.cbv, user_limit, smem_rbw_mask, non_rc_mask, known_rc_mask);
            if let Some(idx_off) = h.index_offset {
                mark_u64(idx_off.user_sgpr, user_limit, known_rc_mask);
            }
        }
        WgslBindingSource::LaneIndexedResourceHeap(h)
        | WgslBindingSource::LaneIndexedSamplerHeap(h) => {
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
        WgslBindingSource::StaticSampler { .. }
        | WgslBindingSource::InlineSampler { .. }
        | WgslBindingSource::RoPack
        | WgslBindingSource::StSpill => {}
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct LiveDemandState {
    scalar_sgprs: u128,
    scalar_scc: bool,
    scalar_m0: bool,
    scalar_exec: bool,
    ptr_sgprs: u128,
    ptr_scc: bool,
}

impl LiveDemandState {
    #[inline]
    fn join_from(&mut self, other: Self) {
        self.scalar_sgprs |= other.scalar_sgprs;
        self.scalar_scc |= other.scalar_scc;
        self.scalar_m0 |= other.scalar_m0;
        self.scalar_exec |= other.scalar_exec;
        self.ptr_sgprs |= other.ptr_sgprs;
        self.ptr_scc |= other.ptr_scc;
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
            self.ptr_sgprs &= !mask;
        } else if reg == 124 {
            self.scalar_m0 = false;
        } else if reg == 126 {
            self.scalar_exec = false;
        }
    }

    #[inline]
    fn kill_range(&mut self, base: u8, count: u8) {
        for k in 0..count {
            if let Some(r) = checked_sgpr_reg(base, k) {
                let bit = Self::sgpr_bit(r);
                self.scalar_sgprs &= !bit;
                self.ptr_sgprs &= !bit;
            }
        }
        if base == 124 {
            self.scalar_m0 = false;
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
            124 => self.scalar_m0 = true,
            126 | 127 => self.scalar_exec = true,
            253 => self.scalar_scc = true,
            _ => {}
        }
    }

    #[inline]
    fn add_ptr_src(&mut self, src: u16, pair: bool) {
        if src <= u16::from(MAX_SGPR_INDEX) {
            let r = src as u8;
            self.ptr_sgprs |= Self::sgpr_bit(r);
            if pair && let Some(hi) = checked_sgpr_reg(r, 1) {
                self.ptr_sgprs |= Self::sgpr_bit(hi);
            }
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
                let needed = state.scalar_exec
                    || state.scalar_scc
                    || state.dst_in_scalar(*sdst, write.wave64);
                state.kill_reg(*sdst, write.wave64);
                state.scalar_scc = false;
                state.ptr_scc = false;
                if needed {
                    state.scalar_exec = true;
                    state.add_scalar_src(u16::from(*ssrc0), write.wave64);
                }
                return;
            }
            let reads_pair = sop1_reads_pair(*op);
            let writes_pair = sop1_writes_pair(*op);
            let writes_scc = !matches!(*op, 0x03..=0x06 | 0x1F..=0x22 | 0x2E..=0x31 | 0x49);
            let reads_scc = matches!(*op, 0x05 | 0x06);
            let reads_sdst = matches!(*op, 0x05 | 0x06 | 0x1B..=0x1E);
            let writes_sdst = !matches!(*op, 0x20 | 0x22 | 0x30 | 0x31 | 0x49);

            let scalar_needed = (*sdst == 126 && state.scalar_exec)
                || (*sdst == 124 && state.scalar_m0)
                || (writes_sdst && state.dst_in_scalar(*sdst, writes_pair))
                || (writes_scc && state.scalar_scc)
                || matches!(*op, 0x30 | 0x31);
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
            0x00 => {
                state.kill_reg(*sdst, false);
            }
            0x02 => {
                if state.dst_in_scalar(*sdst, false) || (*sdst == 124 && state.scalar_m0) {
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
            let scalar_needed = (*sdst == 126 && state.scalar_exec)
                || (*sdst == 124 && state.scalar_m0)
                || state.dst_in_scalar(*sdst, writes_pair)
                || (writes_scc && state.scalar_scc);
            let ptr_op = matches!(
                *op,
                0x00..=0x05 | 0x0A | 0x0B | 0x0E..=0x13 | 0x32..=0x34
            );
            let ptr_needed =
                ptr_op && (state.dst_in_ptr(*sdst, writes_pair) || (writes_scc && state.ptr_scc));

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
            if ptr_needed {
                state.add_ptr_src(u16::from(*ssrc0), p0);
                state.add_ptr_src(u16::from(*ssrc1), p1);
                if reads_scc {
                    state.ptr_scc = true;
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
            if let Some(count) = smem_load_dword_count(*op) {
                state.kill_range(*sdata, count);
                if vsharp_fetch_insts.contains(&inst_idx)
                    || rodata_smem_const_loads.contains_key(&inst_idx)
                {
                    return;
                }
                if *soffset != 0x7D {
                    state.add_scalar_src(u16::from(*soffset), false);
                }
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
        Rdna2Detail::Vop1 { op, vdst, src0, .. } => {
            if matches!(*op, 0x00 | 0x1B | 0x41) {
                return;
            }
            if *op == 0x02 {
                let sd = *vdst & 0x7F;
                let needed = state.dst_in_scalar(sd, false) || (sd == 124 && state.scalar_m0);
                state.kill_reg(sd, false);
                if needed {
                    state.add_scalar_src(*src0, false);
                }
            } else {
                state.add_scalar_src(*src0, false);
            }
        }
        Rdna2Detail::Vopc {
            op, src0, literal, ..
        } => {
            if let Some(sd) = vopc_sdwab_sdst(*op, *src0, *literal) {
                state.kill_reg(sd, false);
            }
            state.add_scalar_src(*src0, false);
        }
        Rdna2Detail::Vop2 { src0, .. } => {
            state.add_scalar_src(*src0, false);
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
            if matches!(*op, 0x180 | 0x19B | 0x1C1) || vop3_is_interp_f16(*op) {
                return;
            }
            if let Some(sd) = sdst {
                state.kill_reg(*sd & 0x7F, true);
            }
            if *op <= 0xFF {
                state.kill_reg(*vdst & 0x7F, true);
            } else if matches!(*op, 0x182 | 0x360) {
                let sd = *vdst & 0x7F;
                let needed = state.dst_in_scalar(sd, false) || (sd == 124 && state.scalar_m0);
                state.kill_reg(sd, false);
                if needed {
                    state.add_scalar_src(*src0, false);
                    if *op == 0x360 {
                        state.add_scalar_src(*src1, false);
                    }
                }
                return;
            }
            state.add_scalar_src(*src0, *op == 0x364);
            if !(0x180..=0x1FF).contains(op) {
                state.add_scalar_src(*src1, matches!(*op, 0x2FF..=0x301 | 0x364));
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
                state.add_scalar_src(*src2, false);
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
                if let Some(base_reg) = checked_descriptor_sgpr(*srsrc, 4) {
                    state.add_ptr_range(base_reg, 8);
                }
                if let Some(samp_reg) = checked_descriptor_sgpr(*ssamp, 4) {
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
                && *saddr != 0x7F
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

/// Infer scalar-read console user-data SGPR blocks that must be backed by `var<uniform>`
/// `WgslBindingSource::RootConstants { user_sgpr }` bindings and seeded in the entry-point
/// prologue.
#[allow(clippy::too_many_arguments)]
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
    if active.is_empty() {
        return Vec::new();
    }

    let user_base = initial_user_sgpr_base(stage, is_mesh) as u8;
    let mut user_limit = initial_user_sgpr_limit(is_mesh) as u8;

    // On RDNA2 non-mesh compute stages, all user-data SGPRs strictly precede `TGID.x` (`s(USER_SGPR)`).
    if stage == ShaderStage::Compute
        && !is_mesh
        && let Some(min_tgid) = compute_seed_wg_sgprs.iter().map(|&(r, _)| r).min()
    {
        user_limit = user_limit.min(min_tgid);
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
        );
    }
    let dispatch_keys = inst_storage_buf_dispatches
        .values()
        .chain(inst_storage_tex_dispatches.values())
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
            );
        }
    }

    let cfg = ControlFlowGraph::from_instructions(active);
    let Some(entry) = cfg.entry() else {
        return Vec::new();
    };
    let num_blocks = cfg.blocks.len();
    let mut block_in = vec![LiveDemandState::default(); num_blocks];

    // Monotone backward dataflow fixpoint on `(scalar_sgprs, scalar_scc/m0/exec, ptr_sgprs, ptr_scc)`.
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
                    state.join_from(succ_in);
                }
            }
            if let Terminator::CondBranch { kind, .. } = block.terminator {
                match kind {
                    BranchKind::Scc0 | BranchKind::Scc1 => state.scalar_scc = true,
                    BranchKind::Execz | BranchKind::Execnz => state.scalar_exec = true,
                    BranchKind::Vccz | BranchKind::Vccnz | BranchKind::Unconditional => {}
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
    for r in user_base..user_limit {
        let bit64 = 1u64 << r;
        let bit128 = 1u128 << r;
        if (entry_demand.ptr_sgprs & bit128) != 0 && (known_rc_mask & bit64) == 0 {
            non_rc_mask |= bit64;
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
