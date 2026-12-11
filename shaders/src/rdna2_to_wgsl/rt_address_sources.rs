//! RT arena `address_sources` provenance tracer (Wave 2 / R1 Phase 2a+2b, `#2419`).
//!
//! When a shader uses the paged RT arena (`plan.rt_arena == true`), traces descriptor/address
//! operands of GFX10.3 BVH ops (`Mimg` `0xE6`/`0xE7`, `bvh_root = true`) and FLAT/GLOBAL ops
//! (`Flat` `!lds && seg in {0, 2}`, `bvh_root = false`) back to their console `user_sgpr` origins
//! (`RootDescriptor`, `Table`, `RootConstants`, `ResourceHeap`, or live-on-entry user-data SGPRs)
//! and emits deduplicated [`RtAddressSource`] records matching `runtime/gpu/stage_reflection.cpp`.

use std::collections::BTreeSet;

use crate::rdna2::{Rdna2Detail, Rdna2Instruction, mimg_addr_vgpr, mimg_bvh_addr_vgpr_count};
use crate::rdna2_cfg::{BlockId, ControlFlowGraph};
use crate::reflect::{RtAddressSource, dedup_and_sort_address_sources};

use super::isa_helpers::{
    ProgramPlan, checked_descriptor_sgpr, checked_vgpr_reg, smem_load_dword_count,
};
use super::origin_analysis::{
    MAX_USER_DATA_SGPR_LIMIT, initial_user_sgpr_base, initial_user_sgpr_limit,
};
use super::origin_lattice::{MAX_TRACKED_SGPR, TRACKED_SGPR_COUNT};
use super::types::{CbvRefSource, WgslBindingSource};

const MAX_BLOCK_VISITS: u8 = 8;

/// Zero-alloc bitmask provenance for one register (`user_sgpr` indices in `0..48`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct AddrProv {
    smem_user_mask: u64,
    direct_user_mask: u64,
}

impl AddrProv {
    const fn bit(user_sgpr: u32) -> u64 {
        if (user_sgpr as usize) < MAX_USER_DATA_SGPR_LIMIT { 1u64 << user_sgpr } else { 0 }
    }
    const fn smem(user_sgpr: u32) -> Self {
        Self { smem_user_mask: Self::bit(user_sgpr), direct_user_mask: 0 }
    }
    const fn direct(user_sgpr: u32) -> Self {
        Self { smem_user_mask: 0, direct_user_mask: Self::bit(user_sgpr) }
    }
    const fn join(self, other: Self) -> Self {
        Self {
            smem_user_mask: self.smem_user_mask | other.smem_user_mask,
            direct_user_mask: self.direct_user_mask | other.direct_user_mask,
        }
    }
    /// Combine ALU operands without letting a 32-bit root-constant offset pollute a proven SMEM pointer.
    const fn combine_alu(self, other: Self) -> Self {
        let smem = self.smem_user_mask | other.smem_user_mask;
        if smem != 0 {
            Self { smem_user_mask: smem, direct_user_mask: 0 }
        } else {
            Self { smem_user_mask: 0, direct_user_mask: self.direct_user_mask | other.direct_user_mask }
        }
    }
    const fn deref_as_smem(self) -> Self {
        Self { smem_user_mask: self.smem_user_mask | self.direct_user_mask, direct_user_mask: 0 }
    }
}

#[derive(Clone, PartialEq, Eq)]
struct AddrState {
    sgpr: [AddrProv; TRACKED_SGPR_COUNT],
    vgpr: [AddrProv; 256],
}

impl AddrState {
    fn entry(plan: &ProgramPlan) -> Self {
        let mut st = Self {
            sgpr: [AddrProv::default(); TRACKED_SGPR_COUNT],
            vgpr: [AddrProv::default(); 256],
        };
        let is_mesh = plan.mesh_output.is_some();
        let user_base = initial_user_sgpr_base(plan.stage, is_mesh);
        let user_limit = initial_user_sgpr_limit(is_mesh).min(MAX_USER_DATA_SGPR_LIMIT);
        let mut tgid_mask = 0u64;
        for &(reg, _) in &plan.compute_seed_wg_sgprs {
            tgid_mask |= AddrProv::bit(u32::from(reg));
        }
        for r in user_base..user_limit {
            if (tgid_mask & (1u64 << r)) == 0 {
                st.sgpr[r] = AddrProv::direct(r as u32);
            }
        }
        st
    }

    fn join_from(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (dst, &src) in self.sgpr.iter_mut().zip(other.sgpr.iter())
            .chain(self.vgpr.iter_mut().zip(other.vgpr.iter()))
        {
            let next = dst.join(src);
            if next != *dst {
                *dst = next;
                changed = true;
            }
        }
        changed
    }

    fn s(&self, src: u8) -> AddrProv {
        self.sgpr.get(usize::from(src)).copied().unwrap_or_default()
    }
    fn s_pair(&self, src: u8) -> (AddrProv, AddrProv) {
        (self.s(src), src.checked_add(1).map_or(AddrProv::default(), |hi| self.s(hi)))
    }
    fn v(&self, src: u16) -> AddrProv {
        if usize::from(src) < TRACKED_SGPR_COUNT {
            self.sgpr[usize::from(src)]
        } else if (256..512).contains(&src) {
            self.vgpr[usize::from(src - 256)]
        } else {
            AddrProv::default()
        }
    }
    fn set_s(&mut self, reg: u8, prov: AddrProv) {
        if reg <= MAX_TRACKED_SGPR {
            self.sgpr[usize::from(reg)] = prov;
        }
    }
    fn set_s_pair(&mut self, reg: u8, lo: AddrProv, hi: AddrProv) {
        self.set_s(reg, lo);
        if let Some(r_hi) = reg.checked_add(1) {
            self.set_s(r_hi, hi);
        }
    }
    fn set_v(&mut self, reg: u8, prov: AddrProv) {
        self.vgpr[usize::from(reg)] = prov;
    }
}

fn cbv_ref_user_sgpr(cbv: CbvRefSource) -> u32 {
    match cbv {
        CbvRefSource::RootDescriptor { user_sgpr }
        | CbvRefSource::Table { user_sgpr, .. }
        | CbvRefSource::RootConstants { user_sgpr } => user_sgpr,
    }
}

fn binding_source_user_sgpr(src: WgslBindingSource) -> Option<u32> {
    match src {
        WgslBindingSource::RootDescriptor { user_sgpr, .. }
        | WgslBindingSource::Table { user_sgpr, .. }
        | WgslBindingSource::RootConstants { user_sgpr } => Some(user_sgpr),
        WgslBindingSource::ResourceHeap { base_user_sgpr, .. } => Some(base_user_sgpr),
        WgslBindingSource::CbvIndexedResourceHeap(h)
        | WgslBindingSource::Cbv2IndexedResourceHeap { heap: h, .. } => Some(cbv_ref_user_sgpr(h.cbv)),
        WgslBindingSource::LaneIndexedResourceHeap(h)
        | WgslBindingSource::LaneIndexedResourceHeapWithCbvOffset { heap: h, .. } => {
            h.window_base.map(|wb| cbv_ref_user_sgpr(wb.cbv))
        }
        _ => None,
    }
}

fn emit_pair_mask(lo: AddrProv, hi: AddrProv, bvh_root: bool, out: &mut Vec<RtAddressSource>) {
    if lo.smem_user_mask != 0 {
        let mut bits = lo.smem_user_mask;
        while bits != 0 {
            let idx = bits.trailing_zeros();
            bits &= bits - 1;
            out.push(RtAddressSource::user_data(idx, bvh_root));
        }
        return;
    }
    if lo.direct_user_mask != 0 {
        let lo_dir = lo.direct_user_mask;
        if hi.direct_user_mask != 0 {
            // When a 64-bit root-SRV VA pair `s[k..k+1]` is split/shifted into a 40-bit 256 B
            // BVH descriptor base or 8 B node pointer via 32-bit ops (`(s[k] >> 8) | (s[k+1] << 24)`,
            // `v_alignbit_b32(s[k+1], s[k], 3)`, `v_alignbyte_b32(s[k+1], s[k], 1)`), `lo` carries
            // both `k` and `k+1` while `hi` carries `k+1`. Strip confirmed pair high halves `k+1`
            // so only the pair base `k` is emitted.
            let mut bits = lo_dir & !((lo_dir << 1) & hi.direct_user_mask);
            while bits != 0 {
                let idx = bits.trailing_zeros();
                bits &= bits - 1;
                out.push(RtAddressSource::user_data(idx, bvh_root));
            }
        } else {
            // When the 40-bit 256 B base fits entirely in word 0 (`(s[k] >> 8) | (s[k+1] << 24)`)
            // and word 1 is filled with a constant, `hi` has no direct mask; collapse each
            // adjacent pair `[k, k+1]` in `lo` to its base `k`.
            let mut bits = lo_dir;
            while bits != 0 {
                let idx = bits.trailing_zeros();
                bits &= !(1u64 << idx);
                if idx + 1 < 64 {
                    bits &= !(1u64 << (idx + 1));
                }
                out.push(RtAddressSource::user_data(idx, bvh_root));
            }
        }
        return;
    }
    let mut bits = hi.smem_user_mask;
    while bits != 0 {
        let idx = bits.trailing_zeros();
        bits &= bits - 1;
        out.push(RtAddressSource::user_data(idx, bvh_root));
    }
}

fn step_inst(
    inst_idx: usize,
    inst: &Rdna2Instruction,
    plan: &ProgramPlan,
    state: &mut AddrState,
    mut out: Option<&mut Vec<RtAddressSource>>,
) {
    if inst.truncated {
        return;
    }
    match &inst.detail {
        Rdna2Detail::Smem { op, sdata, sbase, .. } => {
            let Some(count) = smem_load_dword_count(*op) else { return; };
            let prov = if let Some(key) = plan.indirect_smem_cbv_keys.get(&inst_idx)
                && let Some(&src) = plan.cbv_sources.get(key)
                && let Some(user_sgpr) = binding_source_user_sgpr(src)
            {
                AddrProv::smem(user_sgpr)
            } else if plan.rodata_smem_const_loads.contains_key(&inst_idx)
                || plan.rodata_smem_pool_loads.contains_key(&inst_idx)
            {
                AddrProv::default()
            } else if let Some(base_reg) = checked_descriptor_sgpr(*sbase, 2) {
                state.s(base_reg).deref_as_smem()
            } else {
                AddrProv::default()
            };
            for k in 0..count {
                if let Some(r) = sdata.checked_add(k) {
                    state.set_s(r, prov);
                }
            }
        }
        Rdna2Detail::Sop1 { op, sdst, ssrc0, .. } => match *op {
            0x03 | 0x09 => state.set_s(*sdst, state.s(*ssrc0)),
            0x04 | 0x0A => {
                let (lo, hi) = state.s_pair(*ssrc0);
                state.set_s_pair(*sdst, lo, hi);
            }
            0x05 => state.set_s(*sdst, state.s(*sdst).join(state.s(*ssrc0))),
            0x06 => {
                let (dlo, dhi) = state.s_pair(*sdst);
                let (slo, shi) = state.s_pair(*ssrc0);
                state.set_s_pair(*sdst, dlo.join(slo), dhi.join(shi));
            }
            // `s_bitset{0,1}_b{32,64}` update one bit in place (preserving address provenance);
            // `s_setpc_b64`/`s_rfe_b64` do not write an SGPR.
            0x1B..=0x1E | 0x20 | 0x22 => {}
            _ if matches!(*op, 0x08 | 0x0C | 0x1F | 0x21 | 0x24..=0x2B | 0x2D | 0x2F | 0x31 | 0x37..=0x3B) => {
                state.set_s_pair(*sdst, AddrProv::default(), AddrProv::default());
            }
            _ => state.set_s(*sdst, AddrProv::default()),
        },
        Rdna2Detail::Sopk { op, sdst, .. } => match *op {
            0x02 | 0x0F | 0x01 | 0x03..=0x0E | 0x12 | 0x13 | 0x15 | 0x17..=0x1A => {}
            0x16 => state.set_s_pair(*sdst, AddrProv::default(), AddrProv::default()),
            _ => state.set_s(*sdst, AddrProv::default()),
        },
        Rdna2Detail::Sop2 { op, sdst, ssrc0, ssrc1, .. } => match *op {
            0x00..=0x05 | 0x0E | 0x10 | 0x12 | 0x14 | 0x16 | 0x2E..=0x34 | 0x36..=0x38 => {
                state.set_s(*sdst, state.s(*ssrc0).combine_alu(state.s(*ssrc1)));
            }
            // 32-bit shifts (`s_lshl_b32`, `s_lshr_b32`, `s_ashr_i32`) and bitfield extracts
            // (`s_bfe_u32`, `s_bfe_i32`): `ssrc0` carries the address bits, `ssrc1` is control.
            0x1E | 0x20 | 0x22 | 0x27 | 0x28 => state.set_s(*sdst, state.s(*ssrc0)),
            0x0A => state.set_s(*sdst, state.s(*ssrc0).join(state.s(*ssrc1))),
            0x0B | 0x0F | 0x11 | 0x13 | 0x15 | 0x17 => {
                let (a_lo, a_hi) = state.s_pair(*ssrc0);
                let (b_lo, b_hi) = state.s_pair(*ssrc1);
                if *op == 0x0B {
                    state.set_s_pair(*sdst, a_lo.join(b_lo), a_hi.join(b_hi));
                } else {
                    state.set_s_pair(*sdst, a_lo.combine_alu(b_lo), a_hi.combine_alu(b_hi));
                }
            }
            // 64-bit shifts (`s_lshl_b64`, `s_lshr_b64`, `s_ashr_i64`) and bitfield extracts
            // (`s_bfe_u64`, `s_bfe_i64`).
            0x1F | 0x21 | 0x23 | 0x29 | 0x2A => {
                let (lo, hi) = state.s_pair(*ssrc0);
                state.set_s_pair(*sdst, lo, hi);
            }
            0x19 | 0x1B | 0x1D | 0x25 => {
                state.set_s_pair(*sdst, AddrProv::default(), AddrProv::default());
            }
            _ => state.set_s(*sdst, AddrProv::default()),
        },
        Rdna2Detail::Vop1 { op, vdst, src0, .. } => match *op {
            0x01 => state.set_v(*vdst, state.v(*src0)),
            0x02 => state.set_s(*vdst & 0x7F, state.v(*src0)),
            _ => state.set_v(*vdst, AddrProv::default()),
        },
        Rdna2Detail::Vop2 { op, vdst, src0, vsrc1, .. } => match *op {
            0x00 | 0x01 => state.set_v(*vdst, state.v(*src0).join(state.vgpr[usize::from(*vsrc1)])),
            0x16 | 0x18 | 0x1A => state.set_v(*vdst, state.vgpr[usize::from(*vsrc1)]),
            0x1B..=0x1D | 0x25..=0x2A => {
                state.set_v(*vdst, state.v(*src0).combine_alu(state.vgpr[usize::from(*vsrc1)]));
            }
            _ => state.set_v(*vdst, AddrProv::default()),
        },
        Rdna2Detail::Vop3 { op, vdst, src0, src1, src2, .. } => match *op {
            0x181 => state.set_v(*vdst, state.v(*src0)),
            0x182 | 0x360 => state.set_s(*vdst & 0x7F, state.v(*src0)),
            0x361 => state.set_v(*vdst, state.vgpr[usize::from(*vdst)].join(state.v(*src0))),
            0x100 | 0x101 => state.set_v(*vdst, state.v(*src0).join(state.v(*src1))),
            0x116 | 0x118 | 0x11A => state.set_v(*vdst, state.v(*src1)),
            0x11B..=0x11D | 0x125..=0x12A | 0x30F | 0x310 | 0x319 => {
                state.set_v(*vdst, state.v(*src0).combine_alu(state.v(*src1)));
            }
            // `v_bfe_{u,i}32`: `src0` is the value, `src1`/`src2` are bit offset and width.
            0x148 | 0x149 => state.set_v(*vdst, state.v(*src0)),
            // `v_bfi_b32`: merges `src1` and `src2` under bitmask `src0`.
            0x14A => state.set_v(*vdst, state.v(*src1).combine_alu(state.v(*src2))),
            // `v_alignbit_b32` / `v_alignbyte_b32`: `((src0 << 32) | src1) >> shift` (e.g.
            // 64-bit TLAS VA `>> 3` into node pointer or `>> 8` into 256 B descriptor base).
            0x14E | 0x14F => state.set_v(*vdst, state.v(*src1).combine_alu(state.v(*src0))),
            0x178 | 0x345 | 0x36D | 0x370..=0x372 => {
                state.set_v(
                    *vdst,
                    state.v(*src0).combine_alu(state.v(*src1)).combine_alu(state.v(*src2)),
                );
            }
            0x346 | 0x36E | 0x36F => state.set_v(*vdst, state.v(*src0).combine_alu(state.v(*src2))),
            0x347 => state.set_v(*vdst, state.v(*src0).combine_alu(state.v(*src1))),
            0x2FF..=0x301 => {
                let lo = state.v(*src1);
                let hi = src1.checked_add(1).map_or(AddrProv::default(), |r| state.v(r));
                state.set_v(*vdst, lo);
                if let Some(d_hi) = checked_vgpr_reg(*vdst, 1) {
                    state.set_v(d_hi, hi);
                }
            }
            _ if *op > 0xFF => state.set_v(*vdst, AddrProv::default()),
            _ => {}
        },
        Rdna2Detail::Mimg { op, a16, nsize, vaddr, nsa_vaddrs, vdata, srsrc, .. } => {
            if mimg_bvh_addr_vgpr_count(*op, *a16).is_some() {
                if let Some(out_vec) = out.as_deref_mut() {
                    if let Some(r) = checked_descriptor_sgpr(*srsrc, 4) {
                        let (lo, hi) = state.s_pair(r);
                        emit_pair_mask(lo, hi, true, out_vec);
                    }
                    if *op == 0xE7
                        && let Some(n_lo) = mimg_addr_vgpr(*vaddr, *nsize, nsa_vaddrs, 0)
                    {
                        let lo = state.vgpr[usize::from(n_lo)];
                        let hi = mimg_addr_vgpr(*vaddr, *nsize, nsa_vaddrs, 1)
                            .map_or(AddrProv::default(), |r| state.vgpr[usize::from(r)]);
                        emit_pair_mask(lo, hi, true, out_vec);
                    }
                }
                for d in 0..4u8 {
                    if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                        state.set_v(reg, AddrProv::default());
                    }
                }
            }
        }
        Rdna2Detail::Flat { seg, op, lds, addr, saddr, vdst, .. } if !*lds && matches!(*seg, 0 | 2) => {
            if let Some(out_vec) = out.as_deref_mut() {
                if *seg == 2 && !crate::rdna2::is_flat_saddr_off(*saddr) {
                    let (lo, hi) = state.s_pair(*saddr);
                    emit_pair_mask(lo, hi, false, out_vec);
                } else {
                    let lo = state.vgpr[usize::from(*addr)];
                    let hi = checked_vgpr_reg(*addr, 1)
                        .map_or(AddrProv::default(), |r| state.vgpr[usize::from(r)]);
                    emit_pair_mask(lo, hi, false, out_vec);
                }
            }
            let dst_cnt: u8 = match *op { 0x08..=0x0C => 1, 0x0D => 2, 0x0F => 3, 0x0E => 4, _ => 0 };
            for d in 0..dst_cnt {
                if let Some(reg) = checked_vgpr_reg(*vdst, d) {
                    state.set_v(reg, AddrProv::default());
                }
            }
        }
        Rdna2Detail::Mubuf { vdata, .. } | Rdna2Detail::Mtbuf { vdata, .. } => {
            state.set_v(*vdata, AddrProv::default());
        }
        Rdna2Detail::Vop3P { vdst, .. } | Rdna2Detail::Vintrp { vdst, .. } | Rdna2Detail::Ds { vdst, .. } => {
            state.set_v(*vdst, AddrProv::default());
        }
        Rdna2Detail::Flat { .. }
        | Rdna2Detail::Vopc { .. }
        | Rdna2Detail::Sopc { .. }
        | Rdna2Detail::Sopp { .. }
        | Rdna2Detail::Exp { .. }
        | Rdna2Detail::Unknown { .. } => {}
    }
}

/// Collect deduplicated RT arena [`RtAddressSource`] records for an active RDNA2 program.
pub(super) fn collect_rt_address_sources(
    active: &[Rdna2Instruction],
    cfg: &ControlFlowGraph,
    plan: &ProgramPlan,
) -> Vec<RtAddressSource> {
    if !plan.rt_arena || active.is_empty() {
        return Vec::new();
    }
    let Some(entry) = cfg.entry() else { return Vec::new(); };

    let num_blocks = cfg.blocks.len();
    let mut block_in: Vec<Option<AddrState>> = vec![None; num_blocks];
    let mut visits: Vec<u8> = vec![0; num_blocks];
    let mut worklist: BTreeSet<BlockId> = BTreeSet::new();
    block_in[entry] = Some(AddrState::entry(plan));
    worklist.insert(entry);

    while let Some(bid) = worklist.pop_first() {
        let Some(block) = cfg.blocks.get(bid).filter(|b| !b.synthetic_exit) else { continue; };
        let Some(mut cur) = block_in[bid].clone() else { continue; };
        visits[bid] = visits[bid].saturating_add(1);
        for inst_idx in block.instr_range.clone() {
            if let Some(inst) = active.get(inst_idx) {
                step_inst(inst_idx, inst, plan, &mut cur, None);
            }
        }
        for succ in block.terminator.successors() {
            let Some(slot) = block_in.get_mut(succ) else { continue; };
            let changed = match slot {
                Some(existing) => existing.join_from(&cur),
                None => { *slot = Some(cur.clone()); true }
            };
            if changed && visits.get(succ).copied().unwrap_or(MAX_BLOCK_VISITS) < MAX_BLOCK_VISITS {
                worklist.insert(succ);
            }
        }
    }

    let mut out = Vec::new();
    for (bid, block) in cfg.blocks.iter().enumerate() {
        if block.synthetic_exit || block.instr_range.is_empty() {
            continue;
        }
        let Some(mut cur) = block_in[bid].clone() else { continue; };
        for inst_idx in block.instr_range.clone() {
            if let Some(inst) = active.get(inst_idx) {
                step_inst(inst_idx, inst, plan, &mut cur, Some(&mut out));
            }
        }
    }
    dedup_and_sort_address_sources(&mut out);
    out
}
