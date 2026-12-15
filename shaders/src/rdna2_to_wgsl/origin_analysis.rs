//! CFG-based SGPR/VGPR origin analysis for RDNA2 descriptor and CBV provenance.

use std::collections::{BTreeMap, BTreeSet};

use crate::convert::ShaderStage;
use crate::rdna2::{
    Rdna2Detail, Rdna2Instruction, mimg_bvh_addr_vgpr_count, sop2_src_pair_widths,
    sopc_src_pair_widths, vop3_is_interp_f16,
};
use crate::rdna2_cfg::{BlockId, BranchKind, ControlFlowGraph, Terminator};

use super::isa_helpers::{
    CbvKey, checked_descriptor_sgpr, smem_load_dword_count, vop3p_is_ternary, vopc_sdwab_sdst,
};
use super::origin_analysis_cbv2::Cbv2Pool;
use super::origin_lattice::*;
use super::types::WgslBindingSource;
use super::unresolved_reason::UnresolvedReason;

#[path = "origin_analysis_guard.rs"]
mod origin_analysis_guard;
use origin_analysis_guard::{GuardFacts, inst_preserves_scc};
pub(in crate::rdna2_to_wgsl) use origin_analysis_guard::{
    GuardFacts as BlockGuardFacts, detect_block_guards, inst_written_sgpr_mask,
};

#[path = "origin_analysis_lane.rs"]
mod origin_analysis_lane;
use origin_analysis_lane::{LaneAuxState, WritelaneSpillMap, collect_writelane_spill_map};

#[path = "origin_dispatch_choice.rs"]
mod origin_dispatch_choice;
use origin_dispatch_choice::{
    ChoicePool, ChoiceSidecarState, GuardBranchSnapshot, MultiArmChoiceCache, build_edge_state,
    detect_merged_block_guards, edge_exec_zero, join_guard_snapshot, join_origin_state_canonical,
    recover_canonical_cselect_post_step, step_exec_zero, try_resolve_consumer_choice,
};

#[path = "origin_step_helpers.rs"]
mod origin_step_helpers;
use origin_step_helpers::{CbvByteOffsetState, CbvMaskedByteOffset};

#[path = "origin_step_smem_buf.rs"]
mod origin_step_smem_buf;
#[path = "origin_step_smem_collect.rs"]
mod origin_step_smem_collect;
#[path = "origin_step_smem_load.rs"]
mod origin_step_smem_load;
#[path = "origin_step_sop1_sopk.rs"]
mod origin_step_sop1_sopk;
#[path = "origin_step_sop2_pair.rs"]
mod origin_step_sop2_pair;
#[path = "origin_step_sop2_u32.rs"]
mod origin_step_sop2_u32;
#[path = "origin_step_valu.rs"]
mod origin_step_valu;
#[path = "origin_step_vmem.rs"]
mod origin_step_vmem;

#[cfg(test)]
#[path = "origin_analysis_tests.rs"]
mod cbv_byte_stride_tests;

#[allow(clippy::too_many_arguments)]
fn step_origin_state(
    shader_bytes: &[u8],
    state: &mut OriginState,
    aux: &mut LaneAuxState,
    cbv_byte_off: &mut CbvByteOffsetState,
    cbv2_pool: &mut Cbv2Pool,
    spill_map: &WritelaneSpillMap,
    inst_idx: usize,
    inst: &Rdna2Instruction,
    stage: ShaderStage,
    is_wave32: bool,
    collector: Option<&mut AnalysisCollector>,
) {
    if inst.truncated {
        aux.scc_const = None;
        return;
    }
    let incoming_scc_const = aux.scc_const;
    if !inst_preserves_scc(inst) {
        aux.scc_const = None;
    }
    match &inst.detail {
        Rdna2Detail::Sopc { .. } | Rdna2Detail::Sop1 { .. } | Rdna2Detail::Sopk { .. } => {
            origin_step_sop1_sopk::step_sopc_sop1_sopk(
                state,
                aux,
                cbv_byte_off,
                cbv2_pool,
                inst_idx,
                inst,
                stage,
                collector,
                incoming_scc_const,
            );
        }
        Rdna2Detail::Sop2 { .. } => {
            origin_step_sop2_pair::step_sop2(
                state,
                aux,
                cbv_byte_off,
                cbv2_pool,
                inst_idx,
                inst,
                collector,
            );
        }
        Rdna2Detail::Smem { .. } => {
            origin_step_smem_buf::step_smem(
                shader_bytes,
                state,
                aux,
                cbv_byte_off,
                cbv2_pool,
                inst_idx,
                inst,
                collector,
            );
        }
        Rdna2Detail::Vop1 { .. }
        | Rdna2Detail::Vopc { .. }
        | Rdna2Detail::Vop2 { .. }
        | Rdna2Detail::Vop3 { .. }
        | Rdna2Detail::Vop3P { .. } => {
            origin_step_valu::step_valu(
                state,
                aux,
                cbv_byte_off,
                spill_map,
                inst_idx,
                inst,
                is_wave32,
                collector,
            );
        }
        Rdna2Detail::Mimg { .. }
        | Rdna2Detail::Mubuf { .. }
        | Rdna2Detail::Mtbuf { .. }
        | Rdna2Detail::Flat { .. }
        | Rdna2Detail::Vintrp { .. }
        | Rdna2Detail::Ds { .. } => {
            origin_step_vmem::step_vmem(
                shader_bytes,
                state,
                aux,
                cbv2_pool,
                spill_map,
                inst_idx,
                inst,
                stage,
                collector,
            );
        }
        Rdna2Detail::Sopp { .. } | Rdna2Detail::Exp { .. } | Rdna2Detail::Unknown { .. } => {}
    }
}

pub(super) fn mark_untainted_def_and_parents(
    start_def: usize,
    force_start: bool,
    def_parents: &BTreeMap<usize, usize>,
    def_aliases: &BTreeMap<usize, BTreeSet<usize>>,
    divergent_def_aliases: Option<&BTreeMap<usize, BTreeSet<usize>>>,
    tainted_defs: &BTreeSet<usize>,
    vsharp_fetch_insts: &mut BTreeSet<usize>,
) {
    // Fast path: when `start_def` has no aliases or parent chain, skip BTreeSet/Vec allocations.
    if !def_aliases.contains_key(&start_def)
        && divergent_def_aliases.is_none_or(|m| !m.contains_key(&start_def))
        && !def_parents.contains_key(&start_def)
    {
        if force_start || !tainted_defs.contains(&start_def) {
            vsharp_fetch_insts.insert(start_def);
        }
        return;
    }
    let mut visited: BTreeSet<usize> = BTreeSet::new();
    let mut stack: Vec<(usize, bool)> = vec![(start_def, force_start)];
    while let Some((cur, forced)) = stack.pop() {
        if visited.len() >= 128 || !visited.insert(cur) {
            continue;
        }
        let suppressed = forced || !tainted_defs.contains(&cur);
        if suppressed {
            vsharp_fetch_insts.insert(cur);
        }
        if let Some(aliases) = def_aliases.get(&cur) {
            for &alias in aliases {
                if !visited.contains(&alias) {
                    stack.push((alias, forced));
                }
            }
        }
        if let Some(div_aliases) = divergent_def_aliases.and_then(|m| m.get(&cur)) {
            for &alias in div_aliases {
                if !visited.contains(&alias) {
                    stack.push((alias, false));
                }
            }
        }
        if suppressed
            && let Some(&parent) = def_parents.get(&cur)
            && !visited.contains(&parent)
        {
            stack.push((parent, false));
        }
    }
}

/// Upper SGPR bound (exclusive) tracked for console initial user-data SGPRs.
/// Mesh stages begin at `s16` (`kMeshUserDataBase = 16`) and can carry up to 32 user-data dwords
/// (`s16..s47`, including SM 6.6 trailing implicit heap SGPRs when root signatures exceed 16 dwords).
pub(super) const MAX_USER_DATA_SGPR_LIMIT: usize = 48;

/// Exclusive upper SGPR index for initial user-data seeding (`s48` for mesh `s16..s47`,
/// `s32` for graphics `s8..s31` and compute `s4..s31`).
#[inline]
pub(super) const fn initial_user_sgpr_limit(is_mesh: bool) -> usize {
    if is_mesh {
        MAX_USER_DATA_SGPR_LIMIT
    } else {
        32
    }
}

/// First SGPR holding console root-argument user data for the given stage.
///
/// Matches `runtime/gpu/stage_reflection.h`:
/// - Mesh stages (lowered to compute): `s16` (`kMeshUserDataBase = 16`, `s8..s15` are NGG/mesh sys).
/// - Regular compute stages: `s4`.
/// - Graphics stages (vertex / fragment): `s8`.
#[inline]
pub(super) const fn initial_user_sgpr_base(stage: ShaderStage, is_mesh: bool) -> usize {
    if is_mesh {
        16
    } else if matches!(stage, ShaderStage::Compute) {
        4
    } else {
        8
    }
}

/// Identify SGPRs in `user_base..user_limit` that are NOT live-on-entry (either never read as
/// scalar/pointer user-data inputs, or unconditionally written before any read along every CFG
/// path from entry). Seeding those registers as `Unwritten` instead of `UserTable` prevents
/// scratch SGPRs (e.g. `s12`/`s14`/`s16`/`s19`/`s32+`) and guarded CFG joins from clobbering
/// proven descriptor origins.
pub(super) fn compute_unreferenced_initial_user_sgprs(
    active: &[Rdna2Instruction],
    cfg: &ControlFlowGraph,
    stage: ShaderStage,
    is_mesh: bool,
    is_wave32: bool,
) -> [bool; MAX_USER_DATA_SGPR_LIMIT] {
    let user_base = initial_user_sgpr_base(stage, is_mesh);
    let user_limit = initial_user_sgpr_limit(is_mesh);
    let Some(entry) = cfg.entry() else {
        return [false; MAX_USER_DATA_SGPR_LIMIT];
    };

    #[inline]
    fn bit_u16(reg: u16, limit: usize) -> u64 {
        if usize::from(reg) < limit {
            1u64 << reg
        } else {
            0
        }
    }
    #[inline]
    fn pair_bits_u16(reg: u16, limit: usize) -> u64 {
        let mut mask = bit_u16(reg, limit);
        if let Some(hi) = reg.checked_add(1) {
            mask |= bit_u16(hi, limit);
        }
        mask
    }
    #[inline]
    fn bit_u8(reg: u8, limit: usize) -> u64 {
        if usize::from(reg) < limit {
            1u64 << reg
        } else {
            0
        }
    }
    #[inline]
    fn range_bits_u8(base: u8, count: u8, limit: usize) -> u64 {
        let mut mask = 0u64;
        for k in 0..count {
            if let Some(r) = base.checked_add(k) {
                mask |= bit_u8(r, limit);
            }
        }
        mask
    }

    // Track non-SMEM scalar writes across the program to recognize in-place synthesized root V#s
    // at `s[r..r+3]` where words 2/3 are filled via SALU while words 0/1 come from initial user SGPRs.
    let mut non_smem_written_mask = 0u64;
    for inst in active {
        if inst.truncated {
            continue;
        }
        match &inst.detail {
            Rdna2Detail::Sop1 { op, sdst, .. } if !matches!(*op, 0x20 | 0x22) => {
                non_smem_written_mask |= if sop1_writes_pair(*op) {
                    range_bits_u8(*sdst, 2, user_limit)
                } else {
                    bit_u8(*sdst, user_limit)
                };
            }
            Rdna2Detail::Sopk { op, sdst, .. }
                if !matches!(*op, 0x01 | 0x03..=0x0E | 0x12 | 0x13 | 0x15 | 0x17..=0x1A) =>
            {
                non_smem_written_mask |= if *op == 0x16 {
                    range_bits_u8(*sdst, 2, user_limit)
                } else {
                    bit_u8(*sdst, user_limit)
                };
            }
            Rdna2Detail::Sop2 { op, sdst, .. } => {
                let (p0, _) = sop2_src_pair_widths(*op);
                non_smem_written_mask |= if p0 || *op == 0x25 {
                    range_bits_u8(*sdst, 2, user_limit)
                } else {
                    bit_u8(*sdst, user_limit)
                };
            }
            Rdna2Detail::Vop1 { op, vdst, .. } if *op == 0x02 => {
                non_smem_written_mask |= bit_u8(*vdst & 0x7F, user_limit);
            }
            Rdna2Detail::Vop3 { op, vdst, .. } if matches!(*op, 0x182 | 0x360) => {
                non_smem_written_mask |= bit_u8(*vdst & 0x7F, user_limit);
            }
            _ => {}
        }
    }

    let inst_reads_writes = |inst: &Rdna2Instruction| -> (u64, u64) {
        if inst.truncated {
            return (0, 0);
        }
        let mut reads = 0u64;
        let mut writes = 0u64;
        match &inst.detail {
            Rdna2Detail::Sopc {
                op, ssrc0, ssrc1, ..
            } => {
                let (p0, p1) = sopc_src_pair_widths(*op);
                reads |= if p0 {
                    pair_bits_u16(u16::from(*ssrc0), user_limit)
                } else {
                    bit_u16(u16::from(*ssrc0), user_limit)
                };
                reads |= if p1 {
                    pair_bits_u16(u16::from(*ssrc1), user_limit)
                } else {
                    bit_u16(u16::from(*ssrc1), user_limit)
                };
            }
            Rdna2Detail::Sop1 {
                op, sdst, ssrc0, ..
            } => {
                if matches!(*op, 0x2E | 0x2F | 0x49) {
                    // s_movrels_b32/b64 and s_movrelsd_2_b32 read `s[ssrc0 + m0]` indirectly; treat
                    // all user SGPRs from `ssrc0..user_limit` as live-on-entry so they stay seeded.
                    for r in usize::from(*ssrc0)..user_limit {
                        reads |= 1u64 << r;
                    }
                } else {
                    reads |= if sop1_reads_pair(*op) {
                        pair_bits_u16(u16::from(*ssrc0), user_limit)
                    } else {
                        bit_u16(u16::from(*ssrc0), user_limit)
                    };
                }
                if matches!(*op, 0x05 | 0x1B | 0x1D) {
                    reads |= bit_u16(u16::from(*sdst), user_limit);
                } else if matches!(*op, 0x06 | 0x1C | 0x1E) {
                    reads |= pair_bits_u16(u16::from(*sdst), user_limit);
                }
                if !matches!(*op, 0x20 | 0x22 | 0x30 | 0x31 | 0x49) {
                    writes |= if sop1_writes_pair(*op) {
                        range_bits_u8(*sdst, 2, user_limit)
                    } else {
                        bit_u8(*sdst, user_limit)
                    };
                }
            }
            Rdna2Detail::Sopk { op, sdst, .. } => {
                if matches!(*op, 0x02..=0x10 | 0x12) {
                    reads |= bit_u16(u16::from(*sdst), user_limit);
                }
                if !matches!(*op, 0x01 | 0x03..=0x0E | 0x12 | 0x13 | 0x15 | 0x17..=0x1A) {
                    writes |= if *op == 0x16 {
                        range_bits_u8(*sdst, 2, user_limit)
                    } else {
                        bit_u8(*sdst, user_limit)
                    };
                }
            }
            Rdna2Detail::Sop2 {
                op,
                sdst,
                ssrc0,
                ssrc1,
                ..
            } => {
                let (p0, p1) = sop2_src_pair_widths(*op);
                reads |= if p0 {
                    pair_bits_u16(u16::from(*ssrc0), user_limit)
                } else {
                    bit_u16(u16::from(*ssrc0), user_limit)
                };
                reads |= if p1 {
                    pair_bits_u16(u16::from(*ssrc1), user_limit)
                } else {
                    bit_u16(u16::from(*ssrc1), user_limit)
                };
                writes |= if p0 || *op == 0x25 {
                    range_bits_u8(*sdst, 2, user_limit)
                } else {
                    bit_u8(*sdst, user_limit)
                };
            }
            Rdna2Detail::Smem {
                op,
                sdata,
                sbase,
                soffset,
                ..
            } => {
                let base_count: u8 = if matches!(*op, 0x08..=0x0C | 0x18..=0x1B) {
                    4
                } else {
                    2
                };
                if let Some(sgpr) = checked_descriptor_sgpr(*sbase, 2) {
                    reads |= range_bits_u8(sgpr, base_count, user_limit);
                }
                if *soffset != 0x7D {
                    reads |= bit_u16(u16::from(*soffset), user_limit);
                }
                if let Some(count) = smem_load_dword_count(*op) {
                    writes |= range_bits_u8(*sdata, count, user_limit);
                } else {
                    let store_count: u8 = match *op {
                        0x10 | 0x18 => 1,
                        0x11 | 0x19 => 2,
                        0x12 | 0x1A => 4,
                        0x13 | 0x1B => 8,
                        _ => 0,
                    };
                    if store_count > 0 {
                        reads |= range_bits_u8(*sdata, store_count, user_limit);
                    }
                }
            }
            Rdna2Detail::Vop1 { op, vdst, src0, .. } => {
                reads |= bit_u16(*src0, user_limit);
                if *op == 0x02 {
                    writes |= bit_u8(*vdst & 0x7F, user_limit);
                }
            }
            Rdna2Detail::Vopc {
                op, src0, literal, ..
            } => {
                reads |= bit_u16(*src0, user_limit);
                if let Some(sd) = vopc_sdwab_sdst(*op, *src0, *literal) {
                    if !is_wave32 && sd % 2 == 0 {
                        writes |= pair_bits_u16(u16::from(sd), user_limit);
                    } else {
                        writes |= bit_u8(sd, user_limit);
                    }
                }
            }
            Rdna2Detail::Vop2 { src0, .. } => {
                reads |= bit_u16(*src0, user_limit);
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
                if !vop3_is_interp_f16(*op) {
                    reads |= bit_u16(*src0, user_limit);
                }
                if !(0x180..=0x1FF).contains(op) {
                    if matches!(*op, 0x280 | 0x2FF..=0x301) {
                        reads |= pair_bits_u16(*src1, user_limit);
                    } else {
                        reads |= bit_u16(*src1, user_limit);
                    }
                }
                if *op == 0x280 {
                    reads |= pair_bits_u16(*src0, user_limit);
                }
                if *op != 0x342
                    && matches!(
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
                    )
                {
                    reads |= bit_u16(*src2, user_limit);
                }
                if let Some(sd) = sdst {
                    let sd7 = *sd & 0x7F;
                    writes |= if !is_wave32 && sd7 % 2 == 0 {
                        range_bits_u8(sd7, 2, user_limit)
                    } else {
                        bit_u8(sd7, user_limit)
                    };
                }
                if *op <= 0xFF && (*op & 0x10) == 0 {
                    let sd = *vdst & 0x7F;
                    writes |= if !is_wave32 && sd % 2 == 0 {
                        range_bits_u8(sd, 2, user_limit)
                    } else {
                        bit_u8(sd, user_limit)
                    };
                } else if matches!(*op, 0x182 | 0x360) {
                    writes |= bit_u8(*vdst & 0x7F, user_limit);
                }
            }
            Rdna2Detail::Vop3P {
                op,
                src0,
                src1,
                src2,
                ..
            } => {
                reads |= bit_u16(*src0, user_limit) | bit_u16(*src1, user_limit);
                if vop3p_is_ternary(*op) {
                    reads |= bit_u16(*src2, user_limit);
                }
            }
            Rdna2Detail::Flat { saddr, .. } => {
                reads |= pair_bits_u16(u16::from(*saddr), user_limit);
            }
            Rdna2Detail::Mubuf { srsrc, soffset, .. }
            | Rdna2Detail::Mtbuf { srsrc, soffset, .. } => {
                reads |= bit_u16(u16::from(*soffset), user_limit);
                // If a MUBUF/MTBUF consumes an in-place synthesized root V# at s[r..r+3] whose
                // words 2/3 were written by non-SMEM scalar ops, treat `s[r..r+1]` as read here
                // so they stay live-on-entry unless overwritten beforehand.
                if let Some(r) = checked_descriptor_sgpr(*srsrc, 4)
                    && (r as usize) + 3 < user_limit
                    && (non_smem_written_mask & range_bits_u8(r + 2, 2, user_limit)) != 0
                {
                    reads |= range_bits_u8(r, 2, user_limit);
                }
            }
            Rdna2Detail::Mimg { op, a16, srsrc, .. } => {
                if mimg_bvh_addr_vgpr_count(*op, *a16).is_some()
                    && let Some(r) = checked_descriptor_sgpr(*srsrc, 4)
                {
                    reads |= range_bits_u8(r, 4, user_limit);
                }
            }
            Rdna2Detail::Vintrp { .. }
            | Rdna2Detail::Ds { .. }
            | Rdna2Detail::Sopp { .. }
            | Rdna2Detail::Exp { .. }
            | Rdna2Detail::Unknown { .. } => {}
        }
        (reads, writes)
    };

    let num_blocks = cfg.blocks.len();
    let mut block_gen = vec![0u64; num_blocks];
    let mut block_kill = vec![0u64; num_blocks];
    for (bid, block) in cfg.blocks.iter().enumerate() {
        if block.synthetic_exit {
            continue;
        }
        let mut use_mask = 0u64;
        let mut kill = 0u64;
        for inst_idx in block.instr_range.clone() {
            if let Some(inst) = active.get(inst_idx) {
                let (reads, writes) = inst_reads_writes(inst);
                use_mask |= reads & !kill;
                kill |= writes;
            }
        }
        block_gen[bid] = use_mask;
        block_kill[bid] = kill;
    }

    // Standard backward dataflow fixpoint: `live_in[b] = gen[b] | (union(live_in[succ]) & !kill[b])`.
    // Monotonic on a 48-bit lattice, so guaranteed to converge in at most 48 * num_blocks steps.
    let mut live_in = block_gen.clone();
    loop {
        let mut changed = false;
        for bid in (0..num_blocks).rev() {
            let block = &cfg.blocks[bid];
            if block.synthetic_exit {
                continue;
            }
            let mut live_out = 0u64;
            for succ in block.terminator.successors() {
                if let Some(&succ_in) = live_in.get(succ) {
                    live_out |= succ_in;
                }
            }
            let next_in = block_gen[bid] | (live_out & !block_kill[bid]);
            if next_in != live_in[bid] {
                live_in[bid] = next_in;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let live_at_entry = live_in[entry];
    let mut unreferenced = [false; MAX_USER_DATA_SGPR_LIMIT];
    for (sgpr, slot) in unreferenced
        .iter_mut()
        .enumerate()
        .take(user_limit)
        .skip(user_base)
    {
        *slot = (live_at_entry & (1u64 << sgpr)) == 0;
    }
    unreferenced
}

/// Seeds the exact `root_const(user_sgpr) + 0` offset of every live-on-entry user SGPR, so
/// `s_buffer_load_dword` soffsets copied or offset from it can resolve as
/// `index_offset { stride: 1 }` (#2419). Writes clear it through the step functions; programs
/// with SGPR writes no step can attribute to a register (relative `s_movreld*` /
/// `s_movrelsd_2_b32` destinations, undecoded instructions) get no seed.
fn seed_exact_user_sgpr_offsets(
    cbv_off: &mut CbvByteOffsetState,
    entry_state: &OriginState,
    active: &[Rdna2Instruction],
) {
    if active.iter().any(|inst| {
        matches!(
            inst.detail,
            Rdna2Detail::Sop1 {
                op: 0x30 | 0x31 | 0x49,
                ..
            } | Rdna2Detail::Unknown { .. }
        )
    }) {
        return;
    }
    for reg in 0..=MAX_TRACKED_SGPR {
        if let SgprOrigin::UserTable {
                user_sgpr,
                byte_offset: 0,
            } = entry_state.sgpr_origin(reg)
            && user_sgpr == u32::from(reg)
        {
            cbv_off.set_exact(
                reg,
                Some(CbvMaskedByteOffset {
                    user_sgpr,
                    byte_offset: 0,
                }),
            );
        }
    }
}

/// Detect descriptor-table V#/T#/S# indirections (`s_load_dword*`) and track console user-data
/// SGPR provenance (`s8+` graphics, `s4+` compute, `s16+` mesh) across CFG basic blocks, SALU
/// address derivation, 2-level nested table pointers, VGPR lane/uniform spills, hardware VB-table
/// (`s[0:1]`), SM 6.6 dynamic descriptor heaps, and inline static-sampler S# origins
/// for `<pack>.reflect.json` (S31 / #662, S34 / #733, S40 / #890, S41 / #917).
pub(super) fn analyze_vsharp_indirections(
    shader_bytes: &[u8],
    active: &[Rdna2Instruction],
    stage: ShaderStage,
    is_mesh: bool,
) -> DescriptorAnalysis {
    analyze_vsharp_indirections_with_excluded_user_sgprs(shader_bytes, active, stage, is_mesh, 0)
}

pub(super) fn analyze_vsharp_indirections_with_excluded_user_sgprs(
    shader_bytes: &[u8],
    active: &[Rdna2Instruction],
    stage: ShaderStage,
    is_mesh: bool,
    excluded_user_sgpr_mask: u32,
) -> DescriptorAnalysis {
    if active.is_empty() {
        return DescriptorAnalysis::default();
    }

    let is_wave32 = detect_wave32_program(active);
    let spill_map = collect_writelane_spill_map(active);
    let cfg = ControlFlowGraph::from_instructions(active);
    let unreferenced_user_sgprs =
        compute_unreferenced_initial_user_sgprs(active, &cfg, stage, is_mesh, is_wave32);
    let num_blocks = cfg.blocks.len();
    let mut pred_counts: Vec<usize> = vec![0; num_blocks];
    for block in &cfg.blocks {
        if block.synthetic_exit {
            continue;
        }
        for succ in block.terminator.successors() {
            if let Some(c) = pred_counts.get_mut(succ) {
                *c += 1;
            }
        }
    }
    let (block_guards, guard_slot_count) =
        detect_merged_block_guards(&cfg, active, &pred_counts, is_wave32);

    // Pass 1: Monotonic forward dataflow fixpoint over CFG basic blocks so clobbers on one
    // branch (e.g. before `s_branch` / early `s_endpgm`) never pollute sibling blocks.
    // Use an ordered `BTreeSet` worklist (lowest block ID first = near-RPO, deduplicated) so
    // chained `if/else` diamonds converge linearly without burning the per-block visit budget.
    let mut block_in: Vec<Option<OriginState>> = vec![None; num_blocks];
    let mut block_aux_in: Vec<LaneAuxState> = vec![LaneAuxState::default(); num_blocks];
    let mut block_cbv_byte_off_in: Vec<CbvByteOffsetState> =
        vec![CbvByteOffsetState::default(); num_blocks];
    let mut block_guard_facts_in: Vec<GuardFacts> = vec![GuardFacts::default(); num_blocks];
    let mut block_exec_zero_in: Vec<bool> = vec![false; num_blocks];
    let mut block_choice_in: Vec<ChoiceSidecarState> =
        vec![ChoiceSidecarState::default(); num_blocks];
    let mut guard_ft_in: Vec<Option<GuardBranchSnapshot>> = vec![None; guard_slot_count];
    let mut guard_taken_in: Vec<Option<GuardBranchSnapshot>> = vec![None; guard_slot_count];
    let mut guard_ft_pruned: Vec<bool> = vec![false; guard_slot_count];
    let mut guard_taken_pruned: Vec<bool> = vec![false; guard_slot_count];
    let mut cbv2_pool = Cbv2Pool::default();
    let mut choice_pool = ChoicePool::default();
    let mut visits: Vec<u8> = vec![0; num_blocks];
    let mut worklist: BTreeSet<BlockId> = BTreeSet::new();
    let mut pass1_def_aliases: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    let mut pass1_divergent_def_aliases: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    let mut entry_state = OriginState::initial(stage, is_mesh, &unreferenced_user_sgprs);
    let mut excl = excluded_user_sgpr_mask;
    while excl != 0 {
        let reg = excl.trailing_zeros() as u8;
        excl &= excl - 1;
        entry_state.set_sgpr_origin_with_reason(
            reg,
            SgprOrigin::Unknown,
            UnresolvedReason::DynamicOffsetUnbounded,
        );
    }
    let entry_choice = ChoiceSidecarState::initial(&entry_state);
    let Some(entry) = cfg.entry() else {
        return DescriptorAnalysis::default();
    };
    if let Some(slot) = block_in.get_mut(entry) {
        *slot = Some(entry_state.clone());
        block_choice_in[entry] = entry_choice;
        worklist.insert(entry);
    }
    if let Some(entry_cbv_off) = block_cbv_byte_off_in.get_mut(entry) {
        seed_exact_user_sgpr_offsets(entry_cbv_off, &entry_state, active);
    }

    let mut state = entry_state.clone();
    while let Some(bid) = worklist.pop_first() {
        let Some(visit_count) = visits.get_mut(bid) else {
            continue;
        };
        if *visit_count >= 32 {
            continue;
        }
        *visit_count += 1;
        let Some(block) = cfg.blocks.get(bid) else {
            continue;
        };
        if block.synthetic_exit {
            continue;
        }
        let Some(in_state) = block_in.get(bid).and_then(Option::as_ref) else {
            continue;
        };
        state.clone_from(in_state);
        let mut aux = block_aux_in.get(bid).copied().unwrap_or_default();
        let mut cbv_byte_off = block_cbv_byte_off_in.get(bid).copied().unwrap_or_default();
        let mut facts = block_guard_facts_in.get(bid).copied().unwrap_or_default();
        let mut exec_zero = block_exec_zero_in.get(bid).copied().unwrap_or(false);
        let mut choice = block_choice_in.get(bid).copied().unwrap_or(entry_choice);
        for inst_idx in block.instr_range.clone() {
            let Some(inst) = active.get(inst_idx) else {
                continue;
            };
            let pre_origins = state.origins;
            step_origin_state(
                shader_bytes,
                &mut state,
                &mut aux,
                &mut cbv_byte_off,
                &mut cbv2_pool,
                &spill_map,
                inst_idx,
                inst,
                stage,
                is_wave32,
                None,
            );
            recover_canonical_cselect_post_step(
                &pre_origins,
                &mut state,
                inst,
                Some(&mut pass1_def_aliases),
                &cbv2_pool,
            );
            facts.step_inst(inst);
            exec_zero = step_exec_zero(exec_zero, inst, is_wave32);
            choice.step_inst(
                &pre_origins,
                &state,
                &cbv2_pool,
                &mut choice_pool,
                inst_idx,
                inst,
                is_wave32,
            );
        }
        let cur_guard = block_guards.get(bid).copied().flatten();
        let cur_ft_pruned = cur_guard.is_some_and(|g| guard_ft_pruned[g.slot]);
        let cur_taken_pruned = cur_guard.is_some_and(|g| guard_taken_pruned[g.slot]);
        let mut step_snapshot = |snap: &GuardBranchSnapshot| -> GuardBranchSnapshot {
            let (mut s, mut a, mut c, mut f, mut ez, mut ch) =
                (snap.0.clone(), snap.1, snap.2, snap.3, snap.4, snap.5);
            for inst_idx in block.instr_range.clone() {
                let Some(inst) = active.get(inst_idx) else {
                    continue;
                };
                let pre = s.origins;
                step_origin_state(
                    shader_bytes,
                    &mut s,
                    &mut a,
                    &mut c,
                    &mut cbv2_pool,
                    &spill_map,
                    inst_idx,
                    inst,
                    stage,
                    is_wave32,
                    None,
                );
                recover_canonical_cselect_post_step(
                    &pre,
                    &mut s,
                    inst,
                    Some(&mut pass1_def_aliases),
                    &cbv2_pool,
                );
                f.step_inst(inst);
                ez = step_exec_zero(ez, inst, is_wave32);
                ch.step_inst(&pre, &s, &cbv2_pool, &mut choice_pool, inst_idx, inst, is_wave32);
            }
            (s, a, c, f, ez, ch)
        };
        let guard_ft_out = if cur_ft_pruned
            && let Some(guard) = cur_guard
            && let Some(snap) = guard_ft_in.get(guard.slot).and_then(Option::as_ref)
        {
            Some(step_snapshot(snap))
        } else {
            None
        };
        let guard_taken_out = if cur_taken_pruned
            && let Some(guard) = cur_guard
            && let Some(snap) = guard_taken_in.get(guard.slot).and_then(Option::as_ref)
        {
            Some(step_snapshot(snap))
        } else {
            None
        };
        let execz_bypass_target = match block.terminator {
            Terminator::CondBranch {
                kind: BranchKind::Execz,
                target,
                ..
            } => Some(target),
            _ => None,
        };
        for succ in block.terminator.successors() {
            if cfg.blocks.get(succ).is_none_or(|b| b.synthetic_exit) {
                continue;
            }
            let (src_state, mut src_aux, src_cbv_off, mut src_facts, src_ez_base, src_choice) =
                if cur_ft_pruned && cur_guard.is_some_and(|g| g.fallthrough == succ) {
                    let Some((ref ft_s, ft_a, ft_c, ft_f, ft_ez, ft_ch)) = guard_ft_out else {
                        continue;
                    };
                    (ft_s, ft_a, ft_c, ft_f, ft_ez, ft_ch)
                } else if cur_taken_pruned && cur_guard.is_some_and(|g| g.target == succ) {
                    let Some((ref tk_s, tk_a, tk_c, tk_f, tk_ez, tk_ch)) = guard_taken_out else {
                        continue;
                    };
                    (tk_s, tk_a, tk_c, tk_f, tk_ez, tk_ch)
                } else {
                    (&state, aux, cbv_byte_off, facts, exec_zero, choice)
                };
            let src_exec_zero = edge_exec_zero(src_ez_base, block.terminator, succ);
            if let Terminator::CondBranch {
                kind: kind @ (BranchKind::Scc0 | BranchKind::Scc1),
                target,
                ..
            } = block.terminator
            {
                src_aux.scc_const = Some(u8::from((succ == target) == (kind == BranchKind::Scc1)));
                src_facts.apply_scc_branch_edge(kind, succ == target);
            }
            let scc_bound_edge = match (
                block.terminator,
                src_state.last_scc_bound,
                src_state.last_exec_bound,
            ) {
                (
                    Terminator::CondBranch {
                        kind: kind @ (BranchKind::Scc0 | BranchKind::Scc1),
                        target,
                        fallthrough,
                    },
                    Some((idx_sgpr, max_elems, in_bounds_when_scc1)),
                    _,
                ) => {
                    let in_bounds_succ = if (kind == BranchKind::Scc1) == in_bounds_when_scc1 {
                        target
                    } else {
                        fallthrough
                    };
                    Some((in_bounds_succ, idx_sgpr, max_elems))
                }
                (
                    Terminator::CondBranch {
                        kind: BranchKind::Execz,
                        fallthrough,
                        ..
                    },
                    _,
                    Some((idx_sgpr, max_elems)),
                ) => Some((fallthrough, idx_sgpr, max_elems)),
                _ => None,
            };
            let is_execz_merge = execz_bypass_target == Some(succ)
                && pred_counts.get(succ).copied().unwrap_or(0) >= 2;
            let bound_override = scc_bound_edge
                .filter(|&(in_succ, _, _)| in_succ == succ)
                .map(|(_, reg, max_e)| (reg, max_e));
            let modified_edge = build_edge_state(
                src_state,
                &mut src_aux,
                &mut cbv2_pool,
                &spill_map,
                is_execz_merge,
                bound_override,
            );
            let edge_state_ref = modified_edge.as_ref().unwrap_or(src_state);

            let succ_guard = block_guards.get(succ).copied().flatten();
            let branch_taken = succ_guard
                .and_then(|g| g.eval_branch_taken(edge_state_ref, &src_facts, src_exec_zero));
            let mut guard_newly_pruned = false;
            if let Some(sg) = succ_guard {
                if branch_taken == Some(true) && !guard_ft_pruned[sg.slot] {
                    guard_ft_pruned[sg.slot] = true;
                    if let Some(prev_s) = block_in.get(succ).and_then(Option::as_ref) {
                        guard_ft_in[sg.slot] = Some((
                            prev_s.clone(),
                            block_aux_in[succ],
                            block_cbv_byte_off_in[succ],
                            block_guard_facts_in[succ],
                            block_exec_zero_in[succ],
                            block_choice_in[succ],
                        ));
                    }
                    guard_newly_pruned = true;
                }
                if branch_taken == Some(false) && !guard_taken_pruned[sg.slot] {
                    guard_taken_pruned[sg.slot] = true;
                    if let Some(prev_s) = block_in.get(succ).and_then(Option::as_ref) {
                        guard_taken_in[sg.slot] = Some((
                            prev_s.clone(),
                            block_aux_in[succ],
                            block_cbv_byte_off_in[succ],
                            block_guard_facts_in[succ],
                            block_exec_zero_in[succ],
                            block_choice_in[succ],
                        ));
                    }
                    guard_newly_pruned = true;
                }
            }

            let Some(succ_in) = block_in.get_mut(succ) else {
                continue;
            };
            let mut succ_changed = match succ_in {
                None => {
                    *succ_in = Some(edge_state_ref.clone());
                    if let Some(succ_aux) = block_aux_in.get_mut(succ) {
                        *succ_aux = src_aux;
                    }
                    if let Some(succ_cbv_off) = block_cbv_byte_off_in.get_mut(succ) {
                        *succ_cbv_off = src_cbv_off;
                    }
                    if let Some(succ_facts) = block_guard_facts_in.get_mut(succ) {
                        *succ_facts = src_facts;
                    }
                    block_exec_zero_in[succ] = src_exec_zero;
                    block_choice_in[succ] = src_choice;
                    true
                }
                Some(existing) => {
                    let aux_changed = block_aux_in.get_mut(succ).is_some_and(|succ_aux| {
                        succ_aux.join_from(&existing.origins, &src_aux, &edge_state_ref.origins)
                    });
                    let cbv_off_changed = block_cbv_byte_off_in
                        .get_mut(succ)
                        .is_some_and(|succ_cbv_off| {
                            succ_cbv_off.join_from(
                                &existing.origins,
                                &src_cbv_off,
                                &edge_state_ref.origins,
                            )
                        });
                    let facts_changed = block_guard_facts_in
                        .get_mut(succ)
                        .is_some_and(|succ_facts| succ_facts.join_from(&src_facts));
                    let ez_next = block_exec_zero_in[succ] && src_exec_zero;
                    let ez_changed = ez_next != block_exec_zero_in[succ];
                    block_exec_zero_in[succ] = ez_next;
                    let choice_changed = block_choice_in[succ].join_from(
                        &existing.origins,
                        &src_choice,
                        &edge_state_ref.origins,
                        &mut choice_pool,
                    );
                    let state_changed = join_origin_state_canonical(
                        existing,
                        edge_state_ref,
                        &mut pass1_def_aliases,
                        &mut pass1_divergent_def_aliases,
                        Some(&mut cbv2_pool),
                    );
                    aux_changed
                        || cbv_off_changed
                        || facts_changed
                        || ez_changed
                        || choice_changed
                        || state_changed
                }
            };
            if guard_newly_pruned {
                succ_changed = true;
            }
            if let Some(sg) = succ_guard {
                if guard_ft_pruned[sg.slot]
                    && branch_taken != Some(true)
                    && let Some(ft_slot) = guard_ft_in.get_mut(sg.slot)
                    && join_guard_snapshot(
                        ft_slot,
                        edge_state_ref,
                        src_aux,
                        src_cbv_off,
                        src_facts,
                        src_exec_zero,
                        &src_choice,
                        &mut pass1_def_aliases,
                        &mut pass1_divergent_def_aliases,
                        &mut cbv2_pool,
                        &mut choice_pool,
                    )
                {
                    succ_changed = true;
                }
                if guard_taken_pruned[sg.slot]
                    && branch_taken != Some(false)
                    && let Some(tk_slot) = guard_taken_in.get_mut(sg.slot)
                    && join_guard_snapshot(
                        tk_slot,
                        edge_state_ref,
                        src_aux,
                        src_cbv_off,
                        src_facts,
                        src_exec_zero,
                        &src_choice,
                        &mut pass1_def_aliases,
                        &mut pass1_divergent_def_aliases,
                        &mut cbv2_pool,
                        &mut choice_pool,
                    )
                {
                    succ_changed = true;
                }
            }
            if succ_changed {
                worklist.insert(succ);
            }
        }
    }

    // Pass 2: Single pass over every non-synthetic block using converged incoming origins to
    // record descriptor uses, tainting, nested pointer chains, multi-arm dispatches, and CBVs.
    let mut collector = AnalysisCollector {
        def_aliases: pass1_def_aliases,
        divergent_def_aliases: pass1_divergent_def_aliases,
        ..AnalysisCollector::default()
    };
    let mut choice_cache = MultiArmChoiceCache::default();
    for (bid, block) in cfg.blocks.iter().enumerate() {
        if block.synthetic_exit || block.instr_range.is_empty() {
            continue;
        }
        let mut state = block_in
            .get_mut(bid)
            .and_then(Option::take)
            .unwrap_or_else(|| entry_state.clone());
        let mut aux = block_aux_in.get(bid).copied().unwrap_or_default();
        let mut cbv_byte_off = block_cbv_byte_off_in.get(bid).copied().unwrap_or_default();
        let mut choice = block_choice_in.get(bid).copied().unwrap_or(entry_choice);
        for inst_idx in block.instr_range.clone() {
            let Some(inst) = active.get(inst_idx) else {
                continue;
            };
            let pre_origins = state.origins;
            step_origin_state(
                shader_bytes,
                &mut state,
                &mut aux,
                &mut cbv_byte_off,
                &mut cbv2_pool,
                &spill_map,
                inst_idx,
                inst,
                stage,
                is_wave32,
                Some(&mut collector),
            );
            recover_canonical_cselect_post_step(
                &pre_origins,
                &mut state,
                inst,
                Some(&mut collector.def_aliases),
                &cbv2_pool,
            );
            try_resolve_consumer_choice(
                &choice,
                &choice_pool,
                &cfg,
                active,
                inst_idx,
                inst,
                stage,
                &mut collector,
                &mut choice_cache,
            );
            choice.step_inst(
                &pre_origins,
                &state,
                &cbv2_pool,
                &mut choice_pool,
                inst_idx,
                inst,
                is_wave32,
            );
        }
    }

    // Finalize descriptor fetch suppression & CBV source attribution.
    let AnalysisCollector {
        mut out,
        tainted_defs,
        def_parents,
        def_aliases,
        divergent_def_aliases,
        direct_descriptor_defs,
        raw_descriptor_defs,
        divergent_descriptor_defs,
        buffer_load_uses,
        cbv_ptr_loads,
        direct_root_cbvs,
        ..
    } = collector;

    for def_idx in direct_descriptor_defs {
        mark_untainted_def_and_parents(
            def_idx,
            true,
            &def_parents,
            &def_aliases,
            None,
            &tainted_defs,
            &mut out.vsharp_fetch_insts,
        );
    }

    for def_idx in raw_descriptor_defs {
        mark_untainted_def_and_parents(
            def_idx,
            false,
            &def_parents,
            &def_aliases,
            None,
            &tainted_defs,
            &mut out.vsharp_fetch_insts,
        );
    }

    for def_idx in divergent_descriptor_defs {
        mark_untainted_def_and_parents(
            def_idx,
            false,
            &def_parents,
            &def_aliases,
            Some(&divergent_def_aliases),
            &tainted_defs,
            &mut out.vsharp_fetch_insts,
        );
    }

    for buf_use in buffer_load_uses {
        if buf_use.source.is_some() {
            // `s_buffer_load_*` consumes a 128-bit hardware V# descriptor from a known
            // descriptor table or dynamic heap. Always suppress its V# load(s) and attribute
            // the CBV read even if a V# word (e.g. `num_records` / stride) or a copied SGPR
            // pair was also inspected by scalar/vector ALU or comparisons (S41 / #917).
            mark_untainted_def_and_parents(
                buf_use.def_inst_idx,
                true,
                &def_parents,
                &def_aliases,
                None,
                &tainted_defs,
                &mut out.vsharp_fetch_insts,
            );
            if let Some(key) = buf_use.cbv_key {
                out.indirect_smem_cbv_keys.insert(buf_use.inst_idx, key);
                if let Some(src) = buf_use.source {
                    out.cbv_sources.entry(key).or_insert(src);
                }
            }
        } else if !tainted_defs.contains(&buf_use.def_inst_idx)
            || out.vsharp_fetch_insts.contains(&buf_use.def_inst_idx)
        {
            mark_untainted_def_and_parents(
                buf_use.def_inst_idx,
                false,
                &def_parents,
                &def_aliases,
                None,
                &tainted_defs,
                &mut out.vsharp_fetch_insts,
            );
            if let Some(key) = buf_use.cbv_key {
                out.indirect_smem_cbv_keys.insert(buf_use.inst_idx, key);
            }
        }
    }

    // 2-level CBV pointer loads (`s_load_dwordx2` from table -> `s_load_dword*` reading CBV data):
    // any inner load that was NOT itself a descriptor fetch reads CBV data from its pointer's table slot.
    for ptr_load in cbv_ptr_loads {
        if !out.vsharp_fetch_insts.contains(&ptr_load.inst_idx) {
            if !tainted_defs.contains(&ptr_load.ptr_def) {
                mark_untainted_def_and_parents(
                    ptr_load.ptr_def,
                    false,
                    &def_parents,
                    &def_aliases,
                    None,
                    &tainted_defs,
                    &mut out.vsharp_fetch_insts,
                );
            }
            out.indirect_smem_cbv_keys
                .insert(ptr_load.inst_idx, ptr_load.cbv_key);
            out.cbv_sources
                .entry(ptr_load.cbv_key)
                .or_insert(ptr_load.source);
        }
    }

    // Direct root-descriptor CBV loads (`s_load_dword*` / `s_buffer_load_*` on a `UserTable` SGPR)
    // that were not suppressed as descriptor/pointer fetches.
    // When every remaining load on a `user_sgpr` uses a 32-bit table pointer (`sbase_hi` is a
    // constant) at 32-byte-aligned descriptor-slot boundaries (descriptor-width `s_load_dwordx4/x8`
    // or explicit multiple-of-32 SALU table pointer offset), emit v2 `table_byte_offset` (#1471)
    // for non-zero slots so the runtime joins the exact descriptor slot instead of falling back to 0.
    let mut direct_by_sgpr: BTreeMap<u32, Vec<DirectRootCbvLoad>> = BTreeMap::new();
    for load in direct_root_cbvs {
        if !out.vsharp_fetch_insts.contains(&load.inst_idx)
            && !out.indirect_smem_cbv_keys.contains_key(&load.inst_idx)
        {
            direct_by_sgpr.entry(load.user_sgpr).or_default().push(load);
        }
    }
    for (user_sgpr, loads) in direct_by_sgpr {
        let all_table_slot_loads = loads.iter().all(|l| {
            l.is_32bit_table_ptr
                && l.const_byte_offset.is_some_and(|off| {
                    off >= 0
                        && off % 32 == 0
                        && (l.load_dwords >= 4
                            || (l.load_dwords >= 2 && off > 0)
                            || (l.ptr_byte_offset > 0 && l.ptr_byte_offset % 32 == 0))
                })
        });
        if all_table_slot_loads {
            for load in loads {
                let off = load.const_byte_offset.unwrap_or(0) as u32;
                let tbo = if off > 0 { Some(off) } else { None };
                let key = CbvKey {
                    base_sbase: 0,
                    user_sgpr: Some(user_sgpr),
                    table_offset: tbo.map(|v| v as i32),
                    dynamic_heap: None,
                    cbv_indexed_heap: None,
                    lane_indexed_heap: None,
                    cbv2_outer: None,
                };
                out.indirect_smem_cbv_keys.insert(load.inst_idx, key);
                out.cbv_sources
                    .entry(key)
                    .or_insert(WgslBindingSource::RootDescriptor {
                        user_sgpr,
                        table_byte_offset: tbo,
                    });
            }
        } else {
            let key = CbvKey {
                base_sbase: 0,
                user_sgpr: Some(user_sgpr),
                table_offset: None,
                dynamic_heap: None,
                cbv_indexed_heap: None,
                lane_indexed_heap: None,
                cbv2_outer: None,
            };
            for load in loads {
                out.indirect_smem_cbv_keys.insert(load.inst_idx, key);
            }
            out.cbv_sources
                .entry(key)
                .or_insert(WgslBindingSource::RootDescriptor {
                    user_sgpr,
                    table_byte_offset: None,
                });
        }
    }

    out
}
