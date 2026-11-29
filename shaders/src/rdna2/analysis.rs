//! Register high-water tracking, resource/export extraction, and stage inference.

use std::collections::{BTreeMap, BTreeSet};

use crate::convert::fnv1a_64;

use super::classify::classify_buf_or_flat_atomic_op;
use super::decode::{decode_program, rdna2_code_start_offset};
use super::opcodes::{
    mimg_addr_vgpr, mimg_bvh_addr_vgpr_count, mimg_info, smem_info, sop1_mnemonic, sop2_mnemonic,
    sopp_mnemonic, vop3_info, vop3_is_interp_f16, vop3p_num_srcs,
};
use super::operands::{
    SENDMSG_ID_GS, SENDMSG_ID_GS_ALLOC_REQ, SENDMSG_ID_GS_DONE, sendmsg_id,
    sop1_src_is_pair_narrow_dst, sop2_src_pair_widths, sopc_src_pair_widths,
};
use super::types::{
    Rdna2BranchRef, Rdna2Detail, Rdna2Encoding, Rdna2ExportSummary, Rdna2ExportTarget,
    Rdna2InferredStage, Rdna2Instruction, Rdna2ProgramSummary, Rdna2ResourceRef, Rdna2SmemRef,
};

// ---------------------------------------------------------------------------
// Register tracking & program analysis
// ---------------------------------------------------------------------------

fn record_sgpr(max_sgpr: &mut Option<u8>, reg: u8) {
    if reg <= 105 {
        *max_sgpr = Some(max_sgpr.map_or(reg, |cur| cur.max(reg)));
    }
}

fn record_sgpr_range(max_sgpr: &mut Option<u8>, base: u8, count: u8) {
    if base <= 105 && count > 0 {
        let hi = base.saturating_add(count - 1).min(105);
        record_sgpr(max_sgpr, hi);
    }
}

fn record_vgpr(max_vgpr: &mut Option<u8>, reg: u8) {
    *max_vgpr = Some(max_vgpr.map_or(reg, |cur| cur.max(reg)));
}

fn record_vgpr_range(max_vgpr: &mut Option<u8>, base: u8, count: u8) {
    if count > 0 {
        let hi = base.saturating_add(count - 1);
        record_vgpr(max_vgpr, hi);
    }
}

fn record_src_reg(max_sgpr: &mut Option<u8>, max_vgpr: &mut Option<u8>, src: u16) {
    if src <= 105 {
        record_sgpr(max_sgpr, src as u8);
    } else if (256..=511).contains(&src) {
        record_vgpr(max_vgpr, (src - 256) as u8);
    }
}

/// Analyze a complete RDNA2 machine-code program into a structured [`Rdna2ProgramSummary`].
///
/// Decodes every instruction cleanly to the end of `bytes`, tracks encoding
/// counts, `s_endpgm` positions, inferred pipeline stage, `EXP` targets,
/// `SMEM` descriptor base SGPR pairs, `MIMG`/`MUBUF`/`MTBUF` resource
/// references, control-flow branch targets, max SGPR/VGPR used, and the
/// deterministic FNV-1a 64-bit hash.
pub fn analyze_program(bytes: &[u8]) -> Rdna2ProgramSummary {
    let instructions = decode_program(bytes);
    analyze_instructions(bytes, &instructions)
}

/// Analyze a pre-decoded instruction list alongside the raw `bytes` (used to avoid
/// decoding twice when producing both disassembly and summary).
pub fn analyze_instructions(
    bytes: &[u8],
    instructions: &[Rdna2Instruction],
) -> Rdna2ProgramSummary {
    let mut encoding_counts: BTreeMap<Rdna2Encoding, usize> = BTreeMap::new();
    let mut exports = Vec::new();
    let mut smem_refs = Vec::new();
    let mut smem_base_set: BTreeSet<u8> = BTreeSet::new();
    let mut resource_refs = Vec::new();
    let mut branches = Vec::new();

    let mut truncated_instructions = 0usize;
    let mut unknown_instructions = 0usize;
    let mut endpgm_count = 0usize;
    let mut first_endpgm_offset: Option<usize> = None;
    let mut max_sgpr: Option<u8> = None;
    let mut max_vgpr: Option<u8> = None;

    let mut has_vintrp = false;
    let mut has_barriers = false;
    let mut has_lds = false;
    let mut has_pixel_export = false;
    let mut has_vertex_export = false;
    let mut has_mesh_signal = false;
    let mut has_any_export = false;
    let mut has_compute_mem = false;

    for inst in instructions {
        *encoding_counts.entry(inst.encoding).or_insert(0) += 1;
        if inst.truncated {
            truncated_instructions += 1;
        }
        if inst.encoding == Rdna2Encoding::Unknown {
            unknown_instructions += 1;
        }

        match &inst.detail {
            Rdna2Detail::Sopp {
                op,
                simm16,
                branch_target,
                ..
            } => {
                if matches!(op, 0x01 | 0x1B | 0x1E) {
                    endpgm_count += 1;
                    first_endpgm_offset = Some(
                        first_endpgm_offset.map_or(inst.offset, |cur| cur.min(inst.offset)),
                    );
                }
                if *op == 0x0A {
                    has_barriers = true;
                }
                if matches!(op, 0x10 | 0x11)
                    && matches!(
                        sendmsg_id(*simm16),
                        SENDMSG_ID_GS_ALLOC_REQ | SENDMSG_ID_GS | SENDMSG_ID_GS_DONE
                    )
                {
                    has_mesh_signal = true;
                }
                if let Some(target_offset) = branch_target {
                    let (_, _, conditional) = sopp_mnemonic(*op);
                    branches.push(Rdna2BranchRef {
                        offset: inst.offset,
                        mnemonic: inst.mnemonic.clone(),
                        target_offset: *target_offset,
                        conditional,
                    });
                }
            }
            Rdna2Detail::Sopc {
                op, ssrc0, ssrc1, ..
            } => {
                let (src0_64, src1_64) = sopc_src_pair_widths(*op);
                record_sgpr_range(&mut max_sgpr, *ssrc0, if src0_64 { 2 } else { 1 });
                record_sgpr_range(&mut max_sgpr, *ssrc1, if src1_64 { 2 } else { 1 });
            }
            Rdna2Detail::Sop1 {
                op, sdst, ssrc0, ..
            } => {
                let (_, is_64) = sop1_mnemonic(*op);
                let src_64 = is_64 || sop1_src_is_pair_narrow_dst(*op);
                if *op != 0x20 && *op != 0x22 {
                    record_sgpr_range(&mut max_sgpr, *sdst, if is_64 { 2 } else { 1 });
                }
                if *op != 0x1F {
                    record_sgpr_range(&mut max_sgpr, *ssrc0, if src_64 { 2 } else { 1 });
                }
            }
            Rdna2Detail::Sopk {
                op,
                sdst,
                branch_target,
                ..
            } => {
                let width = if *op == 0x16 { 2 } else { 1 };
                record_sgpr_range(&mut max_sgpr, *sdst, width);
                if let Some(target_offset) = branch_target {
                    branches.push(Rdna2BranchRef {
                        offset: inst.offset,
                        mnemonic: inst.mnemonic.clone(),
                        target_offset: *target_offset,
                        conditional: *op != 0x16,
                    });
                }
            }
            Rdna2Detail::Sop2 {
                op,
                sdst,
                ssrc0,
                ssrc1,
                ..
            } => {
                let (_, is_64) = sop2_mnemonic(*op);
                let (src0_64, src1_64) = sop2_src_pair_widths(*op);
                record_sgpr_range(&mut max_sgpr, *sdst, if is_64 { 2 } else { 1 });
                record_sgpr_range(&mut max_sgpr, *ssrc0, if src0_64 { 2 } else { 1 });
                record_sgpr_range(&mut max_sgpr, *ssrc1, if src1_64 { 2 } else { 1 });
            }
            Rdna2Detail::Smem {
                op,
                sdata,
                sbase,
                soffset,
                offset,
                glc,
                dlc,
            } => {
                let (_, sdata_count, is_buffer) = smem_info(*op);
                let sbase_sgpr = sbase.saturating_mul(2);
                if sdata_count > 0 {
                    has_compute_mem = true;
                    record_sgpr_range(&mut max_sgpr, *sdata, sdata_count);
                    record_sgpr_range(&mut max_sgpr, sbase_sgpr, if is_buffer { 4 } else { 2 });
                    if !inst.truncated && *soffset != 0x7D {
                        record_sgpr(&mut max_sgpr, *soffset);
                    }
                    smem_base_set.insert(sbase_sgpr);
                    smem_refs.push(Rdna2SmemRef {
                        offset: inst.offset,
                        mnemonic: inst.mnemonic.clone(),
                        sbase_sgpr,
                        sdata_sgpr: *sdata,
                        byte_offset: *offset,
                        is_buffer,
                        glc: *glc,
                        dlc: *dlc,
                    });
                }
            }
            Rdna2Detail::Vop1 { op, vdst, src0, .. } => {
                if !matches!(op, 0x00 | 0x1B | 0x41) {
                    if *op == 0x02 {
                        record_sgpr(&mut max_sgpr, *vdst & 0x7F);
                    } else {
                        record_vgpr(&mut max_vgpr, *vdst);
                    }
                    record_src_reg(&mut max_sgpr, &mut max_vgpr, *src0);
                }
            }
            Rdna2Detail::Vopc { vsrc1, src0, .. } => {
                record_vgpr(&mut max_vgpr, *vsrc1);
                record_src_reg(&mut max_sgpr, &mut max_vgpr, *src0);
            }
            Rdna2Detail::Vop2 {
                vdst, vsrc1, src0, ..
            } => {
                record_vgpr(&mut max_vgpr, *vdst);
                record_vgpr(&mut max_vgpr, *vsrc1);
                record_src_reg(&mut max_sgpr, &mut max_vgpr, *src0);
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
                if matches!(*op, 0x180 | 0x19B | 0x1C1) {
                    // v_nop / v_pipeflush / v_clrexcp promoted to VOP3 carry no register operands.
                    continue;
                }
                let (_, num_srcs, _) = vop3_info(*op);
                let is_interp_f16 = vop3_is_interp_f16(*op);
                if is_interp_f16 {
                    has_vintrp = true;
                }
                if *op <= 0xFF || *op == 0x360 || *op == 0x182 {
                    record_sgpr(&mut max_sgpr, *vdst & 0x7F);
                } else {
                    record_vgpr(&mut max_vgpr, *vdst);
                    if matches!(*op, 0x2FF..=0x301 | 0x364 | 0x367..=0x368) && *vdst < 255 {
                        record_vgpr(&mut max_vgpr, *vdst + 1);
                    }
                }
                if let Some(sd) = sdst {
                    record_sgpr(&mut max_sgpr, *sd);
                }
                if !inst.truncated {
                    if !is_interp_f16 {
                        record_src_reg(&mut max_sgpr, &mut max_vgpr, *src0);
                    }
                    if num_srcs >= 2 {
                        record_src_reg(&mut max_sgpr, &mut max_vgpr, *src1);
                    }
                    if num_srcs >= 3 {
                        record_src_reg(&mut max_sgpr, &mut max_vgpr, *src2);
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
                record_vgpr(&mut max_vgpr, *vdst);
                if !inst.truncated {
                    record_src_reg(&mut max_sgpr, &mut max_vgpr, *src0);
                    record_src_reg(&mut max_sgpr, &mut max_vgpr, *src1);
                    if vop3p_num_srcs(*op) >= 3 {
                        record_src_reg(&mut max_sgpr, &mut max_vgpr, *src2);
                    }
                }
            }
            Rdna2Detail::Vintrp { op, vdst, vsrc, .. } => {
                has_vintrp = true;
                record_vgpr(&mut max_vgpr, *vdst);
                if *op != 2 {
                    record_vgpr(&mut max_vgpr, *vsrc);
                }
            }
            Rdna2Detail::Exp {
                target,
                en,
                compr,
                done,
                vm,
                vsrc,
            } => {
                has_any_export = true;
                if target.is_pixel_output() {
                    has_pixel_export = true;
                }
                if matches!(target, Rdna2ExportTarget::Prim) {
                    has_mesh_signal = true;
                }
                if target.is_vertex_output() {
                    has_vertex_export = true;
                }
                if !inst.truncated {
                    if *compr {
                        if (*en & 0b0001) != 0 {
                            record_vgpr(&mut max_vgpr, vsrc[0]);
                        }
                        if (*en & 0b0100) != 0 {
                            record_vgpr(&mut max_vgpr, vsrc[1]);
                        }
                    } else {
                        for (idx, &reg) in vsrc.iter().enumerate() {
                            if (*en & (1 << idx)) != 0 {
                                record_vgpr(&mut max_vgpr, reg);
                            }
                        }
                    }
                }
                exports.push(Rdna2ExportSummary {
                    offset: inst.offset,
                    target: *target,
                    en: *en,
                    compr: *compr,
                    done: *done,
                    vm: *vm,
                    vsrc: *vsrc,
                });
            }
            Rdna2Detail::Mubuf {
                op,
                vaddr,
                vdata,
                srsrc,
                soffset,
                offen,
                idxen,
                lds,
                ..
            } => {
                has_compute_mem = true;
                if *lds {
                    has_lds = true;
                }
                if !inst.truncated {
                    let srsrc_sgpr = srsrc.saturating_mul(4);
                    record_sgpr_range(&mut max_sgpr, srsrc_sgpr, 4);
                    record_sgpr(&mut max_sgpr, *soffset);
                    let data_count = if let Some((_, _, _, atomic_regs)) =
                        classify_buf_or_flat_atomic_op(*op)
                    {
                        atomic_regs
                    } else {
                        match *op {
                            0x01 | 0x05 | 0x0D | 0x1D => 2,
                            0x02 | 0x06 | 0x0F | 0x1F => 3,
                            0x03 | 0x07 | 0x0E | 0x1E => 4,
                            _ => 1,
                        }
                    };
                    record_vgpr_range(&mut max_vgpr, *vdata, data_count);
                    if *offen && *idxen {
                        record_vgpr_range(&mut max_vgpr, *vaddr, 2);
                    } else if *offen || *idxen {
                        record_vgpr(&mut max_vgpr, *vaddr);
                    }
                    resource_refs.push(Rdna2ResourceRef {
                        offset: inst.offset,
                        encoding: Rdna2Encoding::Mubuf,
                        mnemonic: inst.mnemonic.clone(),
                        srsrc_sgpr,
                        ssamp_sgpr: None,
                        dmask: None,
                        vaddr: *vaddr,
                        vdata: *vdata,
                    });
                }
            }
            Rdna2Detail::Mtbuf {
                vaddr,
                vdata,
                srsrc,
                soffset,
                offen,
                idxen,
                ..
            } => {
                has_compute_mem = true;
                if !inst.truncated {
                    let srsrc_sgpr = srsrc.saturating_mul(4);
                    record_sgpr_range(&mut max_sgpr, srsrc_sgpr, 4);
                    record_sgpr(&mut max_sgpr, *soffset);
                    record_vgpr(&mut max_vgpr, *vdata);
                    if *offen || *idxen {
                        record_vgpr(&mut max_vgpr, *vaddr);
                    }
                    resource_refs.push(Rdna2ResourceRef {
                        offset: inst.offset,
                        encoding: Rdna2Encoding::Mtbuf,
                        mnemonic: inst.mnemonic.clone(),
                        srsrc_sgpr,
                        ssamp_sgpr: None,
                        dmask: None,
                        vaddr: *vaddr,
                        vdata: *vdata,
                    });
                }
            }
            Rdna2Detail::Mimg {
                op,
                dmask,
                r128,
                a16,
                nsize,
                vaddr,
                nsa_vaddrs,
                vdata,
                srsrc,
                ssamp,
                ..
            } => {
                let is_bvh = matches!(*op, 0xE6 | 0xE7);
                if is_bvh || matches!(*op, 0x08..=0x0B | 0x0F..=0x1F) {
                    has_compute_mem = true;
                }
                if !inst.truncated {
                    let (_, uses_sampler) = mimg_info(*op);
                    let srsrc_sgpr = srsrc.saturating_mul(4);
                    let srsrc_count = if *r128 || is_bvh { 4 } else { 8 };
                    record_sgpr_range(&mut max_sgpr, srsrc_sgpr, srsrc_count);
                    let ssamp_sgpr = if uses_sampler {
                        let reg = ssamp.saturating_mul(4);
                        record_sgpr_range(&mut max_sgpr, reg, 4);
                        Some(reg)
                    } else {
                        None
                    };
                    if let Some(addr_count) = mimg_bvh_addr_vgpr_count(*op, *a16) {
                        record_vgpr_range(&mut max_vgpr, *vdata, 4);
                        for idx in 0..addr_count {
                            if let Some(reg) = mimg_addr_vgpr(*vaddr, *nsize, nsa_vaddrs, idx) {
                                record_vgpr(&mut max_vgpr, reg);
                            }
                        }
                    } else {
                        let data_count = dmask.count_ones().max(1) as u8;
                        record_vgpr_range(&mut max_vgpr, *vdata, data_count);
                        record_vgpr(&mut max_vgpr, *vaddr);
                    }
                    resource_refs.push(Rdna2ResourceRef {
                        offset: inst.offset,
                        encoding: Rdna2Encoding::Mimg,
                        mnemonic: inst.mnemonic.clone(),
                        srsrc_sgpr,
                        ssamp_sgpr,
                        dmask: Some(*dmask),
                        vaddr: *vaddr,
                        vdata: *vdata,
                    });
                }
            }
            Rdna2Detail::Flat {
                seg,
                op,
                glc,
                lds,
                addr,
                data,
                saddr,
                vdst,
                ..
            } => {
                has_compute_mem = true;
                if *lds {
                    has_lds = true;
                }
                if !inst.truncated {
                    record_vgpr(&mut max_vgpr, *addr);
                    if let Some((_, is_64bit, _, data_regs)) = classify_buf_or_flat_atomic_op(*op)
                    {
                        record_vgpr_range(&mut max_vgpr, *data, data_regs);
                        if *glc {
                            record_vgpr_range(&mut max_vgpr, *vdst, if is_64bit { 2 } else { 1 });
                        }
                    } else if matches!(op, 0x18..=0x1F) {
                        record_vgpr(&mut max_vgpr, *data);
                    } else {
                        record_vgpr(&mut max_vgpr, *vdst);
                    }
                    if *seg != 0 && *saddr != 0x7F {
                        record_sgpr_range(&mut max_sgpr, *saddr, 2);
                    }
                }
            }
            Rdna2Detail::Ds {
                op,
                addr,
                data0,
                data1,
                vdst,
                ..
            } => {
                has_lds = true;
                has_compute_mem = true;
                if !inst.truncated {
                    record_vgpr(&mut max_vgpr, *addr);
                    match *op {
                        0x35 | 0x3D => {
                            record_vgpr(&mut max_vgpr, *vdst);
                        }
                        0xB2 | 0xB3 | 0xB5 | 0xB6 => {
                            record_vgpr(&mut max_vgpr, *data0);
                            record_vgpr(&mut max_vgpr, *vdst);
                        }
                        0xDE => {
                            record_vgpr_range(&mut max_vgpr, *data0, 3);
                        }
                        0xDF => {
                            record_vgpr_range(&mut max_vgpr, *data0, 4);
                        }
                        0x4D => {
                            record_vgpr_range(&mut max_vgpr, *data0, 2);
                        }
                        0xFE => {
                            record_vgpr_range(&mut max_vgpr, *vdst, 3);
                        }
                        0xFF => {
                            record_vgpr_range(&mut max_vgpr, *vdst, 4);
                        }
                        0x76 => {
                            record_vgpr_range(&mut max_vgpr, *vdst, 2);
                        }
                        _ => {
                            record_vgpr(&mut max_vgpr, *data0);
                            if matches!(*op, 0x0E | 0x0F | 0x30) {
                                record_vgpr(&mut max_vgpr, *data1);
                            }
                            record_vgpr(&mut max_vgpr, *vdst);
                        }
                    }
                }
            }
            Rdna2Detail::Unknown { .. } => {}
        }
    }

    // Enforce canonical ascending instruction-offset ordering across all summary lists
    // so callers passing pre-decoded slices always obtain deterministic outputs.
    exports.sort_by_key(|e| e.offset);
    smem_refs.sort_by_key(|r| r.offset);
    resource_refs.sort_by_key(|r| r.offset);
    branches.sort_by_key(|b| b.offset);

    let inferred_stage = if has_pixel_export || has_vintrp {
        Rdna2InferredStage::Pixel
    } else if has_mesh_signal {
        Rdna2InferredStage::Mesh
    } else if has_vertex_export {
        Rdna2InferredStage::Vertex
    } else if !has_any_export && has_compute_mem {
        Rdna2InferredStage::Compute
    } else {
        Rdna2InferredStage::Unknown
    };

    Rdna2ProgramSummary {
        fnv1a_hash: fnv1a_64(bytes),
        byte_len: bytes.len(),
        code_start_offset: rdna2_code_start_offset(bytes),
        trailing_bytes: bytes.len() % 4,
        instruction_count: instructions.len(),
        truncated_instructions,
        unknown_instructions,
        endpgm_count,
        first_endpgm_offset,
        inferred_stage,
        encoding_counts,
        exports,
        smem_refs,
        smem_base_sgprs: smem_base_set.into_iter().collect(),
        resource_refs,
        branches,
        max_sgpr,
        max_vgpr,
        has_vintrp,
        has_barriers,
        has_lds,
    }
}
