
use std::collections::{BTreeMap, BTreeSet};

use naga::Interpolation;

use crate::binding_pack::{canonicalize_binding_source, insert_known_table_sgpr};
use crate::convert::ShaderStage;
use crate::rdna2::{
    Rdna2Detail, Rdna2ExportTarget, Rdna2InferredStage, Rdna2Instruction, Rdna2ProgramSummary,
    SENDMSG_ID_GS_ALLOC_REQ, decode_vop3_interp_attr, mimg_addr_vgpr, mimg_bvh_addr_vgpr_count,
    sendmsg_id, sop2_src_pair_widths, sopc_src_pair_widths, vop2_is_co_ci, vop2_is_madk,
    vop3_is_interp_f16,
};
use crate::rdna2_cfg::{BlockId, BranchKind, ControlFlowGraph, classify_exec_mask_op};
use crate::wave_emul::WaveEmulMode;

use super::compute_tgid::{detect_speculative_tgid_overlap_mask, infer_compute_seed_wg_sgprs};
use super::frag_inputs::{FragInputPlan, resolve_fragment_inputs};
use super::isa_helpers::*;
use super::origin_analysis::{
    analyze_vsharp_indirections, analyze_vsharp_indirections_with_excluded_user_sgprs,
};
use super::origin_lattice::{
    decode_const_lane_index, detect_wave32_program, sop1_reads_pair,
    sop1_writes_pair,
};
use super::rodata_pool::{RodataPoolPlan, RodataPoolSpec, extract_rodata_pool_dwords};
use super::scalar_root_constants::{
    detect_vs_uses_instance_index, infer_scalar_root_const_blocks_with_tex_dispatches,
};
use super::dpp::{dpp_src0_operand, is_dpp_src0};
use super::sdwa::{sdwa_src0_operand, sdwa_src1_operand};
use super::types::*;
use super::unresolved_reason::{UnresolvedReason, join_unresolved_reason};

/// Map a vertex-shader MUBUF/MTBUF attribute fetch to `(attribute_byte_offset, component_shift)`.
///
/// A 1-component 8-bit `tbuffer_load_format_x` (`BUF_FMT_8_*`, formats 1..=6) at a byte offset
/// that is not dword aligned reads a single channel of a packed 4x8-bit attribute (e.g.
/// `offset:7` on an `R8G8B8A8_UNORM` element at `+4` reads `.w`). Such fetches are folded into
/// the dword-aligned `vec4<f32>` attribute (matching WebGPU `unorm8x4`) with a component shift.
pub(super) fn vertex_fetch_slot(is_mtbuf: bool, op: u8, format: u8, byte_offset: u16) -> (u16, u8) {
    let sub_dword = (byte_offset % 4) as u8;
    if is_mtbuf && op == 0x00 && (1..=6).contains(&format) && sub_dword != 0 {
        (byte_offset - u16::from(sub_dword), sub_dword)
    } else {
        (byte_offset, 0)
    }
}

/// Decode a GFX10.3 unified `MTBUF` `format` code (`V_008F0C_BUF_FMT_*`, matching
/// `runtime/gpu/gfx10_descriptors.cpp`) into `(component_type, fetch_format)` for stage
/// reflection (`runtime/gpu/stage_reflection.cpp::vertex_format_from_name`).
pub(super) fn mtbuf_vertex_format_info(format: u8, folded_4x8: bool) -> (&'static str, Option<&'static str>) {
    if folded_4x8 {
        return match format {
            1 | 3 => ("f32", Some("unorm8x4")),
            2 | 4 => ("f32", Some("snorm8x4")),
            5 => ("u32", Some("uint8x4")),
            6 => ("i32", Some("sint8x4")),
            _ => ("f32", Some("unorm8x4")),
        };
    }
    match format {
        1 | 3 => ("f32", Some("unorm8")),
        2 | 4 => ("f32", Some("snorm8")),
        5 => ("u32", Some("uint8")),
        6 => ("i32", Some("sint8")),
        7 | 9 => ("f32", Some("unorm16")),
        8 | 10 => ("f32", Some("snorm16")),
        11 => ("u32", Some("uint16")),
        12 => ("i32", Some("sint16")),
        13 => ("f32", Some("float16")),
        14 | 16 => ("f32", Some("unorm8x2")),
        15 | 17 => ("f32", Some("snorm8x2")),
        18 => ("u32", Some("uint8x2")),
        19 => ("i32", Some("sint8x2")),
        20 => ("u32", Some("uint32")),
        21 => ("i32", Some("sint32")),
        22 => ("f32", Some("float32")),
        23 | 25 => ("f32", Some("unorm16x2")),
        24 | 26 => ("f32", Some("snorm16x2")),
        27 => ("u32", Some("uint16x2")),
        28 => ("i32", Some("sint16x2")),
        29 => ("f32", Some("float16x2")),
        // GFX10.3 `10_10_10_2` (44..49) & `2_10_10_10` (50..55) UNORM/USCALED
        44 | 46 | 50 | 52 => ("f32", Some("unorm10-10-10-2")),
        // GFX10.3 `8_8_8_8` (56..61)
        56 | 58 => ("f32", Some("unorm8x4")),
        57 | 59 => ("f32", Some("snorm8x4")),
        60 => ("u32", Some("uint8x4")),
        61 => ("i32", Some("sint8x4")),
        // GFX10.3 `32_32` (62..64)
        62 => ("u32", Some("uint32x2")),
        63 => ("i32", Some("sint32x2")),
        64 => ("f32", Some("float32x2")),
        // GFX10.3 `16_16_16_16` (65..71)
        65 | 67 => ("f32", Some("unorm16x4")),
        66 | 68 => ("f32", Some("snorm16x4")),
        69 => ("u32", Some("uint16x4")),
        70 => ("i32", Some("sint16x4")),
        71 => ("f32", Some("float16x4")),
        // GFX10.3 `32_32_32` (72..74)
        72 => ("u32", Some("uint32x3")),
        73 => ("i32", Some("sint32x3")),
        74 => ("f32", Some("float32x3")),
        // GFX10.3 `32_32_32_32` (75..77)
        75 => ("u32", Some("uint32x4")),
        76 => ("i32", Some("sint32x4")),
        77 => ("f32", Some("float32x4")),
        _ => ("f32", None),
    }
}

/// Map a raw untyped MUBUF dword load opcode (`buffer_load_dword` / `x2` / `x3` / `x4`) to its
/// WebGPU `fetch_format` string so sub-element vertex loads carry an explicit width in reflection.
/// Returns `None` for formatted loads (`buffer_load_format_*`, `0x00..=0x03`) whose element format
/// is defined by the D3D12 input layout / V# descriptor.
#[inline]
pub(super) const fn mubuf_raw_dword_fetch_format(op: u8) -> Option<&'static str> {
    match op {
        0x0C => Some("float32"),
        0x0D => Some("float32x2"),
        0x0F => Some("float32x3"),
        0x0E => Some("float32x4"),
        _ => None,
    }
}

/// Returns `true` if `inst` reads or writes the scalar `m0` register (`124`) or sends
/// `MSG_GS_ALLOC_REQ` (which implicitly reads `m0`).
pub(super) fn inst_uses_m0(inst: &Rdna2Instruction) -> bool {
    if inst.truncated {
        return false;
    }
    match &inst.detail {
        Rdna2Detail::Sopp { op, simm16, .. } => {
            matches!(*op, 0x10 | 0x11) && sendmsg_id(*simm16) == SENDMSG_ID_GS_ALLOC_REQ
        }
        Rdna2Detail::Sopc { ssrc0, ssrc1, .. } => *ssrc0 == 124 || *ssrc1 == 124,
        Rdna2Detail::Sop1 { sdst, ssrc0, .. } => *sdst == 124 || *ssrc0 == 124,
        Rdna2Detail::Sopk { sdst, .. } => *sdst == 124,
        Rdna2Detail::Sop2 {
            sdst, ssrc0, ssrc1, ..
        } => *sdst == 124 || *ssrc0 == 124 || *ssrc1 == 124,
        Rdna2Detail::Smem { sdata, soffset, .. } => *sdata == 124 || *soffset == 124,
        Rdna2Detail::Mubuf { soffset, .. } | Rdna2Detail::Mtbuf { soffset, .. } => *soffset == 124,
        Rdna2Detail::Vop1 {
            op,
            vdst,
            src0,
            literal,
        } => {
            let eff_src0 = if *src0 == 0xF9
                && let Some(w1) = *literal
            {
                sdwa_src0_operand(w1)
            } else {
                *src0
            };
            eff_src0 == 124 || (*op == 0x02 && (*vdst & 0x7F) == 124)
        }
        Rdna2Detail::Vopc {
            vsrc1,
            src0,
            literal,
            ..
        } => {
            if *src0 == 0xF9
                && let Some(w1) = *literal
            {
                sdwa_src0_operand(w1) == 124 || sdwa_src1_operand(w1, *vsrc1) == 124
            } else {
                *src0 == 124
            }
        }
        Rdna2Detail::Vop2 {
            op,
            vsrc1,
            src0,
            literal,
            ..
        } => {
            if *src0 == 0xF9
                && !vop2_is_madk(*op)
                && let Some(w1) = *literal
            {
                sdwa_src0_operand(w1) == 124 || sdwa_src1_operand(w1, *vsrc1) == 124
            } else {
                *src0 == 124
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
            *src0 == 124
                || *src1 == 124
                || *src2 == 124
                || (*op == 0x360 && (*vdst & 0x7F) == 124)
        }
        Rdna2Detail::Vop3P {
            src0, src1, src2, ..
        } => *src0 == 124 || *src1 == 124 || *src2 == 124,
        Rdna2Detail::Ds { op, .. } => matches!(*op, 0x3E | 0x3F | 0xB0 | 0xB1),
        _ => false,
    }
}

/// Evaluate a scalar operand if it is a compile-time constant or tracked constant SGPR/`m0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ConstLat {
    Const(u32),
    Bottom,
}

impl ConstLat {
    #[inline]
    pub(super) const fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Const(a), Self::Const(b)) if a == b => Self::Const(a),
            _ => Self::Bottom,
        }
    }

    #[inline]
    pub(super) const fn as_const(self) -> Option<u32> {
        match self {
            Self::Const(v) => Some(v),
            Self::Bottom => None,
        }
    }
}

pub(super) fn eval_const_ssrc(
    src: u8,
    literal: Option<u32>,
    sgpr_consts: &[ConstLat; 106],
    m0: ConstLat,
) -> Option<u32> {
    match src {
        0..=105 => sgpr_consts[usize::from(src)].as_const(),
        124 => m0.as_const(),
        128..=192 => Some(u32::from(src - 128)),
        193..=208 => Some((-(i32::from(src) - 192)) as u32),
        255 => literal,
        _ => None,
    }
}

#[derive(Clone, PartialEq, Eq)]
pub(super) struct MeshConstState {
    pub(super) sgprs: [ConstLat; 106],
    pub(super) m0: ConstLat,
}

impl MeshConstState {
    pub(super) fn entry() -> Self {
        Self {
            sgprs: [ConstLat::Bottom; 106],
            m0: ConstLat::Bottom,
        }
    }

    pub(super) fn join_from(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (dst, &src) in self.sgprs.iter_mut().zip(other.sgprs.iter()) {
            let next = dst.join(src);
            if next != *dst {
                *dst = next;
                changed = true;
            }
        }
        let next_m0 = self.m0.join(other.m0);
        if next_m0 != self.m0 {
            self.m0 = next_m0;
            changed = true;
        }
        changed
    }

    pub(super) fn set_reg(&mut self, reg: u8, val: ConstLat) {
        if reg <= 105 {
            self.sgprs[usize::from(reg)] = val;
        } else if reg == 124 {
            self.m0 = val;
        }
    }

    pub(super) fn step(&mut self, inst: &Rdna2Instruction) {
        if inst.truncated {
            return;
        }
        match &inst.detail {
            Rdna2Detail::Sop1 {
                op,
                sdst,
                ssrc0,
                literal,
            } => {
                let c0 = eval_const_ssrc(*ssrc0, *literal, &self.sgprs, self.m0);
                let val = match (*op, c0) {
                    (0x03, Some(v)) => ConstLat::Const(v),
                    (0x07, Some(v)) => ConstLat::Const(!v),
                    (0x0B, Some(v)) => ConstLat::Const(v.reverse_bits()),
                    (0x19, Some(v)) => ConstLat::Const(i32::from(v as i8) as u32),
                    (0x1A, Some(v)) => ConstLat::Const(i32::from(v as i16) as u32),
                    (0x34, Some(v)) => ConstLat::Const((v as i32).wrapping_abs() as u32),
                    _ => ConstLat::Bottom,
                };
                if !matches!(*op, 0x20 | 0x22) {
                    self.set_reg(*sdst, val);
                    if sop1_writes_pair(*op)
                        && let Some(hi) = checked_sgpr_reg(*sdst, 1)
                    {
                        self.set_reg(hi, ConstLat::Bottom);
                    }
                }
            }
            Rdna2Detail::Sopk { op, sdst, simm16, .. } => {
                let imm = (*simm16 as i16 as i32) as u32;
                let prev = eval_const_ssrc(*sdst, None, &self.sgprs, self.m0);
                let val = match (*op, prev) {
                    (0x00, _) => ConstLat::Const(imm),
                    (0x0F, Some(p)) => ConstLat::Const(p.wrapping_add(imm)),
                    (0x10, Some(p)) => ConstLat::Const(p.wrapping_mul(imm)),
                    _ => ConstLat::Bottom,
                };
                if !matches!(*op, 0x01 | 0x03..=0x0E | 0x12 | 0x13 | 0x15 | 0x17..=0x1A) {
                    self.set_reg(*sdst, val);
                    if *op == 0x16 && *sdst < 105 {
                        self.set_reg(*sdst + 1, ConstLat::Bottom);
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
                let a = eval_const_ssrc(*ssrc0, *literal, &self.sgprs, self.m0);
                let b = eval_const_ssrc(*ssrc1, *literal, &self.sgprs, self.m0);
                let val = match (*op, a, b) {
                    (0x00 | 0x02, Some(x), Some(y)) => ConstLat::Const(x.wrapping_add(y)),
                    (0x01 | 0x03, Some(x), Some(y)) => ConstLat::Const(x.wrapping_sub(y)),
                    (0x06, Some(x), Some(y)) => ConstLat::Const((x as i32).min(y as i32) as u32),
                    (0x07, Some(x), Some(y)) => ConstLat::Const(x.min(y)),
                    (0x08, Some(x), Some(y)) => ConstLat::Const((x as i32).max(y as i32) as u32),
                    (0x09, Some(x), Some(y)) => ConstLat::Const(x.max(y)),
                    (0x0E, Some(x), Some(y)) => ConstLat::Const(x & y),
                    (0x10, Some(x), Some(y)) => ConstLat::Const(x | y),
                    (0x12, Some(x), Some(y)) => ConstLat::Const(x ^ y),
                    (0x14, Some(x), Some(y)) => ConstLat::Const(x & !y),
                    (0x1E, Some(x), Some(y)) => ConstLat::Const(x.wrapping_shl(y & 31)),
                    (0x20, Some(x), Some(y)) => ConstLat::Const(x.wrapping_shr(y & 31)),
                    (0x22, Some(x), Some(y)) => {
                        ConstLat::Const(((x as i32).wrapping_shr(y & 31)) as u32)
                    }
                    (0x24, Some(w), Some(o)) => {
                        let width = w & 31;
                        let off = o & 31;
                        let mask = if width == 0 {
                            0u32
                        } else {
                            (1u32 << width).wrapping_sub(1)
                        };
                        ConstLat::Const(mask.wrapping_shl(off))
                    }
                    (0x26, Some(x), Some(y)) => ConstLat::Const(x.wrapping_mul(y)),
                    (0x27, Some(x), Some(p)) => {
                        let off = p & 31;
                        let width = (p >> 16) & 0x7F;
                        let r = if width == 0 {
                            0
                        } else if width >= 32 {
                            x.wrapping_shr(off)
                        } else {
                            x.wrapping_shr(off) & ((1u32 << width) - 1)
                        };
                        ConstLat::Const(r)
                    }
                    (0x2E..=0x31, Some(x), Some(y)) => {
                        let sh = u32::from(*op - 0x2D);
                        ConstLat::Const(x.wrapping_shl(sh).wrapping_add(y))
                    }
                    (0x32, Some(x), Some(y)) => {
                        ConstLat::Const((x & 0xFFFF) | ((y & 0xFFFF) << 16))
                    }
                    (0x33, Some(x), Some(y)) => ConstLat::Const((x & 0xFFFF) | (y & 0xFFFF_0000)),
                    (0x34, Some(x), Some(y)) => ConstLat::Const((x >> 16) | (y & 0xFFFF_0000)),
                    _ => ConstLat::Bottom,
                };
                self.set_reg(*sdst, val);
                let (p0, _) = sop2_src_pair_widths(*op);
                if (p0 || *op == 0x25)
                    && let Some(hi) = checked_sgpr_reg(*sdst, 1)
                {
                    self.set_reg(hi, ConstLat::Bottom);
                }
            }
            Rdna2Detail::Smem { op, sdata, .. } => {
                if let Some(count) = smem_load_dword_count(*op) {
                    for k in 0..count {
                        if let Some(r) = checked_sgpr_reg(*sdata, k) {
                            self.set_reg(r, ConstLat::Bottom);
                        }
                    }
                    if *sdata == 124 {
                        self.m0 = ConstLat::Bottom;
                    }
                }
            }
            Rdna2Detail::Vop1 { op: 0x02, vdst, .. }
            | Rdna2Detail::Vop3 {
                op: 0x182 | 0x360,
                vdst,
                ..
            } => {
                self.set_reg(*vdst & 0x7F, ConstLat::Bottom);
            }
            _ => {}
        }
    }
}

/// CFG-aware static inference of `(max_vertices, max_primitives)` when every reachable
/// `s_sendmsg(MSG_GS_ALLOC_REQ)` site in `active` has a statically known constant `m0`
/// (`verts = m0 & 0x7FF`, `prims = (m0 >> 12) & 0x7FF`) that is either a culled zero-primitive
/// early exit (`m0 == 0`) or within `1..=256`, with at least one non-zero allocation site.
pub(super) fn infer_static_mesh_counts(active: &[Rdna2Instruction]) -> Option<(u32, u32)> {
    let cfg = ControlFlowGraph::from_instructions(active);
    let entry = cfg.entry()?;
    let num_blocks = cfg.blocks.len();
    let mut block_in: Vec<Option<MeshConstState>> = vec![None; num_blocks];
    let mut visits: Vec<u8> = vec![0; num_blocks];
    let mut worklist: BTreeSet<BlockId> = BTreeSet::new();

    block_in[entry] = Some(MeshConstState::entry());
    worklist.insert(entry);

    while let Some(bid) = worklist.pop_first() {
        if visits[bid] >= 16 {
            continue;
        }
        visits[bid] += 1;
        let block = &cfg.blocks[bid];
        if block.synthetic_exit {
            continue;
        }
        let Some(mut state) = block_in[bid].clone() else {
            continue;
        };
        for inst_idx in block.instr_range.clone() {
            if let Some(inst) = active.get(inst_idx) {
                state.step(inst);
            }
        }
        for succ in block.terminator.successors() {
            if cfg.blocks.get(succ).is_none_or(|b| b.synthetic_exit) {
                continue;
            }
            match &mut block_in[succ] {
                None => {
                    block_in[succ] = Some(state.clone());
                    worklist.insert(succ);
                }
                Some(existing) => {
                    if existing.join_from(&state) {
                        worklist.insert(succ);
                    }
                }
            }
        }
    }

    let mut saw_nonzero = false;
    let mut max_verts: u32 = 0;
    let mut max_prims: u32 = 0;

    for (bid, block) in cfg.blocks.iter().enumerate() {
        if block.synthetic_exit {
            continue;
        }
        let Some(mut state) = block_in[bid].clone() else {
            continue;
        };
        for inst_idx in block.instr_range.clone() {
            let Some(inst) = active.get(inst_idx) else {
                continue;
            };
            if inst.truncated {
                continue;
            }
            if let Rdna2Detail::Sopp { op, simm16, .. } = inst.detail
                && matches!(op, 0x10 | 0x11)
                && sendmsg_id(simm16) == SENDMSG_ID_GS_ALLOC_REQ
            {
                let m0 = state.m0.as_const()?;
                let verts = m0 & 0x7FF;
                let prims = (m0 >> 12) & 0x7FF;
                if verts == 0 && prims == 0 {
                    // Culled zero-primitive early-exit SetMeshOutputCounts(0, 0).
                    continue;
                }
                if !(1..=MAX_MESH_VERTICES).contains(&verts)
                    || !(1..=MAX_MESH_PRIMITIVES).contains(&prims)
                {
                    return None;
                }
                saw_nonzero = true;
                max_verts = max_verts.max(verts);
                max_prims = max_prims.max(prims);
            } else {
                state.step(inst);
            }
        }
    }

    if saw_nonzero {
        Some((max_verts, max_prims))
    } else {
        None
    }
}

/// Compute exact per-instruction CFG reachability matching `wgsl_emit::translate_rdna2_to_wgsl`.
///
/// Straight-line programs (`real_block_count <= 1 && !has_branch`) execute every instruction in
/// `active`; structured-CFG programs only execute blocks reachable from `cfg.entry()`. Used to
/// prevent unreachable `flat_load`/`bvh` islands from falsely claiming 6 `rt_arena` group-3
/// storage-buffer slots (which are runtime-owned and cannot be pruned by post-opt compaction).
fn compute_cfg_reachable_insts(active: &[Rdna2Instruction]) -> Vec<bool> {
    if active.is_empty() {
        return Vec::new();
    }
    let cfg = ControlFlowGraph::from_instructions(active);
    let real_block_count = cfg.blocks.iter().filter(|b| !b.synthetic_exit).count();
    let has_branch = active.iter().any(|inst| {
        matches!(inst.detail, Rdna2Detail::Sopp { op, .. } if BranchKind::from_sopp_op(op).is_some())
    });
    if real_block_count <= 1 && !has_branch {
        return vec![true; active.len()];
    }
    let Some(entry) = cfg.entry() else {
        return vec![false; active.len()];
    };
    let mut visited = vec![false; cfg.blocks.len()];
    let mut worklist = vec![entry];
    let mut reachable_inst = vec![false; active.len()];
    while let Some(bid) = worklist.pop() {
        if bid >= visited.len() || visited[bid] {
            continue;
        }
        visited[bid] = true;
        let block = &cfg.blocks[bid];
        if block.synthetic_exit {
            continue;
        }
        for inst_idx in block.instr_range.clone() {
            if inst_idx < reachable_inst.len() {
                reachable_inst[inst_idx] = true;
            }
        }
        for succ in block.terminator.successors() {
            if succ < visited.len() && !visited[succ] {
                worklist.push(succ);
            }
        }
    }
    reachable_inst
}

pub(super) fn plan_program(
    shader_bytes: &[u8],
    summary: &Rdna2ProgramSummary,
    instructions: &[Rdna2Instruction],
    options: &Rdna2TranslateOptions,
) -> ProgramPlan {
    let is_mesh = options.stage == Rdna2StageOverride::Mesh
        || (options.stage == Rdna2StageOverride::Auto
            && summary.inferred_stage == Rdna2InferredStage::Mesh);
    let stage = resolve_stage(summary.inferred_stage, options.stage);
    let entry_point = match &options.entry_point {
        Some(custom) => sanitize_wgsl_ident(custom, default_entry_point(stage)),
        None => default_entry_point(stage).to_string(),
    };

    // Determine effective instruction slice (stop at first s_endpgm if no branch targets past it).
    let max_branch_target = summary
        .branches
        .iter()
        .map(|b| b.target_offset)
        .max()
        .unwrap_or(-1);
    let mut active_inst_count = instructions.len();
    for (idx, inst) in instructions.iter().enumerate() {
        if let Rdna2Detail::Sopp { op, .. } = inst.detail
            && matches!(op, 0x01 | 0x1B | 0x1E)
            && max_branch_target <= inst.offset as i64
        {
            active_inst_count = idx + 1;
            break;
        }
    }

    let active = &instructions[..active_inst_count];
    let reachable_inst = compute_cfg_reachable_insts(active);
    let mut desc_analysis = analyze_vsharp_indirections(shader_bytes, active, stage, is_mesh);
    let compute_pgm_rsrc2 = options.fssm_meta.as_ref().and_then(|m| m.cs_pgm_rsrc2);
    if stage == ShaderStage::Compute && !is_mesh {
        let tgid_overlap_mask = detect_speculative_tgid_overlap_mask(
            active,
            options.workgroup_id_sgpr_base,
            compute_pgm_rsrc2,
            &desc_analysis,
        );
        if tgid_overlap_mask != 0 {
            desc_analysis = analyze_vsharp_indirections_with_excluded_user_sgprs(
                shader_bytes,
                active,
                stage,
                is_mesh,
                tgid_overlap_mask,
            );
        }
    }
    super::index_chain::attach_index_chains(active, stage, is_mesh, &mut desc_analysis);
    super::lane_tex_expand::expand_bounded_lane_indexed_textures(active, stage, is_mesh, &mut desc_analysis);
    super::samp_dispatch::filter_samp_dispatches_for_limit(
        active,
        &reachable_inst,
        &desc_analysis.inst_samp_keys,
        &mut desc_analysis.inst_samp_dispatches,
        &mut desc_analysis.inst_samp_unresolved_reasons,
    );
    let vsharp_fetch_insts = desc_analysis.vsharp_fetch_insts;
    let rodata_smem_const_loads = desc_analysis.rodata_smem_const_loads;
    let mut rodata_pools: Vec<RodataPoolPlan> = Vec::new();
    let mut rodata_pool_ids: BTreeMap<RodataPoolSpec, usize> = BTreeMap::new();
    let mut intern_rodata_pool = |spec: RodataPoolSpec| -> Option<usize> {
        if let Some(&id) = rodata_pool_ids.get(&spec) {
            return Some(id);
        }
        let dwords = extract_rodata_pool_dwords(shader_bytes, spec)?;
        let id = rodata_pools.len();
        rodata_pools.push(RodataPoolPlan {
            byte_offset: spec.byte_offset,
            dwords,
        });
        rodata_pool_ids.insert(spec, id);
        Some(id)
    };
    let mut rodata_smem_pool_loads: BTreeMap<usize, usize> = BTreeMap::new();
    for (&inst_idx, &spec) in &desc_analysis.rodata_smem_pool_loads {
        if let Some(pool_id) = intern_rodata_pool(spec) {
            rodata_smem_pool_loads.insert(inst_idx, pool_id);
        }
    }
    let mut rodata_buf_loads: BTreeMap<usize, usize> = BTreeMap::new();
    for (&inst_idx, &spec) in &desc_analysis.rodata_buf_loads {
        if let Some(pool_id) = intern_rodata_pool(spec) {
            rodata_buf_loads.insert(inst_idx, pool_id);
        }
    }
    let indirect_smem_cbv_keys = desc_analysis.indirect_smem_cbv_keys;
    let mut vertex_storage_buf_insts = desc_analysis.vertex_storage_buf_insts;
    let vertex_fetch_vb_slots = desc_analysis.vertex_fetch_vb_slots;

    let mut cbv_usage: BTreeMap<CbvKey, CbvUsage> = BTreeMap::new();
    let mut cbv_unresolved_reasons: BTreeMap<CbvKey, UnresolvedReason> = BTreeMap::new();
    let mut tex_unresolved_reasons: BTreeMap<ResourceKey, UnresolvedReason> = BTreeMap::new();
    let mut samp_unresolved_reasons: BTreeMap<ResourceKey, UnresolvedReason> = BTreeMap::new();
    let mut storage_buf_unresolved_reasons: BTreeMap<ResourceKey, UnresolvedReason> =
        BTreeMap::new();
    let mut storage_tex_unresolved_reasons: BTreeMap<ResourceKey, UnresolvedReason> =
        BTreeMap::new();
    let mut tex_dims: BTreeMap<ResourceKey, TexDim> = BTreeMap::new();
    let mut tex_has_compare: BTreeSet<ResourceKey> = BTreeSet::new();
    let mut tex_has_non_compare: BTreeSet<ResourceKey> = BTreeSet::new();
    let mut tex_has_load: BTreeSet<ResourceKey> = BTreeSet::new();
    // Textures read through a sampler (sample / gather / compare): these stay `f32`.
    let mut tex_has_sample: BTreeSet<ResourceKey> = BTreeSet::new();
    let mut samp_rsrc_set: BTreeSet<ResourceKey> = BTreeSet::new();
    let mut samp_has_compare: BTreeSet<ResourceKey> = BTreeSet::new();
    let mut samp_has_non_compare: BTreeSet<ResourceKey> = BTreeSet::new();
    let mut compare_tex_samp_pairs: BTreeSet<(ResourceKey, ResourceKey)> = BTreeSet::new();
    let mut storage_buf_usage: BTreeMap<ResourceKey, bool> = BTreeMap::new();
    let mut non_atomic_storage_buf_keys: BTreeSet<ResourceKey> = BTreeSet::new();
    let mut lowered_atomic_storage_buf_keys: BTreeSet<ResourceKey> = BTreeSet::new();
    let mut unlowered_atomic_storage_buf_keys: BTreeSet<ResourceKey> = BTreeSet::new();
    let mut storage_tex_dims: BTreeMap<ResourceKey, TexDim> = BTreeMap::new();
    // Dead-only bindings from CFG-unreachable blocks are tracked separately so unreachable
    // instructions can never upgrade writability, atomicness, dimensions, compare mode, or
    // unresolved reasons on any CFG-reachable binding, while still letting post-lowering
    // `compact_module_bindings` account for dead-only bindings.
    let mut dead_cbv_usage: BTreeMap<CbvKey, CbvUsage> = BTreeMap::new();
    let mut dead_tex_dims: BTreeMap<ResourceKey, TexDim> = BTreeMap::new();
    let mut dead_samp_rsrc_set: BTreeSet<ResourceKey> = BTreeSet::new();
    let mut dead_storage_buf_usage: BTreeMap<ResourceKey, bool> = BTreeMap::new();
    let mut dead_storage_tex_dims: BTreeMap<ResourceKey, TexDim> = BTreeMap::new();
    let mut smem_rbw_base_sgprs: BTreeSet<u8> = BTreeSet::new();
    let mut uses_lds = false;
    let mut uses_lds_atomics = false;
    let mut uses_wave_lds = false;
    let is_wave32 = detect_wave32_program(active);
    let subgroups_active = options.wave_emul_mode == WaveEmulMode::Subgroups
        && matches!(stage, ShaderStage::Compute | ShaderStage::Fragment);
    let wave64_ballot = subgroups_active && !is_wave32;
    let mut has_buffer_fetch = false;
    let mut first_swappc_idx: Option<usize> = None;
    let mut vertex_buf_fetches: BTreeMap<(u32, u16), VertexFetchPlan> = BTreeMap::new();
    let mut frag_attr_set: BTreeSet<u8> = BTreeSet::new();
    let mut frag_attr_interp: BTreeMap<u8, FragAttrInterp> = BTreeMap::new();
    let mut frag_attr_f32_channels: BTreeSet<(u8, u8)> = BTreeSet::new();
    let mut frag_attr_f16_low_channels: BTreeSet<(u8, u8)> = BTreeSet::new();
    let mut frag_attr_f16_high_channels: BTreeSet<(u8, u8)> = BTreeSet::new();
    let mut vs_param_set: BTreeSet<u8> = BTreeSet::new();
    let mut has_param15_export = false;
    let mut ps_mrt_set: BTreeSet<u8> = BTreeSet::new();
    let mut ps_exports_depth = false;
    let mut ps_exports_sample_mask = false;

    let mut vgprs: BTreeSet<u8> = BTreeSet::new();
    let mut sgprs: BTreeSet<u8> = BTreeSet::new();
    let mut lane_spill_slots: BTreeSet<(u8, u8)> = BTreeSet::new();
    let mut written_vgprs: BTreeSet<u8> = BTreeSet::new();
    let mut read_before_write_vgprs: BTreeSet<u8> = BTreeSet::new();
    let mut written_sgprs: BTreeSet<u8> = BTreeSet::new();
    let mut read_before_write_sgprs: BTreeSet<u8> = BTreeSet::new();
    let mut needs_vcc = false;
    let mut needs_vcc_hi = false;
    let mut vcc_lo_scalar_written = false;
    let mut needs_scc = false;
    let mut needs_exec = false;

    // Record a source operand read (register usage, read-before-write, VCC/VCC_HI/SCC needs).
    macro_rules! record_src {
        ($src:expr) => {
            record_src_usage(
                $src,
                &mut vgprs,
                &mut sgprs,
                &written_vgprs,
                &mut read_before_write_vgprs,
                &written_sgprs,
                &mut read_before_write_sgprs,
                &mut needs_vcc,
                &mut needs_vcc_hi,
                wave64_ballot,
                &mut needs_scc,
            )
        };
    }
    // Record the high half of a 64-bit SGPR (`s[n:n+1]`) or VGPR (`v[n:n+1]`) pair source.
    macro_rules! record_src_pair_hi {
        ($src:expr) => {{
            let src: u16 = $src;
            if src <= 104 || (256..=510).contains(&src) {
                record_src!(src + 1);
            }
        }};
    }

    for (inst_idx, inst) in active.iter().enumerate() {
        if inst.truncated {
            continue;
        }
        let is_reachable = reachable_inst[inst_idx];
        match &inst.detail {
            Rdna2Detail::Sopc {
                op, ssrc0, ssrc1, ..
            } => {
                record_src!(u16::from(*ssrc0));
                record_src!(u16::from(*ssrc1));
                let (pair0, pair1) = sopc_src_pair_widths(*op);
                if pair0 {
                    record_src_pair_hi!(u16::from(*ssrc0));
                }
                if pair1 {
                    record_src_pair_hi!(u16::from(*ssrc1));
                }
                needs_scc = true;
            }
            Rdna2Detail::Sop1 {
                op, sdst, ssrc0, ..
            } => {
                if stage == ShaderStage::Vertex && *op == 0x21 {
                    // `s_swappc_b64`: Xbox FSSM vertex fetch shader call. Handled directly by
                    // synthesized `@location(k)` VsIn attribute loads; do not pollute SGPRs with
                    // the fetch-shader pointer pair (`s[4:5]`).
                    first_swappc_idx.get_or_insert(inst_idx);
                    continue;
                }
                record_src!(u16::from(*ssrc0));
                if matches!(*sdst, 126 | 127) {
                    // `exec_lo` / `exec_hi` / `exec` destination (e.g. `s_mov_b64 exec, s[0:1]`).
                    needs_exec = true;
                }
                if let Some(write) = classify_exec_mask_op(inst) {
                    // `s_*_saveexec_*` / `s_andn{1,2}_wrexec_*`: read `exec`, write `exec`,
                    // `sdst` (an SGPR pair for `_b64`) and `scc`.
                    needs_exec = true;
                    needs_scc = true;
                    if write.wave64 {
                        record_src_pair_hi!(u16::from(*ssrc0));
                    }
                    if *sdst <= 105 {
                        sgprs.insert(*sdst);
                        written_sgprs.insert(*sdst);
                        if write.wave64 && *sdst <= 104 {
                            sgprs.insert(*sdst + 1);
                            written_sgprs.insert(*sdst + 1);
                        }
                    } else if *sdst == 106 {
                        needs_vcc = true;
                        if !write.wave64 {
                            vcc_lo_scalar_written = true;
                        }
                    } else if *sdst == 107 && !write.wave64 {
                        needs_vcc_hi = true;
                    }
                } else if sop1_reads_pair(*op) || sop1_writes_pair(*op) {
                    if matches!(*op, 0x06 | 0x08 | 0x0E | 0x10 | 0x2D) {
                        needs_scc = true;
                    }
                    if sop1_reads_pair(*op) && *ssrc0 <= 104 {
                        let hi = *ssrc0 + 1;
                        sgprs.insert(hi);
                        if !written_sgprs.contains(&hi) {
                            read_before_write_sgprs.insert(hi);
                        }
                    }
                    if matches!(*op, 0x06 | 0x1C | 0x1E) {
                        if *sdst <= 105 {
                            sgprs.insert(*sdst);
                            if !written_sgprs.contains(sdst) {
                                read_before_write_sgprs.insert(*sdst);
                            }
                        }
                        if *sdst <= 104 {
                            let hi = *sdst + 1;
                            sgprs.insert(hi);
                            if !written_sgprs.contains(&hi) {
                                read_before_write_sgprs.insert(hi);
                            }
                        }
                    }
                    if sop1_writes_pair(*op) {
                        if *sdst <= 104 {
                            sgprs.insert(*sdst);
                            sgprs.insert(*sdst + 1);
                            written_sgprs.insert(*sdst);
                            written_sgprs.insert(*sdst + 1);
                        } else if *sdst == 105 {
                            sgprs.insert(105);
                            written_sgprs.insert(105);
                        } else if *sdst == 106 {
                            needs_vcc = true;
                        }
                    } else if *sdst <= 105 {
                        sgprs.insert(*sdst);
                        written_sgprs.insert(*sdst);
                    } else if *sdst == 106 {
                        needs_vcc = true;
                        vcc_lo_scalar_written = true;
                    } else if *sdst == 107 {
                        needs_vcc_hi = true;
                    }
                } else {
                    if matches!(*op, 0x05 | 0x1B | 0x1D) {
                        if *op == 0x05 {
                            needs_scc = true;
                        }
                        if *sdst <= 105 {
                            sgprs.insert(*sdst);
                            if !written_sgprs.contains(sdst) {
                                read_before_write_sgprs.insert(*sdst);
                            }
                        }
                    }
                    if *sdst <= 105 {
                        sgprs.insert(*sdst);
                        written_sgprs.insert(*sdst);
                    } else if *sdst == 106 {
                        needs_vcc = true;
                        vcc_lo_scalar_written = true;
                    } else if *sdst == 107 {
                        needs_vcc_hi = true;
                    }
                }
            }
            Rdna2Detail::Sopk { op, sdst, .. } => {
                if matches!(*op, 0x03..=0x0E) {
                    needs_scc = true;
                    record_src!(u16::from(*sdst));
                } else if *sdst <= 105 {
                    if matches!(*op, 0x0F | 0x10) && !written_sgprs.contains(sdst) {
                        read_before_write_sgprs.insert(*sdst);
                    }
                    sgprs.insert(*sdst);
                    written_sgprs.insert(*sdst);
                } else if *sdst == 106 {
                    needs_vcc = true;
                    vcc_lo_scalar_written = true;
                } else if *sdst == 107 {
                    needs_vcc_hi = true;
                }
            }
            Rdna2Detail::Sop2 {
                op,
                sdst,
                ssrc0,
                ssrc1,
                ..
            } => {
                record_src!(u16::from(*ssrc0));
                record_src!(u16::from(*ssrc1));
                let (pair0, pair1) = sop2_src_pair_widths(*op);
                if pair0 {
                    record_src_pair_hi!(u16::from(*ssrc0));
                }
                if pair1 {
                    record_src_pair_hi!(u16::from(*ssrc1));
                }
                if matches!(*op, 0x04 | 0x05 | 0x0A | 0x0B) {
                    // s_addc_u32 / s_subb_u32 / s_cselect_b32 / s_cselect_b64 read SCC
                    needs_scc = true;
                }
                if matches!(*sdst, 126 | 127) {
                    // `exec_lo` / `exec_hi` / `exec` destination (e.g. `s_or_b32 exec_lo, exec_lo, s0`).
                    needs_exec = true;
                }
                let writes_pair = pair0 || *op == 0x25;
                if writes_pair && *sdst <= 104 {
                    // 64-bit SGPR pair destination
                    sgprs.insert(*sdst);
                    sgprs.insert(*sdst + 1);
                    written_sgprs.insert(*sdst);
                    written_sgprs.insert(*sdst + 1);
                } else if *sdst <= 105 {
                    sgprs.insert(*sdst);
                    written_sgprs.insert(*sdst);
                } else if *sdst == 106 {
                    needs_vcc = true;
                    if !writes_pair {
                        vcc_lo_scalar_written = true;
                    }
                } else if *sdst == 107 && !writes_pair {
                    needs_vcc_hi = true;
                }
            }
            Rdna2Detail::Smem {
                op,
                sdata,
                sbase,
                soffset,
                offset,
                ..
            } => {
                if smem_load_dword_count(*op).is_some() || matches!(*op, 0x10..=0x13 | 0x18..=0x1B)
                {
                    let base_count: u8 = if matches!(*op, 0x08..=0x0C | 0x18..=0x1B) {
                        4
                    } else {
                        2
                    };
                    if let Some(base_reg) = checked_descriptor_sgpr(*sbase, 2) {
                        for k in 0..base_count {
                            if let Some(r) = checked_sgpr_reg(base_reg, k)
                                && r < 32
                                && !written_sgprs.contains(&r)
                            {
                                smem_rbw_base_sgprs.insert(r);
                            }
                        }
                    }
                }
                if vsharp_fetch_insts.contains(&inst_idx) {
                    if let Some(count) = smem_load_dword_count(*op) {
                        for k in 0..count {
                            if let Some(reg) = checked_sgpr_reg(*sdata, k) {
                                written_sgprs.insert(reg);
                            }
                        }
                    }
                    continue;
                }
                if rodata_smem_const_loads.contains_key(&inst_idx) {
                    if let Some(count) = smem_load_dword_count(*op) {
                        for k in 0..count {
                            if let Some(reg) = checked_sgpr_reg(*sdata, k) {
                                sgprs.insert(reg);
                                written_sgprs.insert(reg);
                            }
                        }
                    }
                    continue;
                }
                if rodata_smem_pool_loads.contains_key(&inst_idx) {
                    if let Some(count) = smem_load_dword_count(*op) {
                        if *soffset <= 105 {
                            sgprs.insert(*soffset);
                            if !written_sgprs.contains(soffset) {
                                read_before_write_sgprs.insert(*soffset);
                            }
                        }
                        for k in 0..count {
                            if let Some(reg) = checked_sgpr_reg(*sdata, k) {
                                sgprs.insert(reg);
                                written_sgprs.insert(reg);
                            }
                        }
                    }
                    continue;
                }
                if let Some(count) = smem_load_dword_count(*op) {
                    let is_dynamic = *soffset <= 105 || *soffset == 124;
                    let is_buffer_load = matches!(*op, 0x08..=0x0C);
                    if *soffset <= 105 {
                        sgprs.insert(*soffset);
                        if !written_sgprs.contains(soffset) {
                            read_before_write_sgprs.insert(*soffset);
                        }
                    }
                    let base_word = if *offset > 0 {
                        (*offset as u32) / 4
                    } else {
                        0
                    };
                    let loaded_dwords = if *sdata <= 105 {
                        u32::from(count).min(u32::from(106 - *sdata))
                    } else {
                        u32::from(count)
                    }
                    .max(1);
                    let highest_dword = base_word.saturating_add(loaded_dwords - 1);
                    let highest_vec4 = highest_dword / 4;
                    let cbv_key = indirect_smem_cbv_keys
                        .get(&inst_idx)
                        .copied()
                        .unwrap_or(CbvKey::raw(*sbase));
                    let target_cbv_usage = if is_reachable {
                        &mut cbv_usage
                    } else {
                        &mut dead_cbv_usage
                    };
                    target_cbv_usage
                        .entry(cbv_key)
                        .and_modify(|usage| {
                            usage.max_vec4_index = usage.max_vec4_index.max(highest_vec4);
                            usage.has_dynamic_offset |= is_dynamic;
                            usage.has_static_offset |= !is_dynamic;
                            usage.has_buffer_load |= is_buffer_load;
                        })
                        .or_insert(CbvUsage {
                            max_vec4_index: highest_vec4,
                            has_dynamic_offset: is_dynamic,
                            has_static_offset: !is_dynamic,
                            has_buffer_load: is_buffer_load,
                        });
                    if is_reachable
                        && !desc_analysis.cbv_sources.contains_key(&cbv_key)
                        && let Some(&reason) =
                            desc_analysis.inst_cbv_unresolved_reasons.get(&inst_idx)
                    {
                        cbv_unresolved_reasons
                            .entry(cbv_key)
                            .and_modify(|cur| *cur = join_unresolved_reason(*cur, reason))
                            .or_insert(reason);
                    }
                    for k in 0..count {
                        if let Some(reg) = checked_sgpr_reg(*sdata, k) {
                            sgprs.insert(reg);
                            written_sgprs.insert(reg);
                        }
                    }
                }
            }
            Rdna2Detail::Vop1 {
                op,
                vdst,
                src0,
                literal,
            } => {
                if !matches!(op, 0x00 | 0x1B | 0x41) {
                    let eff_src0 = if *src0 == 0xF9
                        && let Some(w1) = *literal
                    {
                        sdwa_src0_operand(w1)
                    } else if is_dpp_src0(*src0)
                        && let Some(w1) = *literal
                    {
                        dpp_src0_operand(w1)
                    } else {
                        *src0
                    };
                    record_src!(eff_src0);
                    if *op == 0x02 {
                        let sd = *vdst & 0x7F;
                        if sd <= 105 {
                            sgprs.insert(sd);
                            written_sgprs.insert(sd);
                        } else if sd == 106 {
                            needs_vcc = true;
                            vcc_lo_scalar_written = true;
                        } else if sd == 107 {
                            needs_vcc_hi = true;
                        } else if matches!(sd, 126 | 127) {
                            needs_exec = true;
                        }
                    } else if *op == 0x65 {
                        // v_swap_b32 vdst, vsrc0: reads AND writes both VGPRs
                        record_src!(256 + u16::from(*vdst));
                        vgprs.insert(*vdst);
                        written_vgprs.insert(*vdst);
                        if (256..=511).contains(&eff_src0) {
                            let vsrc = (eff_src0 - 256) as u8;
                            vgprs.insert(vsrc);
                            written_vgprs.insert(vsrc);
                        }
                    } else {
                        vgprs.insert(*vdst);
                        written_vgprs.insert(*vdst);
                    }
                }
            }
            Rdna2Detail::Vopc {
                op,
                vsrc1,
                src0,
                literal,
            } => {
                let (eff_src0, eff_src1) = if *src0 == 0xF9
                    && let Some(w1) = *literal
                {
                    (sdwa_src0_operand(w1), sdwa_src1_operand(w1, *vsrc1))
                } else if is_dpp_src0(*src0)
                    && let Some(w1) = *literal
                {
                    (dpp_src0_operand(w1), 256 + u16::from(*vsrc1))
                } else {
                    (*src0, 256 + u16::from(*vsrc1))
                };
                record_src!(eff_src0);
                record_src!(eff_src1);
                if (*op & 0x10) != 0 {
                    needs_exec = true;
                } else if let Some(sd) = vopc_sdwab_sdst(*op, *src0, *literal) {
                    if sd <= MAX_SGPR_INDEX {
                        sgprs.insert(sd);
                        written_sgprs.insert(sd);
                    } else if sd == 106 {
                        needs_vcc = true;
                    } else if sd == 107 && is_wave32 {
                        needs_vcc_hi = true;
                    }
                } else {
                    needs_vcc = true;
                }
            }
            Rdna2Detail::Vop2 {
                op,
                vdst,
                vsrc1,
                src0,
                literal,
            } => {
                let (eff_src0, eff_src1) = if *src0 == 0xF9
                    && !vop2_is_madk(*op)
                    && let Some(w1) = *literal
                {
                    (sdwa_src0_operand(w1), sdwa_src1_operand(w1, *vsrc1))
                } else if is_dpp_src0(*src0)
                    && !vop2_is_madk(*op)
                    && let Some(w1) = *literal
                {
                    (dpp_src0_operand(w1), 256 + u16::from(*vsrc1))
                } else {
                    (*src0, 256 + u16::from(*vsrc1))
                };
                record_src!(eff_src0);
                record_src!(eff_src1);
                if matches!(op, 0x02 | 0x06 | 0x1F | 0x2B | 0x36 | 0x3C) {
                    // v_dot2c_f32_f16 / v_fmac* / v_mac_f32 / v_pk_fmac_f16 read vdst as accumulator
                    record_src!(256 + u16::from(*vdst));
                }
                if matches!(op, 0x00 | 0x01) || vop2_is_co_ci(*op) {
                    // v_cndmask_b32 reads VCC; v_*_co_ci_u32 read carry-in from and write carry-out to VCC
                    needs_vcc = true;
                }
                vgprs.insert(*vdst);
                written_vgprs.insert(*vdst);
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
                if matches!(*op, 0x180 | 0x19B | 0x1C1) {
                    // v_nop / v_pipeflush / v_clrexcp promoted to VOP3 carry no register operands.
                    continue;
                }
                if vop3_is_interp_f16(*op) {
                    let (attr, attrchan, high) = decode_vop3_interp_attr(*src0);
                    if stage == ShaderStage::Fragment {
                        let clamped_attr = attr % MAX_INTER_STAGE_LOCATIONS;
                        frag_attr_set.insert(clamped_attr);
                        if high {
                            frag_attr_f16_high_channels.insert((clamped_attr, attrchan & 0x3));
                        } else {
                            frag_attr_f16_low_channels.insert((clamped_attr, attrchan & 0x3));
                        }
                        let interp = if (256..512).contains(src1) {
                            let bary_vgpr = (*src1 - 256) as u8;
                            if !written_vgprs.contains(&bary_vgpr) {
                                classify_vintrp_barycentric(bary_vgpr)
                            } else {
                                FragAttrInterp::default()
                            }
                        } else {
                            FragAttrInterp::default()
                        };
                        merge_frag_attr_interp(&mut frag_attr_interp, clamped_attr, interp);
                    }
                    vgprs.insert(*vdst);
                    written_vgprs.insert(*vdst);
                    continue;
                }
                record_src!(*src0);
                let is_unary = (0x180..=0x1FF).contains(op);
                if !is_unary {
                    record_src!(*src1);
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
                        | 0x36D..=0x373
                        | 0x377
                        | 0x378
                );
                if is_ternary {
                    record_src!(*src2);
                }
                if matches!(*op, 0x102 | 0x106 | 0x11F | 0x12B | 0x136 | 0x13C | 0x1E5) {
                    // VOP3-promoted accumulating VOP2 ops & v_swap_b32 read vdst
                    record_src!(256 + u16::from(*vdst));
                }
                let is_shift64 = matches!(*op, 0x2FF..=0x301);
                if is_shift64 {
                    // v_lshlrev_b64 / v_lshrrev_b64 / v_ashrrev_i64 read a 64-bit src1 pair
                    record_src_pair_hi!(*src1);
                }
                let is_pair_dst = is_shift64 || *op == 0x280;
                // Lane-mask SGPR destinations are written as canonical `(lo = lane bit, hi = 0)` pairs.
                let mut record_lane_mask_dst = |sd7: u8| {
                    if sd7 <= 105 {
                        sgprs.insert(sd7);
                        written_sgprs.insert(sd7);
                        if sd7 <= 104 {
                            sgprs.insert(sd7 + 1);
                            written_sgprs.insert(sd7 + 1);
                        }
                    } else if sd7 == 106 {
                        needs_vcc = true;
                    } else if sd7 == 107 && is_wave32 {
                        needs_vcc_hi = true;
                    }
                };
                if let Some(sd) = sdst {
                    record_lane_mask_dst(*sd & 0x7F);
                }
                if *op <= 0xFF {
                    if ((*op as u8) & 0x10) != 0 {
                        needs_exec = true;
                    } else {
                        record_lane_mask_dst(*vdst & 0x7F);
                    }
                } else if matches!(*op, 0x182 | 0x360) {
                    // v_readfirstlane_b32_e64 / v_readlane_b32: writes 32-bit scalar destination sdst
                    let sd = *vdst & 0x7F;
                    if sd <= 105 {
                        sgprs.insert(sd);
                        written_sgprs.insert(sd);
                    } else if sd == 106 {
                        needs_vcc = true;
                        if matches!(*op, 0x182 | 0x360) {
                            vcc_lo_scalar_written = true;
                        }
                    } else if sd == 107 {
                        needs_vcc_hi = true;
                    } else if matches!(sd, 126 | 127) {
                        needs_exec = true;
                    }
                } else if *op == 0x361 {
                    // v_writelane_b32 vdst, ssrc0, ssrc1: reserve per-(vgpr, lane) slot for const lane
                    if let Some(lane) = decode_const_lane_index(*src1, *literal) {
                        lane_spill_slots.insert((*vdst, lane));
                    }
                    vgprs.insert(*vdst);
                    written_vgprs.insert(*vdst);
                } else {
                    vgprs.insert(*vdst);
                    written_vgprs.insert(*vdst);
                    if *op == 0x1E5 && (256..=511).contains(src0) {
                        let vsrc = (*src0 - 256) as u8;
                        vgprs.insert(vsrc);
                        written_vgprs.insert(vsrc);
                    }
                    if matches!(*op, 0x377 | 0x378) && !subgroups_active && stage == ShaderStage::Compute {
                        uses_wave_lds = true;
                    }
                    if is_pair_dst && *vdst < 255 {
                        vgprs.insert(*vdst + 1);
                        written_vgprs.insert(*vdst + 1);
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
                record_src!(*src0);
                record_src!(*src1);
                if vop3p_is_ternary(*op) {
                    record_src!(*src2);
                }
                vgprs.insert(*vdst);
                written_vgprs.insert(*vdst);
            }
            Rdna2Detail::Vintrp {
                op,
                vdst,
                attr,
                attrchan,
                vsrc,
                ..
            } => {
                if stage == ShaderStage::Fragment {
                    let clamped_attr = *attr % MAX_INTER_STAGE_LOCATIONS;
                    frag_attr_set.insert(clamped_attr);
                    frag_attr_f32_channels.insert((clamped_attr, *attrchan & 0x3));
                    let interp = if *op == 2 {
                        // v_interp_mov_f32 (p0/p10/p20) -> flat interpolation
                        FragAttrInterp {
                            interpolation: Interpolation::Flat,
                            sampling: None,
                        }
                    } else if !written_vgprs.contains(vsrc) {
                        classify_vintrp_barycentric(*vsrc)
                    } else {
                        FragAttrInterp::default()
                    };
                    merge_frag_attr_interp(&mut frag_attr_interp, clamped_attr, interp);
                }
                vgprs.insert(*vdst);
                written_vgprs.insert(*vdst);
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
                vdata, srsrc, ssamp, glc, ..
            } => {
                if let Some(addr_count) = mimg_bvh_addr_vgpr_count(*op, *a16) {
                    if stage != ShaderStage::Vertex && !is_mesh {
                        let srsrc_base = srsrc.saturating_mul(4);
                        for k in 0..4u8 {
                            if let Some(reg) = checked_sgpr_reg(srsrc_base, k) {
                                sgprs.insert(reg);
                                if !written_sgprs.contains(&reg) {
                                    read_before_write_sgprs.insert(reg);
                                }
                            }
                        }
                        for a in 0..addr_count {
                            if let Some(reg) = mimg_addr_vgpr(*vaddr, *nsize, nsa_vaddrs, a) {
                                vgprs.insert(reg);
                                if !written_vgprs.contains(&reg) {
                                    read_before_write_vgprs.insert(reg);
                                }
                            }
                        }
                        for d in 0..4u8 {
                            if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                                vgprs.insert(reg);
                                written_vgprs.insert(reg);
                            }
                        }
                    }
                } else if let Some(layout) = mimg_addr_layout(*op) {
                    let eff_mask = if *dmask == 0 { 0xF } else { *dmask };
                    let comp_cnt = if layout.is_gather4 {
                        4
                    } else {
                        eff_mask.count_ones()
                    };
                    let data_vgprs = (if *d16 { comp_cnt.div_ceil(2) } else { comp_cnt } as u8).max(if *op == 0x10 { 2 } else { 0 });
                    if layout.is_get_lod {
                        for d in 0..data_vgprs {
                            if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                                vgprs.insert(reg);
                                written_vgprs.insert(reg);
                            }
                        }
                        continue;
                    }
                    let tex_dim = if layout.is_store || layout.is_load {
                        TexDim::from_storage_mimg_dim(*dim)
                    } else {
                        TexDim::from_mimg_dim(*dim)
                    };
                    let addr_vgprs =
                        mimg_effective_addr_vgpr_count(layout, *dim, tex_dim, *a16);
                    if layout.is_store {
                        if stage != ShaderStage::Vertex {
                            let target_stex = if is_reachable {
                                &mut storage_tex_dims
                            } else {
                                &mut dead_storage_tex_dims
                            };
                            if let Some(dispatch) =
                                desc_analysis.inst_storage_tex_dispatches.get(&inst_idx)
                            {
                                match dispatch {
                                    StorageDispatch::TwoWayChoice { keys, .. } => {
                                        for &k in keys {
                                            target_stex
                                                .entry(k)
                                                .and_modify(|d| *d = d.merge(tex_dim))
                                                .or_insert(tex_dim);
                                        }
                                    }
                                    StorageDispatch::BoundedIndexed { keys, .. } => {
                                        for &k in keys {
                                            target_stex
                                                .entry(k)
                                                .and_modify(|d| *d = d.merge(tex_dim))
                                                .or_insert(tex_dim);
                                        }
                                    }
                                }
                            } else {
                                let key = desc_analysis
                                    .inst_storage_tex_keys
                                    .get(&inst_idx)
                                    .copied()
                                    .unwrap_or(ResourceKey::RawSlot(*srsrc));
                                target_stex
                                    .entry(key)
                                    .and_modify(|d| *d = d.merge(tex_dim))
                                    .or_insert(tex_dim);
                                if is_reachable
                                    && key.to_source().is_none()
                                    && let Some(&reason) = desc_analysis
                                        .inst_storage_tex_unresolved_reasons
                                        .get(&inst_idx)
                                {
                                    storage_tex_unresolved_reasons
                                        .entry(key)
                                        .and_modify(|cur| {
                                            *cur = join_unresolved_reason(*cur, reason)
                                        })
                                        .or_insert(reason);
                                }
                            }
                            for a in 0..addr_vgprs {
                                if let Some(reg) = mimg_addr_vgpr(*vaddr, *nsize, nsa_vaddrs, a) {
                                    vgprs.insert(reg);
                                    if !written_vgprs.contains(&reg) {
                                        read_before_write_vgprs.insert(reg);
                                    }
                                }
                            }
                            for d in 0..data_vgprs {
                                if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                                    vgprs.insert(reg);
                                    if !written_vgprs.contains(&reg) {
                                        read_before_write_vgprs.insert(reg);
                                    }
                                    if layout.is_atomic && *glc && d == 0 { written_vgprs.insert(reg); }
                                }
                            }
                        }
                    } else {
                        if let Some(dispatch) = desc_analysis.inst_tex_dispatches.get(&inst_idx) {
                            let target_tex = if is_reachable {
                                &mut tex_dims
                            } else {
                                &mut dead_tex_dims
                            };
                            let keys: &[ResourceKey] = match dispatch {
                                StorageDispatch::TwoWayChoice { keys, .. } => keys.as_slice(),
                                StorageDispatch::BoundedIndexed { keys, .. } => keys.as_slice(),
                            };
                            for &k in keys {
                                target_tex
                                    .entry(k)
                                    .and_modify(|d| *d = d.merge(tex_dim))
                                    .or_insert(tex_dim);
                                if is_reachable {
                                    if layout.is_load {
                                        tex_has_load.insert(k);
                                        tex_has_non_compare.insert(k);
                                    } else if layout.compare_off.is_some() {
                                        tex_has_compare.insert(k);
                                        tex_has_sample.insert(k);
                                    } else {
                                        tex_has_non_compare.insert(k);
                                        tex_has_sample.insert(k);
                                    }
                                }
                            }
                            if !layout.is_load {
                                super::samp_dispatch::record_mimg_sampler_usage(
                                    inst_idx,
                                    *ssamp,
                                    is_reachable,
                                    layout.compare_off.is_some(),
                                    keys,
                                    &desc_analysis.inst_samp_keys,
                                    &desc_analysis.inst_samp_dispatches,
                                    &desc_analysis.inst_samp_unresolved_reasons,
                                    &mut samp_rsrc_set,
                                    &mut dead_samp_rsrc_set,
                                    &mut samp_unresolved_reasons,
                                    &mut samp_has_compare,
                                    &mut samp_has_non_compare,
                                    &mut compare_tex_samp_pairs,
                                );
                            }
                        } else {
                            let key = desc_analysis
                                .inst_tex_keys
                                .get(&inst_idx)
                                .copied()
                                .unwrap_or(ResourceKey::RawSlot(*srsrc));
                            if is_reachable {
                                tex_dims
                                    .entry(key)
                                    .and_modify(|d| *d = d.merge(tex_dim))
                                    .or_insert(tex_dim);
                                if key.to_source().is_none()
                                    && let Some(&reason) =
                                        desc_analysis.inst_tex_unresolved_reasons.get(&inst_idx)
                                {
                                    tex_unresolved_reasons
                                        .entry(key)
                                        .and_modify(|cur| {
                                            *cur = join_unresolved_reason(*cur, reason)
                                        })
                                        .or_insert(reason);
                                }
                                if layout.is_load {
                                    tex_has_load.insert(key);
                                    tex_has_non_compare.insert(key);
                                } else {
                                    tex_has_sample.insert(key);
                                    if layout.compare_off.is_some() {
                                        tex_has_compare.insert(key);
                                    } else {
                                        tex_has_non_compare.insert(key);
                                    }
                                    super::samp_dispatch::record_mimg_sampler_usage(
                                        inst_idx,
                                        *ssamp,
                                        true,
                                        layout.compare_off.is_some(),
                                        &[key],
                                        &desc_analysis.inst_samp_keys,
                                        &desc_analysis.inst_samp_dispatches,
                                        &desc_analysis.inst_samp_unresolved_reasons,
                                        &mut samp_rsrc_set,
                                        &mut dead_samp_rsrc_set,
                                        &mut samp_unresolved_reasons,
                                        &mut samp_has_compare,
                                        &mut samp_has_non_compare,
                                        &mut compare_tex_samp_pairs,
                                    );
                                }
                            } else {
                                dead_tex_dims
                                    .entry(key)
                                    .and_modify(|d| *d = d.merge(tex_dim))
                                    .or_insert(tex_dim);
                                if !layout.is_load {
                                    super::samp_dispatch::record_mimg_sampler_usage(
                                        inst_idx,
                                        *ssamp,
                                        false,
                                        layout.compare_off.is_some(),
                                        &[key],
                                        &desc_analysis.inst_samp_keys,
                                        &desc_analysis.inst_samp_dispatches,
                                        &desc_analysis.inst_samp_unresolved_reasons,
                                        &mut samp_rsrc_set,
                                        &mut dead_samp_rsrc_set,
                                        &mut samp_unresolved_reasons,
                                        &mut samp_has_compare,
                                        &mut samp_has_non_compare,
                                        &mut compare_tex_samp_pairs,
                                    );
                                }
                            }
                        }
                        for a in 0..addr_vgprs {
                            if let Some(reg) = mimg_addr_vgpr(*vaddr, *nsize, nsa_vaddrs, a) {
                                vgprs.insert(reg);
                                if !written_vgprs.contains(&reg) {
                                    read_before_write_vgprs.insert(reg);
                                }
                            }
                        }
                        for d in 0..data_vgprs {
                            if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                                vgprs.insert(reg);
                                written_vgprs.insert(reg);
                            }
                        }
                    }
                }
            }
            Rdna2Detail::Mubuf {
                op,
                offset,
                offen,
                idxen,
                glc,
                vaddr,
                vdata,
                srsrc,
                soffset,
                ..
            } => {
                if stage == ShaderStage::Vertex && mubuf_is_store(*op) {
                    vertex_storage_buf_insts.insert(inst_idx);
                }
                if stage == ShaderStage::Vertex
                    && !vertex_storage_buf_insts.contains(&inst_idx)
                    && mubuf_load_components(*op).is_some()
                {
                    if let Some(comps) = mubuf_load_components(*op) {
                        has_buffer_fetch = true;
                        let vb_slot = vertex_fetch_vb_slots.get(&inst_idx).copied().unwrap_or(0);
                        let raw_fetch_fmt = mubuf_raw_dword_fetch_format(*op);
                        vertex_buf_fetches
                            .entry((vb_slot, *offset))
                            .and_modify(|p| {
                                if comps > p.components {
                                    p.components = comps;
                                    if raw_fetch_fmt.is_some() {
                                        p.fetch_format = raw_fetch_fmt;
                                    }
                                } else if p.fetch_format.is_none() && raw_fetch_fmt.is_some() {
                                    p.fetch_format = match p.components {
                                        1 => Some("float32"),
                                        2 => Some("float32x2"),
                                        3 => Some("float32x3"),
                                        4 => Some("float32x4"),
                                        _ => raw_fetch_fmt,
                                    };
                                }
                            })
                            .or_insert(VertexFetchPlan {
                                components: comps,
                                component_type: "f32",
                                fetch_format: raw_fetch_fmt,
                            });
                        for d in 0..comps {
                            if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                                vgprs.insert(reg);
                                written_vgprs.insert(reg);
                            }
                        }
                    }
                } else if let Some(buf_op) = mubuf_storage_op(*op) {
                    if stage == ShaderStage::Vertex {
                        vertex_storage_buf_insts.insert(inst_idx);
                    }
                    let writable = buf_op.is_store() && stage != ShaderStage::Vertex;
                    if rodata_buf_loads.contains_key(&inst_idx) {
                        // Lowered directly against an embedded `var<private>` `.rodata` pool;
                        // do not allocate a `@group/@binding` storage buffer slot.
                    } else if !is_reachable {
                        let key = desc_analysis
                            .inst_storage_buf_keys
                            .get(&inst_idx)
                            .copied()
                            .unwrap_or(ResourceKey::RawSlot(*srsrc));
                        dead_storage_buf_usage
                            .entry(key)
                            .and_modify(|w| *w |= writable)
                            .or_insert(writable);
                    } else if let Some(dispatch) =
                        desc_analysis.inst_storage_buf_dispatches.get(&inst_idx)
                    {
                        if !matches!(buf_op, StorageBufOpKind::StoreByte | StorageBufOpKind::StoreShort) {
                            let keys: &[ResourceKey] = match dispatch {
                                StorageDispatch::TwoWayChoice { keys, .. } => keys.as_slice(),
                                StorageDispatch::BoundedIndexed { keys, .. } => keys.as_slice(),
                            };
                            for &k in keys {
                                *storage_buf_usage.entry(k).or_insert(false) |= writable;
                                non_atomic_storage_buf_keys.insert(k);
                            }
                        } else {
                            let primary_key = match dispatch {
                                StorageDispatch::TwoWayChoice { keys, .. } => keys[0],
                                StorageDispatch::BoundedIndexed { keys, .. } => {
                                    keys.first().copied().unwrap_or(ResourceKey::RawSlot(*srsrc))
                                }
                            };
                            *storage_buf_usage.entry(primary_key).or_insert(false) |= writable;
                            non_atomic_storage_buf_keys.insert(primary_key);
                        }
                    } else {
                        let key = desc_analysis
                            .inst_storage_buf_keys
                            .get(&inst_idx)
                            .copied()
                            .unwrap_or(ResourceKey::RawSlot(*srsrc));
                        storage_buf_usage
                            .entry(key)
                            .and_modify(|w| *w |= writable)
                            .or_insert(writable);
                        non_atomic_storage_buf_keys.insert(key);
                        if key.to_source().is_none()
                            && let Some(&reason) = desc_analysis
                                .inst_storage_buf_unresolved_reasons
                                .get(&inst_idx)
                        {
                            storage_buf_unresolved_reasons
                                .entry(key)
                                .and_modify(|cur| *cur = join_unresolved_reason(*cur, reason))
                                .or_insert(reason);
                        }
                    }
                    if *offen || *idxen {
                        vgprs.insert(*vaddr);
                        if !written_vgprs.contains(vaddr) {
                            read_before_write_vgprs.insert(*vaddr);
                        }
                    }
                    if *offen
                        && *idxen
                        && let Some(v1) = checked_vgpr_reg(*vaddr, 1)
                    {
                        vgprs.insert(v1);
                        if !written_vgprs.contains(&v1) {
                            read_before_write_vgprs.insert(v1);
                        }
                    }
                    if *soffset <= 105 {
                        sgprs.insert(*soffset);
                        if !written_sgprs.contains(soffset) {
                            read_before_write_sgprs.insert(*soffset);
                        }
                    }
                    let cnt = buf_op.vdata_count();
                    if buf_op.is_store() {
                        for d in 0..cnt {
                            if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                                vgprs.insert(reg);
                                if !written_vgprs.contains(&reg) {
                                    read_before_write_vgprs.insert(reg);
                                }
                            }
                        }
                    } else {
                        for d in 0..cnt {
                            if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                                vgprs.insert(reg);
                                written_vgprs.insert(reg);
                            }
                        }
                    }
                } else if let Some(atomic_op) = mubuf_atomic_op(*op)
                    && stage != ShaderStage::Vertex
                {
                    if !is_reachable {
                        let key = desc_analysis
                            .inst_storage_buf_keys
                            .get(&inst_idx)
                            .copied()
                            .unwrap_or(ResourceKey::RawSlot(*srsrc));
                        dead_storage_buf_usage.insert(key, true);
                    } else if let Some(dispatch) =
                        desc_analysis.inst_storage_buf_dispatches.get(&inst_idx)
                    {
                        match dispatch {
                            StorageDispatch::TwoWayChoice { keys, .. } => {
                                for &k in keys {
                                    storage_buf_usage.insert(k, true);
                                    lowered_atomic_storage_buf_keys.insert(k);
                                }
                            }
                            StorageDispatch::BoundedIndexed { keys, .. } => {
                                for &k in keys {
                                    storage_buf_usage.insert(k, true);
                                    lowered_atomic_storage_buf_keys.insert(k);
                                }
                            }
                        }
                    } else {
                        let key = desc_analysis
                            .inst_storage_buf_keys
                            .get(&inst_idx)
                            .copied()
                            .unwrap_or(ResourceKey::RawSlot(*srsrc));
                        storage_buf_usage.insert(key, true);
                        lowered_atomic_storage_buf_keys.insert(key);
                        if key.to_source().is_none()
                            && let Some(&reason) = desc_analysis
                                .inst_storage_buf_unresolved_reasons
                                .get(&inst_idx)
                        {
                            storage_buf_unresolved_reasons
                                .entry(key)
                                .and_modify(|cur| *cur = join_unresolved_reason(*cur, reason))
                                .or_insert(reason);
                        }
                    }
                    if *offen || *idxen {
                        vgprs.insert(*vaddr);
                        if !written_vgprs.contains(vaddr) {
                            read_before_write_vgprs.insert(*vaddr);
                        }
                    }
                    if *offen
                        && *idxen
                        && let Some(v1) = checked_vgpr_reg(*vaddr, 1)
                    {
                        vgprs.insert(v1);
                        if !written_vgprs.contains(&v1) {
                            read_before_write_vgprs.insert(v1);
                        }
                    }
                    if *soffset <= 105 {
                        sgprs.insert(*soffset);
                        if !written_sgprs.contains(soffset) {
                            read_before_write_sgprs.insert(*soffset);
                        }
                    }
                    for d in 0..atomic_op.data_vgpr_count() {
                        if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                            vgprs.insert(reg);
                            if !written_vgprs.contains(&reg) {
                                read_before_write_vgprs.insert(reg);
                            }
                        }
                    }
                    if *glc {
                        vgprs.insert(*vdata);
                        written_vgprs.insert(*vdata);
                    }
                } else if mubuf_is_atomic(*op) && stage != ShaderStage::Vertex {
                    if !is_reachable {
                        let key = desc_analysis
                            .inst_storage_buf_keys
                            .get(&inst_idx)
                            .copied()
                            .unwrap_or(ResourceKey::RawSlot(*srsrc));
                        dead_storage_buf_usage.insert(key, true);
                    } else if let Some(dispatch) =
                        desc_analysis.inst_storage_buf_dispatches.get(&inst_idx)
                    {
                        match dispatch {
                            StorageDispatch::TwoWayChoice { keys, .. } => {
                                for &k in keys {
                                    storage_buf_usage.insert(k, true);
                                    unlowered_atomic_storage_buf_keys.insert(k);
                                }
                            }
                            StorageDispatch::BoundedIndexed { keys, .. } => {
                                for &k in keys {
                                    storage_buf_usage.insert(k, true);
                                    unlowered_atomic_storage_buf_keys.insert(k);
                                }
                            }
                        }
                    } else {
                        let key = desc_analysis
                            .inst_storage_buf_keys
                            .get(&inst_idx)
                            .copied()
                            .unwrap_or(ResourceKey::RawSlot(*srsrc));
                        storage_buf_usage.insert(key, true);
                        unlowered_atomic_storage_buf_keys.insert(key);
                        if key.to_source().is_none()
                            && let Some(&reason) = desc_analysis
                                .inst_storage_buf_unresolved_reasons
                                .get(&inst_idx)
                        {
                            storage_buf_unresolved_reasons
                                .entry(key)
                                .and_modify(|cur| *cur = join_unresolved_reason(*cur, reason))
                                .or_insert(reason);
                        }
                    }
                }
            }
            Rdna2Detail::Mtbuf {
                op,
                format,
                offset,
                offen,
                idxen,
                vaddr,
                vdata,
                srsrc,
                soffset,
                ..
            } => {
                if stage == ShaderStage::Vertex && mtbuf_is_store(*op) {
                    vertex_storage_buf_insts.insert(inst_idx);
                }
                if stage == ShaderStage::Vertex
                    && !vertex_storage_buf_insts.contains(&inst_idx)
                    && mtbuf_load_components(*op).is_some()
                {
                    if let Some(comps) = mtbuf_load_components(*op) {
                        has_buffer_fetch = true;
                        let vb_slot = vertex_fetch_vb_slots.get(&inst_idx).copied().unwrap_or(0);
                        let (attr_offset, shift) = vertex_fetch_slot(true, *op, *format, *offset);
                        let attr_comps = if shift != 0 { 4 } else { comps };
                        let (comp_ty, fetch_fmt) = mtbuf_vertex_format_info(*format, shift != 0);
                        vertex_buf_fetches
                            .entry((vb_slot, attr_offset))
                            .and_modify(|p| {
                                p.components = p.components.max(attr_comps);
                                if p.fetch_format.is_none() && fetch_fmt.is_some() {
                                    p.component_type = comp_ty;
                                    p.fetch_format = fetch_fmt;
                                }
                            })
                            .or_insert(VertexFetchPlan {
                                components: attr_comps,
                                component_type: comp_ty,
                                fetch_format: fetch_fmt,
                            });
                        for d in 0..comps {
                            if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                                vgprs.insert(reg);
                                written_vgprs.insert(reg);
                            }
                        }
                    }
                } else if let Some(buf_op) = mtbuf_storage_op(*op) {
                    if stage == ShaderStage::Vertex {
                        vertex_storage_buf_insts.insert(inst_idx);
                    }
                    let writable = buf_op.is_store() && stage != ShaderStage::Vertex;
                    if rodata_buf_loads.contains_key(&inst_idx) {
                        // Lowered directly against an embedded `var<private>` `.rodata` pool;
                        // do not allocate a `@group/@binding` storage buffer slot.
                    } else if !is_reachable {
                        let key = desc_analysis
                            .inst_storage_buf_keys
                            .get(&inst_idx)
                            .copied()
                            .unwrap_or(ResourceKey::RawSlot(*srsrc));
                        dead_storage_buf_usage
                            .entry(key)
                            .and_modify(|w| *w |= writable)
                            .or_insert(writable);
                    } else if let Some(dispatch) =
                        desc_analysis.inst_storage_buf_dispatches.get(&inst_idx)
                    {
                        let keys: &[ResourceKey] = match dispatch {
                            StorageDispatch::TwoWayChoice { keys, .. } => keys.as_slice(),
                            StorageDispatch::BoundedIndexed { keys, .. } => keys.as_slice(),
                        };
                        for &k in keys {
                            storage_buf_usage
                                .entry(k)
                                .and_modify(|w| *w |= writable)
                                .or_insert(writable);
                            non_atomic_storage_buf_keys.insert(k);
                        }
                    } else {
                        let key = desc_analysis
                            .inst_storage_buf_keys
                            .get(&inst_idx)
                            .copied()
                            .unwrap_or(ResourceKey::RawSlot(*srsrc));
                        storage_buf_usage
                            .entry(key)
                            .and_modify(|w| *w |= writable)
                            .or_insert(writable);
                        non_atomic_storage_buf_keys.insert(key);
                        if key.to_source().is_none()
                            && let Some(&reason) = desc_analysis
                                .inst_storage_buf_unresolved_reasons
                                .get(&inst_idx)
                        {
                            storage_buf_unresolved_reasons
                                .entry(key)
                                .and_modify(|cur| *cur = join_unresolved_reason(*cur, reason))
                                .or_insert(reason);
                        }
                    }
                    if *offen || *idxen {
                        vgprs.insert(*vaddr);
                        if !written_vgprs.contains(vaddr) {
                            read_before_write_vgprs.insert(*vaddr);
                        }
                    }
                    if *offen
                        && *idxen
                        && let Some(v1) = checked_vgpr_reg(*vaddr, 1)
                    {
                        vgprs.insert(v1);
                        if !written_vgprs.contains(&v1) {
                            read_before_write_vgprs.insert(v1);
                        }
                    }
                    if *soffset <= 105 {
                        sgprs.insert(*soffset);
                        if !written_sgprs.contains(soffset) {
                            read_before_write_sgprs.insert(*soffset);
                        }
                    }
                    let cnt = buf_op.vdata_count();
                    if buf_op.is_store() {
                        for d in 0..cnt {
                            if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                                vgprs.insert(reg);
                                if !written_vgprs.contains(&reg) {
                                    read_before_write_vgprs.insert(reg);
                                }
                            }
                        }
                    } else {
                        for d in 0..cnt {
                            if let Some(reg) = checked_vgpr_reg(*vdata, d) {
                                vgprs.insert(reg);
                                written_vgprs.insert(reg);
                            }
                        }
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
                if stage == ShaderStage::Compute
                    && let Some(plan_op) = ds_plan_op(*op)
                {
                    let reads_addr = !matches!(
                        plan_op,
                        DsPlanOp::Append | DsPlanOp::WriteAddTid | DsPlanOp::ReadAddTid
                    );
                    if reads_addr {
                        vgprs.insert(*addr);
                        if !written_vgprs.contains(addr) {
                            read_before_write_vgprs.insert(*addr);
                        }
                    }
                    match plan_op {
                        DsPlanOp::Lowerable(DsLdsOp::ReadContiguous(n)) => {
                            uses_lds = true;
                            for k in 0..n {
                                if let Some(reg) = checked_vgpr_reg(*vdst, k) {
                                    vgprs.insert(reg);
                                    written_vgprs.insert(reg);
                                }
                            }
                        }
                        DsPlanOp::Lowerable(DsLdsOp::Read2 { .. }) => {
                            uses_lds = true;
                            for k in 0..2u8 {
                                if let Some(reg) = checked_vgpr_reg(*vdst, k) {
                                    vgprs.insert(reg);
                                    written_vgprs.insert(reg);
                                }
                            }
                        }
                        DsPlanOp::Lowerable(DsLdsOp::WriteContiguous(n)) => {
                            uses_lds = true;
                            for k in 0..n {
                                if let Some(reg) = checked_vgpr_reg(*data0, k) {
                                    vgprs.insert(reg);
                                    if !written_vgprs.contains(&reg) {
                                        read_before_write_vgprs.insert(reg);
                                    }
                                }
                            }
                        }
                        DsPlanOp::Lowerable(DsLdsOp::Write2 { .. }) => {
                            uses_lds = true;
                            for &reg in &[data0, data1] {
                                vgprs.insert(*reg);
                                if !written_vgprs.contains(reg) {
                                    read_before_write_vgprs.insert(*reg);
                                }
                            }
                        }
                        DsPlanOp::Lowerable(DsLdsOp::Atomic { returns_value, .. })
                        | DsPlanOp::SignedAtomic { returns_value, .. } => {
                            uses_lds = true;
                            uses_lds_atomics = true;
                            vgprs.insert(*data0);
                            if !written_vgprs.contains(data0) {
                                read_before_write_vgprs.insert(*data0);
                            }
                            if returns_value {
                                vgprs.insert(*vdst);
                                written_vgprs.insert(*vdst);
                            }
                        }
                        DsPlanOp::Lowerable(DsLdsOp::Swizzle) => {
                            if !subgroups_active {
                                uses_wave_lds = true;
                            }
                            vgprs.insert(*vdst);
                            written_vgprs.insert(*vdst);
                        }
                        DsPlanOp::Lowerable(DsLdsOp::Permute) => {
                            uses_wave_lds = true;
                            vgprs.insert(*data0);
                            if !written_vgprs.contains(data0) {
                                read_before_write_vgprs.insert(*data0);
                            }
                            vgprs.insert(*vdst);
                            written_vgprs.insert(*vdst);
                        }
                        DsPlanOp::Lowerable(DsLdsOp::BPermute) => {
                            if !subgroups_active {
                                uses_wave_lds = true;
                            }
                            vgprs.insert(*data0);
                            if !written_vgprs.contains(data0) {
                                read_before_write_vgprs.insert(*data0);
                            }
                            vgprs.insert(*vdst);
                            written_vgprs.insert(*vdst);
                        }
                        DsPlanOp::Write2B64 { .. } => {
                            uses_lds = true;
                            for &base in &[data0, data1] {
                                for k in 0..2u8 {
                                    if let Some(reg) = checked_vgpr_reg(*base, k) {
                                        vgprs.insert(reg);
                                        if !written_vgprs.contains(&reg) {
                                            read_before_write_vgprs.insert(reg);
                                        }
                                    }
                                }
                            }
                        }
                        DsPlanOp::Read2B64 { .. } => {
                            uses_lds = true;
                            for k in 0..4u8 {
                                if let Some(reg) = checked_vgpr_reg(*vdst, k) {
                                    vgprs.insert(reg);
                                    written_vgprs.insert(reg);
                                }
                            }
                        }
                        DsPlanOp::WriteD16Hi | DsPlanOp::WriteAddTid => {
                            uses_lds = true;
                            vgprs.insert(*data0);
                            if !written_vgprs.contains(data0) {
                                read_before_write_vgprs.insert(*data0);
                            }
                        }
                        DsPlanOp::ReadD16 { .. } => {
                            // Packed D16 LDS reads preserve the untouched 16-bit half of `vdst`.
                            uses_lds = true;
                            vgprs.insert(*vdst);
                            if !written_vgprs.contains(vdst) {
                                read_before_write_vgprs.insert(*vdst);
                            }
                            written_vgprs.insert(*vdst);
                        }
                        DsPlanOp::Append | DsPlanOp::OrderedCount => {
                            uses_lds = true;
                            uses_lds_atomics = true;
                            vgprs.insert(*vdst);
                            written_vgprs.insert(*vdst);
                        }
                        DsPlanOp::Cmpst { returns_value } => {
                            uses_lds = true;
                            uses_lds_atomics = true;
                            for &reg in &[data0, data1] {
                                vgprs.insert(*reg);
                                if !written_vgprs.contains(reg) {
                                    read_before_write_vgprs.insert(*reg);
                                }
                            }
                            if returns_value {
                                vgprs.insert(*vdst);
                                written_vgprs.insert(*vdst);
                            }
                        }
                        DsPlanOp::ReadAddTid => {
                            uses_lds = true;
                            vgprs.insert(*vdst);
                            written_vgprs.insert(*vdst);
                        }
                    }
                }
            }
            Rdna2Detail::Exp {
                target,
                en,
                compr,
                vsrc,
                ..
            } => {
                if *compr {
                    if (*en & 0b0001) != 0 {
                        vgprs.insert(vsrc[0]);
                        if !written_vgprs.contains(&vsrc[0]) {
                            read_before_write_vgprs.insert(vsrc[0]);
                        }
                    }
                    if (*en & 0b0100) != 0 {
                        vgprs.insert(vsrc[1]);
                        if !written_vgprs.contains(&vsrc[1]) {
                            read_before_write_vgprs.insert(vsrc[1]);
                        }
                    }
                } else {
                    for (idx, &reg) in vsrc.iter().enumerate() {
                        if (*en & (1 << idx)) != 0 {
                            vgprs.insert(reg);
                            if !written_vgprs.contains(&reg) {
                                read_before_write_vgprs.insert(reg);
                            }
                        }
                    }
                }
                match target {
                    Rdna2ExportTarget::Param(n) if is_mesh => {
                        if *n < MAX_INTER_STAGE_LOCATIONS {
                            vs_param_set.insert(*n);
                        }
                    }
                    Rdna2ExportTarget::Param(n) if stage == ShaderStage::Vertex => {
                        // Reserve @builtin(position) + up to 15 param locations.
                        vs_param_set.insert(*n % MAX_INTER_STAGE_LOCATIONS);
                        has_param15_export |= *n == MAX_INTER_STAGE_LOCATIONS;
                    }
                    Rdna2ExportTarget::Mrt(n) if stage == ShaderStage::Fragment => {
                        if *n < MAX_WEBGPU_MRTS {
                            ps_mrt_set.insert(*n);
                        }
                    }
                    Rdna2ExportTarget::MrtZ if stage == ShaderStage::Fragment => {
                        if (*en & 0x1) != 0 {
                            ps_exports_depth = true;
                        }
                        if (*en & 0x4) != 0 {
                            ps_exports_sample_mask = true;
                        }
                    }
                    _ => {}
                }
            }
            Rdna2Detail::Sopp { op, .. } => match BranchKind::from_sopp_op(*op) {
                // Branch conditions lifted by `rdna2_cfg` read SCC / VCC / EXEC.
                Some(BranchKind::Scc0 | BranchKind::Scc1) => needs_scc = true,
                Some(BranchKind::Vccz | BranchKind::Vccnz) => needs_vcc = true,
                Some(BranchKind::Execz | BranchKind::Execnz) => needs_exec = true,
                Some(BranchKind::Unconditional) | None => {}
            },
            Rdna2Detail::Flat {
                seg,
                op,
                lds,
                addr,
                saddr,
                vdst,
                ..
            } => {
                if stage != ShaderStage::Vertex
                    && !is_mesh
                    && !*lds
                    && matches!(*seg, 0 | 2)
                    && matches!(*op, 0x08..=0x0F)
                {
                    if *seg == 2 && !crate::rdna2::is_flat_saddr_off(*saddr) {
                        for k in 0..2u8 {
                            if let Some(reg) = checked_sgpr_reg(*saddr, k) {
                                sgprs.insert(reg);
                                if !written_sgprs.contains(&reg) {
                                    read_before_write_sgprs.insert(reg);
                                }
                            }
                        }
                        vgprs.insert(*addr);
                        if !written_vgprs.contains(addr) {
                            read_before_write_vgprs.insert(*addr);
                        }
                    } else {
                        for k in 0..2u8 {
                            if let Some(reg) = checked_vgpr_reg(*addr, k) {
                                vgprs.insert(reg);
                                if !written_vgprs.contains(&reg) {
                                    read_before_write_vgprs.insert(reg);
                                }
                            }
                        }
                    }
                    let dst_count: u8 = match *op {
                        0x0D => 2,
                        0x0F => 3,
                        0x0E => 4,
                        _ => 1,
                    };
                    for k in 0..dst_count {
                        if let Some(reg) = checked_vgpr_reg(*vdst, k) {
                            vgprs.insert(reg);
                            written_vgprs.insert(reg);
                        }
                    }
                }
            }
            Rdna2Detail::Unknown { .. } => {}
        }
    }

    // Merge dead-only bindings from CFG-unreachable blocks without overwriting or upgrading any
    // CFG-reachable binding's writability, atomicness, dimensions, or unresolved reason.
    for (k, usage) in dead_cbv_usage {
        cbv_usage.entry(k).or_insert(usage);
    }
    for (k, dim) in dead_tex_dims {
        tex_dims.entry(k).or_insert(dim);
    }
    for k in dead_samp_rsrc_set {
        samp_rsrc_set.insert(k);
    }
    for (k, writable) in dead_storage_buf_usage {
        if let std::collections::btree_map::Entry::Vacant(e) = storage_buf_usage.entry(k) {
            e.insert(writable);
            non_atomic_storage_buf_keys.insert(k);
        }
    }
    for (k, dim) in dead_storage_tex_dims {
        storage_tex_dims.entry(k).or_insert(dim);
    }

    let mut vertex_attrs: Vec<VertexInputAttr> = Vec::new();
    let mut swappc_fetch_attrs: Vec<SwappcFetchAttr> = Vec::new();
    let mut legacy_uv_attr_index: Option<usize> = None;
    let vertex_input_mode = if stage == ShaderStage::Vertex {
        if has_buffer_fetch && !vertex_buf_fetches.is_empty() {
            // Map MUBUF/MTBUF vertex fetches deterministically by ascending (vb_slot, byte_offset):
            //   (0, 0)  -> @location(0) position: vec3 (3-comp) or vec4
            //   (0, 12) -> @location(1+) color: vec4<f32> (R8G8B8A8_UNORM) or exact integer width
            //   (0, 16) -> @location(2+) uv: vec2<f32> (R32G32_FLOAT at +16B)
            //   any other slot/offset -> deterministic sequential @location(N) attr_<offset>
            let mut next_loc: u32 = 0;
            for (&(vb_slot, byte_offset), &fetch) in &vertex_buf_fetches {
                let max_comps = fetch.components;
                let (location, name, components) = match (vb_slot, byte_offset) {
                    (0, 0) => {
                        let loc = next_loc;
                        next_loc = loc + 1;
                        let comps = if fetch.component_type != "f32" {
                            max_comps.clamp(1, 4)
                        } else if max_comps == 3 {
                            3
                        } else {
                            4
                        };
                        (loc, "position".to_string(), comps)
                    }
                    (0, 12) => {
                        let loc = next_loc.max(1);
                        next_loc = loc + 1;
                        let comps = if fetch.component_type != "f32" {
                            max_comps.clamp(1, 4)
                        } else {
                            4
                        };
                        (loc, "color".to_string(), comps)
                    }
                    (0, 16) => {
                        let loc = next_loc.max(2);
                        next_loc = loc + 1;
                        let comps = if fetch.component_type != "f32" {
                            max_comps.clamp(1, 4)
                        } else {
                            2
                        };
                        (loc, "uv".to_string(), comps)
                    }
                    (0, other) => {
                        let loc = next_loc;
                        next_loc = loc + 1;
                        (loc, format!("attr_{other}"), max_comps.clamp(1, 4))
                    }
                    (slot, other) => {
                        let loc = next_loc;
                        next_loc = loc + 1;
                        (loc, format!("vb{slot}_attr_{other}"), max_comps.clamp(1, 4))
                    }
                };
                if location < u32::from(MAX_WEBGPU_LOCATIONS) {
                    vertex_attrs.push(VertexInputAttr {
                        vb_slot,
                        byte_offset: Some(byte_offset),
                        location,
                        name,
                        components,
                        component_type: fetch.component_type,
                        fetch_format: fetch.fetch_format,
                        positional: false,
                    });
                }
            }
            // Preserve legacy multi-VGPR v4/v5 UV input when the shader reads v4 or v5
            // before writing and has no explicit offset-16 UV buffer fetch.
            let reads_legacy_uv =
                read_before_write_vgprs.contains(&4) || read_before_write_vgprs.contains(&5);
            if reads_legacy_uv
                && !vertex_buf_fetches.contains_key(&(0, 16))
                && next_loc < u32::from(MAX_WEBGPU_LOCATIONS)
            {
                legacy_uv_attr_index = Some(vertex_attrs.len());
                vertex_attrs.push(VertexInputAttr {
                    vb_slot: 0,
                    byte_offset: None,
                    location: next_loc,
                    name: "uv".to_string(),
                    components: 2,
                    component_type: "f32",
                    fetch_format: None,
                    positional: false,
                });
            }
            if vertex_attrs.iter().any(|a| a.byte_offset.is_some()) {
                VertexInputMode::Attributes
            } else {
                vertex_attrs.clear();
                legacy_uv_attr_index = None;
                vgprs.insert(0);
                VertexInputMode::VertexIndex
            }
        } else if let Some(swappc_idx) = first_swappc_idx {
            // Unlinked Xbox Series FSSM vertex shader calling driver-generated fetch shader via
            // `s_swappc_b64`. Prefer exact FSSM `.meta` VS input table when supplied; otherwise
            // infer 4-VGPR attribute groups (`v4..v7`, `v8..v11`, ...) from VGPRs read before
            // being written after `s_swappc_b64`.
            let (rbw_after_swappc, as_float, as_uint, as_sint) =
                classify_swappc_vgpr_reads(active, swappc_idx);
            let infer_comp_type = |base_vgpr: u8, mask: u8| -> &'static str {
                let mut saw_float = false;
                let mut saw_uint = false;
                let mut saw_sint = false;
                for lane in 0..4u8 {
                    if (mask & (1u8 << lane)) == 0 {
                        continue;
                    }
                    if let Some(reg) = checked_vgpr_reg(base_vgpr, lane) {
                        saw_float |= as_float.contains(&reg);
                        saw_uint |= as_uint.contains(&reg);
                        saw_sint |= as_sint.contains(&reg);
                    }
                }
                if saw_float {
                    "f32"
                } else if saw_uint {
                    "u32"
                } else if saw_sint {
                    "i32"
                } else {
                    "f32"
                }
            };

            let raw_specs: Vec<(u8, u8, u8)> = if let Some(meta) = options.fssm_meta.as_ref()
                && !meta.vs_inputs.is_empty()
            {
                meta.vs_inputs
                    .iter()
                    .map(|inp| {
                        let mask = if inp.mask == 0 { 0x01 } else { inp.mask & 0x0F };
                        let comps = (inp.max_comp + 1).clamp(1, 4);
                        (inp.base_vgpr, mask, comps)
                    })
                    .collect()
            } else {
                // Fallback heuristic: group read-before-write VGPRs (`reg >= 4`) into 4-VGPR
                // fetch-shader output slots `slot = (reg - 4) / 4` (`v4..v7`, `v8..v11`, ...).
                let mut buckets: BTreeMap<u8, u8> = BTreeMap::new();
                for &reg in &rbw_after_swappc {
                    if reg < 4 {
                        continue;
                    }
                    let slot = (reg - 4) / 4;
                    if u32::from(slot) >= u32::from(MAX_WEBGPU_LOCATIONS) {
                        continue;
                    }
                    let lane = (reg - 4) % 4;
                    *buckets.entry(slot).or_insert(0) |= 1u8 << lane;
                }
                buckets
                    .into_iter()
                    .map(|(slot, mask)| {
                        let base_vgpr = 4u8.saturating_add(slot.saturating_mul(4));
                        let highest_lane = (0..4u8).rev().find(|&c| (mask & (1u8 << c)) != 0).unwrap_or(0);
                        (base_vgpr, mask, highest_lane + 1)
                    })
                    .collect()
            };

            let mut cur_byte_offset: u16 = 0;
            for (loc_idx, (base_vgpr, mask, components)) in raw_specs.into_iter().enumerate() {
                let location = loc_idx as u32;
                if location >= u32::from(MAX_WEBGPU_LOCATIONS) {
                    break;
                }
                let component_type = infer_comp_type(base_vgpr, mask);
                for lane in 0..components {
                    if (mask & (1u8 << lane)) != 0
                        && let Some(reg) = checked_vgpr_reg(base_vgpr, lane)
                    {
                        vgprs.insert(reg);
                    }
                }
                swappc_fetch_attrs.push(SwappcFetchAttr {
                    location,
                    base_vgpr,
                    mask,
                    components,
                    component_type,
                });
                vertex_attrs.push(VertexInputAttr {
                    vb_slot: 0,
                    byte_offset: Some(cur_byte_offset),
                    location,
                    name: format!("attr_{location}"),
                    components,
                    component_type,
                    fetch_format: None,
                    positional: true,
                });
                cur_byte_offset = cur_byte_offset
                    .saturating_add(fssm_attr_packed_byte_stride(location, components));
            }

            if !swappc_fetch_attrs.is_empty() {
                VertexInputMode::Attributes
            } else {
                vgprs.insert(0);
                VertexInputMode::VertexIndex
            }
        } else {
            // Buffer-pulling / procedural vertex shaders with zero IA VbDesc vertex fetches
            // use `@builtin(vertex_index)` only and emit `vertex_input_mode: "vertex_index"`
            // with no `@location(...)` inputs (S42 / #949).
            vgprs.insert(0);
            VertexInputMode::VertexIndex
        }
    } else {
        VertexInputMode::None
    };

    let fssm_mesh_threads = (is_mesh && options.workgroup_size == DEFAULT_COMPUTE_WORKGROUP_SIZE)
        .then(|| options.fssm_meta.as_ref())
        .flatten()
        .and_then(|m| {
            m.ms_num_threads.filter(|&n| n >= 1).or_else(|| {
                m.cs_num_threads
                    .filter(|&[x, y, z]| x >= 1 && y >= 1 && z >= 1)
                    .map(|[x, y, z]| x.saturating_mul(y).saturating_mul(z))
            })
        });
    let mut workgroup_size = if is_mesh {
        [fssm_mesh_threads.unwrap_or(options.workgroup_size[0]).clamp(1, MAX_MESH_VERTICES), 1, 1]
    } else if stage == ShaderStage::Compute
        && options.workgroup_size == DEFAULT_COMPUTE_WORKGROUP_SIZE
        && let Some(native) = options
            .fssm_meta
            .as_ref()
            .and_then(|m| m.cs_num_threads)
            .filter(|&t| native_workgroup_size_fits(t))
    {
        // The stage's own `COMPUTE_NUM_THREAD_*`: the hardware thread-ID VGPRs (`v0..v2`) and the
        // per-workgroup tiling the code assumes only hold for that shape.
        native
    } else {
        [
            options.workgroup_size[0].max(1),
            options.workgroup_size[1].max(1),
            options.workgroup_size[2].max(1),
        ]
    };
    let needs_m0 = is_mesh
        || active
            .iter()
            .enumerate()
            .any(|(i, inst)| reachable_inst[i] && inst_uses_m0(inst));
    let mesh_output = if is_mesh {
        const D3D_MAX_MESH_THREADS: u32 = 128;
        let static_counts = infer_static_mesh_counts(active);
        let (max_vertices, max_primitives) = static_counts.unwrap_or_else(|| {
            let m = options.fssm_meta.as_ref();
            (
                m.and_then(|m| m.ms_max_vertices).filter(|&n| n >= 1).unwrap_or(MAX_MESH_VERTICES),
                m.and_then(|m| m.ms_max_primitives).filter(|&n| n >= 1).unwrap_or(MAX_MESH_PRIMITIVES),
            )
        });
        let vertex_words = match vs_param_set.iter().next_back() {
            Some(&max_param) => {
                let attrs = (u32::from(max_param) + 1).min(MAX_MESH_ATTRIBUTES);
                4 + 4 * attrs
            }
            None => 4,
        };
        let layout = MeshOutputLayout {
            max_vertices: max_vertices.clamp(1, MAX_MESH_VERTICES),
            max_primitives: max_primitives.clamp(1, MAX_MESH_PRIMITIVES),
            vertex_words,
            root_len_phase: false,
        };
        let needed = layout.max_vertices.max(layout.max_primitives);
        if static_counts.is_some() && workgroup_size[0] < needed {
            let wave_gran = if is_wave32 { 32 } else { 64 };
            workgroup_size[0] = needed.next_multiple_of(wave_gran).min(MAX_MESH_VERTICES);
        } else if static_counts.is_none()
            && fssm_mesh_threads.is_none()
            && options.workgroup_size == DEFAULT_COMPUTE_WORKGROUP_SIZE
            && (read_before_write_sgprs.contains(&3) || read_before_write_vgprs.contains(&5))
        {
            workgroup_size[0] = workgroup_size[0].max(D3D_MAX_MESH_THREADS);
        }
        debug_assert!(layout.is_valid());
        Some(layout)
    } else {
        None
    };
    let (compute_seed_wg_sgprs, compute_seed_tg_size_sgpr): (Vec<(u8, u32)>, Option<u8>) =
        if stage == ShaderStage::Compute {
            vgprs.insert(0);
            infer_compute_seed_wg_sgprs(
                active,
                is_mesh,
                options.workgroup_id_sgpr_base,
                compute_pgm_rsrc2,
                &sgprs,
                &read_before_write_sgprs,
                &written_sgprs,
                &smem_rbw_base_sgprs,
                &desc_analysis.cbv_sources,
                &desc_analysis.inst_tex_keys,
                &desc_analysis.inst_samp_keys,
                &desc_analysis.inst_storage_buf_keys,
                &desc_analysis.inst_storage_tex_keys,
                &desc_analysis.inst_storage_buf_dispatches,
                &desc_analysis.inst_storage_tex_dispatches,
                &desc_analysis.inst_tex_dispatches,
                &desc_analysis.inst_samp_dispatches,
            )
        } else {
            (Vec::new(), None)
        };
    if stage == ShaderStage::Compute
        && !is_mesh
        && options.workgroup_size == DEFAULT_COMPUTE_WORKGROUP_SIZE
        && options.fssm_meta.as_ref().and_then(|m| m.cs_num_threads).is_none()
        && !read_before_write_vgprs.contains(&1)
        && !read_before_write_vgprs.contains(&2)
        && let Some(inferred) = super::lds_extended::infer_1d_workgroup_from_tgid_shift(active, &compute_seed_wg_sgprs)
    {
        workgroup_size = inferred;
    }

    let mut ps_mrts: Vec<u8> = ps_mrt_set.into_iter().collect();
    if stage == ShaderStage::Fragment
        && ps_mrts.is_empty()
        && !ps_exports_depth
        && !ps_exports_sample_mask
    {
        ps_mrts.push(0);
    }
    if stage == ShaderStage::Vertex {
        for &extra in &options.extra_vs_output_params {
            if extra < MAX_INTER_STAGE_LOCATIONS {
                vs_param_set.insert(extra);
            }
        }
        // Preserve the legacy modulo outputs, and additionally retain PARAM15's
        // actual value for FSSM remapping when the interface has a spare slot.
        // Mesh output storage/layout and saturated interfaces stay unchanged.
        if has_param15_export && vs_param_set.len() < usize::from(MAX_INTER_STAGE_LOCATIONS) {
            vs_param_set.insert(MAX_INTER_STAGE_LOCATIONS);
        }
    }
    let mut ps_mrt_types: BTreeMap<u8, MrtOutputType> = if stage == ShaderStage::Fragment {
        options.ps_mrt_types.iter().filter(|&(&mrt, _)| mrt < MAX_WEBGPU_MRTS).map(|(&m, &t)| (m, t)).collect()
    } else {
        BTreeMap::new()
    };
    if stage == ShaderStage::Fragment {
        super::frag_inputs::infer_compr_mrt_types(active, &mut ps_mrt_types);
    }

    // Canonicalize duplicate/aliased descriptor keys before finalizing resource slot plans:
    // - Power-of-two `stride == 1 << shift` vs `stride == 0` in CBV/lane-indexed heaps
    // - `RootDescriptor { user_sgpr, table_byte_offset }` vs `Table { user_sgpr, table_byte_offset }`
    //   when `user_sgpr` is proven to be a descriptor table in the same stage.
    // Preserves the first-seen key representation so canonical `stride` fields stay unchanged.
    let mut known_table_sgprs: BTreeSet<u32> = BTreeSet::new();
    for &src in desc_analysis.cbv_sources.values() {
        insert_known_table_sgpr(src, &mut known_table_sgprs);
    }
    for k in tex_dims
        .keys()
        .chain(samp_rsrc_set.iter())
        .chain(storage_buf_usage.keys())
        .chain(storage_tex_dims.keys())
    {
        if let Some(src) = k.to_source() {
            insert_known_table_sgpr(src, &mut known_table_sgprs);
        }
    }

    let mut indirect_smem_cbv_keys = indirect_smem_cbv_keys;
    let mut cbv_sources = desc_analysis.cbv_sources;
    let mut inst_tex_keys = desc_analysis.inst_tex_keys;
    let mut inst_samp_keys = desc_analysis.inst_samp_keys;
    let mut inst_storage_buf_keys = desc_analysis.inst_storage_buf_keys;
    let mut inst_storage_tex_keys = desc_analysis.inst_storage_tex_keys;
    let mut smem_tsharp_defs = desc_analysis.smem_tsharp_defs;
    let mut inst_storage_buf_dispatches = desc_analysis.inst_storage_buf_dispatches;
    let mut inst_storage_tex_dispatches = desc_analysis.inst_storage_tex_dispatches;
    let mut inst_tex_dispatches = desc_analysis.inst_tex_dispatches;
    let mut inst_samp_dispatches = desc_analysis.inst_samp_dispatches;
    let mut duplicate_bindings_folded = 0usize;

    // 1. Canonicalize CBV keys sharing an identical canonical `WgslBindingSource`.
    {
        let mut primary_by_src: BTreeMap<WgslBindingSource, CbvKey> = BTreeMap::new();
        let mut cbv_remap: BTreeMap<CbvKey, CbvKey> = BTreeMap::new();
        let mut merged_cbv_usage: BTreeMap<CbvKey, CbvUsage> = BTreeMap::new();
        for (key, usage) in cbv_usage {
            let target = if let Some(&raw_src) = cbv_sources.get(&key) {
                let canon = canonicalize_binding_source(raw_src, &known_table_sgprs);
                if let Some(&primary) = primary_by_src.get(&canon) {
                    if primary != key {
                        cbv_remap.insert(key, primary);
                        duplicate_bindings_folded += 1;
                    }
                    primary
                } else {
                    primary_by_src.insert(canon, key);
                    key
                }
            } else {
                key
            };
            merged_cbv_usage
                .entry(target)
                .and_modify(|u| {
                    u.max_vec4_index = u.max_vec4_index.max(usage.max_vec4_index);
                    u.has_dynamic_offset |= usage.has_dynamic_offset;
                    u.has_static_offset |= usage.has_static_offset;
                    u.has_buffer_load |= usage.has_buffer_load;
                })
                .or_insert(usage);
        }
        cbv_usage = merged_cbv_usage;
        if !cbv_remap.is_empty() {
            for k in indirect_smem_cbv_keys.values_mut() {
                if let Some(&primary) = cbv_remap.get(k) {
                    *k = primary;
                }
            }
            for dup in cbv_remap.keys() {
                cbv_sources.remove(dup);
            }
        }
    }

    // Helper to build a `ResourceKey -> primary ResourceKey` canonicalization map for one class.
    let canonicalize_rsrc_keys = |keys: &[ResourceKey], folded: &mut usize| -> BTreeMap<ResourceKey, ResourceKey> {
        let mut primary_by_src: BTreeMap<WgslBindingSource, ResourceKey> = BTreeMap::new();
        let mut remap: BTreeMap<ResourceKey, ResourceKey> = BTreeMap::new();
        for &k in keys {
            if let Some(raw_src) = k.to_source() {
                let canon = canonicalize_binding_source(raw_src, &known_table_sgprs);
                if let Some(&primary) = primary_by_src.get(&canon) {
                    if primary != k {
                        remap.insert(k, primary);
                        *folded += 1;
                    }
                } else {
                    primary_by_src.insert(canon, k);
                }
            }
        }
        remap
    };

    // 2. Canonicalize sampled textures & samplers.
    let tex_key_list: Vec<ResourceKey> = tex_dims.keys().copied().collect();
    let tex_remap = canonicalize_rsrc_keys(&tex_key_list, &mut duplicate_bindings_folded);
    if !tex_remap.is_empty() {
        let map_t = |k: ResourceKey| tex_remap.get(&k).copied().unwrap_or(k);
        let mut new_dims: BTreeMap<ResourceKey, TexDim> = BTreeMap::new();
        for (k, d) in tex_dims {
            let pk = map_t(k);
            new_dims
                .entry(pk)
                .and_modify(|cur| *cur = cur.merge(d))
                .or_insert(d);
        }
        tex_dims = new_dims;
        tex_has_compare = tex_has_compare.into_iter().map(map_t).collect();
        tex_has_non_compare = tex_has_non_compare.into_iter().map(map_t).collect();
        tex_has_load = tex_has_load.into_iter().map(map_t).collect();
        tex_has_sample = tex_has_sample.into_iter().map(map_t).collect();
        compare_tex_samp_pairs = compare_tex_samp_pairs
            .into_iter()
            .map(|(tk, sk)| (map_t(tk), sk))
            .collect();
        for tk in inst_tex_keys.values_mut() {
            *tk = map_t(*tk);
        }
        for disp in inst_tex_dispatches.values_mut() {
            match disp {
                StorageDispatch::TwoWayChoice { keys, .. } => {
                    keys[0] = map_t(keys[0]);
                    keys[1] = map_t(keys[1]);
                }
                StorageDispatch::BoundedIndexed { keys, .. } => {
                    for k in keys.iter_mut() {
                        *k = map_t(*k);
                    }
                }
            }
        }
    }
    {
        let mut collapsed_ro_tex_dispatches = Vec::new();
        for (&inst_idx, disp) in &inst_tex_dispatches {
            match disp {
                StorageDispatch::TwoWayChoice { keys, .. } if keys[0] == keys[1] => {
                    collapsed_ro_tex_dispatches.push((inst_idx, keys[0]));
                }
                StorageDispatch::BoundedIndexed { keys, .. } => {
                    if let Some(&first) = keys.first()
                        && keys.iter().all(|&k| k == first)
                    {
                        collapsed_ro_tex_dispatches.push((inst_idx, first));
                    }
                }
                _ => {}
            }
        }
        for (inst_idx, single_key) in collapsed_ro_tex_dispatches {
            inst_tex_dispatches.remove(&inst_idx);
            inst_tex_keys.insert(inst_idx, single_key);
        }
    }

    let samp_key_list: Vec<ResourceKey> = samp_rsrc_set.iter().copied().collect();
    let samp_remap = canonicalize_rsrc_keys(&samp_key_list, &mut duplicate_bindings_folded);
    if !samp_remap.is_empty() {
        let map_s = |k: ResourceKey| samp_remap.get(&k).copied().unwrap_or(k);
        samp_rsrc_set = samp_rsrc_set.into_iter().map(map_s).collect();
        samp_has_compare = samp_has_compare.into_iter().map(map_s).collect();
        samp_has_non_compare = samp_has_non_compare.into_iter().map(map_s).collect();
        compare_tex_samp_pairs = compare_tex_samp_pairs
            .into_iter()
            .map(|(tk, sk)| (tk, map_s(sk)))
            .collect();
        for sk in inst_samp_keys.values_mut() {
            *sk = map_s(*sk);
        }
    }
    super::samp_dispatch::canonicalize_and_collapse_samp_dispatches(
        &samp_remap,
        &mut inst_samp_dispatches,
        &mut inst_samp_keys,
    );

    // 3. Canonicalize storage buffers and collapse trivial identical dispatches.
    let sbuf_key_list: Vec<ResourceKey> = storage_buf_usage.keys().copied().collect();
    let sbuf_remap = canonicalize_rsrc_keys(&sbuf_key_list, &mut duplicate_bindings_folded);
    if !sbuf_remap.is_empty() {
        let map_sb = |k: ResourceKey| sbuf_remap.get(&k).copied().unwrap_or(k);
        let mut new_usage: BTreeMap<ResourceKey, bool> = BTreeMap::new();
        for (k, w) in storage_buf_usage {
            let pk = map_sb(k);
            new_usage.entry(pk).and_modify(|cur| *cur |= w).or_insert(w);
        }
        storage_buf_usage = new_usage;
        non_atomic_storage_buf_keys = non_atomic_storage_buf_keys.into_iter().map(map_sb).collect();
        lowered_atomic_storage_buf_keys = lowered_atomic_storage_buf_keys
            .into_iter()
            .map(map_sb)
            .collect();
        unlowered_atomic_storage_buf_keys = unlowered_atomic_storage_buf_keys
            .into_iter()
            .map(map_sb)
            .collect();
        for k in inst_storage_buf_keys.values_mut() {
            *k = map_sb(*k);
        }
        for disp in inst_storage_buf_dispatches.values_mut() {
            match disp {
                StorageDispatch::TwoWayChoice { keys, .. } => {
                    keys[0] = map_sb(keys[0]);
                    keys[1] = map_sb(keys[1]);
                }
                StorageDispatch::BoundedIndexed { keys, .. } => {
                    for k in keys.iter_mut() {
                        *k = map_sb(*k);
                    }
                }
            }
        }
    }
    {
        let mut collapsed_buf_dispatches = Vec::new();
        for (&inst_idx, disp) in &inst_storage_buf_dispatches {
            match disp {
                StorageDispatch::TwoWayChoice { keys, .. } if keys[0] == keys[1] => {
                    collapsed_buf_dispatches.push((inst_idx, keys[0]));
                }
                StorageDispatch::BoundedIndexed { keys, .. } => {
                    if let Some(&first) = keys.first()
                        && keys.iter().all(|&k| k == first)
                    {
                        collapsed_buf_dispatches.push((inst_idx, first));
                    }
                }
                _ => {}
            }
        }
        for (inst_idx, single_key) in collapsed_buf_dispatches {
            inst_storage_buf_dispatches.remove(&inst_idx);
            inst_storage_buf_keys.insert(inst_idx, single_key);
        }
    }

    // 4. Canonicalize storage textures and collapse trivial identical dispatches.
    let stex_key_list: Vec<ResourceKey> = storage_tex_dims.keys().copied().collect();
    let stex_remap = canonicalize_rsrc_keys(&stex_key_list, &mut duplicate_bindings_folded);
    if !stex_remap.is_empty() {
        let map_st = |k: ResourceKey| stex_remap.get(&k).copied().unwrap_or(k);
        let mut new_dims: BTreeMap<ResourceKey, TexDim> = BTreeMap::new();
        for (k, d) in storage_tex_dims {
            let pk = map_st(k);
            new_dims
                .entry(pk)
                .and_modify(|cur| *cur = cur.merge(d))
                .or_insert(d);
        }
        storage_tex_dims = new_dims;
        for k in inst_storage_tex_keys.values_mut() {
            *k = map_st(*k);
        }
        for disp in inst_storage_tex_dispatches.values_mut() {
            match disp {
                StorageDispatch::TwoWayChoice { keys, .. } => {
                    keys[0] = map_st(keys[0]);
                    keys[1] = map_st(keys[1]);
                }
                StorageDispatch::BoundedIndexed { keys, .. } => {
                    for k in keys.iter_mut() {
                        *k = map_st(*k);
                    }
                }
            }
        }
    }
    {
        let mut collapsed_tex_dispatches = Vec::new();
        for (&inst_idx, disp) in &inst_storage_tex_dispatches {
            match disp {
                StorageDispatch::TwoWayChoice { keys, .. } if keys[0] == keys[1] => {
                    collapsed_tex_dispatches.push((inst_idx, keys[0]));
                }
                StorageDispatch::BoundedIndexed { keys, .. } => {
                    if let Some(&first) = keys.first()
                        && keys.iter().all(|&k| k == first)
                    {
                        collapsed_tex_dispatches.push((inst_idx, first));
                    }
                }
                _ => {}
            }
        }
        for (inst_idx, single_key) in collapsed_tex_dispatches {
            inst_storage_tex_dispatches.remove(&inst_idx);
            inst_storage_tex_keys.insert(inst_idx, single_key);
        }
    }

    let atomic_storage_tex_keys = super::mimg_atomic::collect_atomic_storage_tex_keys(active, stage, &inst_storage_tex_keys, &inst_storage_tex_dispatches, &mut tex_dims);
    let mut bounded_stex_keys: BTreeSet<ResourceKey> = BTreeSet::new();
    let mut non_bounded_stex_keys: BTreeSet<ResourceKey> = inst_storage_tex_keys
        .values()
        .copied()
        .collect();
    for &k in storage_tex_dims.keys() {
        if matches!(k, ResourceKey::RawSlot(_)) {
            non_bounded_stex_keys.insert(k);
        }
    }
    for disp in inst_storage_tex_dispatches.values() {
        match disp {
            StorageDispatch::TwoWayChoice { keys, .. } => {
                non_bounded_stex_keys.extend(keys.iter().copied());
            }
            StorageDispatch::BoundedIndexed { keys, .. } => {
                bounded_stex_keys.extend(keys.iter().copied());
            }
        }
    }
    let bounded_only_storage_tex_keys: BTreeSet<ResourceKey> = bounded_stex_keys
        .difference(&non_bounded_stex_keys)
        .copied()
        .collect();

    let atomic_storage_buf_keys = lowered_atomic_storage_buf_keys;
    let atomic_only_storage_keys: BTreeSet<ResourceKey> = unlowered_atomic_storage_buf_keys
        .difference(&non_atomic_storage_buf_keys)
        .copied()
        .filter(|k| !atomic_storage_buf_keys.contains(k))
        .collect();

    // WGSL forbids `textureLoad` on cube/cube-array textures; downgrade any texture that
    // also executes `image_load` from Cube/CubeArray to D2Array.
    for key in &tex_has_load {
        if let Some(dim) = tex_dims.get_mut(key)
            && matches!(*dim, TexDim::Cube | TexDim::CubeArray)
        {
            *dim = TexDim::D2Array;
        }
    }

    // Classify compare-used textures/samplers into pure depth/comparison bindings vs dual-use
    // split bindings so 2D/2DArray/Cube/CubeArray shadow maps always get hardware comparison.
    let super::shadow_split::ShadowComparePlan {
        tex_is_depth,
        tex_compare_split,
        samp_is_comparison,
        samp_compare_split,
    } = super::shadow_split::plan_shadow_compare_split(
        &tex_dims,
        &tex_has_compare,
        &tex_has_non_compare,
        &samp_has_compare,
        &samp_has_non_compare,
        &compare_tex_samp_pairs,
    );

    // Integer SRVs (`texture_*<u32|i32>`): combine runtime `--sample-type-hints` (guarding
    // float-consumed non-gather `image_sample*` slots from stale integer hints) with static
    // load-only integer inference.
    let tex_int_types = super::sample_type_infer::resolve_tex_int_types(
        active,
        &reachable_inst,
        &tex_has_load,
        &tex_has_sample,
        &tex_dims,
        &tex_is_depth,
        &tex_has_compare,
        &inst_tex_keys,
        &inst_tex_dispatches,
        &ps_mrt_types,
        options,
    );

    // Resolve storage-texture UAV formats: Priority 1 = explicit `--storage-format-hints`,
    // Priority 2 = static RDNA2 ISA inference (`dmask`, `d16`, VGPR/SGPR scalar-class dataflow),
    // Priority 3 = fallback `StorageFormat::Rgba8Unorm` (absent keys).
    let storage_tex_formats = super::storage_format_infer::resolve_storage_tex_formats(
        active,
        stage,
        &reachable_inst,
        &storage_tex_dims,
        &inst_storage_tex_keys,
        &inst_storage_tex_dispatches,
        &inst_tex_keys,
        &inst_tex_dispatches,
        &options.storage_tex_formats,
        &options.storage_tex_formats_by_source,
    );

    let min_vec4s = options.min_cbv_vec4_count.clamp(1, MAX_CBV_VEC4_COUNT);
    let cbv_slots: Vec<CbvSlotPlan> = cbv_usage
        .into_iter()
        .map(|(key, usage)| {
            let static_needed = usage.max_vec4_index.saturating_add(1);
            let floor = if usage.has_dynamic_offset {
                min_vec4s.max(DEFAULT_DYNAMIC_CBV_VEC4_COUNT)
            } else {
                min_vec4s
            };
            let vec4_count = static_needed.max(floor).clamp(1, MAX_CBV_VEC4_COUNT);
            let highest_vec4_offset = usage.max_vec4_index.min(vec4_count - 1);
            CbvSlotPlan {
                key,
                vec4_count,
                highest_vec4_offset,
                has_dynamic_offset: usage.has_dynamic_offset,
                has_static_offset: usage.has_static_offset,
                has_buffer_load: usage.has_buffer_load,
            }
        })
        .collect();
    let tex_slots: Vec<ResourceKey> = tex_dims.keys().copied().collect();
    let tex_swizzles = super::srv_swizzle::resolve_tex_swizzles(&tex_slots, &options.srv_swizzles);
    let samp_slots: Vec<ResourceKey> = samp_rsrc_set.into_iter().collect();
    let storage_buf_slots: Vec<StorageBufSlotPlan> = storage_buf_usage
        .into_iter()
        .map(|(key, writable)| StorageBufSlotPlan { key, writable })
        .collect();
    let storage_tex_slots: Vec<ResourceKey> = storage_tex_dims.keys().copied().collect();

    let mut bvh_ops: u32 = 0;
    let mut raw_address = false;
    let mut atomic64 = false;
    let mut has_lowered_flat_load = false;
    for (inst_idx, inst) in active.iter().enumerate() {
        if inst.truncated || !reachable_inst[inst_idx] {
            continue;
        }
        match &inst.detail {
            Rdna2Detail::Mimg { op, .. } if matches!(*op, 0xE6 | 0xE7) => {
                bvh_ops = bvh_ops.saturating_add(1);
            }
            Rdna2Detail::Flat { seg, op, lds, .. } if !*lds && matches!(*seg, 0 | 2) => {
                raw_address = true;
                if matches!(*op, 0x08..=0x0F) {
                    has_lowered_flat_load = true;
                } else if matches!(*op, 0x50..=0x5F) {
                    atomic64 = true;
                }
            }
            _ => {}
        }
    }
    let rt_arena = stage != ShaderStage::Vertex
        && mesh_output.is_none()
        && (bvh_ops > 0 || has_lowered_flat_load);

    for (&def_idx, writes) in &desc_analysis.choice_def_writes {
        if !reachable_inst.get(def_idx).copied().unwrap_or(false) {
            continue;
        }
        for &(_, write) in writes {
            match write {
                ChoiceWrite::CopySgpr(reg) if reg <= MAX_SGPR_INDEX => { sgprs.insert(reg); }
                ChoiceWrite::LaneLayerFromVgpr { vaddr, base_sgpr, .. } => {
                    vgprs.insert(vaddr);
                    if let Some(reg) = base_sgpr && reg <= MAX_SGPR_INDEX { sgprs.insert(reg); }
                }
                ChoiceWrite::LaneCndmaskInit { cond_src, .. }
                | ChoiceWrite::LaneCndmaskUpdate { cond_src, .. } if cond_src <= u16::from(MAX_SGPR_INDEX) => {
                    sgprs.insert(cond_src as u8);
                }
                _ => {}
            }
        }
    }

    let vs_uses_instance_index = stage == ShaderStage::Vertex
        && detect_vs_uses_instance_index(active, &vertex_storage_buf_insts);
    if vs_uses_instance_index {
        vgprs.insert(3);
    }

    let frag_inputs = if stage == ShaderStage::Fragment {
        let resolved = resolve_fragment_inputs(
            active,
            &reachable_inst,
            options.fssm_meta.as_ref().and_then(|m| m.ps_input_ena),
        );
        for &(reg, _) in &resolved.seeds {
            if let Ok(r) = u8::try_from(reg) {
                vgprs.insert(r);
            }
        }
        resolved
    } else {
        FragInputPlan::default()
    };

    let scalar_root_const_blocks = infer_scalar_root_const_blocks_with_tex_dispatches(
        active,
        stage,
        is_mesh,
        &vsharp_fetch_insts,
        &rodata_smem_const_loads,
        &rodata_smem_pool_loads,
        &rodata_buf_loads,
        &vertex_storage_buf_insts,
        &smem_rbw_base_sgprs,
        &compute_seed_wg_sgprs,
        compute_seed_tg_size_sgpr,
        &cbv_sources,
        &inst_tex_keys,
        &inst_samp_keys,
        &inst_storage_buf_keys,
        &inst_storage_tex_keys,
        &inst_storage_buf_dispatches,
        &inst_storage_tex_dispatches,
        &inst_tex_dispatches,
        &inst_samp_dispatches,
    );
    for block in &scalar_root_const_blocks {
        for &(reg, _) in &block.seeded_sgprs {
            sgprs.insert(reg);
        }
    }

    if !stex_remap.is_empty() || !tex_remap.is_empty() {
        super::tsharp_dims::remap_tsharp_defs(&mut smem_tsharp_defs, &tex_remap, &stex_remap);
    }
    let tsharp_dims = super::tsharp_dims::TSharpDimsContext::build(active, smem_tsharp_defs);
    let frag_f16_interp = super::frag_f16_interp::build_frag_f16_interp_plan(
        &mut frag_attr_set,
        &mut frag_attr_interp,
        &frag_attr_f32_channels,
        &frag_attr_f16_low_channels,
        &frag_attr_f16_high_channels,
        options.preserve_fragment_interpolation,
    );

    ProgramPlan {
        stage,
        entry_point,
        workgroup_size,
        compute_seed_wg_sgprs,
        compute_seed_tg_size_sgpr,
        tsharp_dims,
        scalar_root_const_blocks,
        active_inst_count,
        vertex_input_mode,
        vs_uses_instance_index,
        vertex_attrs,
        swappc_fetch_attrs,
        has_buffer_fetch,
        legacy_uv_attr_index,
        vsharp_fetch_insts,
        rodata_pools,
        rodata_smem_const_loads,
        rodata_smem_pool_loads,
        rodata_buf_loads,
        indirect_smem_cbv_keys,
        cbv_sources,
        cbv_unresolved_reasons,
        tex_unresolved_reasons,
        samp_unresolved_reasons,
        storage_buf_unresolved_reasons,
        storage_tex_unresolved_reasons,
        inst_tex_keys,
        inst_samp_keys,
        inst_storage_buf_keys,
        inst_storage_tex_keys,
        inst_storage_buf_dispatches,
        inst_storage_tex_dispatches,
        inst_tex_dispatches,
        inst_samp_dispatches,
        bounded_choice_shifted_by_2: desc_analysis.bounded_choice_shifted_by_2,
        choice_def_writes: desc_analysis.choice_def_writes,
        choice_count: desc_analysis.choice_count,
        tex_dims,
        tex_is_depth,
        tex_compare_split,
        tex_int_types,
        tex_swizzles,
        samp_is_comparison,
        samp_compare_split,
        storage_tex_dims,
        atomic_storage_tex_keys,
        storage_tex_formats,
        vertex_storage_buf_insts,
        vertex_fetch_vb_slots,
        cbv_slots,
        tex_slots,
        samp_slots,
        storage_buf_slots,
        storage_tex_slots,
        uses_lds,
        uses_lds_atomics,
        lds_dwords: super::lds_extended::compute_lds_dwords(active, uses_lds, uses_wave_lds),
        uses_wave_lds,
        wave_emul_mode: options.wave_emul_mode,
        is_wave32,
        frag_attrs: frag_attr_set.into_iter().collect(),
        frag_attr_interp: if options.preserve_fragment_interpolation {
            frag_attr_interp
        } else {
            BTreeMap::new()
        },
        frag_f16_interp,
        frag_inputs,
        vs_params: vs_param_set.into_iter().collect(),
        ps_mrts,
        ps_mrt_types,
        ps_exports_depth,
        ps_exports_sample_mask,
        vgprs,
        sgprs,
        lane_spill_slots,
        needs_vcc,
        needs_vcc_hi,
        vcc_lo_scalar_written,
        needs_scc,
        needs_exec,
        needs_m0,
        mesh_output,
        rt_arena,
        bvh_ops,
        raw_address,
        atomic64,
        atomic_storage_buf_keys,
        atomic_only_storage_keys,
        bounded_only_storage_tex_keys,
        duplicate_bindings_folded,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rdna2::{analyze_instructions, decode_program};

    fn words_to_bytes(words: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(words.len() * 4);
        for &w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn enc_sopp(op: u8, simm16: u16) -> u32 {
        (0b1011_1111_1u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
    }

    fn enc_vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
        let w0 = (0b1101_01u32 << 26) | (u32::from(op & 0x3FF) << 16) | u32::from(vdst);
        let w1 = u32::from(src0 & 0x1FF)
            | (u32::from(src1 & 0x1FF) << 9)
            | (u32::from(src2 & 0x1FF) << 18);
        [w0, w1]
    }

    fn enc_ds(
        op: u8,
        offset0: u8,
        offset1: u8,
        addr: u8,
        data0: u8,
        data1: u8,
        vdst: u8,
    ) -> [u32; 2] {
        let w0 = (0b1101_10u32 << 26)
            | (u32::from(op) << 18)
            | (u32::from(offset1) << 8)
            | u32::from(offset0);
        let w1 = (u32::from(vdst) << 24)
            | (u32::from(data1) << 16)
            | (u32::from(data0) << 8)
            | u32::from(addr);
        [w0, w1]
    }

    fn enc_mubuf(
        op: u8,
        offset: u16,
        offen: bool,
        idxen: bool,
        vaddr: u8,
        vdata: u8,
        srsrc: u8,
        soffset: u8,
    ) -> [u32; 2] {
        let w0 = (0b1110_00u32 << 26)
            | (u32::from(op & 0x7F) << 18)
            | (u32::from(idxen) << 13)
            | (u32::from(offen) << 12)
            | u32::from(offset & 0xFFF);
        let w1 = (u32::from(soffset) << 24)
            | (u32::from(srsrc & 0x1F) << 16)
            | (u32::from(vdata) << 8)
            | u32::from(vaddr);
        [w0, w1]
    }

    fn enc_mtbuf(
        op: u8,
        format: u8,
        offset: u16,
        offen: bool,
        idxen: bool,
        vaddr: u8,
        vdata: u8,
        srsrc: u8,
        soffset: u8,
    ) -> [u32; 2] {
        let w0 = (0b1110_10u32 << 26)
            | (u32::from(format & 0x7F) << 19)
            | (u32::from(op & 0x7) << 16)
            | (u32::from(idxen) << 13)
            | (u32::from(offen) << 12)
            | u32::from(offset & 0xFFF);
        let w1 = (u32::from(soffset) << 24)
            | (u32::from(srsrc & 0x1F) << 16)
            | (u32::from(vdata) << 8)
            | u32::from(vaddr)
            | (u32::from((op >> 3) & 1) << 21);
        [w0, w1]
    }

    fn enc_exp_pos0(v0: u8, v1: u8, v2: u8, v3: u8) -> [u32; 2] {
        let w0 = (0b1111_10u32 << 26) | (1u32 << 11) | (12u32 << 4) | 0xF;
        let w1 = (u32::from(v3) << 24)
            | (u32::from(v2) << 16)
            | (u32::from(v1) << 8)
            | u32::from(v0);
        [w0, w1]
    }

    fn plan_words(words: &[u32], stage: Rdna2StageOverride) -> ProgramPlan {
        let bytes = words_to_bytes(words);
        let insts = decode_program(&bytes);
        let summary = analyze_instructions(&bytes, &insts);
        let opts = Rdna2TranslateOptions {
            stage,
            ..Default::default()
        };
        plan_program(&bytes, &summary, &insts, &opts)
    }

    #[test]
    fn plan_vop3_0x373_records_src2_vgpr_and_sgpr() {
        let mut words = Vec::new();
        // v_mad_u32_u16 v5, 1, 2, v19
        words.extend_from_slice(&enc_vop3(0x373, 5, 129, 130, 256 + 19));
        // v_mad_u32_u16 v6, 1, 2, s11
        words.extend_from_slice(&enc_vop3(0x373, 6, 129, 130, 11));
        words.push(enc_sopp(0x01, 0));

        let plan = plan_words(&words, Rdna2StageOverride::Compute);
        assert!(plan.vgprs.contains(&19), "src2 VGPR v19 must be planned");
        assert!(plan.sgprs.contains(&11), "src2 SGPR s11 must be planned");
    }

    #[test]
    fn plan_wave2_ds_ops_track_lds_atomics_m0_and_vgpr_counts() {
        // 1) ds_write2_b64 (0x4E): reads addr v2, data0 v[10:11], data1 v[14:15]
        let mut w_w2 = Vec::new();
        w_w2.extend_from_slice(&enc_ds(0x4E, 0, 1, 2, 10, 14, 0));
        w_w2.push(enc_sopp(0x01, 0));
        let p_w2 = plan_words(&w_w2, Rdna2StageOverride::Compute);
        assert!(p_w2.uses_lds);
        assert!(!p_w2.uses_lds_atomics);
        for reg in [2u8, 10, 11, 14, 15] {
            assert!(p_w2.vgprs.contains(&reg), "ds_write2_b64 missing v{reg}");
        }

        // 2) ds_write2st64_b64 (0x4F): reads addr v3, data0 v[20:21], data1 v[24:25]
        let mut w_w2s = Vec::new();
        w_w2s.extend_from_slice(&enc_ds(0x4F, 0, 1, 3, 20, 24, 0));
        w_w2s.push(enc_sopp(0x01, 0));
        let p_w2s = plan_words(&w_w2s, Rdna2StageOverride::Compute);
        assert!(p_w2s.uses_lds);
        for reg in [3u8, 20, 21, 24, 25] {
            assert!(p_w2s.vgprs.contains(&reg), "ds_write2st64_b64 missing v{reg}");
        }

        // 3) ds_read2_b64 (0x77): reads addr v4, writes v[30:33]
        let mut w_r2 = Vec::new();
        w_r2.extend_from_slice(&enc_ds(0x77, 0, 1, 4, 0, 0, 30));
        w_r2.push(enc_sopp(0x01, 0));
        let p_r2 = plan_words(&w_r2, Rdna2StageOverride::Compute);
        assert!(p_r2.uses_lds);
        for reg in [4u8, 30, 31, 32, 33] {
            assert!(p_r2.vgprs.contains(&reg), "ds_read2_b64 missing v{reg}");
        }

        // 4) ds_append (0x3E): M0-based atomic, writes v12, does NOT read addr v9
        let mut w_app = Vec::new();
        w_app.extend_from_slice(&enc_ds(0x3E, 4, 0, 9, 0, 0, 12));
        w_app.push(enc_sopp(0x01, 0));
        let p_app = plan_words(&w_app, Rdna2StageOverride::Compute);
        assert!(p_app.uses_lds);
        assert!(p_app.uses_lds_atomics);
        assert!(p_app.needs_m0);
        assert!(p_app.vgprs.contains(&12));
        assert!(!p_app.vgprs.contains(&9), "ds_append does not read addr VGPR");

        // 5) ds_write_b16_d16_hi (0xA1) + ds_read_u16_d16 (0xA6) + ds_read_u16_d16_hi (0xA7)
        let mut w_d16 = Vec::new();
        w_d16.extend_from_slice(&enc_ds(0xA1, 0, 0, 5, 6, 0, 0));
        w_d16.extend_from_slice(&enc_ds(0xA6, 0, 0, 5, 0, 0, 7));
        w_d16.extend_from_slice(&enc_ds(0xA7, 2, 0, 5, 0, 0, 8));
        w_d16.push(enc_sopp(0x01, 0));
        let p_d16 = plan_words(&w_d16, Rdna2StageOverride::Compute);
        assert!(p_d16.uses_lds);
        assert!(!p_d16.uses_lds_atomics);
        for reg in [5u8, 6, 7, 8] {
            assert!(p_d16.vgprs.contains(&reg), "D16 DS op missing v{reg}");
        }

        // 6) Signed ds_min_i32 (0x05) & ds_max_rtn_i32 (0x26)
        let mut w_sgn = Vec::new();
        w_sgn.extend_from_slice(&enc_ds(0x05, 0, 0, 2, 3, 0, 0));
        w_sgn.extend_from_slice(&enc_ds(0x26, 4, 0, 2, 4, 0, 9));
        w_sgn.push(enc_sopp(0x01, 0));
        let p_sgn = plan_words(&w_sgn, Rdna2StageOverride::Compute);
        assert!(p_sgn.uses_lds);
        assert!(p_sgn.uses_lds_atomics);
        for reg in [2u8, 3, 4, 9] {
            assert!(p_sgn.vgprs.contains(&reg), "signed DS atomic missing v{reg}");
        }
    }

    #[test]
    fn plan_vertex_mubuf_buffer_store_dwordx3_classifies_as_storage_buffer() {
        // Vertex shader executing an unresolved-slot `buffer_store_dwordx3` (0x1F) with
        // offen=true (vaddr=v3 -> SV_InstanceID!), vdata=v[10:12], srsrc=s[12:15] (slot 3),
        // soffset=s7, plus exp pos0 + s_endpgm.
        let mut words = Vec::new();
        words.extend_from_slice(&enc_mubuf(0x1F, 16, true, false, 3, 10, 3, 7));
        words.extend_from_slice(&enc_exp_pos0(0, 0, 0, 0));
        words.push(enc_sopp(0x01, 0));

        let plan = plan_words(&words, Rdna2StageOverride::Vertex);
        assert!(
            plan.vertex_storage_buf_insts.contains(&0),
            "vertex buffer_store_dwordx3 must be marked in vertex_storage_buf_insts"
        );
        assert!(
            !plan.has_buffer_fetch,
            "vertex store must not masquerade as IA vertex buffer fetch"
        );
        assert_eq!(plan.vertex_input_mode, VertexInputMode::VertexIndex);
        assert_eq!(plan.storage_buf_slots.len(), 1);
        assert_eq!(plan.storage_buf_slots[0].key, ResourceKey::RawSlot(3));
        assert!(
            !plan.storage_buf_slots[0].writable,
            "WebGPU forbids writable storage buffers in vertex stage"
        );
        for reg in [3u8, 10, 11, 12] {
            assert!(plan.vgprs.contains(&reg), "missing vertex store VGPR v{reg}");
        }
        assert!(plan.sgprs.contains(&7), "missing vertex store soffset s7");
        assert!(
            plan.vs_uses_instance_index,
            "vertex store reading v3 as vaddr must set vs_uses_instance_index"
        );
    }

    #[test]
    fn plan_vertex_mtbuf_store_classifies_as_storage_buffer() {
        // Vertex shader with `tbuffer_store_format_xyz` (MTBUF op 0x06) on raw slot 2.
        let mut words = Vec::new();
        words.extend_from_slice(&enc_mtbuf(0x06, 74, 0, true, false, 1, 14, 2, 0x7D));
        words.extend_from_slice(&enc_exp_pos0(0, 0, 0, 0));
        words.push(enc_sopp(0x01, 0));

        let plan = plan_words(&words, Rdna2StageOverride::Vertex);
        assert!(plan.vertex_storage_buf_insts.contains(&0));
        assert!(!plan.has_buffer_fetch);
        assert_eq!(plan.storage_buf_slots.len(), 1);
        assert_eq!(plan.storage_buf_slots[0].key, ResourceKey::RawSlot(2));
        assert!(!plan.storage_buf_slots[0].writable);
        for reg in [1u8, 14, 15, 16] {
            assert!(plan.vgprs.contains(&reg), "missing vertex mtbuf store VGPR v{reg}");
        }
    }
}

/// Whether a native `COMPUTE_NUM_THREAD_*` shape fits WebGPU's negotiated compute limits
/// (`maxComputeWorkgroupSizeX/Y/Z` 1024/1024/64, `maxComputeInvocationsPerWorkgroup` 1024).
fn native_workgroup_size_fits([x, y, z]: [u32; 3]) -> bool {
    (1..=1024).contains(&x)
        && (1..=1024).contains(&y)
        && (1..=64).contains(&z)
        && x * y * z <= 1024
}
