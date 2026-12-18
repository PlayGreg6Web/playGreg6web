//! Analysis and narrowing for 32-bit typed `MUBUF` formatted buffer ops (`buffer_load_format_xyzw`
//! / `buffer_store_format_xyzw` with `idxen=1, offen=0`).
//!
//! On AMD RDNA2 (GFX10.3), typed `RWBuffer<T>` / `Buffer<T>` descriptors (`V#`) carry the element
//! byte stride in hardware (`4` bytes for `R32_UINT` / `R32_FLOAT`, `8` bytes for
//! `R32G32_UINT` / `R32G32_FLOAT`, `16` bytes for `R32G32B32A32_FLOAT`). The Xbox/DXC backend
//! routinely lowers 1- and 2-component `RWBuffer` stores to `buffer_store_format_xyzw`
//! (`op = 0x07`, `bit25 = 0`) using three hardware idioms:
//! 1. **4-way scalar splat (1-component, `stride = 4`):** copies the single scalar value
//!    identically into all 4 `vdata` registers (`v[d] == v[d+1] == v[d+2] == v[d+3]`, via
//!    `v_mov_b32` or `v_lshrrev_b64 ..., 0, 0/-1`) before `buffer_store_format_xyzw`.
//! 2. **Single-channel `.x`-only RMW (1-component, `stride = 4`):** pairs
//!    `buffer_load_format_xyzw v[d]` -> overwrite `v[d]` only (leaving `v[d+1..d+3]` untouched
//!    and unread elsewhere) -> `buffer_store_format_xyzw v[d]` on a buffer also accessed via
//!    1-component `buffer_load_format_x` / `buffer_store_format_x`.
//! 3. **2-component `.x`-padded store (2-component, `stride = 8`):** writes two distinct values
//!    into `v[d], v[d+1]` and replicates the non-constant `.x` value into the unused `.z, .w`
//!    lanes (`v[d] != v[d+1] && v[d+2] == v[d] && v[d+3] == v[d]`).
//!
//! Lowering those `xyzw` instructions with a hardcoded 16-byte stride (`idx * 4`) and 4-dword
//! writes scatters 1- or 2-dword elements to `4 * idx` and clobbers neighboring elements,
//! corrupting volumetric cloud radix sorts, deferred lighting tile lists, and GPU culling buffers.
//!
//! This module runs a sound, bounded forward CFG dataflow pass over VGPR/SGPR value provenance
//! to identify proven 1- and 2-dword typed buffers and returns `inst_idx -> dword_width` (`1|2`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::rdna2::{Rdna2Detail, Rdna2Instruction};
use crate::rdna2_cfg::ControlFlowGraph;

use super::dpp::is_dpp_src0;
use super::ir_state::IrEmitter;
use super::isa_helpers::{
    DsLdsOp, MAX_SGPR_INDEX, ProgramPlan, ResourceKey, StorageBufOpKind, StorageDispatch,
    checked_vgpr_reg, ds_lds_op, mubuf_is_atomic, mubuf_storage_op, smem_load_dword_count,
};

/// Combined MUBUF formatted buffer analysis:
/// - `narrow_insts`: 32-bit `xyzw` ops narrowed to `1` or `2` dwords (`stride = 4` or `8`).
/// - `xyzw_u16_insts`: un-narrowed `buffer_{load,store}_format_xyzw` ops whose 4 channels are
///   proven 16-bit (`R16G16B16A16_UINT`, `stride = 8` -> unpack/pack 4x16-bit across 2 dwords).
/// - `subdword_store_insts`: 1-component `buffer_store_format_x` / narrowed 1-comp `xyzw` stores
///   whose value is proven 16-bit/8-bit (needs atomic sub-dword RMW when runtime `V#.STRIDE < 4`).
#[derive(Clone, Debug, Default)]
pub(super) struct MubufFormatAnalysis {
    pub(super) narrow_insts: BTreeMap<usize, u8>,
    pub(super) xyzw_u16_insts: BTreeSet<usize>,
    pub(super) subdword_store_insts: BTreeSet<usize>,
}

/// Upper bound on CFG worklist visits per basic block (matches `exec_dataflow.rs`).
const MAX_BLOCK_VISITS: u8 = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VgprVal {
    /// Distinct value defined at `(inst_idx, comp)`.
    Def { inst_idx: usize, comp: u8 },
    /// Live-in VGPR at shader entry.
    Entry(u8),
    /// Conservative phi value at block `block` for VGPR `reg` (never compares equal across regs).
    Phi { block: usize, reg: u8 },
    /// Exact 32-bit compile-time constant (inline or literal).
    Const(u32),
    /// Copy of SGPR `reg` at its definition site `sgpr_def`.
    Sgpr { reg: u8, sgpr_def: usize },
    /// Component `comp` (`0..4`) produced by 32-bit `buffer_load_format_xyzw` at `load_inst`.
    FmtLoadXyzw {
        load_inst: usize,
        srsrc: u8,
        vaddr: u8,
        comp: u8,
    },
}

#[derive(Clone, PartialEq, Eq)]
struct FlowState {
    vgpr: [VgprVal; 256],
    sgpr_def: [usize; (MAX_SGPR_INDEX as usize) + 1],
}

impl FlowState {
    fn entry() -> Self {
        let mut vgpr = [VgprVal::Entry(0); 256];
        for (i, slot) in vgpr.iter_mut().enumerate() {
            *slot = VgprVal::Entry(i as u8);
        }
        Self {
            vgpr,
            sgpr_def: [usize::MAX; (MAX_SGPR_INDEX as usize) + 1],
        }
    }

    fn meet_into(&mut self, incoming: &Self, block_id: usize) -> bool {
        let mut changed = false;
        for r in 0..256 {
            if self.vgpr[r] != incoming.vgpr[r] {
                let phi = VgprVal::Phi {
                    block: block_id,
                    reg: r as u8,
                };
                if self.vgpr[r] != phi {
                    self.vgpr[r] = phi;
                    changed = true;
                }
            }
        }
        let phi_sgpr = usize::MAX - 1 - block_id;
        for s in 0..self.sgpr_def.len() {
            if self.sgpr_def[s] != incoming.sgpr_def[s] && self.sgpr_def[s] != phi_sgpr {
                self.sgpr_def[s] = phi_sgpr;
                changed = true;
            }
        }
        changed
    }

    #[inline]
    fn clobber_vgprs(&mut self, base: u8, count: u8, inst_idx: usize) {
        for k in 0..count {
            if let Some(r) = checked_vgpr_reg(base, k) {
                self.vgpr[usize::from(r)] = VgprVal::Def { inst_idx, comp: k };
            }
        }
    }

    #[inline]
    fn clobber_sgprs(&mut self, base: u8, count: u8, inst_idx: usize) {
        for k in 0..count {
            if let Some(r) = base.checked_add(k)
                && r <= MAX_SGPR_INDEX
            {
                self.sgpr_def[usize::from(r)] = inst_idx;
            }
        }
    }
}

/// Returns `true` when the raw GFX10.3 MUBUF instruction word has bit 25 (`OP[7]`, `d16`) set.
#[inline]
pub(super) fn mubuf_is_d16_raw(bytes: &[u8], offset: usize) -> bool {
    bytes
        .get(offset..offset + 4)
        .and_then(|s| <[u8; 4]>::try_from(s).ok())
        .map(|arr| (u32::from_le_bytes(arr) >> 25) & 1 != 0)
        .unwrap_or(false)
}

/// Decode a GFX10.3 inline constant or literal `src` operand to its exact 32-bit bit pattern.
fn decode_src_const_u32(src: u16, literal: Option<u32>) -> Option<u32> {
    match src {
        128..=192 => Some(u32::from(src - 128)),
        193..=208 => Some((-(i32::from(src - 192))) as u32),
        240 => Some(0.5_f32.to_bits()),
        241 => Some((-0.5_f32).to_bits()),
        242 => Some(1.0_f32.to_bits()),
        243 => Some((-1.0_f32).to_bits()),
        244 => Some(2.0_f32.to_bits()),
        245 => Some((-2.0_f32).to_bits()),
        246 => Some(4.0_f32.to_bits()),
        247 => Some((-4.0_f32).to_bits()),
        248 => Some(0x3E22_F983), // 1 / (2*pi)
        255 => literal,
        _ => None,
    }
}

fn eval_mov_src(state: &FlowState, inst_idx: usize, src0: u16, literal: Option<u32>) -> VgprVal {
    if (256..=511).contains(&src0) {
        state.vgpr[usize::from((src0 - 256) as u8)]
    } else if src0 <= u16::from(MAX_SGPR_INDEX) {
        let reg = src0 as u8;
        VgprVal::Sgpr {
            reg,
            sgpr_def: state.sgpr_def[usize::from(reg)],
        }
    } else if let Some(c) = decode_src_const_u32(src0, literal) {
        VgprVal::Const(c)
    } else {
        VgprVal::Def { inst_idx, comp: 0 }
    }
}

fn transfer_inst(state: &mut FlowState, bytes: &[u8], inst_idx: usize, inst: &Rdna2Instruction) {
    if inst.truncated {
        return;
    }
    match &inst.detail {
        Rdna2Detail::Sop1 { op, sdst, .. } => {
            let count = if matches!(
                *op,
                0x04 | 0x06
                    | 0x08
                    | 0x0A
                    | 0x0C
                    | 0x0E
                    | 0x10
                    | 0x12
                    | 0x14
                    | 0x16
                    | 0x20..=0x2B
                    | 0x2F
                    | 0x37..=0x3C
                    | 0x3E
            ) {
                2
            } else {
                1
            };
            state.clobber_sgprs(*sdst, count, inst_idx);
        }
        Rdna2Detail::Sop2 { op, sdst, .. } => {
            let count = if matches!(
                *op,
                0x0B | 0x0F
                    | 0x11
                    | 0x13
                    | 0x15
                    | 0x17
                    | 0x19
                    | 0x1B
                    | 0x1D
                    | 0x1F
                    | 0x21
                    | 0x23
                    | 0x25
            ) {
                2
            } else {
                1
            };
            state.clobber_sgprs(*sdst, count, inst_idx);
        }
        Rdna2Detail::Sopk { sdst, .. } => {
            state.clobber_sgprs(*sdst, 1, inst_idx);
        }
        Rdna2Detail::Smem { op, sdata, .. } => {
            if let Some(n) = smem_load_dword_count(*op) {
                state.clobber_sgprs(*sdata, n, inst_idx);
            }
        }
        Rdna2Detail::Vop1 {
            op,
            vdst,
            src0,
            literal,
        } => {
            if *op == 0x02 {
                // `v_readfirstlane_b32 sdst, vsrc` writes an SGPR, not a VGPR.
                state.clobber_sgprs(*vdst, 1, inst_idx);
            } else if *op == 0x01 && *src0 != 0xF9 && !is_dpp_src0(*src0) {
                state.vgpr[usize::from(*vdst)] = eval_mov_src(state, inst_idx, *src0, *literal);
            } else {
                let width = if matches!(
                    *op,
                    0x04..=0x07 | 0x0C | 0x0F | 0x18..=0x1D | 0x2F..=0x31 | 0x33 | 0x38 | 0x3A
                ) {
                    2
                } else {
                    1
                };
                state.clobber_vgprs(*vdst, width, inst_idx);
            }
        }
        Rdna2Detail::Vop2 { vdst, .. } => {
            state.clobber_vgprs(*vdst, 1, inst_idx);
        }
        Rdna2Detail::Vop3 {
            op,
            vdst,
            sdst,
            src0,
            src1,
            clamp,
            omod,
            abs,
            neg,
            op_sel,
            literal,
            ..
        } => {
            if let Some(s) = *sdst {
                state.clobber_sgprs(s, 2, inst_idx);
            }
            if *op <= 0xFF {
                state.clobber_sgprs(*vdst, 2, inst_idx);
            } else if *op == 0x360 {
                // `v_readlane_b32 sdst, vsrc, lane` writes an SGPR.
                state.clobber_sgprs(*vdst, 1, inst_idx);
            } else if *op == 0x182 {
                // `v_readfirstlane_b32` in VOP3 form.
                state.clobber_sgprs(*vdst, 1, inst_idx);
            } else if *op == 0x181
                && !*clamp
                && *omod == 0
                && *abs == 0
                && *neg == 0
                && *op_sel == 0
            {
                state.vgpr[usize::from(*vdst)] = eval_mov_src(state, inst_idx, *src0, *literal);
            } else if *op == 0x300
                && *src0 == 128
                && matches!(*src1, 128 | 193)
                && *abs == 0
                && *neg == 0
            {
                // `v_lshrrev_b64 v[d:d+1], 0, 0/-1` — AMD Xbox 64-bit zero / -1 splat idiom.
                let val = if *src1 == 128 { 0u32 } else { u32::MAX };
                state.vgpr[usize::from(*vdst)] = VgprVal::Const(val);
                if let Some(hi) = checked_vgpr_reg(*vdst, 1) {
                    state.vgpr[usize::from(hi)] = VgprVal::Const(val);
                }
            } else {
                let width = if matches!(
                    *op,
                    0x164..=0x16B
                        | 0x184..=0x187
                        | 0x18C
                        | 0x18F
                        | 0x198..=0x19D
                        | 0x1AF..=0x1B1
                        | 0x1B3
                        | 0x1B8
                        | 0x1BA
                        | 0x280
                        | 0x2FF..=0x301
                        | 0x364..=0x369
                ) {
                    2
                } else {
                    1
                };
                state.clobber_vgprs(*vdst, width, inst_idx);
            }
        }
        Rdna2Detail::Vop3P { vdst, .. } | Rdna2Detail::Vintrp { vdst, .. } => {
            state.clobber_vgprs(*vdst, 1, inst_idx);
        }
        Rdna2Detail::Mubuf {
            op,
            offen,
            idxen,
            glc,
            vaddr,
            vdata,
            srsrc,
            ..
        } => {
            if *op == 0x03 && *idxen && !*offen && !mubuf_is_d16_raw(bytes, inst.offset) {
                for k in 0..4u8 {
                    if let Some(r) = checked_vgpr_reg(*vdata, k) {
                        state.vgpr[usize::from(r)] = VgprVal::FmtLoadXyzw {
                            load_inst: inst_idx,
                            srsrc: *srsrc,
                            vaddr: *vaddr,
                            comp: k,
                        };
                    }
                }
            } else if let Some(buf_op) = mubuf_storage_op(*op) {
                if !buf_op.is_store() {
                    state.clobber_vgprs(*vdata, buf_op.vdata_count(), inst_idx);
                }
            } else if mubuf_is_atomic(*op) && *glc {
                let cnt = if *op >= 0x50 { 2 } else { 1 };
                state.clobber_vgprs(*vdata, cnt, inst_idx);
            }
        }
        Rdna2Detail::Mtbuf { op, vdata, .. } => {
            if let Some(buf_op) = super::isa_helpers::mtbuf_storage_op(*op)
                && !buf_op.is_store()
            {
                state.clobber_vgprs(*vdata, buf_op.vdata_count(), inst_idx);
            }
        }
        Rdna2Detail::Mimg {
            op,
            dmask,
            glc,
            vdata,
            ..
        } => {
            // Pure image_store (0x08..=0x0E) does not write vdata; loads/samples/glc atomics do.
            let is_store = matches!(*op, 0x08..=0x0E);
            let is_atomic = matches!(*op, 0x0F..=0x1B);
            if !is_store && (!is_atomic || *glc) {
                let cnt = (dmask.count_ones() as u8).clamp(1, 4);
                state.clobber_vgprs(*vdata, cnt, inst_idx);
            }
        }
        Rdna2Detail::Ds { op, vdst, .. } => {
            if let Some(ds_op) = ds_lds_op(*op) {
                let cnt = match ds_op {
                    DsLdsOp::WriteContiguous(_)
                    | DsLdsOp::Write2 { .. }
                    | DsLdsOp::Atomic {
                        returns_value: false,
                        ..
                    } => 0,
                    DsLdsOp::ReadContiguous(n) => n.max(1),
                    DsLdsOp::Read2 { .. } => 2,
                    DsLdsOp::Atomic {
                        returns_value: true,
                        ..
                    }
                    | DsLdsOp::Swizzle
                    | DsLdsOp::BPermute
                    | DsLdsOp::Permute => 1,
                };
                if cnt > 0 {
                    state.clobber_vgprs(*vdst, cnt, inst_idx);
                }
            } else {
                // Unknown DS op: conservatively clobber 4 VGPRs if it could be a read/rtn.
                state.clobber_vgprs(*vdst, 4, inst_idx);
            }
        }
        Rdna2Detail::Flat { op, glc, vdst, .. } => {
            let is_store = matches!(*op, 0x18..=0x1F);
            let is_atomic = *op >= 0x30;
            if !is_store && (!is_atomic || *glc) {
                state.clobber_vgprs(*vdst, 4, inst_idx);
            }
        }
        Rdna2Detail::Sopp { .. }
        | Rdna2Detail::Sopc { .. }
        | Rdna2Detail::Vopc { .. }
        | Rdna2Detail::Exp { .. }
        | Rdna2Detail::Unknown { .. } => {}
    }
}

#[derive(Default)]
struct BufferFormatEvidence {
    has_single_comp: bool,
    has_explicit_xy: bool,
    has_explicit_xyz: bool,
    has_non_x_rmw: bool,
    has_distinct_multi_store: bool,
    has_splat4_const: bool,
    has_splat4_nonconst: bool,
    has_splat2: bool,
    has_rmw_x_only: bool,
}

impl BufferFormatEvidence {
    /// Resolve the proven element dword width (`Some(1)` or `Some(2)`) when all evidence on this
    /// `ResourceKey` is mutually consistent, or `None` to preserve full 4-dword `stride = 16`.
    fn resolved_width(&self) -> Option<u8> {
        if self.has_explicit_xyz || self.has_non_x_rmw || self.has_distinct_multi_store {
            return None;
        }
        if self.has_splat2 && !self.has_single_comp && !self.has_splat4_nonconst && !self.has_rmw_x_only {
            return Some(2);
        }
        let has_splat4 = self.has_splat4_const || self.has_splat4_nonconst;
        if !self.has_explicit_xy
            && !self.has_splat2
            && (has_splat4 || (self.has_rmw_x_only && self.has_single_comp))
        {
            return Some(1);
        }
        None
    }
}

fn inst_resource_keys(plan: &ProgramPlan, inst_idx: usize, srsrc: u8) -> Vec<ResourceKey> {
    match plan.inst_storage_buf_dispatches.get(&inst_idx) {
        Some(StorageDispatch::TwoWayChoice { keys, .. }) => keys.to_vec(),
        Some(StorageDispatch::BoundedIndexed { keys, .. }) if !keys.is_empty() => keys.clone(),
        _ => vec![
            plan.inst_storage_buf_keys
                .get(&inst_idx)
                .copied()
                .unwrap_or(ResourceKey::RawSlot(srsrc)),
        ],
    }
}

fn note_rmw_read(
    leaked_loads: &mut BTreeSet<usize>,
    rmw_pairs: &BTreeMap<usize, usize>,
    state: &FlowState,
    reg: u8,
    inst_idx: usize,
) {
    if let VgprVal::FmtLoadXyzw {
        load_inst, comp, ..
    } = state.vgpr[usize::from(reg)]
        && comp >= 1
        && let Some(&allowed_store) = rmw_pairs.get(&load_inst)
        && inst_idx != allowed_store
    {
        leaked_loads.insert(load_inst);
    }
}

fn note_rmw_src(
    leaked_loads: &mut BTreeSet<usize>,
    rmw_pairs: &BTreeMap<usize, usize>,
    state: &FlowState,
    src: u16,
    inst_idx: usize,
) {
    if (256..=511).contains(&src) {
        note_rmw_read(leaked_loads, rmw_pairs, state, (src - 256) as u8, inst_idx);
    }
}

/// Checks whether any instruction other than `allowed_store_idx` reads a VGPR whose current
/// value is `FmtLoadXyzw { load_inst, comp: 1..=3 }`.
fn check_rmw_yzw_unread_elsewhere(
    block_in: &[Option<FlowState>],
    bytes: &[u8],
    active: &[Rdna2Instruction],
    cfg: &ControlFlowGraph,
    rmw_pairs: &BTreeMap<usize, usize>, // load_inst -> store_inst
) -> BTreeSet<usize> {
    let mut leaked_loads = BTreeSet::new();
    if rmw_pairs.is_empty() {
        return leaked_loads;
    }
    for (bb_id, block) in cfg.blocks.iter().enumerate() {
        if block.synthetic_exit {
            continue;
        }
        let Some(mut state) = block_in[bb_id].clone() else {
            continue;
        };
        for inst_idx in block.instr_range.clone() {
            let Some(inst) = active.get(inst_idx) else {
                continue;
            };
            if !inst.truncated {
                match &inst.detail {
                    Rdna2Detail::Vop1 { src0, .. } => {
                        note_rmw_src(&mut leaked_loads, rmw_pairs, &state, *src0, inst_idx);
                    }
                    Rdna2Detail::Vopc { src0, vsrc1, .. } | Rdna2Detail::Vop2 { src0, vsrc1, .. } => {
                        note_rmw_src(&mut leaked_loads, rmw_pairs, &state, *src0, inst_idx);
                        note_rmw_read(&mut leaked_loads, rmw_pairs, &state, *vsrc1, inst_idx);
                    }
                    Rdna2Detail::Vop3 {
                        src0, src1, src2, ..
                    }
                    | Rdna2Detail::Vop3P {
                        src0, src1, src2, ..
                    } => {
                        note_rmw_src(&mut leaked_loads, rmw_pairs, &state, *src0, inst_idx);
                        note_rmw_src(&mut leaked_loads, rmw_pairs, &state, *src1, inst_idx);
                        note_rmw_src(&mut leaked_loads, rmw_pairs, &state, *src2, inst_idx);
                    }
                    Rdna2Detail::Vintrp { vsrc, .. } => {
                        note_rmw_read(&mut leaked_loads, rmw_pairs, &state, *vsrc, inst_idx);
                    }
                    Rdna2Detail::Exp { en, vsrc, .. } => {
                        for (k, &r) in vsrc.iter().enumerate() {
                            if (en & (1u8 << k)) != 0 {
                                note_rmw_read(&mut leaked_loads, rmw_pairs, &state, r, inst_idx);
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
                            note_rmw_read(&mut leaked_loads, rmw_pairs, &state, *vaddr, inst_idx);
                        }
                        if let Some(buf_op) = mubuf_storage_op(*op)
                            && buf_op.is_store()
                        {
                            for k in 0..buf_op.vdata_count() {
                                if let Some(r) = checked_vgpr_reg(*vdata, k) {
                                    note_rmw_read(&mut leaked_loads, rmw_pairs, &state, r, inst_idx);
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
                            note_rmw_read(&mut leaked_loads, rmw_pairs, &state, *vaddr, inst_idx);
                        }
                        if let Some(buf_op) = super::isa_helpers::mtbuf_storage_op(*op)
                            && buf_op.is_store()
                        {
                            for k in 0..buf_op.vdata_count() {
                                if let Some(r) = checked_vgpr_reg(*vdata, k) {
                                    note_rmw_read(&mut leaked_loads, rmw_pairs, &state, r, inst_idx);
                                }
                            }
                        }
                    }
                    Rdna2Detail::Mimg {
                        op,
                        dmask,
                        vaddr,
                        vdata,
                        ..
                    } => {
                        note_rmw_read(&mut leaked_loads, rmw_pairs, &state, *vaddr, inst_idx);
                        if matches!(*op, 0x08..=0x1B) {
                            for k in 0..(dmask.count_ones() as u8).clamp(1, 4) {
                                if let Some(r) = checked_vgpr_reg(*vdata, k) {
                                    note_rmw_read(&mut leaked_loads, rmw_pairs, &state, r, inst_idx);
                                }
                            }
                        }
                    }
                    Rdna2Detail::Ds {
                        addr, data0, data1, ..
                    } => {
                        note_rmw_read(&mut leaked_loads, rmw_pairs, &state, *addr, inst_idx);
                        note_rmw_read(&mut leaked_loads, rmw_pairs, &state, *data0, inst_idx);
                        note_rmw_read(&mut leaked_loads, rmw_pairs, &state, *data1, inst_idx);
                    }
                    Rdna2Detail::Flat { addr, data, .. } => {
                        note_rmw_read(&mut leaked_loads, rmw_pairs, &state, *addr, inst_idx);
                        note_rmw_read(&mut leaked_loads, rmw_pairs, &state, *data, inst_idx);
                    }
                    _ => {}
                }
            }
            transfer_inst(&mut state, bytes, inst_idx, inst);
        }
    }
    leaked_loads
}

/// Analyze `active` over `cfg` and return `inst_idx -> dword_width` (`1` or `2`) for every
/// 32-bit MUBUF formatted `xyzw` load/store (`op == 0x03 | 0x07`, `idxen && !offen`, `bit25 == 0`)
/// targeting a proven 1-dword (`stride = 4`) or 2-dword (`stride = 8`) typed buffer.
pub(super) fn analyze_narrow_mubuf_format_insts(
    bytes: &[u8],
    active: &[Rdna2Instruction],
    cfg: &ControlFlowGraph,
    plan: &ProgramPlan,
) -> BTreeMap<usize, u8> {
    let mut result = BTreeMap::new();
    // Fast skip when the shader contains no 32-bit MUBUF `buffer_store_format_xyzw` (`op == 0x07`).
    let has_xyzw_store = active.iter().any(|inst| {
        !inst.truncated
            && matches!(
                inst.detail,
                Rdna2Detail::Mubuf {
                    op: 0x07,
                    idxen: true,
                    offen: false,
                    ..
                }
            )
            && !mubuf_is_d16_raw(bytes, inst.offset)
    });
    if !has_xyzw_store || cfg.blocks.is_empty() {
        return result;
    }

    // 1. Bounded forward CFG worklist fixpoint over VGPR/SGPR value provenance.
    let n_blocks = cfg.blocks.len();
    let mut block_in: Vec<Option<FlowState>> = vec![None; n_blocks];
    let mut visits = vec![0u8; n_blocks];
    let mut worklist = VecDeque::new();
    block_in[0] = Some(FlowState::entry());
    worklist.push_back(0usize);

    while let Some(bb_id) = worklist.pop_front() {
        let block = &cfg.blocks[bb_id];
        if block.synthetic_exit {
            continue;
        }
        let Some(mut state) = block_in[bb_id].clone() else {
            continue;
        };
        for inst_idx in block.instr_range.clone() {
            if let Some(inst) = active.get(inst_idx) {
                transfer_inst(&mut state, bytes, inst_idx, inst);
            }
        }
        for sid in block.terminator.successors() {
            if sid >= n_blocks || cfg.blocks[sid].synthetic_exit {
                continue;
            }
            let changed = match &mut block_in[sid] {
                None => {
                    block_in[sid] = Some(state.clone());
                    true
                }
                Some(existing) => {
                    if visits[sid] >= MAX_BLOCK_VISITS {
                        false
                    } else {
                        existing.meet_into(&state, sid)
                    }
                }
            };
            if changed {
                visits[sid] = visits[sid].saturating_add(1);
                worklist.push_back(sid);
            }
        }
    }

    // 2. Collect per-instruction classification and per-ResourceKey evidence.
    let mut evidence: BTreeMap<ResourceKey, BufferFormatEvidence> = BTreeMap::new();
    let mut rmw_x_pairs: BTreeMap<usize, usize> = BTreeMap::new(); // load_inst -> store_inst
    let mut xyzw_insts: Vec<(usize, u8, Vec<ResourceKey>)> = Vec::new(); // (inst_idx, op, keys)

    for (bb_id, block) in cfg.blocks.iter().enumerate() {
        if block.synthetic_exit {
            continue;
        }
        let Some(mut state) = block_in[bb_id].clone() else {
            continue;
        };
        for inst_idx in block.instr_range.clone() {
            let Some(inst) = active.get(inst_idx) else {
                continue;
            };
            if !inst.truncated
                && let Rdna2Detail::Mubuf {
                    op,
                    offen: false,
                    idxen: true,
                    vaddr,
                    vdata,
                    srsrc,
                    ..
                } = inst.detail
                && matches!(op, 0x00..=0x07)
                && !mubuf_is_d16_raw(bytes, inst.offset)
            {
                let keys = inst_resource_keys(plan, inst_idx, srsrc);
                match op {
                    0x00 | 0x04 => {
                        for &k in &keys {
                            evidence.entry(k).or_default().has_single_comp = true;
                        }
                    }
                    0x01 | 0x05 => {
                        for &k in &keys {
                            evidence.entry(k).or_default().has_explicit_xy = true;
                        }
                    }
                    0x02 | 0x06 => {
                        for &k in &keys {
                            evidence.entry(k).or_default().has_explicit_xyz = true;
                        }
                    }
                    0x03 => {
                        xyzw_insts.push((inst_idx, op, keys));
                    }
                    0x07 => {
                        let vals: Option<[VgprVal; 4]> = (|| {
                            let r0 = checked_vgpr_reg(vdata, 0)?;
                            let r1 = checked_vgpr_reg(vdata, 1)?;
                            let r2 = checked_vgpr_reg(vdata, 2)?;
                            let r3 = checked_vgpr_reg(vdata, 3)?;
                            Some([
                                state.vgpr[usize::from(r0)],
                                state.vgpr[usize::from(r1)],
                                state.vgpr[usize::from(r2)],
                                state.vgpr[usize::from(r3)],
                            ])
                        })();
                        if let Some([v0, v1, v2, v3]) = vals {
                            if v0 == v1 && v1 == v2 && v2 == v3 {
                                let is_const = matches!(v0, VgprVal::Const(_));
                                for &k in &keys {
                                    let ev = evidence.entry(k).or_default();
                                    if is_const {
                                        ev.has_splat4_const = true;
                                    } else {
                                        ev.has_splat4_nonconst = true;
                                    }
                                }
                            } else if v0 != v1
                                && v2 == v0
                                && v3 == v0
                                && !matches!(v0, VgprVal::Const(_))
                            {
                                // 2-component `RWBuffer<T2>` store: `(x, y, x, x)` with non-constant `.x`.
                                for &k in &keys {
                                    evidence.entry(k).or_default().has_splat2 = true;
                                }
                            } else if let (
                                VgprVal::FmtLoadXyzw {
                                    load_inst: l1,
                                    srsrc: sr1,
                                    vaddr: va1,
                                    comp: 1,
                                },
                                VgprVal::FmtLoadXyzw {
                                    load_inst: l2,
                                    srsrc: sr2,
                                    vaddr: va2,
                                    comp: 2,
                                },
                                VgprVal::FmtLoadXyzw {
                                    load_inst: l3,
                                    srsrc: sr3,
                                    vaddr: va3,
                                    comp: 3,
                                },
                            ) = (v1, v2, v3)
                                && l1 == l2
                                && l2 == l3
                                && sr1 == srsrc
                                && sr2 == srsrc
                                && sr3 == srsrc
                                && va1 == vaddr
                                && va2 == vaddr
                                && va3 == vaddr
                                && v0
                                    != (VgprVal::FmtLoadXyzw {
                                        load_inst: l1,
                                        srsrc,
                                        vaddr,
                                        comp: 0,
                                    })
                            {
                                rmw_x_pairs.insert(l1, inst_idx);
                                for &k in &keys {
                                    evidence.entry(k).or_default().has_rmw_x_only = true;
                                }
                            } else if matches!(
                                v0,
                                VgprVal::FmtLoadXyzw {
                                    srsrc: sr0,
                                    vaddr: va0,
                                    comp: 0,
                                    ..
                                } if sr0 == srsrc && va0 == vaddr
                            ) {
                                // RMW that kept `.x` and modified `.y`/`.z`/`.w` (multi-component).
                                for &k in &keys {
                                    evidence.entry(k).or_default().has_non_x_rmw = true;
                                }
                            } else {
                                // Genuine multi-channel store (distinct `.z`/`.w` or const-padded
                                // non-splat4 vector): veto narrowing on this `ResourceKey`.
                                for &k in &keys {
                                    evidence.entry(k).or_default().has_distinct_multi_store = true;
                                }
                            }
                        }
                        xyzw_insts.push((inst_idx, op, keys));
                    }
                    _ => {}
                }
            }
            transfer_inst(&mut state, bytes, inst_idx, inst);
        }
    }

    // 3. Verify RMW `.yzw` outputs are never consumed outside the paired store.
    let leaked_rmw = check_rmw_yzw_unread_elsewhere(&block_in, bytes, active, cfg, &rmw_x_pairs);
    rmw_x_pairs.retain(|load_inst, _| !leaked_rmw.contains(load_inst));

    // 4. Resolve proven per-ResourceKey dword width (`1` or `2`).
    let mut key_width: BTreeMap<ResourceKey, u8> = BTreeMap::new();
    for (&key, ev) in &evidence {
        if let Some(w) = ev.resolved_width() {
            key_width.insert(key, w);
        }
    }

    // 5. Mark every `xyzw` load/store whose target ResourceKey(s) all agree on one narrowed width.
    for (inst_idx, op, keys) in xyzw_insts {
        if keys.is_empty() {
            continue;
        }
        let first_w = key_width.get(&keys[0]).copied();
        if let Some(w) = first_w
            && keys.iter().all(|k| key_width.get(k).copied() == Some(w))
            && matches!(op, 0x03 | 0x07)
        {
            result.insert(inst_idx, w);
        }
    }
    // Ensure paired `.x`-only RMW loads/stores always stay consistent.
    for (&load_inst, &store_inst) in &rmw_x_pairs {
        if let Some(&w) = result.get(&store_inst) {
            result.insert(load_inst, w);
        }
    }
    result
}

/// Run combined MUBUF formatted buffer analysis: width narrowing (`1|2` dwords) plus 16-bit
/// typed-buffer detection (`R16G16B16A16_UINT` `stride == 8` and `R16_UINT` `stride < 4` stores).
pub(super) fn analyze_mubuf_format(
    bytes: &[u8],
    active: &[Rdna2Instruction],
    cfg: &ControlFlowGraph,
    plan: &ProgramPlan,
) -> MubufFormatAnalysis {
    let narrow_insts = analyze_narrow_mubuf_format_insts(bytes, active, cfg, plan);
    let (xyzw_u16_insts, subdword_store_insts) =
        super::mubuf_format_u16::analyze_mubuf_format_16bit(bytes, active, cfg, &narrow_insts);
    MubufFormatAnalysis {
        narrow_insts,
        xyzw_u16_insts,
        subdword_store_insts,
    }
}

impl IrEmitter {
    /// Narrow a 32-bit MUBUF formatted `xyzw` op (`LoadDwords(4)` / `StoreDwords(4)`) to `1` or
    /// `2` dwords (`stride = 4` or `8`) when `analyze_narrow_mubuf_format_insts` proved the target
    /// buffer width. Returns `(effective_op, narrowed_load_width)`.
    #[inline]
    pub(super) fn narrow_mubuf_format_op(
        &self,
        inst_idx: usize,
        is_mtbuf: bool,
        buf_op: StorageBufOpKind,
    ) -> (StorageBufOpKind, Option<u8>) {
        if !is_mtbuf
            && let Some(&w) = self.mubuf_format_analysis.narrow_insts.get(&inst_idx)
            && matches!(w, 1 | 2)
        {
            match buf_op {
                StorageBufOpKind::StoreDwords(4) => (StorageBufOpKind::StoreDwords(w), None),
                StorageBufOpKind::LoadDwords(4) => (StorageBufOpKind::LoadDwords(w), Some(w)),
                other => (other, None),
            }
        } else {
            (buf_op, None)
        }
    }

    /// Populate missing tail channels (`w..4`) with `(0, 0, 1)` for a narrowed
    /// `buffer_load_format_xyzw` on a 1- or 2-component `R32`/`R32G32` buffer (matching RDNA2
    /// hardware format expansion; `ir_opt` eliminates unused channels).
    pub(super) fn fill_narrowed_format_load_tail(&mut self, vdata: u8, width: u8) {
        let zero = self.lit_u32(0);
        let one = self.lit_u32(1);
        for k in width..3 {
            self.store_vgpr_offset_u32(vdata, k, zero);
        }
        if width < 4 {
            self.store_vgpr_offset_u32(vdata, 3, one);
        }
    }
}
